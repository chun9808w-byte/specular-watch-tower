"""Cheap image-quality checks and five-landmark geometric pose proxies.

Yaw and pitch values here are dimensionless heuristics, not head-pose angles.
Tune them using representative camera clips. Only eye-line roll is an angle.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Detection


@dataclass(frozen=True)
class QualityResult:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float]


class QualityGate:
    @classmethod
    def for_enrollment(cls, **thresholds) -> QualityGate:
        """Allow softer webcam reference photos while honoring lower user settings."""
        thresholds["min_blur_variance"] = min(thresholds.get("min_blur_variance", 40), 10)
        return cls(**thresholds)

    def __init__(
        self,
        min_face_size: float = 64,
        min_detection_score: float = 0.5,
        min_blur_variance: float = 40,
        max_yaw_ratio: float = 0.35,
        min_pitch_ratio: float = 0.15,
        max_pitch_ratio: float = 0.85,
        max_roll_degrees: float = 30,
    ) -> None:
        values = [
            min_face_size,
            min_detection_score,
            min_blur_variance,
            max_yaw_ratio,
            min_pitch_ratio,
            max_pitch_ratio,
            max_roll_degrees,
        ]
        if not np.isfinite(values).all():
            raise ValueError("Quality thresholds must be finite")
        if min_face_size <= 0 or min_blur_variance < 0:
            raise ValueError("Face size must be positive and blur variance nonnegative")
        if not 0 <= min_detection_score <= 1 or max_yaw_ratio < 0:
            raise ValueError("Invalid confidence or yaw threshold")
        if not 0 <= min_pitch_ratio < max_pitch_ratio <= 1:
            raise ValueError("Pitch proxy limits must satisfy 0 <= min < max <= 1")
        if not 0 <= max_roll_degrees <= 180:
            raise ValueError("Roll limit must be between 0 and 180 degrees")
        self.min_face_size = min_face_size
        self.min_detection_score = min_detection_score
        self.min_blur_variance = min_blur_variance
        self.max_yaw_ratio = max_yaw_ratio
        self.min_pitch_ratio = min_pitch_ratio
        self.max_pitch_ratio = max_pitch_ratio
        self.max_roll_degrees = max_roll_degrees

    def evaluate(self, frame_bgr: np.ndarray, detection: Detection) -> QualityResult:
        reasons: list[str] = []
        metrics: dict[str, float] = {}
        box = np.asarray(detection.bbox, dtype=np.float64)
        points = np.asarray(detection.keypoints, dtype=np.float64)
        score = float(detection.score)
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size:
            raise ValueError("Quality gate requires a nonempty BGR image")
        if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(score):
            return QualityResult(False, ("invalid_detection",), metrics)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            return QualityResult(False, ("invalid_landmarks",), metrics)
        width, height = box[2:] - box[:2]
        metrics.update(face_width=float(width), face_height=float(height), detection_score=score)
        if width <= 0 or height <= 0:
            return QualityResult(False, ("invalid_bbox",), metrics)
        if min(width, height) < self.min_face_size:
            reasons.append("tiny_face")
        if score < self.min_detection_score:
            reasons.append("low_detection_score")
        frame_h, frame_w = frame_bgr.shape[:2]
        if box[0] < 0 or box[1] < 0 or box[2] > frame_w or box[3] > frame_h:
            reasons.append("clipped_bbox")
        if (
            np.any(points < box[:2])
            or np.any(points > box[2:])
            or np.any(points < 0)
            or np.any(points[:, 0] >= frame_w)
            or np.any(points[:, 1] >= frame_h)
        ):
            reasons.append("landmarks_outside_face")
        x1, y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
        x2, y2 = np.minimum(np.ceil(box[2:]), [frame_w, frame_h]).astype(int)
        if x2 <= x1 or y2 <= y1:
            return QualityResult(False, tuple(reasons + ["empty_crop"]), metrics)
        gray = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        metrics["blur_variance"] = blur_variance
        if blur_variance < self.min_blur_variance:
            reasons.append("blurred_face")

        eye_vector = points[1] - points[0]
        eye_distance = float(np.linalg.norm(eye_vector))
        if eye_distance < 1 or eye_vector[0] <= 0:
            return QualityResult(False, tuple(reasons + ["degenerate_landmarks"]), metrics)
        # Project into an eye-aligned coordinate system before evaluating proxies.
        eye_center = (points[0] + points[1]) / 2
        x_axis = eye_vector / eye_distance
        y_axis = np.array([-x_axis[1], x_axis[0]])
        nose = points[2] - eye_center
        mouth = (points[3] + points[4]) / 2 - eye_center
        mouth_depth = float(mouth @ y_axis)
        if mouth_depth < 1 or float((points[4] - points[3]) @ x_axis) < 1:
            return QualityResult(False, tuple(reasons + ["degenerate_landmarks"]), metrics)
        yaw_ratio = abs(float(nose @ x_axis)) / eye_distance
        pitch_ratio = float(nose @ y_axis) / mouth_depth
        roll_degrees = float(np.degrees(np.arctan2(eye_vector[1], eye_vector[0])))
        metrics.update(yaw_ratio=yaw_ratio, pitch_ratio=pitch_ratio, roll_degrees=roll_degrees)
        if yaw_ratio > self.max_yaw_ratio:
            reasons.append("yaw_proxy")
        if not self.min_pitch_ratio <= pitch_ratio <= self.max_pitch_ratio:
            reasons.append("pitch_proxy")
        if abs(roll_degrees) > self.max_roll_degrees:
            reasons.append("roll")
        return QualityResult(not reasons, tuple(reasons), metrics)
