"""Body-owned face verification: detect bodies first and stop rescanning locked IDs."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .identity import TrackIdentity
from .quality import QualityResult
from .types import Detection

LOST_BODY_FRAMES = 120
MIN_FACE_SIZE = 40
MIN_FACE_SCORE = 0.55
MIN_MATCH_MARGIN = 0.06
MAX_BODY_IOU = 0.25


@dataclass
class BodyState:
    status: str = "UNRECOGNIZED"
    name: str = "Unknown"
    color: tuple[int, int, int] = (0, 0, 255)
    face_locked: bool = False
    ema: np.ndarray | None = None
    temp_face: object | None = None
    identity: str | None = None
    similarity: float | None = None
    margin: float | None = None
    samples: int = 0
    unknown_streak: int = 0
    last_seen: int = 0
    generation: int = 0
    candidate: str | None = None
    confirmations: int = 0

    def break_confirmation(self):
        self.candidate = None
        self.confirmations = 0


class BodyTrackletAdapter:
    """Retained body EMA access for the dashboard's session bookkeeping."""

    def __init__(self, states):
        self.states = states

    def get(self, track_id):
        state = self.states.get(track_id)
        if state is None or state.samples == 0:
            return None
        return TrackIdentity(
            state.identity, state.samples, state.similarity or 0.0, state.margin or 0.0,
            status="AUTHORIZED" if state.face_locked else "PENDING",
            locked=state.face_locked,
        )

    def embedding(self, track_id):
        state = self.states.get(track_id)
        return state.ema.copy() if state is not None and state.ema is not None else None

    def reset(self):
        self.states.clear()


def _unit(vector):
    vector = np.asarray(vector, np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("A body face embedding must be a finite, nonempty vector.")
    norm = np.linalg.norm(vector)
    if norm <= 1e-8 or not np.isfinite(norm):
        raise ValueError("A body face embedding must have nonzero length.")
    return vector / norm


def _frame_box(body, shape):
    height, width = shape[:2]
    box = np.asarray(body, np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    x1, y1 = np.floor(box[:2]).astype(int)
    x2 = int(np.ceil(box[2]))
    y2 = int(np.ceil(box[3]))
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _body_overlaps(tracked):
    """Maximum IoU with any other visible body, including already locked bodies."""
    overlaps = {track.track_id: 0.0 for track in tracked}
    for index, first in enumerate(tracked):
        a = np.asarray(first.detection.bbox)
        for second in tracked[index + 1:]:
            b = np.asarray(second.detection.bbox)
            intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
            area = float(np.prod(intersection))
            union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area)
            iou = area / union if union > 0 else 0.0
            overlaps[first.track_id] = max(overlaps[first.track_id], iou)
            overlaps[second.track_id] = max(overlaps[second.track_id], iou)
    return overlaps


def _duplicate_face(first, second):
    a, b = np.asarray(first.bbox), np.asarray(second.bbox)
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
    overlap = float(np.prod(intersection))
    union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap)
    return union > 0 and overlap / union >= 0.85


def _assign_faces(tracked, faces):
    """One global face/body assignment, preferring the nearest body's top center."""
    unique = []
    for face in sorted(faces, key=lambda item: (-item.score, *item.bbox.tolist())):
        if not any(_duplicate_face(face, existing) for existing in unique):
            unique.append(face)
    preferred = []
    for index, face in enumerate(unique):
        center = (face.bbox[:2] + face.bbox[2:]) / 2
        candidates = []
        for track in tracked:
            box = track.detection.bbox
            top_center = np.array([(box[0] + box[2]) / 2, box[1]])
            if (
                box[0] + 0.2 * (box[2] - box[0]) <= center[0]
                <= box[2] - 0.2 * (box[2] - box[0])
                and box[1] <= center[1] <= box[1] + 0.38 * (box[3] - box[1])
            ):
                candidates.append((float(np.linalg.norm(center - top_center)), track.track_id))
        if candidates:
            distance, track_id = min(candidates)
            preferred.append((distance, track_id, index))
    assigned = {}
    for _, track_id, index in sorted(preferred):
        # A competing face stays unmatched instead of being redirected to a
        # farther body, which could transfer identity during a crossing.
        if track_id not in assigned:
            assigned[track_id] = unique[index]
    return assigned, len(unique)


class BodyMasterPipeline:
    def __init__(self, owner):
        self.owner = owner
        self.states: dict[int, BodyState] = {}
        self.tracklets = BodyTrackletAdapter(self.states)
        self._processed = 0
        self._next_generation = 0

    def reset(self):
        self.states.clear()
        self._processed = 0

    def _find_faces(self, frame, tracked):
        owner = self.owner
        unlocked = [track for track in tracked if not self.states[track.track_id].face_locked]
        if not unlocked:
            return {}, 0
        # SCRFD sees one native-size frame. Mask the entire locked body so its
        # face cannot seed a neighboring unverified track during a crossing.
        mask = np.ones(frame.shape[:2], dtype=bool)
        for track in tracked:
            if self.states[track.track_id].face_locked:
                region = _frame_box(track.detection.bbox, frame.shape)
                if region is not None:
                    x1, y1, x2, y2 = region
                    mask[y1:y2, x1:x2] = False
        scan = frame
        if not mask.all():
            scan = frame.copy()
            scan[~mask] = 0
        detector = owner.detector
        detected = (
            detector.detect(scan, stop_event=owner.stop_event)
            if owner.stop_event is not None and getattr(detector, "supports_stop_event", False)
            else detector.detect(scan)
        )
        height, width = frame.shape[:2]
        faces = []
        for face in detected:
            box, points = np.asarray(face.bbox), np.asarray(face.keypoints)
            if (
                box.shape != (4,) or points.shape != (5, 2)
                or not np.isfinite(box).all() or not np.isfinite(points).all()
                or not np.isfinite(face.score) or face.score < MIN_FACE_SCORE
                or np.any(box[2:] <= box[:2])
                or np.any(box[:2] < 0) or box[2] > width or box[3] > height
                or np.any(points < box[:2]) or np.any(points > box[2:])
                or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height)
            ):
                continue
            coords = np.vstack(((box[:2] + box[2:]) / 2, points)).astype(int)
            if not mask[coords[:, 1], coords[:, 0]].all():
                continue
            faces.append(Detection(box.astype(np.float32), float(face.score),
                                   points.astype(np.float32)))
        polygon = owner.polygon(frame)
        faces = [
            face for face in faces
            if polygon is None or cv2.pointPolygonTest(
                polygon, tuple(map(float, (face.bbox[:2] + face.bbox[2:]) / 2)), False,
            ) >= 0
        ]
        return _assign_faces(unlocked, faces)

    def _quality(self, frame, detection):
        quality = self.owner.gate.evaluate(frame, detection)
        reasons = list(quality.reasons)
        # Saved settings may predate the body verifier's minimum requirements.
        if min(detection.bbox[2:] - detection.bbox[:2]) < MIN_FACE_SIZE:
            reasons.append("tiny_face")
        if detection.score < MIN_FACE_SCORE:
            reasons.append("low_detection_score")
        return QualityResult(
            quality.accepted and not reasons, tuple(dict.fromkeys(reasons)), quality.metrics,
        )

    def process(self, frame, frame_index, *, prepared=None, motion_decision=None):
        owner = self.owner
        started = time.perf_counter()
        paused = owner._recognition_is_paused()

        def moving():
            nonlocal paused
            paused = paused or owner._recognition_is_paused()
            return paused

        self._processed += 1
        prepared = prepared if prepared is not None else owner.detect_frame(frame)
        bodies = prepared["bodies"] or []
        track_started = time.perf_counter()
        tracked = owner.tracker.update(bodies)
        visible_ids = {track.track_id for track in tracked}
        for track_id, state in list(self.states.items()):
            if track_id not in visible_ids:
                state.break_confirmation()
                if self._processed - state.last_seen > LOST_BODY_FRAMES:
                    del self.states[track_id]
        for track in tracked:
            if track.track_id not in self.states:
                self._next_generation += 1
                self.states[track.track_id] = BodyState(generation=self._next_generation)
            self.states[track.track_id].last_seen = self._processed
        track_seconds = time.perf_counter() - track_started
        face_started = time.perf_counter()
        assigned, face_count = self._find_faces(frame, tracked)
        face_seconds = time.perf_counter() - face_started
        observations, authorized, decisions = [], {}, {}
        overlaps = _body_overlaps(tracked)
        active_identities = {
            self.states[track_id].identity for track_id in visible_ids
            if self.states[track_id].face_locked
        }
        quality_seconds = recognition_seconds = 0.0
        for track in tracked:
            state = self.states[track.track_id]
            previous_status = self._legacy_status(state)
            detection = assigned.get(track.track_id)
            newly_locked = embedded = False
            gate_started = time.perf_counter()
            quality = (
                QualityResult(True, (), {}) if state.face_locked
                else QualityResult(False, ("camera_moving",), {}) if moving()
                else QualityResult(False, ("body_overlap",), {"body_iou": overlaps[track.track_id]})
                if overlaps[track.track_id] > MAX_BODY_IOU
                else self._quality(frame, detection) if detection is not None
                else QualityResult(False, ("face_not_visible",), {})
            )
            if not state.face_locked and not quality.accepted:
                state.break_confirmation()
            quality_seconds += time.perf_counter() - gate_started
            if (
                not state.face_locked and detection is not None and quality.accepted
                and not moving()
            ):
                recognize_started = time.perf_counter()
                vector = _unit(owner.recognizer.embed(frame, detection.keypoints))
                if not moving():
                    alpha = owner.config.recognition.ema_alpha
                    combined = vector if state.ema is None else (1-alpha)*state.ema + alpha*vector
                    ema = _unit(combined) if np.linalg.norm(combined) > 1e-8 else vector
                    match = owner.gallery.match(
                        ema, threshold=owner.config.recognition.threshold,
                        margin=max(MIN_MATCH_MARGIN, owner.config.recognition.margin),
                    )
                    if not moving():
                        state.ema = ema.copy()
                        state.samples += 1
                        state.similarity, state.margin = match.similarity, match.margin
                        if (
                            match.identity is None
                            and owner.gallery.size > 0
                            and match.similarity < owner.config.recognition.unknown_threshold
                        ):
                            state.unknown_streak += 1
                        else:
                            state.unknown_streak = 0
                        embedded = True
                        if match.identity is None or match.identity in active_identities:
                            state.break_confirmation()
                        else:
                            state.confirmations = (
                                state.confirmations + 1 if state.candidate == match.identity else 1
                            )
                            state.candidate = match.identity
                            if state.confirmations >= max(
                                3, owner.config.recognition.confirm_matches,
                            ):
                                state.identity = state.name = match.identity
                                state.status, state.color = "RECOGNIZED", (0, 255, 0)
                                state.face_locked = newly_locked = True
                                active_identities.add(match.identity)
                                authorized[track.track_id] = state.ema.copy()
                recognition_seconds += time.perf_counter() - recognize_started
            if moving():
                quality = owner._moving_quality(quality)
                if not state.face_locked:
                    state.break_confirmation()
            status = self._legacy_status(state)
            if status == "UNAUTHORIZED" and previous_status != status:
                decisions[track.track_id] = state.ema.copy()
            # Crops are local temporaries. A locked track retains neither its
            # face coordinates nor pixels; all subsequent frames are body-only.
            state.temp_face = None
            visible_face = detection is not None and not state.face_locked
            observations.append({
                "track_id": track.track_id, "track_generation": state.generation,
                "bbox": track.detection.bbox.tolist(),
                "face_bbox": detection.bbox.tolist() if visible_face else None,
                "face_keypoints": detection.keypoints.tolist() if visible_face else None,
                "tracking_kind": "body", "face_visible": visible_face,
                "appearance_pending": False, "detection_score": track.detection.score,
                "identity": state.identity, "name": state.name,
                "similarity": state.similarity, "margin": state.margin,
                "samples": state.samples, "embedded": embedded,
                "status": status,
                "recognition_status": state.status, "face_locked": state.face_locked,
                "body_color": state.color, "recognition_locked": state.face_locked,
                "recognition_source": "gallery", "session_relinked": False,
                "decision_changed": newly_locked or status != previous_status,
                "recognition_paused": paused,
                "quality": {
                    "accepted": quality.accepted, "reasons": quality.reasons,
                    "metrics": quality.metrics,
                },
            })
        owner._had_visible_tracks = bool(tracked)
        owner._last_frame_index = frame_index
        return {
            "frame_index": frame_index, "detections_in_roi": face_count,
            "tracking_kind": "body", "faces": observations,
            "bodies": [
                {"bbox": body.bbox.tolist(), "detection_score": body.score} for body in bodies
            ],
            "inference_skipped": False, "recognition_paused": paused,
            "motion": {"reason": "body_master", "fraction": 0.0},
            "_decision_embeddings": decisions, "_authorized_embeddings": authorized,
            "timing_ms": {
                "motion_gate": 0.0, "detect_roi": face_seconds*1000,
                "body_detect": prepared["body_seconds"]*1000, "body_reid": 0.0,
                "track": track_seconds*1000, "quality": quality_seconds*1000,
                "recognize_match": recognition_seconds*1000,
                "pipeline": (time.perf_counter()-started)*1000,
            },
        }

    def _legacy_status(self, state):
        if state.face_locked:
            return "AUTHORIZED"
        return (
            "UNAUTHORIZED"
            if state.unknown_streak >= self.owner.config.recognition.unknown_min_samples
            else "PENDING"
        )
