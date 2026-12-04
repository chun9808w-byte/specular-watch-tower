"""Optional ONNX body models; no PyTorch dependency in the camera runtime.

Person detection accepts raw YOLOv8/YOLO11 detect exports, not end-to-end NMS,
YOLOv5 objectness heads, segmentation, or pose exports. Re-ID accepts an OSNet
feature export with external Torchreid-style RGB/ImageNet normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import _create_session, _nms, _run_session, _validate_frame, _validate_input


@dataclass(frozen=True)
class BodyDetection:
    bbox: np.ndarray
    score: float


class ONNXPersonDetector:
    """COCO class 0 (person), with pixel-space center/size raw YOLO outputs.

    Supported tensor layouts are [1,84,N] and [1,N,84]. A person-only export
    may use 5 channels, [cx,cy,w,h,person_probability], in either layout.
    Normalized coordinates, logits and objectness columns are not supported.
    """

    def __init__(
        self,
        model_path: Path,
        input_size: tuple[int, int] = (640, 640),
        score_threshold: float = 0.1,
        nms_threshold: float = 0.45,
        providers: list[str] | None = None,
        max_detections: int = 100,
    ) -> None:
        self.input_size = tuple(input_size)
        if len(self.input_size) != 2 or any(size < 32 or size % 32 for size in input_size):
            raise ValueError("YOLO input width and height must be positive multiples of 32.")
        if not 0 <= score_threshold <= 1 or not 0 < nms_threshold <= 1:
            raise ValueError("YOLO confidence/NMS thresholds must be in [0,1] / (0,1].")
        if not isinstance(max_detections, int) or not 1 <= max_detections <= 1000:
            raise ValueError("YOLO max_detections must be an integer in [1,1000].")
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_detections = max_detections
        self.session = _create_session(Path(model_path), providers)
        self.input_name = _validate_input(self.session, self.input_size, "YOLO person detector")
        outputs = self.session.get_outputs()
        if len(outputs) != 1:
            raise ValueError("YOLO person detector requires one raw detection output.")
        self.output_name = outputs[0].name
        shape = outputs[0].shape
        if len(shape) != 3 or isinstance(shape[0], int) and shape[0] != 1:
            raise ValueError("YOLO person detector requires raw [1,84,N] / [1,N,84] output.")
        if all(isinstance(axis, int) for axis in shape[1:]):
            self._rows(np.empty((1, *shape[1:]), np.float32))

    @staticmethod
    def _rows(raw: np.ndarray) -> np.ndarray:
        value = np.asarray(raw)
        if value.ndim != 3 or value.shape[0] != 1 or value.dtype.kind != "f":
            raise ValueError("YOLO output must be floating-point [1,84,N] or [1,N,84].")
        channels_first = value.shape[1] in (5, 84)
        channels_last = value.shape[2] in (5, 84)
        if channels_first == channels_last:
            raise ValueError(
                f"Unsupported or ambiguous YOLO output {value.shape}; expected raw 84 "
                "COCO channels or 5 person-only channels. End-to-end/NMS exports are unsupported."
            )
        return value[0].T if channels_first else value[0]

    def detect(self, frame_bgr: np.ndarray) -> list[BodyDetection]:
        _validate_frame(frame_bgr)
        image_h, image_w = frame_bgr.shape[:2]
        width, height = self.input_size
        scale = min(width / image_w, height / image_h)
        resized_w = max(1, min(width, round(image_w * scale)))
        resized_h = max(1, min(height, round(image_h * scale)))
        # Centered integer letterbox, exactly matching the pixels submitted to ORT.
        left, top = (width - resized_w) // 2, (height - resized_h) // 2
        padded = np.full((height, width, 3), 114, np.uint8)
        padded[top : top + resized_h, left : left + resized_w] = cv2.resize(
            frame_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
        )
        blob = cv2.dnn.blobFromImage(
            padded, scalefactor=1 / 255.0, size=self.input_size, swapRB=True
        )
        raw = _run_session(
            self.session, [self.output_name], {self.input_name: blob}, "YOLO person detector"
        )
        if len(raw) != 1:
            raise ValueError("YOLO person detector returned an unexpected output count.")
        rows = self._rows(raw[0]).astype(np.float32, copy=False)
        if not len(rows):
            return []
        finite = np.isfinite(rows).all(axis=1)
        rows = rows[finite]
        probabilities = rows[:, 4:]
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("YOLO class scores must be probabilities in [0,1], not logits.")
        person_scores = probabilities[:, 0]
        # The winning COCO class must be person; a high car score cannot admit a body.
        selected = (person_scores >= self.score_threshold) & (probabilities.argmax(axis=1) == 0)
        rows, scores = rows[selected], person_scores[selected]
        if not len(rows):
            return []
        valid = (rows[:, 2] > 0) & (rows[:, 3] > 0)
        rows, scores = rows[valid], scores[valid]
        centers, sizes = rows[:, :2], rows[:, 2:4]
        boxes = np.column_stack((centers - sizes / 2, centers + sizes / 2))
        factors = np.array([resized_w / image_w, resized_h / image_h], np.float32)
        boxes = (boxes - np.array([left, top, left, top], np.float32)) / np.tile(factors, 2)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_h)
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0])
        valid &= boxes[:, 3] > boxes[:, 1]
        boxes, scores = boxes[valid], scores[valid]
        # Bound pathological model outputs before quadratic greedy NMS.
        candidates = np.argsort(-scores, kind="stable")[:3000]
        boxes, scores = boxes[candidates], scores[candidates]
        return [
            BodyDetection(bbox=boxes[index].copy(), score=float(scores[index]))
            for index in _nms(boxes, scores, self.nms_threshold)[: self.max_detections]
        ]


class ONNXBodyReID:
    """OSNet-style eval features: RGB [1,3,256,128], ImageNet normalization.

    The export must output features rather than training classifier logits and
    must not embed its own pixel normalization. This is an appearance vector,
    never a substitute for the face gallery or evidence of lab authorization.
    """

    def __init__(
        self,
        model_path: Path,
        input_size: tuple[int, int] = (128, 256),
        providers: list[str] | None = None,
    ) -> None:
        self.input_size = tuple(input_size)
        if len(self.input_size) != 2 or any(size <= 0 for size in self.input_size):
            raise ValueError("Re-ID input width and height must be positive.")
        self.session = _create_session(Path(model_path), providers)
        self.input_name = _validate_input(self.session, self.input_size, "OSNet Re-ID")
        outputs = self.session.get_outputs()
        if len(outputs) != 1:
            raise ValueError("OSNet Re-ID requires one feature output.")
        self.output_name = outputs[0].name
        shape = outputs[0].shape
        if (
            len(shape) != 2
            or isinstance(shape[0], int)
            and shape[0] != 1
            or isinstance(shape[1], int)
            and shape[1] < 2
        ):
            raise ValueError("OSNet Re-ID requires features shaped [1,dimension].")
        self.dimension = shape[1] if isinstance(shape[1], int) else None

    def embed(self, frame_bgr: np.ndarray, bbox) -> np.ndarray:
        _validate_frame(frame_bgr)
        box = np.asarray(bbox, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            raise ValueError("Re-ID crop requires one finite positive-area xyxy box.")
        height, width = frame_bgr.shape[:2]
        box = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
        x1, y1 = np.floor(box[:2]).astype(np.int64)
        x2, y2 = np.ceil(box[2:]).astype(np.int64)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Re-ID body box does not intersect the source image.")
        crop = cv2.resize(frame_bgr[y1:y2, x1:x2], self.input_size, interpolation=cv2.INTER_LINEAR)
        image = crop[:, :, ::-1].astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        blob = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        raw = _run_session(self.session, [self.output_name], {self.input_name: blob}, "OSNet Re-ID")
        if len(raw) != 1:
            raise ValueError("OSNet Re-ID returned an unexpected output count.")
        result = np.asarray(raw[0])
        if (
            result.ndim != 2
            or result.shape[0] != 1
            or result.shape[1] < 2
            or result.dtype.kind != "f"
            or self.dimension is not None
            and result.shape[1] != self.dimension
        ):
            raise ValueError("OSNet Re-ID must return one floating-point feature vector.")
        embedding = result[0].astype(np.float32)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(embedding).all() or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("OSNet Re-ID returned a non-finite or zero embedding.")
        return embedding / norm
