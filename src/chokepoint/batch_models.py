"""Native batch-1..4 ONNX face/person detection with per-image coordinates.

SCRFD requires the derived batch-preserving heads prepared by
``scripts/prepare_batch_models.py``. Original batch-1 SCRFD graphs are rejected;
their H,W,B,C head transpose would mix images if only the input were relabeled.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

from .body_models import BodyDetection, ONNXPersonDetector
from .models import SCRFD, _nms, _run_session, _validate_frame
from .types import Detection


@dataclass(frozen=True, eq=False)
class PreparedImage:
    """One normalized NCHW tensor and its immutable source-image geometry."""

    blob: np.ndarray
    geometry: tuple[int, ...]
    _owner: object


@dataclass(frozen=True, eq=False)
class RawDetections:
    """One frame's model output views; source frames/input tensors are not retained."""

    raw: tuple[np.ndarray, ...]
    geometry: tuple[int, ...]
    _owner: object


class TensorBatchModel:
    """Inference-only adapter for MicroBatchDetector; no resize or NMS runs here."""

    def __init__(self, model):
        if not callable(getattr(model, "infer_prepared_batch", None)):
            raise ValueError("A model with infer_prepared_batch is required")
        self.model = model

    @property
    def session(self):
        return self.model.session

    def detect_batch(self, prepared):
        return self.model.infer_prepared_batch(prepared)


def _prepared_inputs(prepared, owner, size, max_batch_size=4):
    if not isinstance(prepared, (list, tuple)) or len(prepared) > max_batch_size:
        raise ValueError(
            f"Native detector batches must contain zero to {max_batch_size} prepared images"
        )
    width, height = size
    for item in prepared:
        if not isinstance(item, PreparedImage) or item._owner is not owner:
            raise ValueError("Prepared image belongs to a different detector")
        if (
            item.blob.shape != (1, 3, height, width)
            or item.blob.dtype != np.float32
            or not item.blob.flags.c_contiguous
        ):
            raise ValueError("Prepared image tensor has the wrong input contract")
    if not prepared:
        return None
    return prepared[0].blob if len(prepared) == 1 else np.concatenate([x.blob for x in prepared])


def _payload(payload, owner):
    if not isinstance(payload, RawDetections) or payload._owner is not owner:
        raise ValueError("Raw detection payload belongs to a different detector")
    return payload


def _frames(frames, max_batch_size=4) -> list[np.ndarray]:
    if not isinstance(frames, (list, tuple)) or len(frames) > max_batch_size:
        raise ValueError(f"Native detector batches must contain zero to {max_batch_size} images")
    for frame in frames:
        _validate_frame(frame)
    return list(frames)


def _dynamic_batch(session, task: str) -> None:
    batch = session.get_inputs()[0].shape[0]
    if isinstance(batch, int):
        raise ValueError(f"{task} requires a native dynamic-batch ONNX graph")


def _batch_limit(value):
    if type(value) is not int or not 1 <= value <= 4:
        raise ValueError("Maximum detector batch size must be an integer from 1 to 4")
    return value


def bounded_batch_factory(factory, max_batch_size):
    """Keep the configured scheduler limit and native engine profile identical."""
    limit = _batch_limit(max_batch_size)
    return factory if limit == 4 else partial(factory, max_batch_size=limit)


def _bounded_tensor_profiles(model_path, kwargs, max_batch_size=4):
    """Build only the configured range, including its partial batches."""
    max_batch_size = _batch_limit(max_batch_size)
    providers = kwargs.get("providers")
    if not providers or not any(
        (item[0] if isinstance(item, tuple) else item) == "TensorrtExecutionProvider"
        for item in providers
    ):
        return kwargs
    import onnxruntime as ort

    # Metadata inspection executes no graph and needs no TensorRT build.
    metadata = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = metadata.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Batched detection requires one image input")
    name = inputs[0].name
    del metadata
    width, height = kwargs.get("input_size", (640, 640))
    selected = []
    for provider in providers:
        provider_name = provider[0] if isinstance(provider, tuple) else provider
        if provider_name == "TensorrtExecutionProvider":
            options = dict(provider[1]) if isinstance(provider, tuple) else {}
            for key, batch in (("min", 1), ("opt", max_batch_size), ("max", max_batch_size)):
                options.setdefault(
                    f"trt_profile_{key}_shapes", f"{name}:{batch}x3x{height}x{width}"
                )
            selected.append((provider_name, options))
        else:
            selected.append(provider)
    return {**kwargs, "providers": selected}


class BatchSCRFD(SCRFD):
    """One ORT call for 1..4 faces frames; outputs remain [B,anchors,C]."""

    def __init__(self, model_path, *, max_batch_size=4, **kwargs):
        self.max_batch_size = _batch_limit(max_batch_size)
        kwargs = _bounded_tensor_profiles(model_path, kwargs, self.max_batch_size)
        super().__init__(model_path, **kwargs)
        self._prepared_owner = object()
        _dynamic_batch(self.session, "Batched SCRFD")
        if len(self.output_names) != 9:
            raise ValueError("Batched SCRFD supports the prepared nine-output landmark graphs")
        for index, meta in enumerate(self.session.get_outputs()):
            columns = (1, 4, 10)[index // 3]
            if (
                len(meta.shape) != 3
                or isinstance(meta.shape[0], int)
                or isinstance(meta.shape[2], int)
                and meta.shape[2] != columns
            ):
                raise ValueError("Batched SCRFD outputs must retain [batch,anchors,channels]")

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return self.detect_batch([frame_bgr])[0]

    def detect_batch(self, frames) -> list[list[Detection]]:
        frames = _frames(frames, self.max_batch_size)
        prepared = [self.prepare(frame) for frame in frames]
        return [self.finish(payload) for payload in self.infer_prepared_batch(prepared)]

    def prepare(self, frame: np.ndarray) -> PreparedImage:
        """CPU preprocessing, safe to execute in an individual camera caller."""
        _validate_frame(frame)
        width, height = self.input_size
        image_h, image_w = frame.shape[:2]
        scale = min(width / image_w, height / image_h)
        resized_w = max(1, min(width, round(image_w * scale)))
        resized_h = max(1, min(height, round(image_h * scale)))
        image = np.zeros((height, width, 3), np.uint8)
        image[:resized_h, :resized_w] = cv2.resize(frame, (resized_w, resized_h))
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1 / 128.0,
            size=self.input_size,
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        blob.setflags(write=False)
        return PreparedImage(blob, (image_w, image_h, resized_w, resized_h), self._prepared_owner)

    def infer_prepared_batch(self, prepared) -> list[RawDetections]:
        """Concatenate ready tensors and execute exactly one native ONNX call."""
        blob = _prepared_inputs(
            prepared, self._prepared_owner, self.input_size, self.max_batch_size
        )
        if blob is None:
            return []
        outputs = _run_session(
            self.session, self.output_names, {self.input_name: blob}, "Batch SCRFD"
        )
        self._validate_outputs(outputs, len(prepared))
        for output in outputs:
            output.setflags(write=False)
        return [
            RawDetections(
                tuple(output[i : i + 1] for output in outputs), item.geometry, self._prepared_owner
            )
            for i, item in enumerate(prepared)
        ]

    def _validate_outputs(self, outputs, count):
        if len(outputs) != 9:
            raise ValueError("Batched SCRFD returned an unexpected output count")
        for index, output in enumerate(outputs):
            expected = (count, len(self.centers[index % 3]), (1, 4, 10)[index // 3])
            if np.asarray(output).shape != expected or np.asarray(output).dtype.kind != "f":
                raise ValueError(
                    f"Batched SCRFD output must be {expected}, got {np.asarray(output).shape}"
                )

    def finish(self, payload: RawDetections) -> list[Detection]:
        """CPU thresholding, inverse geometry, and NMS for this caller's frame."""
        payload = _payload(payload, self._prepared_owner)
        self._validate_outputs(payload.raw, 1)
        return self._decode(payload.raw, 0, payload.geometry)

    def _decode(self, raw, batch_index, geometry):
        image_w, image_h, resized_w, resized_h = geometry
        boxes_list, scores_list, keypoints_list = [], [], []
        for level, stride in enumerate(self.strides):
            count = len(self.centers[level])
            scores = np.asarray(raw[level][batch_index], np.float32).ravel()
            distances = np.asarray(raw[level + 3][batch_index], np.float32) * stride
            offsets = (
                np.asarray(raw[level + 6][batch_index], np.float32).reshape(count, 5, 2) * stride
            )
            selected = np.flatnonzero(np.isfinite(scores) & (scores >= self.score_threshold))
            centers = self.centers[level][selected]
            distances = distances[selected]
            boxes_list.append(
                np.column_stack((centers - distances[:, :2], centers + distances[:, 2:]))
            )
            scores_list.append(scores[selected])
            keypoints_list.append(centers[:, None, :] + offsets[selected])
        boxes, scores, keypoints = map(np.concatenate, (boxes_list, scores_list, keypoints_list))
        if not len(boxes):
            return []
        factors = np.array([resized_w / image_w, resized_h / image_h], np.float32)
        boxes /= np.tile(factors, 2)
        keypoints /= factors
        valid = np.isfinite(boxes).all(axis=1) & np.isfinite(keypoints).all(axis=(1, 2))
        valid &= (scores <= 1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, keypoints = boxes[valid], scores[valid], keypoints[valid]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_h)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, keypoints = boxes[valid], scores[valid], keypoints[valid]
        return [
            Detection(boxes[index].copy(), float(scores[index]), keypoints[index].copy())
            for index in _nms(boxes, scores, self.nms_threshold)
        ]


class BatchPersonDetector(ONNXPersonDetector):
    """Existing dynamic YOLO11n graph, one ORT call and independent image NMS."""

    def __init__(self, model_path, *, max_batch_size=4, **kwargs):
        self.max_batch_size = _batch_limit(max_batch_size)
        kwargs = _bounded_tensor_profiles(model_path, kwargs, self.max_batch_size)
        super().__init__(model_path, **kwargs)
        self._prepared_owner = object()
        _dynamic_batch(self.session, "Batched person detector")

    def detect(self, frame_bgr: np.ndarray) -> list[BodyDetection]:
        return self.detect_batch([frame_bgr])[0]

    def detect_batch(self, frames) -> list[list[BodyDetection]]:
        frames = _frames(frames, self.max_batch_size)
        prepared = [self.prepare(frame) for frame in frames]
        return [self.finish(payload) for payload in self.infer_prepared_batch(prepared)]

    def prepare(self, frame: np.ndarray) -> PreparedImage:
        """CPU person-detector letterbox and normalization, outside GPU scheduling."""
        _validate_frame(frame)
        width, height = self.input_size
        image_h, image_w = frame.shape[:2]
        scale = min(width / image_w, height / image_h)
        resized_w = max(1, min(width, round(image_w * scale)))
        resized_h = max(1, min(height, round(image_h * scale)))
        left, top = (width - resized_w) // 2, (height - resized_h) // 2
        image = np.full((height, width, 3), 114, np.uint8)
        image[top : top + resized_h, left : left + resized_w] = cv2.resize(
            frame,
            (resized_w, resized_h),
            interpolation=cv2.INTER_LINEAR,
        )
        blob = cv2.dnn.blobFromImage(
            image, scalefactor=1 / 255.0, size=self.input_size, swapRB=True
        )
        blob.setflags(write=False)
        return PreparedImage(
            blob, (image_w, image_h, resized_w, resized_h, left, top), self._prepared_owner
        )

    def infer_prepared_batch(self, prepared) -> list[RawDetections]:
        """One YOLO invocation on already-normalized image tensors."""
        blob = _prepared_inputs(
            prepared, self._prepared_owner, self.input_size, self.max_batch_size
        )
        if blob is None:
            return []
        raw = _run_session(self.session, [self.output_name], {self.input_name: blob}, "Batch YOLO")
        if (
            len(raw) != 1
            or np.asarray(raw[0]).ndim != 3
            or np.asarray(raw[0]).shape[0] != len(prepared)
        ):
            raise ValueError(
                "Batched person detector must return one [batch,channels,anchors] output"
            )
        # Validate layout/dtype once without doing per-image filtering or NMS.
        self._rows(raw[0][:1])
        raw[0].setflags(write=False)
        return [
            RawDetections((raw[0][i : i + 1],), item.geometry, self._prepared_owner)
            for i, item in enumerate(prepared)
        ]

    def finish(self, payload: RawDetections) -> list[BodyDetection]:
        """Caller-local CPU decode; no GPU worker or source-image buffer is used."""
        payload = _payload(payload, self._prepared_owner)
        if len(payload.raw) != 1 or np.asarray(payload.raw[0]).shape[0] != 1:
            raise ValueError("Person-detector payload must contain one image's raw output")
        return self._decode_body(payload.raw[0], payload.geometry)

    def _decode_body(self, output, geometry):
        image_w, image_h, resized_w, resized_h, left, top = geometry
        rows = self._rows(output).astype(np.float32, copy=False)
        rows = rows[np.isfinite(rows).all(axis=1)]
        probabilities = rows[:, 4:]
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("YOLO class scores must be probabilities in [0,1], not logits.")
        scores = probabilities[:, 0]
        selected = (scores >= self.score_threshold) & (probabilities.argmax(axis=1) == 0)
        rows, scores = rows[selected], scores[selected]
        valid = (rows[:, 2] > 0) & (rows[:, 3] > 0)
        rows, scores = rows[valid], scores[valid]
        if not len(rows):
            return []
        boxes = np.column_stack((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2))
        factors = np.array([resized_w / image_w, resized_h / image_h], np.float32)
        boxes = (boxes - np.array([left, top, left, top], np.float32)) / np.tile(factors, 2)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_h)
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0])
        valid &= boxes[:, 3] > boxes[:, 1]
        boxes, scores = boxes[valid], scores[valid]
        candidates = np.argsort(-scores, kind="stable")[:3000]
        boxes, scores = boxes[candidates], scores[candidates]
        return [
            BodyDetection(boxes[index].copy(), float(scores[index]))
            for index in _nms(boxes, scores, self.nms_threshold)[: self.max_detections]
        ]
