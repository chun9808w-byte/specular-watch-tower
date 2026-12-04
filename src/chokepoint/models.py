"""Small ONNX adapters with explicit model contracts; see docs/MODELS.md."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .device import (
    ProviderSpec,
    prepare_cuda_runtime,
    prepare_tensorrt_runtime,
    provider_names,
    tensorrt_cache_identity,
)
from .types import Detection

# Published InsightFace 112 px alignment template (see docs/MODELS.md).
FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _tensorrt_cache_options(model_path: Path, original: dict, ort_version: str) -> dict:
    """Share layer timings safely while keeping each compiled graph separate."""
    options = dict(original)
    engine_enabled = options.get("trt_engine_cache_enable")
    timing_enabled = options.get("trt_timing_cache_enable")
    if not engine_enabled and not timing_enabled:
        return options
    identity = tensorrt_cache_identity(ort_version, int(options.get("device_id", 0)))
    if identity is None:
        # Unknown provenance must not reuse either engines or timing records.
        if engine_enabled:
            options["trt_engine_cache_enable"] = False
        if timing_enabled:
            options["trt_timing_cache_enable"] = False
        return options
    cache = options.get("trt_engine_cache_path")
    if timing_enabled:
        timing_root = options.get("trt_timing_cache_path")
        if not timing_root and cache:
            timing_root = Path(cache) / "timing"
        if timing_root:
            precision = {
                key: options.get(key, False)
                for key in ("trt_fp16_enable", "trt_int8_enable", "trt_bf16_enable")
            }
            timing_key = hashlib.sha256(
                json.dumps(
                    {"runtime": identity, "precision": precision},
                    sort_keys=True, default=str,
                ).encode()
            ).hexdigest()[:20]
            # ORT expects a directory, then appends its own smXX.timing filename.
            # Omit model/profile so compatible layer timings can be reused by
            # the face and body graphs and by another resolution of the graph.
            actual_timing = Path(timing_root) / timing_key
            actual_timing.mkdir(parents=True, exist_ok=True)
            options["trt_timing_cache_path"] = str(actual_timing)
            options["trt_force_timing_cache"] = False
        else:
            # Never let an unspecified path put a shared timing file in cwd.
            options["trt_timing_cache_enable"] = False
    if engine_enabled and cache:
        digest = hashlib.sha256()
        with model_path.open("rb") as incoming:
            for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                digest.update(chunk)
        key_options = {
            key: value for key, value in options.items()
            if key not in {"trt_engine_cache_path", "trt_timing_cache_path"}
        }
        option_key = hashlib.sha256(
            json.dumps(
                {"options": key_options, "runtime": identity}, sort_keys=True, default=str,
            ).encode()
        ).hexdigest()[:12]
        actual_cache = Path(cache) / f"{digest.hexdigest()}-{option_key}"
        actual_cache.mkdir(parents=True, exist_ok=True)
        options["trt_engine_cache_path"] = str(actual_cache)
    return options


def _create_session(
    model_path: Path, providers: list[ProviderSpec] | None, log_severity_level: int | None = None
) -> Any:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}. Add your model weights; see docs/MODELS.md."
        )
    import onnxruntime as ort

    selected = list(providers) if providers else ["CPUExecutionProvider"]
    names = provider_names(selected)
    available = ort.get_available_providers()
    unavailable = [provider for provider in names if provider not in available]
    if unavailable:
        raise ValueError(
            f"Unavailable ONNX providers: {unavailable}; installed providers: {available}. "
            "Select CPUExecutionProvider or install a compatible GPU runtime."
        )
    try:
        if "TensorrtExecutionProvider" in names:
            prepare_tensorrt_runtime(ort)
            for index, provider in enumerate(selected):
                if (
                    isinstance(provider, tuple)
                    and provider[0] == "TensorrtExecutionProvider"
                ):
                    selected[index] = (
                        provider[0], _tensorrt_cache_options(
                            model_path, provider[1], getattr(ort, "__version__", ""),
                        ),
                    )
        elif "CUDAExecutionProvider" in names:
            # Locate CUDA/cuDNN in NVIDIA Python packages or a compatible system
            # runtime without requiring global PATH or driver changes.
            prepare_cuda_runtime(ort)
        kwargs = {}
        options = None
        if names == ["CPUExecutionProvider"]:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if hasattr(options, "add_session_config_entry"):
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if log_severity_level is not None:
            if options is None:
                options = ort.SessionOptions()
            options.log_severity_level = log_severity_level
        if options is not None:
            kwargs["sess_options"] = options
        session = ort.InferenceSession(str(model_path), providers=selected, **kwargs)
    except Exception as exc:
        # ORT's native exception classes inherit directly from Exception.
        raise RuntimeError(
            f"Could not initialize ONNX model {model_path}. Verify the model export and "
            "runtime compatibility; try --device cpu to diagnose GPU setup. "
            + (
                "TensorRT requires its compatible SDK libraries; see docs/TENSORRT.md."
                if "TensorrtExecutionProvider" in names
                else "See docs/MODELS.md."
            )
        ) from exc
    if names[0] not in session.get_providers():
        raise RuntimeError(
            f"ONNX Runtime failed to activate requested provider {names[0]}. "
            "Verify the runtime/device setup or select --device cpu."
        )
    if {"CUDAExecutionProvider", "TensorrtExecutionProvider"}.intersection(names):
        # EP failures otherwise cause ORT to rerun inference on CPU silently.
        # CPU kernels assigned during graph partitioning remain permitted.
        session.disable_fallback()
    return session


def _run_session(session: Any, names: list[str], feeds: dict, task: str) -> list:
    try:
        return session.run(names, feeds)
    except Exception as exc:
        raise RuntimeError(
            f"{task} ONNX inference failed. Verify the model export/input contract and "
            "runtime compatibility; try --device cpu to diagnose GPU setup. See docs/MODELS.md."
        ) from exc


def _validate_input(session: Any, size: tuple[int, int], task: str) -> str:
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"{task} model must have one float32 NCHW image input.")
    meta = inputs[0]
    shape = meta.shape
    if meta.type != "tensor(float)" or len(shape) != 4:
        raise ValueError(f"{task} requires float32 NCHW input, received {meta.type} {shape}.")
    expected = (1, 3, size[1], size[0])
    for actual, wanted in zip(shape, expected):
        if isinstance(actual, int) and actual > 0 and actual != wanted:
            raise ValueError(
                f"{task} input shape {shape} does not match {expected}. "
                "Use a matching model/configuration; see docs/MODELS.md."
            )
    return meta.name


def _validate_frame(frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) == 0:
        raise ValueError("Expected a non-empty BGR frame with shape (height, width, 3).")
    if frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR frame.")


def similarity_transform(keypoints: np.ndarray) -> np.ndarray:
    """Least-squares orientation-preserving similarity from landmarks to 112 px."""
    source = np.asarray(keypoints, dtype=np.float64)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError("Face alignment requires five finite (x, y) landmarks.")
    if np.linalg.matrix_rank(source - source.mean(axis=0), tol=1e-6) < 2:
        raise ValueError("Cannot align degenerate or collinear face landmarks.")
    # Solve [a, b, tx, ty], where x'=a*x-b*y+tx and y'=b*x+a*y+ty.
    design = np.zeros((10, 4), dtype=np.float64)
    design[0::2, 0] = source[:, 0]
    design[0::2, 1] = -source[:, 1]
    design[0::2, 2] = 1
    design[1::2, 0] = source[:, 1]
    design[1::2, 1] = source[:, 0]
    design[1::2, 3] = 1
    a, b, tx, ty = np.linalg.lstsq(design, FACE_TEMPLATE.ravel(), rcond=None)[0]
    if not np.isfinite([a, b, tx, ty]).all() or a * a + b * b < 1e-12:
        raise ValueError("Cannot estimate a valid face alignment transform.")
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)


def align_face(frame_bgr: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    _validate_frame(frame_bgr)
    return cv2.warpAffine(
        frame_bgr,
        similarity_transform(keypoints),
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy IoU NMS using continuous xyxy coordinates."""
    order = np.argsort(-scores, kind="stable")
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    kept: list[int] = []
    while order.size:
        best = int(order[0])
        kept.append(best)
        rest = order[1:]
        overlap_wh = np.maximum(
            np.minimum(boxes[best, 2:], boxes[rest, 2:])
            - np.maximum(boxes[best, :2], boxes[rest, :2]),
            0,
        )
        overlap = overlap_wh.prod(axis=1)
        union = area[best] + area[rest] - overlap
        iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
        order = rest[iou <= threshold]
    return kept


class SCRFD:
    """Landmark SCRFD: ordered raw scores, box distances, and keypoint offsets."""

    def __init__(
        self,
        model_path: Path,
        input_size: tuple[int, int] = (640, 640),
        score_threshold: float = 0.1,
        nms_threshold: float = 0.4,
        providers: list[str] | None = None,
    ) -> None:
        self.input_size = tuple(input_size)
        if len(self.input_size) != 2 or any(size <= 0 or size % 32 for size in self.input_size):
            raise ValueError("SCRFD input width and height must be positive multiples of 32.")
        if not 0 <= score_threshold <= 1 or not 0 <= nms_threshold <= 1:
            raise ValueError("Detector score and NMS thresholds must be in [0, 1].")
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        if self.input_size == (640, 640):
            self.session = _create_session(Path(model_path), providers)
        else:
            # Standard exports retain VGA anchor counts in output metadata even
            # when their spatial inputs are dynamic. These per-output warnings
            # can dominate inference time at other supported sizes. Keep errors
            # visible; _validate_input and _rows still check actual contracts.
            self.session = _create_session(Path(model_path), providers, 3)
        self.input_name = _validate_input(self.session, self.input_size, "SCRFD")
        outputs = self.session.get_outputs()
        if len(outputs) == 9:
            self.strides, self.anchors_per_cell = (8, 16, 32), 2
        elif len(outputs) == 15:
            self.strides, self.anchors_per_cell = (8, 16, 32, 64, 128), 1
            if any(size % 128 for size in self.input_size):
                raise ValueError("15-output SCRFD requires dimensions divisible by 128.")
        else:
            raise ValueError(
                "Expected SCRFD with 5 keypoints (9 or 15 raw outputs). "
                "BBox-only and end-to-end NMS exports are unsupported."
            )
        self.output_names = [output.name for output in outputs]
        self.centers: list[np.ndarray] = []
        width, height = self.input_size
        for stride in self.strides:
            yy, xx = np.indices((height // stride, width // stride))
            points = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32) * stride
            self.centers.append(np.repeat(points, self.anchors_per_cell, axis=0))

    @staticmethod
    def _rows(output: np.ndarray, count: int, columns: int) -> np.ndarray:
        value = np.asarray(output)
        if value.shape not in ((count, columns), (1, count, columns)):
            raise ValueError(
                f"Unexpected SCRFD output {value.shape}; expected ({count}, {columns}) "
                "or its batch-1 equivalent. Check export ordering and input resolution."
            )
        return value.reshape(count, columns).astype(np.float32, copy=False)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        _validate_frame(frame_bgr)
        image_h, image_w = frame_bgr.shape[:2]
        width, height = self.input_size
        scale = min(width / image_w, height / image_h)
        resized_w = max(1, min(width, round(image_w * scale)))
        resized_h = max(1, min(height, round(image_h * scale)))
        padded = np.zeros((height, width, 3), dtype=np.uint8)
        padded[:resized_h, :resized_w] = cv2.resize(frame_bgr, (resized_w, resized_h))
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1 / 128.0,
            size=(width, height),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        raw = _run_session(self.session, self.output_names, {self.input_name: blob}, "SCRFD")
        levels = len(self.strides)
        boxes_list, scores_list, keypoints_list = [], [], []
        for level, stride in enumerate(self.strides):
            count = len(self.centers[level])
            scores = self._rows(raw[level], count, 1).ravel()
            distances = self._rows(raw[level + levels], count, 4) * stride
            offsets = self._rows(raw[level + 2 * levels], count, 10).reshape(count, 5, 2) * stride
            selected = np.flatnonzero(np.isfinite(scores) & (scores >= self.score_threshold))
            centers = self.centers[level][selected]
            distances = distances[selected]
            boxes = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:]))
            keypoints = centers[:, None, :] + offsets[selected]
            boxes_list.append(boxes)
            scores_list.append(scores[selected])
            keypoints_list.append(keypoints)
        boxes = np.concatenate(boxes_list)
        scores = np.concatenate(scores_list)
        keypoints = np.concatenate(keypoints_list)
        if not len(boxes):
            return []
        # Separate x/y factors account for integer rounding on non-square sources.
        factors = np.array([resized_w / image_w, resized_h / image_h], dtype=np.float32)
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
            Detection(
                bbox=boxes[index].copy(),
                score=float(scores[index]),
                keypoints=keypoints[index].copy(),
            )
            for index in _nms(boxes, scores, self.nms_threshold)
        ]


class ONNXRecognizer:
    """112 px external-normalization ArcFace or AdaFace embedding export."""

    def __init__(
        self,
        model_path: Path,
        family: str = "arcface",
        providers: list[str] | None = None,
    ) -> None:
        if family not in {"arcface", "adaface"}:
            raise ValueError("Recognizer family must be 'arcface' or 'adaface'.")
        self.family = family
        self.model_path = Path(model_path)
        self.session = _create_session(self.model_path, providers)
        self.input_name = _validate_input(self.session, (112, 112), "Recognizer")
        outputs = self.session.get_outputs()
        if not outputs or len(outputs) > (2 if family == "adaface" else 1):
            raise ValueError(
                "Recognizer must output embeddings first, optionally followed by AdaFace norms."
            )
        self.output_name = outputs[0].name
        output_shape = outputs[0].shape
        if len(output_shape) != 2 or (isinstance(output_shape[1], int) and output_shape[1] < 2):
            raise ValueError(
                "Recognizer first output must be an embedding matrix [batch, dimension]."
            )
        digest = hashlib.sha256()
        with self.model_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.fingerprint = f"{family}:112-v1:{digest.hexdigest()}"

    def embed(self, frame_bgr: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        aligned = align_face(frame_bgr, keypoints)
        # Official AdaFace expects BGR, while InsightFace ArcFace expects RGB.
        blob = cv2.dnn.blobFromImage(
            aligned,
            scalefactor=1 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=self.family == "arcface",
        )
        result = np.asarray(
            _run_session(self.session, [self.output_name], {self.input_name: blob}, "Recognizer")[0]
        )
        if result.ndim != 2 or result.shape[0] != 1 or result.shape[1] < 2:
            raise ValueError(f"Expected one embedding [1, dimension], received {result.shape}.")
        embedding = result[0].astype(np.float32)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(embedding).all() or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Recognizer returned a non-finite or zero embedding.")
        return embedding / norm
