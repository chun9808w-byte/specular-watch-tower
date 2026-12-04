from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import chokepoint.models as models


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "CUDAExecutionProvider"])
def test_gpu_preload_precedes_session_and_cpu_does_not_preload(tmp_path, monkeypatch, provider):
    import onnxruntime as ort

    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake model; session constructor is replaced")
    calls = []
    monkeypatch.setattr(ort, "get_available_providers", lambda: [provider])
    monkeypatch.setattr(ort, "preload_dlls", lambda **kwargs: calls.append("preload"))

    def session(*args, **kwargs):
        calls.append("session")
        return SimpleNamespace(
            get_providers=lambda: [provider], disable_fallback=lambda: calls.append("strict")
        )

    monkeypatch.setattr(ort, "InferenceSession", session)
    models._create_session(path, [provider])
    assert calls == (
        ["preload", "session", "strict"] if provider == "CUDAExecutionProvider" else ["session"]
    )


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "CUDAExecutionProvider"])
def test_explicit_log_severity_applies_to_cpu_and_cuda_sessions(tmp_path, monkeypatch, provider):
    import onnxruntime as ort

    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake model")
    monkeypatch.setattr(ort, "get_available_providers", lambda: [provider])
    monkeypatch.setattr(models, "prepare_cuda_runtime", lambda _: None)
    observed = []

    def session(*args, **kwargs):
        observed.append(kwargs["sess_options"].log_severity_level)
        return SimpleNamespace(get_providers=lambda: [provider], disable_fallback=lambda: None)

    monkeypatch.setattr(ort, "InferenceSession", session)
    models._create_session(path, [provider], 3)
    assert observed == [3]


class DetectorSession:
    def __init__(self, size=(64, 64), batched=False):
        self.size = size
        self.batched = batched
        self.last_blob = None

    def get_inputs(self):
        return [
            SimpleNamespace(
                name="image", type="tensor(float)", shape=[1, 3, self.size[1], self.size[0]]
            )
        ]

    def get_outputs(self):
        return [SimpleNamespace(name=str(index)) for index in range(9)]

    def run(self, output_names, feeds):
        self.last_blob = feeds["image"]
        scores, boxes, points = [], [], []
        for stride in [8, 16, 32]:
            count = self.size[0] // stride * (self.size[1] // stride) * 2
            scores.append(np.zeros((count, 1), np.float32))
            boxes.append(np.zeros((count, 4), np.float32))
            points.append(np.zeros((count, 10), np.float32))
        # Anchor center (16, 8) in a 64x64 detector image.
        index = (1 * (self.size[0] // 8) + 2) * 2
        scores[0][index] = 0.95
        boxes[0][index] = [1, 0.5, 2, 1.5]
        points[0][index] = [-0.5, -0.25, 0.5, -0.25, 0, 0.25, -0.5, 0.75, 0.5, 0.75]
        result = scores + boxes + points
        return [array[None] for array in result] if self.batched else result


class RecognitionSession:
    def __init__(self, result=None):
        self.last_blob = None
        self.result = np.array([[3, 4]], np.float32) if result is None else result

    def get_inputs(self):
        return [SimpleNamespace(name="image", type="tensor(float)", shape=[None, 3, 112, 112])]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding", shape=[None, 2])]

    def run(self, output_names, feeds):
        self.last_blob = feeds["image"]
        return [self.result]


@pytest.mark.parametrize("size", [(640, 640), (512, 288), (640, 384)])
def test_only_non_vga_detectors_request_warning_suppression(monkeypatch, size):
    observed = []

    def create(*args):
        observed.append(args)
        return DetectorSession(size=size)

    monkeypatch.setattr(models, "_create_session", create)
    models.SCRFD(Path("unused.onnx"), input_size=size)
    assert len(observed[0]) == (2 if size == (640, 640) else 3)
    if size != (640, 640):
        assert observed[0][2] == 3


def test_non_vga_detector_still_rejects_invalid_actual_output_shape(monkeypatch):
    session = DetectorSession(size=(512, 288))
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    session.run = lambda *args: [np.zeros((1, 1), np.float32)] * 9
    detector = models.SCRFD(Path("unused.onnx"), input_size=(512, 288))
    with pytest.raises(ValueError, match="Unexpected SCRFD output"):
        detector.detect(np.zeros((480, 640, 3), np.uint8))


@pytest.mark.parametrize("batched", [False, True])
def test_detector_unscales_non_square_image(monkeypatch, batched):
    session = DetectorSession(batched=batched)
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    detector = models.SCRFD(Path("unused.onnx"), input_size=(64, 64))
    # Source 128x64 is resized to 64x32 and padded at the bottom.
    frame = np.full((64, 128, 3), [10, 20, 30], np.uint8)
    detections = detector.detect(frame)
    assert len(detections) == 1
    np.testing.assert_allclose(detections[0].bbox, [16, 8, 64, 40])
    np.testing.assert_allclose(detections[0].keypoints[0], [24, 12])
    assert detections[0].score == pytest.approx(0.95)
    assert session.last_blob.shape == (1, 3, 64, 64)
    np.testing.assert_allclose(
        session.last_blob[0, :, 0, 0], (np.array([30, 20, 10]) - 127.5) / 128
    )
    np.testing.assert_allclose(session.last_blob[0, :, 63, 0], -127.5 / 128)


def test_detector_uses_actual_rounded_resize_factors(monkeypatch):
    session = DetectorSession()
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    detector = models.SCRFD(Path("unused.onnx"), input_size=(64, 64))
    frame = np.zeros((47, 127, 3), np.uint8)
    detection = detector.detect(frame)[0]
    # Rounded resized image is 64x24: x and y scale factors differ slightly.
    np.testing.assert_allclose(
        detection.bbox, [8 * 127 / 64, 4 * 47 / 24, 32 * 127 / 64, 20 * 47 / 24]
    )


def test_nms_suppresses_overlap_but_keeps_distinct_faces():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
    assert models._nms(boxes, np.array([0.8, 0.9, 0.7]), 0.4) == [1, 2]
    assert models._nms(np.empty((0, 4), np.float32), np.empty(0), 0.4) == []


def test_similarity_recovers_rotation_scale_translation():
    theta = 0.31
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    source = 1.7 * models.FACE_TEMPLATE @ rotation.T + [21, 38]
    transform = models.similarity_transform(source)
    transformed = cv2.transform(source[None].astype(np.float32), transform)[0]
    np.testing.assert_allclose(transformed, models.FACE_TEMPLATE, atol=2e-5)


@pytest.mark.parametrize(
    "landmarks",
    [
        np.zeros((5, 2)),
        np.ones((4, 2)),
        np.full((5, 2), np.nan),
        np.column_stack((np.arange(5), np.arange(5))),
    ],
)
def test_degenerate_alignment_is_rejected(landmarks):
    with pytest.raises(ValueError):
        models.similarity_transform(landmarks)


@pytest.mark.parametrize("family,channels", [("arcface", [30, 20, 10]), ("adaface", [10, 20, 30])])
def test_recognizer_channel_order_and_unit_embedding(monkeypatch, tmp_path, family, channels):
    session = RecognitionSession()
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    model_path = tmp_path / "recognizer.onnx"
    model_path.write_bytes(b"test model")
    recognizer = models.ONNXRecognizer(model_path, family=family)
    image = np.full((112, 112, 3), [10, 20, 30], np.uint8)
    embedding = recognizer.embed(image, models.FACE_TEMPLATE)
    np.testing.assert_allclose(embedding, [0.6, 0.8])
    np.testing.assert_allclose(
        session.last_blob[0, :, 50, 50], (np.array(channels) - 127.5) / 127.5, atol=1e-7
    )
    assert recognizer.fingerprint.startswith(f"{family}:112-v1:")


@pytest.mark.parametrize("result", [np.zeros((1, 2)), np.array([[np.nan, 1]]), np.ones((2, 2))])
def test_recognizer_invalid_output_is_rejected(monkeypatch, tmp_path, result):
    session = RecognitionSession(result)
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    model_path = tmp_path / "recognizer.onnx"
    model_path.write_bytes(b"test model")
    recognizer = models.ONNXRecognizer(model_path)
    with pytest.raises(ValueError):
        recognizer.embed(np.zeros((112, 112, 3), np.uint8), models.FACE_TEMPLATE)


def test_missing_weights_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="docs/MODELS.md"):
        models.SCRFD(tmp_path / "absent.onnx")


def test_export_shape_mismatch_fails_early(monkeypatch):
    monkeypatch.setattr(models, "_create_session", lambda *args: DetectorSession(size=(128, 128)))
    with pytest.raises(ValueError, match="does not match"):
        models.SCRFD(Path("unused.onnx"), input_size=(64, 64))


def test_malformed_onnx_initialization_is_actionable(tmp_path):
    model_path = tmp_path / "malformed.onnx"
    model_path.write_bytes(b"not an ONNX protobuf")
    with pytest.raises(RuntimeError, match="initialize ONNX model") as error:
        models.SCRFD(model_path)
    assert error.value.__cause__ is not None
    assert "--device cpu" in str(error.value)


@pytest.mark.parametrize("task", ["SCRFD", "Recognizer"])
def test_session_run_failure_is_actionable(monkeypatch, tmp_path, task):
    failure = Exception("native runtime failure")
    session = DetectorSession() if task == "SCRFD" else RecognitionSession()

    def fail_run(*args):
        raise failure

    monkeypatch.setattr(session, "run", fail_run)
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fake model")
    frame = np.zeros((112, 112, 3), np.uint8)
    with pytest.raises(RuntimeError, match=f"{task} ONNX inference failed") as error:
        if task == "SCRFD":
            models.SCRFD(model_path, input_size=(64, 64)).detect(frame)
        else:
            models.ONNXRecognizer(model_path).embed(frame, models.FACE_TEMPLATE)
    assert error.value.__cause__ is failure
    assert "--device cpu" in str(error.value)
