from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import chokepoint.body_models as models


class Session:
    def __init__(self, output, *, size=(64, 64), shape=None, input_type="tensor(float)"):
        self.output = output
        self.size = size
        self.shape = output.shape if shape is None else shape
        self.input_type = input_type
        self.last_blob = None

    def get_inputs(self):
        return [
            SimpleNamespace(
                name="images", type=self.input_type, shape=[1, 3, self.size[1], self.size[0]]
            )
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=self.shape)]

    def run(self, names, feeds):
        self.last_blob = feeds["images"]
        return [self.output]


def person_rows(*, channels=84):
    rows = np.zeros((3, channels), np.float32)
    rows[:, :4] = [[24, 32, 32, 24], [25, 33, 32, 24], [50, 32, 8, 20]]
    rows[:, 4] = [0.9, 0.8, 0.7]
    return rows


def detector(monkeypatch, rows=None, *, transposed=True, size=(64, 64)):
    rows = person_rows() if rows is None else rows
    session = Session((rows.T if transposed else rows)[None], size=size)
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    return models.ONNXPersonDetector(Path("unused.onnx"), input_size=size), session


@pytest.mark.parametrize("channels", [5, 84])
@pytest.mark.parametrize("transposed", [False, True])
def test_person_detector_letterbox_nms_and_rgb_preprocessing(monkeypatch, channels, transposed):
    model, session = detector(monkeypatch, person_rows(channels=channels), transposed=transposed)
    frame = np.full((64, 128, 3), [10, 20, 30], np.uint8)
    result = model.detect(frame)
    assert len(result) == 2
    # Frame resized to 64x32, centered with 16px top/bottom padding.
    np.testing.assert_allclose(result[0].bbox, [16, 8, 80, 56])
    assert result[0].score == pytest.approx(0.9)
    assert session.last_blob.shape == (1, 3, 64, 64)
    assert session.last_blob.dtype == np.float32
    np.testing.assert_allclose(session.last_blob[0, :, 16, 0], np.array([30, 20, 10]) / 255)
    np.testing.assert_allclose(session.last_blob[0, :, 0, 0], 114 / 255)


def test_nonperson_winning_class_never_becomes_person(monkeypatch):
    rows = person_rows()
    rows[0, 6] = 0.95  # Person score .9, but car wins: reject rather than mislabel.
    rows[1, 4] = 0.05
    model, _ = detector(monkeypatch, rows)
    result = model.detect(np.zeros((64, 64, 3), np.uint8))
    assert len(result) == 1
    assert result[0].score == pytest.approx(0.7)


def test_rounding_is_inverted_using_actual_xy_scales(monkeypatch):
    model, _ = detector(monkeypatch)
    result = model.detect(np.zeros((47, 127, 3), np.uint8))[0]
    # Resized size64x24, top20, each axis has a slightly different effective scale.
    np.testing.assert_allclose(result.bbox, [8 * 127 / 64, 0, 40 * 127 / 64, 47])


def test_boxes_are_clipped_invalid_rows_rejected_and_output_bounded(monkeypatch):
    rows = person_rows()
    rows[0, :4] = [5, 5, 30, 30]
    rows[1, 2] = -10
    rows[2, 0] = np.nan
    model, _ = detector(monkeypatch, rows)
    result = model.detect(np.zeros((64, 64, 3), np.uint8))
    assert len(result) == 1
    np.testing.assert_allclose(result[0].bbox, [0, 0, 20, 20])


def test_empty_person_predictions(monkeypatch):
    model, _ = detector(monkeypatch, np.empty((0, 84), np.float32))
    assert model.detect(np.zeros((64, 64, 3), np.uint8)) == []


@pytest.mark.parametrize(
    "shape", [(1, 300, 6), (1, 85, 8400), (2, 84, 8400), (1, 84, 84), (84, 8400), (1, 116, 8400)]
)
def test_wrong_yolo_contract_rejected_at_load(monkeypatch, shape):
    session = Session(np.zeros(shape, np.float32))
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    with pytest.raises(ValueError, match="YOLO"):
        models.ONNXPersonDetector(Path("unused.onnx"), input_size=(64, 64))


def test_dynamic_metadata_still_validates_actual_yolo_output(monkeypatch):
    session = Session(np.zeros((1, 300, 6), np.float32), shape=[1, "channels", "anchors"])
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    model = models.ONNXPersonDetector(Path("unused.onnx"), input_size=(64, 64))
    with pytest.raises(ValueError, match="Unsupported"):
        model.detect(np.zeros((64, 64, 3), np.uint8))


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_yolo_logits_are_not_treated_as_confidence(monkeypatch, score):
    rows = person_rows()
    rows[0, 4] = score
    model, _ = detector(monkeypatch, rows)
    with pytest.raises(ValueError, match="probabilities"):
        model.detect(np.zeros((64, 64, 3), np.uint8))


@pytest.mark.parametrize(
    "options",
    [
        {"input_size": (63, 64)},
        {"score_threshold": 1.1},
        {"nms_threshold": 0},
        {"max_detections": 0},
    ],
)
def test_bad_person_parameters_rejected_before_loading(options):
    with pytest.raises(ValueError):
        models.ONNXPersonDetector(Path("missing.onnx"), **options)


def reid(monkeypatch, output=None, *, shape=None):
    output = np.array([[3, 4]], np.float32) if output is None else output
    session = Session(output, size=(128, 256), shape=shape)
    monkeypatch.setattr(models, "_create_session", lambda *args: session)
    return models.ONNXBodyReID(Path("unused.onnx")), session


def test_reid_uses_body_crop_rgb_imagenet_and_unit_norm(monkeypatch):
    model, session = reid(monkeypatch)
    frame = np.full((200, 200, 3), [10, 20, 30], np.uint8)
    frame[40:180, 20:80] = [90, 120, 150]
    embedding = model.embed(frame, [20, 40, 80, 180])
    np.testing.assert_allclose(embedding, [0.6, 0.8])
    assert session.last_blob.shape == (1, 3, 256, 128)
    assert session.last_blob.dtype == np.float32
    expected = (np.array([150, 120, 90]) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    np.testing.assert_allclose(session.last_blob[0, :, 0, 0], expected, atol=2e-7)


@pytest.mark.parametrize("box", [[5, 5, 5, 10], [np.nan, 0, 1, 1], [0, 0, 1], [300, 300, 350, 350]])
def test_reid_bad_crop_does_not_call_onnx(monkeypatch, box):
    model, session = reid(monkeypatch)
    with pytest.raises(ValueError, match="Re-ID"):
        model.embed(np.zeros((100, 100, 3), np.uint8), box)
    assert session.last_blob is None


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((1, 2), np.float32),
        np.array([[np.nan, 1]], np.float32),
        np.array([[np.inf, 1]], np.float32),
    ],
)
def test_reid_invalid_embedding_rejected(monkeypatch, output):
    model, _ = reid(monkeypatch, output)
    with pytest.raises(ValueError, match="non-finite or zero"):
        model.embed(np.zeros((100, 100, 3), np.uint8), [10, 10, 50, 90])


def test_dynamic_reid_output_metadata_does_not_allow_multiple_people(monkeypatch):
    model, _ = reid(monkeypatch, np.ones((2, 512), np.float32), shape=["batch", "features"])
    with pytest.raises(ValueError, match="one floating-point feature"):
        model.embed(np.zeros((100, 100, 3), np.uint8), [10, 10, 50, 90])


def test_reid_declared_feature_size_must_remain_consistent(monkeypatch):
    model, _ = reid(monkeypatch, np.ones((1, 3), np.float32), shape=[1, 2])
    with pytest.raises(ValueError, match="feature vector"):
        model.embed(np.zeros((100, 100, 3), np.uint8), [10, 10, 50, 90])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_person_and_reid_validate_source_pixel_type(monkeypatch, dtype):
    person, _ = detector(monkeypatch)
    appearance, _ = reid(monkeypatch)
    frame = np.zeros((100, 100, 3), dtype)
    with pytest.raises(ValueError, match="uint8"):
        person.detect(frame)
    with pytest.raises(ValueError, match="uint8"):
        appearance.embed(frame, [1, 1, 50, 90])
