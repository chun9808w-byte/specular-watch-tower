"""Body-Master integration with real ByteTrack and deterministic model stand-ins."""

import numpy as np
import pytest

from chokepoint.body_models import BodyDetection
from chokepoint.config import AppConfig
from chokepoint.identity import Gallery
from chokepoint.pipeline import Pipeline
from chokepoint.types import Detection


class SyntheticFaceDetector:
    """Return native-frame detections in one SCRFD pass."""
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.calls = 0
        self.shapes = []

    def detect(self, frame):
        self.calls += 1
        self.shapes.append(frame.shape)
        assert frame.shape == (480, 640, 3)
        return list(self.detections)


class SyntheticBodyDetector:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


class SyntheticRecognizer:
    def __init__(self):
        self.embedding = np.array([1, 0], np.float32)
        self.calls = 0
        self.keypoints = []
        self.by_position = False

    def embed(self, frame, keypoints):
        self.calls += 1
        self.keypoints.append(keypoints.copy())
        if self.by_position:
            return np.array([0, 1] if keypoints[:, 0].mean() > 200 else [1, 0], np.float32)
        return self.embedding.copy()


class SyntheticReID:
    def __init__(self):
        self.calls = 0

    def embed(self, frame, bbox):
        self.calls += 1
        return np.array([1, 0, 0], np.float32)


def face(box=(70, 40, 130, 120), score=0.95):
    box = np.asarray(box, np.float32)
    relative = np.array(
        [[0.3, 1 / 3], [0.7, 1 / 3], [0.5, 13 / 24], [0.35, 0.75], [0.65, 0.75]],
        np.float32,
    )
    return Detection(box, score, box[:2] + relative * (box[2:] - box[:2]))


def body(box=(40, 20, 180, 380), score=0.95):
    return BodyDetection(np.asarray(box, np.float32), score)


@pytest.fixture
def frame():
    return np.zeros((480, 640, 3), np.uint8)


def make_pipeline(*, reid=False, lost_buffer=30, session_cache=None, recognition_paused=None):
    config = AppConfig.model_validate({
        "body": {"enabled": True}, "body_reid": {"enabled": reid},
        "tracker": {"lost_track_buffer": lost_buffer},
        "quality": {"edge_margin_px": 0, "min_face_size": 20, "min_blur_variance": 0},
        "recognition": {"min_samples": 3, "confirm_matches": 2, "lock_authorized": True},
    })
    gallery = Gallery("synthetic-model")
    gallery.add("Ali", np.array([1, 0], np.float32))
    detector, body_detector = SyntheticFaceDetector([face()]), SyntheticBodyDetector([body()])
    recognizer, appearance = SyntheticRecognizer(), SyntheticReID()
    pipeline = Pipeline(config, detector, recognizer, gallery, body_detector=body_detector,
                        body_reid=appearance if reid else None, session_cache=session_cache,
                        recognition_paused=recognition_paused)
    return pipeline, detector, body_detector, recognizer, appearance


def lock(pipeline, frame, start=0):
    for index in range(start, start + 3):
        result = pipeline.process(frame, index)
    return result


def test_body_boxes_alone_enter_bytetrack_and_three_matches_lock(frame, monkeypatch):
    pipeline, faces, bodies, recognizer, _ = make_pipeline()
    received = []
    update = pipeline.tracker.update
    def observe(detections):
        received.extend(detections)
        return update(detections)
    monkeypatch.setattr(pipeline.tracker, "update", observe)
    result = lock(pipeline, frame)
    assert received == bodies.detections * 3
    assert pipeline.tracker._tracker.max_time_lost == 120
    assert faces.shapes == [frame.shape] * 3
    tracked = result["faces"][0]
    assert tracked["bbox"] == bodies.detections[0].bbox.tolist()
    assert tracked["status"] == "AUTHORIZED"
    assert tracked["recognition_status"] == "RECOGNIZED"
    assert tracked["identity"] == "Ali" and tracked["face_locked"]
    assert tracked["face_bbox"] is None and tracked["face_keypoints"] is None
    assert tracked["body_color"] == (0, 255, 0)
    assert recognizer.calls == 3
    np.testing.assert_allclose(recognizer.keypoints[0], faces.detections[0].keypoints)
    assert result["_authorized_embeddings"][tracked["track_id"]].shape == (2,)


def test_locked_body_skips_both_face_models_and_keeps_identity(frame):
    pipeline, faces, bodies, recognizer, _ = make_pipeline()
    original = lock(pipeline, frame)["faces"][0]
    assert original["face_locked"]
    faces.detections = []
    for index in range(3, 20):
        result = pipeline.process(frame, index)
        tracked = result["faces"][0]
        assert tracked["track_id"] == original["track_id"]
        assert tracked["track_generation"] == original["track_generation"]
        assert tracked["identity"] == "Ali" and tracked["face_locked"]
        assert tracked["samples"] == 3 and not tracked["embedded"]
        assert tracked["face_bbox"] is None and tracked["face_keypoints"] is None
        assert result["_authorized_embeddings"] == {}
    assert faces.calls == recognizer.calls == 3
    assert bodies.calls == 20


def test_no_body_skips_face_detection_and_recognition(frame):
    pipeline, faces, bodies, recognizer, _ = make_pipeline()
    bodies.detections = []
    for index in range(3):
        result = pipeline.process(frame, index)
        assert result["faces"] == [] and result["bodies"] == []
        assert result["detections_in_roi"] == 0
    assert faces.calls == recognizer.calls == 0
    assert bodies.calls == 3


def test_unlocked_body_without_face_does_not_accumulate_evidence(frame):
    pipeline, faces, _, recognizer, appearance = make_pipeline(reid=True)
    faces.detections = []
    for index in range(10):
        result = pipeline.process(frame, index)
        tracked = result["faces"][0]
        assert tracked["recognition_status"] == "UNRECOGNIZED"
        assert tracked["body_color"] == (0, 0, 255) and not tracked["face_locked"]
        assert tracked["status"] == "PENDING" and tracked["samples"] == 0
        assert tracked["identity"] is None and tracked["face_bbox"] is None
        assert not tracked["decision_changed"] and not tracked["embedded"]
        assert result["_decision_embeddings"] == result["_authorized_embeddings"] == {}
    assert faces.calls == 10 and recognizer.calls == 0 and appearance.calls == 0


def test_unknown_face_keeps_full_frame_bbox_and_requires_five_failures_for_alarm(frame):
    pipeline, faces, _, recognizer, appearance = make_pipeline(reid=True)
    recognizer.embedding = np.array([0, 1], np.float32)
    for index in range(5):
        result = pipeline.process(frame, index)
        tracked = result["faces"][0]
        assert tracked["face_bbox"] == faces.detections[0].bbox.tolist()
        assert tracked["face_visible"] and not tracked["face_locked"]
        assert tracked["samples"] == index + 1
        assert tracked["status"] == ("UNAUTHORIZED" if index == 4 else "PENDING")
        assert bool(result["_decision_embeddings"]) is (index == 4)
    faces.detections = []
    later = pipeline.process(frame, 5)
    assert later["faces"][0]["status"] == "UNAUTHORIZED"
    assert later["faces"][0]["samples"] == 5
    assert not later["faces"][0]["decision_changed"]
    assert later["_decision_embeddings"] == {}
    assert recognizer.calls == 5 and appearance.calls == 0


def test_missed_body_keeps_lock_during_buffer_then_purges(frame):
    pipeline, faces, bodies, recognizer, _ = make_pipeline(lost_buffer=1)
    original = lock(pipeline, frame)["faces"][0]
    faces.detections, bodies.detections = [], []
    assert pipeline.process(frame, 1)["faces"] == []
    assert pipeline.tracklets.get(original["track_id"]).locked
    bodies.detections = [body()]
    recovered = pipeline.process(frame, 2)["faces"][0]
    assert recovered["track_id"] == original["track_id"]
    assert recovered["identity"] == "Ali" and recovered["face_locked"]
    assert recognizer.calls == 3
    bodies.detections = []
    for index in range(3, 125):
        assert pipeline.process(frame, index)["faces"] == []
    assert pipeline.tracklets.get(original["track_id"]) is None


def test_face_center_below_top_38_percent_is_not_associated(frame):
    pipeline, faces, _, recognizer, _ = make_pipeline()
    faces.detections = [face((80, 166, 120, 178))]
    result = pipeline.process(frame, 0)
    tracked = result["faces"][0]
    assert tracked["status"] == "PENDING" and not tracked["face_locked"]
    assert tracked["samples"] == 0 and tracked["face_bbox"] is None
    assert recognizer.calls == 0


def test_malformed_face_landmarks_are_rejected_before_embedding(frame, monkeypatch):
    pipeline, faces, _, recognizer, _ = make_pipeline()
    invalid = Detection(np.array([10, 10, 60, 90], np.float32), 0.9,
                        np.array([[np.nan, 15]] * 5, np.float32))
    monkeypatch.setattr(faces, "detect", lambda crop: [invalid])
    tracked = pipeline.process(frame, 0)["faces"][0]
    assert not tracked["face_locked"] and tracked["samples"] == 0
    assert tracked["face_bbox"] is None and recognizer.calls == 0


def test_small_associated_face_is_rejected_even_with_loose_saved_config(frame):
    pipeline, faces, _, recognizer, _ = make_pipeline()
    faces.detections = [face((90, 50, 102, 66))]
    tracked = pipeline.process(frame, 0)["faces"][0]
    assert tracked["identity"] is None and not tracked["face_locked"]
    assert recognizer.calls == 0
    assert "tiny_face" in tracked["quality"]["reasons"]


def test_two_separate_bodies_lock_independently_without_extra_face_work(frame):
    pipeline, faces, bodies, recognizer, appearance = make_pipeline(reid=True)
    pipeline.gallery.add("Bea", np.array([0, 1], np.float32))
    recognizer.by_position = True
    bodies.detections = [body(), body((200, 20, 340, 380))]
    faces.detections = [face(), face((230, 40, 290, 120))]
    result = lock(pipeline, frame)
    assert {item["identity"] for item in result["faces"]} == {"Ali", "Bea"}
    assert all(item["face_locked"] for item in result["faces"])
    assert faces.calls == 3 and recognizer.calls == 6
    faces.detections = []
    for index in range(3, 6):
        result = pipeline.process(frame, index)
        assert {item["identity"] for item in result["faces"]} == {"Ali", "Bea"}
        assert all(item["face_locked"] for item in result["faces"])
    assert faces.calls == 3 and recognizer.calls == 6 and appearance.calls == 0


def test_overlap_does_not_discard_verified_track_lock(frame):
    pipeline, faces, bodies, recognizer, _ = make_pipeline()
    original = lock(pipeline, frame)["faces"][0]
    faces.detections = []
    bodies.detections = [body(), body((70, 30, 130, 160))]
    pipeline.process(frame, 1)
    result = pipeline.process(frame, 2)
    assert len(result["faces"]) == 2
    previous = next(item for item in result["faces"] if item["track_id"] == original["track_id"])
    assert previous["identity"] == "Ali" and previous["face_locked"]
    assert previous["track_generation"] == original["track_generation"]
    other = next(item for item in result["faces"] if item["track_id"] != original["track_id"])
    assert other["identity"] is None and not other["face_locked"]
    assert recognizer.calls == 3


def test_reset_discards_body_identity_and_restarts_unlocked(frame):
    pipeline, faces, _, recognizer, _ = make_pipeline(reid=True)
    assert lock(pipeline, frame)["faces"][0]["face_locked"]
    pipeline.reset()
    faces.detections = []
    tracked = pipeline.process(frame, 0)["faces"][0]
    assert tracked["status"] == "PENDING" and tracked["identity"] is None
    assert tracked["samples"] == 0 and not tracked["face_locked"]
    assert recognizer.calls == 3


def test_movement_keeps_detection_but_pauses_embedding_and_unknown_count(frame):
    moving = [True]
    pipeline, faces, _, recognizer, _ = make_pipeline(recognition_paused=lambda: moving[0])
    recognizer.embedding = np.array([0, 1], np.float32)
    for index in range(6):
        tracked = pipeline.process(frame, index)["faces"][0]
        assert tracked["face_visible"] and tracked["samples"] == 0
        assert tracked["status"] == "PENDING" and tracked["recognition_paused"]
    assert faces.calls == 6 and recognizer.calls == 0
    moving[0] = False
    tracked = pipeline.process(frame, 6)["faces"][0]
    assert tracked["samples"] == 1 and tracked["status"] == "PENDING"
    assert recognizer.calls == 1
