"""Real motion scheduling, tracking, and clean-face evidence orchestration."""

import numpy as np

from chokepoint.config import AppConfig
from chokepoint.identity import Gallery
from chokepoint.models import FACE_TEMPLATE
from chokepoint.pipeline import Pipeline
from chokepoint.types import Detection


class Detector:
    def __init__(self):
        self.visible = False
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return (
            [Detection(np.array([32, 24, 144, 136], np.float32), 0.99, FACE_TEMPLATE + [32, 24])]
            if self.visible
            else []
        )


class Recognizer:
    def __init__(self):
        self.calls = 0
        self.vector = np.array([1.0, 0.0], np.float32)

    def embed(self, frame, keypoints):
        self.calls += 1
        return self.vector.copy()


def setup(*, body=False):
    config = AppConfig.model_validate(
        {
            "motion": {
                "enabled": True,
                "algorithm": "absdiff",
                "width": 64,
                "warmup_frames": 1,
                "hold_seconds": 0,
                "check_interval_seconds": 1,
            },
            "quality": {"edge_margin_px": 0, "min_face_size": 32, "min_blur_variance": 0},
            "body": {"enabled": body},
        }
    )
    detector, recognizer = Detector(), Recognizer()
    body_detector = Detector() if body else None
    gallery = Gallery("synthetic-motion")
    gallery.add("Synthetic Student", np.array([1.0, 0.0], np.float32))
    pipeline = Pipeline(config, detector, recognizer, gallery, body_detector=body_detector)
    clock = [0.0]
    real_motion = pipeline.motion.should_process
    pipeline.motion.should_process = lambda frame, *, force=False: real_motion(
        frame, now=clock[0], force=force
    )
    return pipeline, detector, recognizer, body_detector, clock


def test_body_master_prepared_stage_detects_only_bodies():
    pipeline, *_ = setup(body=True)
    image = np.zeros((160, 160, 3), np.uint8)
    events = []
    pipeline.stop_event = object()

    class Model:
        supports_stop_event = True

        def __init__(self, name):
            self.name = name

        def detect(self, frame, *, stop_event):
            assert frame is image and stop_event is pipeline.stop_event
            events.append(f"{self.name} detected")
            return [self.name]

    pipeline.detector, pipeline.body_detector = Model("face"), Model("body")
    result = pipeline.detect_frame(image)
    assert result["faces"] == [] and result["bodies"] == ["body"]
    assert events == ["body detected"]


def test_body_detector_failure_does_not_start_face_detection():
    import pytest

    pipeline, *_ = setup(body=True)
    calls = []

    class Model:
        def __init__(self, name):
            self.name = name

        def detect(self, *_args, **_kwargs):
            calls.append(self.name)
            raise RuntimeError("controlled inference failure")

    pipeline.detector, pipeline.body_detector = Model("face"), Model("body")
    with pytest.raises(RuntimeError, match="controlled inference failure"):
        pipeline.detect_frame(np.zeros((160, 160, 3), np.uint8))
    assert calls == ["body"]


def test_quiet_empty_body_frames_still_run_person_detector_but_skip_face_models():
    pipeline, detector, recognizer, body, clock = setup(body=True)
    frame = np.zeros((200, 200, 3), np.uint8)
    initial = pipeline.process(frame, 0)
    assert not initial["inference_skipped"]
    for index in range(1, 10):
        clock[0] = index / 24
        result = pipeline.process(frame, index)
        assert not result["inference_skipped"]
        assert result["motion"]["reason"] == "body_master"
        assert result["faces"] == result["bodies"] == []
        assert result["_decision_embeddings"] == result["_authorized_embeddings"] == {}
    assert body.calls == 10
    assert detector.calls == recognizer.calls == 0
    clock[0] = 1.01
    result = pipeline.process(frame, 10)
    assert not result["inference_skipped"]
    assert result["motion"]["reason"] == "body_master"
    assert body.calls == 11 and detector.calls == recognizer.calls == 0


def test_motion_wakes_the_models_immediately_before_the_quiet_heartbeat_deadline():
    pipeline, detector, _, _, clock = setup()
    empty = np.zeros((200, 200, 3), np.uint8)
    pipeline.process(empty, 0)
    clock[0] = 0.1
    assert pipeline.process(empty, 1)["inference_skipped"]
    moving = empty.copy()
    moving[60:130, 50:150] = 230
    clock[0] = 0.2
    result = pipeline.process(moving, 2)
    assert not result["inference_skipped"]
    assert result["motion"]["reason"] == "motion"
    assert detector.calls == 2


def test_stationary_visible_people_continue_verification_then_keep_the_authorized_track():
    pipeline, detector, recognizer, _, clock = setup()
    detector.visible = True
    frame = np.zeros((200, 200, 3), np.uint8)
    original = None
    for index in range(12):
        clock[0] = index / 24
        result = pipeline.process(frame, index)
        assert not result["inference_skipped"]
        face = result["faces"][0]
        assert face["samples"] == min(index + 1, 3)
        assert face["status"] == ("PENDING" if index < 2 else "AUTHORIZED")
        if original is None:
            original = face["track_id"]
        assert face["track_id"] == original
    assert detector.calls == 12
    assert recognizer.calls == 3
    assert face["recognition_locked"]


def test_gating_never_substitutes_idle_frames_for_five_failed_clean_face_samples():
    pipeline, detector, recognizer, _, clock = setup()
    detector.visible = True
    recognizer.vector = np.array([0.0, 1.0], np.float32)
    frame = np.zeros((200, 200, 3), np.uint8)
    for index in range(5):
        clock[0] = index / 24
        result = pipeline.process(frame, index)
        assert not result["inference_skipped"]
        assert result["faces"][0]["samples"] == index + 1
        assert result["faces"][0]["status"] == ("PENDING" if index < 4 else "UNAUTHORIZED")
        assert bool(result["_decision_embeddings"]) is (index == 4)
    assert recognizer.calls == 5


def test_security_force_bypasses_an_otherwise_quiet_skip():
    pipeline, detector, _, _, clock = setup()
    frame = np.zeros((200, 200, 3), np.uint8)
    pipeline.process(frame, 0)
    clock[0] = 0.1
    decision = pipeline.check_motion(frame, force=True)
    assert decision.run_inference and decision.reason == "forced"
    result = pipeline.process(frame, 1, motion_decision=decision)
    assert not result["inference_skipped"]
    assert detector.calls == 2


def test_prepared_detector_batch_is_used_once_without_a_second_model_call():
    pipeline, detector, recognizer, _, _ = setup()
    detector.visible = True
    frame = np.zeros((200, 200, 3), np.uint8)
    decision = pipeline.check_motion(frame)
    prepared = pipeline.detect_frame(frame)
    result = pipeline.process(frame, 0, motion_decision=decision, prepared=prepared)
    assert detector.calls == recognizer.calls == 1
    assert result["faces"][0]["samples"] == 1


def test_reset_forces_a_fresh_scan_instead_of_reusing_the_old_quiet_background():
    pipeline, detector, _, _, clock = setup()
    frame = np.zeros((200, 200, 3), np.uint8)
    pipeline.process(frame, 0)
    clock[0] = 0.1
    assert pipeline.process(frame, 1)["inference_skipped"]
    pipeline.reset()
    clock[0] = 0.2
    assert not pipeline.process(frame, 2)["inference_skipped"]
    assert detector.calls == 2
