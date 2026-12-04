import numpy as np
import pytest

from chokepoint.motion import MotionGate


def image(value=0, shape=(180, 320, 3)):
    return np.full(shape, value, np.uint8)


def gate(**options):
    return MotionGate(warmup_frames=1, hold_seconds=0, **options)


def test_initial_and_warmup_frames_run_before_static_scene_can_be_skipped():
    motion = MotionGate(warmup_frames=3)
    assert motion.should_process(image(), now=0).reason == "initial"
    assert motion.should_process(image(), now=0.1).reason == "warmup"
    assert motion.should_process(image(), now=0.2).reason == "warmup"
    result = motion.should_process(image(), now=0.3)
    assert not result.run_inference and result.reason == "idle"
    assert result.motion_fraction == 0


def test_motion_wakes_immediately_and_static_heartbeat_is_bounded():
    motion = gate(check_interval_seconds=1)
    motion.should_process(image(), now=0)
    assert not motion.should_process(image(), now=0.1).run_inference
    changed = image()
    changed[30:100, 40:100] = 180
    result = motion.should_process(changed, now=0.2)
    assert result.run_inference and result.reason == "motion"
    assert result.motion_fraction > 0.01
    assert not motion.should_process(changed, now=0.9).run_inference
    assert motion.should_process(changed, now=1.2).reason == "heartbeat"
    assert not motion.should_process(changed, now=1.3).run_inference


def test_motion_hold_runs_then_releases_without_continuing_gpu_work_forever():
    motion = MotionGate(warmup_frames=1, hold_seconds=0.5, check_interval_seconds=2)
    motion.should_process(image(), now=0)
    assert motion.should_process(image(100), now=0.1).reason == "motion"
    assert motion.should_process(image(100), now=0.2).reason == "motion_hold"
    assert motion.should_process(image(100), now=0.59).reason == "motion_hold"
    assert not motion.should_process(image(100), now=0.6).run_inference


def test_noise_below_pixel_threshold_does_not_trigger_motion():
    motion = gate()
    motion.should_process(image(100), now=0)
    random = np.random.default_rng(9)
    noisy = np.clip(
        image(100).astype(np.int16) + random.integers(-8, 9, (180, 320, 3)), 0, 255
    ).astype(np.uint8)
    result = motion.should_process(noisy, now=0.1)
    assert not result.run_inference
    assert result.motion_fraction == 0


def test_strong_lighting_change_is_conservative_and_does_not_poison_reference():
    motion = gate()
    motion.should_process(image(80), now=0)
    assert motion.should_process(image(200), now=0.1).reason == "motion"
    assert motion.should_process(image(80), now=0.2).reason == "motion"
    assert not motion.should_process(image(80), now=0.3).run_inference


def test_too_small_changed_area_waits_for_heartbeat():
    motion = gate(min_changed_fraction=0.1)
    motion.should_process(image(), now=0)
    small = image()
    small[30:34, 30:34] = 255
    assert not motion.should_process(small, now=0.1).run_inference
    assert motion.should_process(small, now=1).reason == "heartbeat"


def test_gradual_cumulative_change_is_not_erased_by_previous_frame_updates():
    motion = gate(check_interval_seconds=10)
    motion.should_process(image(0), now=0)
    assert not motion.should_process(image(8), now=0.1).run_inference
    assert not motion.should_process(image(16), now=0.2).run_inference
    result = motion.should_process(image(24), now=0.3)
    assert result.run_inference and result.reason == "motion"
    assert result.motion_fraction == 1


def test_force_keeps_static_visible_people_eligible_for_ai_without_motion_claim():
    motion = gate()
    motion.should_process(image(), now=0)
    result = motion.should_process(image(), now=0.1, force=True)
    assert result.run_inference and result.reason == "forced"
    assert result.motion_fraction == 0
    assert not motion.should_process(image(), now=0.2).run_inference


def test_visible_people_bypass_cpu_background_work_without_being_skipped(monkeypatch):
    motion = MotionGate(algorithm="mog2", warmup_frames=1)
    motion.should_process(image(), now=0)
    monkeypatch.setattr(
        motion,
        "_gray",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("Already-forced inference needs no CPU motion analysis")
        ),
    )
    for index in range(1, 10):
        decision = motion.should_process(image(), now=index / 24, force=True)
        assert decision.run_inference and decision.reason == "forced"


def test_clock_rollback_forces_fresh_scan_and_warmup():
    motion = MotionGate(warmup_frames=2)
    motion.should_process(image(), now=10)
    motion.should_process(image(), now=10.1)
    assert not motion.should_process(image(), now=10.2).run_inference
    assert motion.should_process(image(), now=1).reason == "clock_reset"
    assert motion.should_process(image(), now=1.1).reason == "warmup"


def test_shape_change_and_explicit_reset_force_fresh_scan():
    motion = gate()
    motion.should_process(image(), now=0)
    assert not motion.should_process(image(), now=0.1).run_inference
    assert motion.should_process(image(shape=(1080, 1920, 3)), now=0.2).reason == "shape_changed"
    motion.reset()
    assert motion.should_process(image(), now=0.3).reason == "initial"


@pytest.mark.parametrize("shape", [(1080, 1920, 3), (1920, 1080, 3), (90, 120, 3)])
def test_analysis_memory_is_bounded_and_keeps_source_aspect_ratio(shape):
    motion = gate()
    frame = image(shape=shape)
    motion.should_process(frame, now=0)
    reduced = motion._reference
    assert reduced.shape[0] <= 180 and reduced.shape[1] <= 320
    assert abs(reduced.shape[1] / reduced.shape[0] - shape[1] / shape[0]) < 0.02
    assert not np.shares_memory(reduced, frame)


def test_disabled_gate_avoids_preprocessing_and_always_runs(monkeypatch):
    motion = gate(enabled=False)
    monkeypatch.setattr(motion, "_gray", lambda *_: (_ for _ in ()).throw(AssertionError()))
    result = motion.should_process(image(), now=0)
    assert result.run_inference and result.reason == "disabled"
    assert motion._reference is None


def test_mog2_learns_static_scene_and_wakes_for_new_foreground():
    motion = MotionGate(algorithm="mog2", warmup_frames=3, hold_seconds=0)
    assert motion.should_process(image(80), now=0).reason == "initial"
    motion.should_process(image(80), now=0.1)
    motion.should_process(image(80), now=0.2)
    assert not motion.should_process(image(80), now=0.3).run_inference
    moved = image(80)
    moved[30:100, 40:100] = 200
    decision = motion.should_process(moved, now=0.4)
    assert decision.run_inference and decision.reason == "motion"
    assert decision.motion_fraction > 0.01


def test_mog2_shadow_detection_disabled_and_background_resets(monkeypatch):
    import cv2

    original = cv2.createBackgroundSubtractorMOG2
    configurations = []

    def create(**options):
        configurations.append(options)
        return original(**options)

    monkeypatch.setattr(cv2, "createBackgroundSubtractorMOG2", create)
    motion = MotionGate(algorithm="mog2", warmup_frames=1)
    motion.should_process(image(), now=0)
    previous = motion._background
    assert configurations == [{"history": 120, "varThreshold": 16, "detectShadows": False}]
    motion.reset()
    assert motion._background is None
    assert motion.should_process(image(), now=0.1).reason == "initial"
    assert motion._background is not previous
    assert len(configurations) == 2


def test_mog2_keeps_cumulative_difference_safety_when_background_absorbs_change():
    motion = MotionGate(
        algorithm="mog2", warmup_frames=1, hold_seconds=0, check_interval_seconds=10
    )
    motion.should_process(image(0), now=0)

    class AbsorbedBackground:
        def apply(self, gray):
            return np.zeros_like(gray)

    motion._background = AbsorbedBackground()
    assert not motion.should_process(image(8), now=0.1).run_inference
    assert not motion.should_process(image(16), now=0.2).run_inference
    assert motion.should_process(image(24), now=0.3).reason == "motion"


@pytest.mark.parametrize(
    "options",
    [
        {"width": 0},
        {"width": True},
        {"width": 641},
        {"enabled": "true"},
        {"algorithm": "invalid"},
        {"algorithm": None},
        {"algorithm": []},
        {"pixel_threshold": 0},
        {"pixel_threshold": 256},
        {"pixel_threshold": np.nan},
        {"min_changed_fraction": 0},
        {"min_changed_fraction": 1.1},
        {"check_interval_seconds": 0},
        {"check_interval_seconds": np.inf},
        {"hold_seconds": -1},
        {"warmup_frames": 0},
        {"warmup_frames": True},
    ],
)
def test_invalid_motion_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        MotionGate(**options)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.zeros((0, 3, 3), np.uint8),
        np.zeros((3, 3), np.uint8),
        np.zeros((3, 3, 4), np.uint8),
        np.zeros((3, 3, 3), np.float32),
    ],
)
def test_invalid_source_frames_are_rejected(frame):
    with pytest.raises(ValueError, match="BGR"):
        gate().should_process(frame)


@pytest.mark.parametrize("now", [np.nan, np.inf, -np.inf])
def test_invalid_clock_values_do_not_poison_state(now):
    motion = gate()
    with pytest.raises(ValueError, match="clock"):
        motion.should_process(image(), now=now)
    assert motion.should_process(image(), now=0).reason == "initial"
