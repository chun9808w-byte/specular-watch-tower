import numpy as np
import pytest

from chokepoint.quality import QualityGate
from chokepoint.tracking import ByteTracker
from chokepoint.types import Detection


def face(x=20, score=0.9):
    return Detection(
        bbox=np.array([x, 20, x + 100, 140], dtype=np.float32),
        score=score,
        keypoints=np.array(
            [[x + 30, 55], [x + 70, 55], [x + 50, 80], [x + 35, 110], [x + 65, 110]],
            dtype=np.float32,
        ),
    )


def textured_frame():
    return np.random.default_rng(7).integers(0, 256, (200, 400, 3), dtype=np.uint8)


def test_tracker_preserves_current_detections_when_input_order_changes():
    tracker = ByteTracker()
    first = tracker.update([face(20), face(220)])
    by_x = {int(t.detection.bbox[0]): t.track_id for t in first}
    assert len(by_x) == 2
    current = [face(222), face(22)]
    second = tracker.update(current)
    assert len(second) == 2
    for tracked in second:
        index = 0 if tracked.detection.bbox[0] > 200 else 1
        assert tracked.detection is current[index]
        assert tracked.track_id == by_x[220 if index == 0 else 20]


def test_low_confidence_detection_can_continue_existing_track():
    tracker = ByteTracker()
    track_id = tracker.update([face()])[0].track_id
    low_score_face = face(22, score=0.2)
    tracked = tracker.update([low_score_face])
    assert len(tracked) == 1
    assert tracked[0].track_id == track_id
    assert tracked[0].detection is low_score_face


def test_empty_updates_age_tracks_and_do_not_return_stale_landmarks():
    tracker = ByteTracker(lost_track_buffer=2)
    original = tracker.update([face()])[0].track_id
    for _ in range(5):
        assert tracker.update([]) == []
    # A newly activated post-first-frame track needs another observation.
    tracker.update([face()])
    current = tracker.update([face()])
    assert len(current) == 1
    assert current[0].track_id != original


def test_reset_starts_a_fresh_tracking_session():
    tracker = ByteTracker()
    tracker.update([face()])
    tracker.update([face(220)])
    tracker.reset()
    assert tracker.update([face()])[0].track_id == 1


def test_frontal_textured_face_passes_quality_gate():
    result = QualityGate().evaluate(textured_frame(), face())
    assert result.accepted, result.reasons
    assert result.metrics["yaw_ratio"] == pytest.approx(0)
    assert result.metrics["pitch_ratio"] == pytest.approx(25 / 55)


def test_blurred_tiny_and_low_confidence_faces_are_rejected():
    result = QualityGate(min_face_size=128).evaluate(
        np.zeros((200, 400, 3), np.uint8), face(score=0.2)
    )
    assert not result.accepted
    assert set(result.reasons) == {"tiny_face", "low_detection_score", "blurred_face"}


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("nan", "invalid_landmarks"),
        ("degenerate", "degenerate_landmarks"),
        ("outside", "landmarks_outside_face"),
        ("yaw", "yaw_proxy"),
        ("pitch", "pitch_proxy"),
    ],
)
def test_bad_landmarks_and_extreme_pose_proxies(mode, reason):
    detection = face()
    if mode == "nan":
        detection.keypoints[0, 0] = np.nan
    elif mode == "degenerate":
        detection.keypoints[1] = detection.keypoints[0]
    elif mode == "outside":
        detection.keypoints[0, 0] = -1
    elif mode == "yaw":
        detection.keypoints[2, 0] += 20
    else:
        detection.keypoints[2, 1] = 108
    result = QualityGate().evaluate(textured_frame(), detection)
    assert not result.accepted
    assert reason in result.reasons


def test_pose_proxies_are_roll_invariant_but_roll_gate_rejects():
    detection = face(100)
    center = np.array([150, 80])
    radians = np.deg2rad(40)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    detection.keypoints[:] = (detection.keypoints - center) @ rotation.T + center
    detection.bbox[:] = [60, 0, 250, 190]
    result = QualityGate().evaluate(textured_frame(), detection)
    assert not result.accepted
    assert result.reasons == ("roll",)
    assert result.metrics["yaw_ratio"] == pytest.approx(0, abs=1e-6)
    assert result.metrics["pitch_ratio"] == pytest.approx(25 / 55, abs=1e-6)


def test_clipped_bbox_and_empty_crop_are_rejected():
    detection = face(-200)
    result = QualityGate().evaluate(textured_frame(), detection)
    assert not result.accepted
    assert "empty_crop" in result.reasons
