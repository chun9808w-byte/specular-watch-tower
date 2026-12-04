"""Body IDs own recognition; SCRFD receives one masked native frame."""

import numpy as np
import pytest

from chokepoint.body_master import _assign_faces
from chokepoint.body_models import BodyDetection
from chokepoint.config import AppConfig
from chokepoint.identity import Gallery
from chokepoint.pipeline import Pipeline
from chokepoint.types import Detection, TrackedFace


def face(box=(80, 30, 120, 80)):
    box = np.asarray(box, np.float32)
    relative = np.array([[.3, .3], [.7, .3], [.5, .5], [.35, .75], [.65, .75]])
    return Detection(box, .99, box[:2] + relative * (box[2:]-box[:2]))


def body(box=(40, 20, 180, 380)):
    return BodyDetection(np.asarray(box, np.float32), .99)


class Bodies:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        assert frame.shape == (480, 640, 3)
        return self.boxes


class Faces:
    def __init__(self):
        self.calls = []
        self.faces = [face()]

    def detect(self, crop):
        assert crop.shape[:2] == (480, 640), "SCRFD must receive one full frame"
        self.calls.append(crop.copy())
        return self.faces


class Recognizer:
    def __init__(self):
        self.calls = []
        self.vector = np.array([1., 0.], np.float32)
        self.on_embed = None

    def embed(self, frame, points):
        self.calls.append(points.copy())
        if self.on_embed:
            self.on_embed()
        return self.vector.copy()


@pytest.fixture
def setup():
    config = AppConfig.model_validate({
        "body": {"enabled": True},
        "source": {"fps": 10},
        "motion": {"enabled": True, "algorithm": "absdiff", "warmup_frames": 1},
        "quality": {"min_face_size": 20, "min_detection_score": .1},
        "recognition": {"threshold": .7, "ema_alpha": 1., "margin": 0, "confirm_matches": 2},
    })
    faces, bodies, recognizer = Faces(), Bodies([body()]), Recognizer()
    gallery = Gallery("body-master-test")
    gallery.add("Alice", np.array([1., 0.]))
    moving = [False]
    pipeline = Pipeline(
        config, faces, recognizer, gallery, body_detector=bodies,
        recognition_paused=lambda: moving[0],
    )
    texture = ((np.indices((480, 640)).sum(axis=0) % 2) * 200 + 40).astype(np.uint8)
    image = np.repeat(texture[:, :, None], 3, axis=2)
    return pipeline, faces, bodies, recognizer, moving, image


def lock(pipeline, image, start=0):
    for index in range(start, start + 3):
        result = pipeline.process(image, index)
    return result


def test_three_consecutive_matches_lock_and_release_face(setup):
    pipeline, faces, bodies, recognizer, _, image = setup
    for index in range(2):
        result = pipeline.process(image, index)
        assert not result["faces"][0]["face_locked"]
        assert not result["_authorized_embeddings"]
    result = pipeline.process(image, 2)
    observation = result["faces"][0]
    assert observation["samples"] == 3 and observation["status"] == "AUTHORIZED"
    assert observation["recognition_status"] == "RECOGNIZED"
    assert observation["face_locked"] and observation["name"] == "Alice"
    assert observation["body_color"] == (0, 255, 0)
    assert observation["face_bbox"] is observation["face_keypoints"] is None
    state = pipeline.body_states[observation["track_id"]]
    assert state.face_locked and state.temp_face is None
    np.testing.assert_allclose(state.ema, [1, 0])
    assert faces.calls[0].shape == image.shape
    assert bodies.calls == len(recognizer.calls) == len(faces.calls) == 3
    assert set(result["_authorized_embeddings"]) == {observation["track_id"]}


def test_locked_or_missing_bodies_globally_skip_face_and_recognition_models(setup):
    pipeline, faces, bodies, recognizer, _, image = setup
    original = lock(pipeline, image)["faces"][0]
    faces.faces = []
    for index in range(3, 8):
        current = pipeline.process(image, index)["faces"][0]
        assert current["identity"] == "Alice" and current["face_locked"]
        assert current["track_id"] == original["track_id"]
        assert current["samples"] == 3
    bodies.boxes = []
    assert pipeline.process(image, 8)["faces"] == []
    assert bodies.calls == 9 and len(faces.calls) == len(recognizer.calls) == 3


def test_prepared_stage_is_body_only_and_quiet_motion_never_skips_body_detector(setup):
    pipeline, faces, bodies, recognizer, moving, image = setup
    bodies.boxes = []
    for index in range(4):
        decision = pipeline.check_motion(image)
        assert decision.run_inference
        prepared = pipeline.detect_frame(image)
        assert prepared["faces"] == [] and not faces.calls
        result = pipeline.process(image, index, prepared=prepared, motion_decision=decision)
        assert not result["inference_skipped"]
    assert bodies.calls == 4 and not recognizer.calls


def test_native_face_coordinates_and_five_landmarks_are_preserved_before_recognition(setup):
    pipeline, faces, _, recognizer, _, image = setup
    pipeline.process(image, 0)
    np.testing.assert_allclose(recognizer.calls[0], face().keypoints)


def test_lock_survives_120_missing_processed_frames_but_new_id_needs_fresh_face(setup):
    pipeline, faces, bodies, recognizer, _, image = setup
    original = lock(pipeline, image)["faces"][0]
    bodies.boxes = []
    for index in range(1, 121):
        pipeline.process(image, index)
    bodies.boxes = [body()]
    faces.faces = []
    returned = pipeline.process(image, 121)["faces"][0]
    assert returned["track_id"] == original["track_id"] and returned["face_locked"]
    assert pipeline.tracker._tracker.max_time_lost == 120
    bodies.boxes = []
    for index in range(122, 245):
        pipeline.process(image, index)
    assert original["track_id"] not in pipeline.body_states
    bodies.boxes = [body()]
    pipeline.process(image, 245)
    returned = pipeline.process(image, 246)["faces"][0]
    assert returned["track_id"] != original["track_id"]
    assert not returned["face_locked"] and returned["samples"] == 0
    assert len(recognizer.calls) == 3


def test_ptz_motion_preserves_detection_but_never_adds_face_evidence(setup):
    pipeline, faces, bodies, recognizer, moving, image = setup
    moving[0] = True
    for index in range(6):
        result = pipeline.process(image, index)
        observation = result["faces"][0]
        assert observation["recognition_paused"] and result["recognition_paused"]
        assert observation["samples"] == 0 and "camera_moving" in observation["quality"]["reasons"]
    assert bodies.calls == len(faces.calls) == 6 and not recognizer.calls
    moving[0] = False
    assert lock(pipeline, image, 6)["faces"][0]["face_locked"]


def test_motor_starting_during_embedding_discards_vector_ema_and_sample(setup):
    pipeline, _, _, recognizer, moving, image = setup
    recognizer.on_embed = lambda: moving.__setitem__(0, True)
    result = pipeline.process(image, 0)
    observation = result["faces"][0]
    state = pipeline.body_states[observation["track_id"]]
    assert not observation["embedded"] and not observation["face_locked"]
    assert state.ema is None and state.samples == state.unknown_streak == 0
    assert result["_authorized_embeddings"] == result["_decision_embeddings"] == {}
    moving[0], recognizer.on_embed = False, None
    assert pipeline.process(image, 1)["faces"][0]["samples"] == 1


def test_empty_gallery_collects_ema_without_lock_or_unknown_alert(setup):
    pipeline, _, _, recognizer, _, image = setup
    pipeline.gallery = Gallery("empty")
    for index in range(8):
        result = pipeline.process(image, index)
    observation = result["faces"][0]
    assert observation["samples"] == 8 and len(recognizer.calls) == 8
    assert observation["status"] == "PENDING"
    assert observation["recognition_status"] == "UNRECOGNIZED"
    assert observation["name"] == "Unknown" and observation["body_color"] == (0, 0, 255)
    assert result["_decision_embeddings"] == {}


def test_unknown_supervision_needs_clean_nonmoving_samples_while_internal_state_stays_unrecognized(
    setup,
):
    pipeline, _, _, recognizer, moving, image = setup
    recognizer.vector = np.array([0., 1.])
    for index in range(4):
        pipeline.process(image, index)
    moving[0] = True
    for index in range(4, 10):
        result = pipeline.process(image, index)
        assert result["faces"][0]["status"] == "PENDING"
        assert not result["_decision_embeddings"]
    moving[0] = False
    result = pipeline.process(image, 10)
    observation = result["faces"][0]
    assert observation["status"] == "UNAUTHORIZED" and observation["samples"] == 5
    assert observation["recognition_status"] == "UNRECOGNIZED" and not observation["face_locked"]
    assert result["_decision_embeddings"]
    assert not pipeline.process(image, 11)["_decision_embeddings"]


def test_reset_clears_body_ema_locks_and_never_uses_appearance_or_session_identity(setup):
    pipeline, faces, _, recognizer, _, image = setup
    assert lock(pipeline, image)["faces"][0]["face_locked"]
    pipeline.reset()
    assert pipeline.body_states == {}
    faces.faces = []
    result = pipeline.process(image, 0)
    assert result["faces"][0]["recognition_status"] == "UNRECOGNIZED"
    assert len(recognizer.calls) == 3 and pipeline.appearance.size == 0


def test_one_native_pass_masks_entire_locked_body_and_keeps_unlocked_coordinates(setup):
    pipeline, faces, bodies, recognizer, _, image = setup
    lock(pipeline, image)
    other = body((260, 200, 400, 480))
    pipeline.tracker.update = lambda _: [TrackedFace(1, bodies.boxes[0]), TrackedFace(2, other)]
    other_face = face((300, 220, 340, 270))
    faces.faces = [face(), other_face]
    recognizer.vector = np.array([0., 1.])
    before = image.copy()
    result = pipeline.process(image, 3)
    assert len(faces.calls) == len(recognizer.calls) == 4
    np.testing.assert_array_equal(image, before)
    scanned = faces.calls[-1]
    assert np.all(scanned[20:380, 40:180] == 0)
    np.testing.assert_array_equal(scanned[380:], image[380:])
    np.testing.assert_array_equal(scanned[:, 180:], image[:, 180:])
    np.testing.assert_allclose(recognizer.calls[-1], other_face.keypoints)
    assert result["faces"][0]["face_bbox"] is None
    assert result["faces"][1]["face_bbox"] == other_face.bbox.tolist()


def test_mask_rejects_detector_output_from_locked_neighbor_lower_body(setup):
    pipeline, faces, bodies, recognizer, _, image = setup
    lock(pipeline, image)
    pipeline.tracker.update = lambda _: [
        TrackedFace(1, bodies.boxes[0]), TrackedFace(2, body((0, 200, 220, 480))),
    ]
    faces.faces = [face((80, 220, 120, 270))]
    result = pipeline.process(image, 3)
    assert result["detections_in_roi"] == 0 and len(recognizer.calls) == 3


def test_assignment_prefers_nearest_top_center_and_never_redirects_competing_faces():
    tracks = [TrackedFace(10, body((0, 0, 200, 300))),
              TrackedFace(20, body((50, 0, 250, 300)))]
    first, second = face((120, 10, 160, 50)), face((140, 20, 180, 60))
    assigned, count = _assign_faces(tracks, [first, first, second])
    assert count == 2 and set(assigned) == {20}
    assert assigned[20] is first


@pytest.mark.parametrize("box", [(40, 40, 80, 80), (140, 40, 180, 80), (80, 140, 120, 180)])
def test_face_center_outside_inner_width_or_top_38_percent_is_rejected(setup, box):
    pipeline, faces, _, recognizer, _, image = setup
    faces.faces = [face(box)]
    result = pipeline.process(image, 0)
    assert result["faces"][0]["samples"] == 0 and not recognizer.calls


@pytest.mark.parametrize("failure", ["tiny", "score", "blur", "yaw", "pitch", "roll"])
def test_quality_gates_prevent_embedding_and_ema_despite_loose_saved_limits(setup, failure):
    pipeline, faces, _, recognizer, _, image = setup
    detection = face()
    expected = {"tiny": "tiny_face", "blur": "blurred_face", "yaw": "yaw_proxy",
                "pitch": "pitch_proxy", "roll": "roll"}.get(failure)
    if failure == "tiny":
        detection = face((90, 30, 129, 80))
    elif failure == "score":
        detection = Detection(detection.bbox, .549, detection.keypoints)
    elif failure == "blur":
        image[:] = 123
    elif failure == "yaw":
        detection.keypoints[2, 0] = 115
    elif failure == "pitch":
        detection.keypoints[2, 1] = 69
    else:
        detection.keypoints[1, 1] += 12
    faces.faces = [detection]
    observation = pipeline.process(image, 0)["faces"][0]
    state = pipeline.body_states[observation["track_id"]]
    assert not recognizer.calls and state.ema is None and state.samples == 0
    if expected:
        assert expected in observation["quality"]["reasons"]


@pytest.mark.parametrize("interruption", [
    "missing_face", "missing_body", "blur", "overlap", "motion", "ambiguous", "different_identity",
])
def test_interruption_breaks_confirmation_streak(setup, interruption):
    pipeline, faces, bodies, recognizer, moving, image = setup
    pipeline.gallery.add("Bob", np.array([0., 1.]))
    pipeline.process(image, 0)
    pipeline.process(image, 1)
    state = next(iter(pipeline.body_states.values()))
    assert state.confirmations == 2
    original = image.copy()
    if interruption == "missing_face":
        faces.faces = []
    elif interruption == "missing_body":
        bodies.boxes = []
    elif interruption == "blur":
        image[:] = 123
    elif interruption == "overlap":
        pipeline.tracker.update = lambda _: [
            TrackedFace(1, body()), TrackedFace(2, body((70, 20, 210, 380))),
        ]
    elif interruption == "motion":
        moving[0] = True
    elif interruption == "ambiguous":
        recognizer.vector = np.array([1., 1.])
    else:
        recognizer.vector = np.array([0., 1.])
    pipeline.process(image, 2)
    assert not state.face_locked
    assert state.confirmations == (1 if interruption == "different_identity" else 0)
    if interruption in {"missing_face", "missing_body", "blur", "overlap", "motion"}:
        assert state.samples == len(recognizer.calls) == 2
    faces.faces, bodies.boxes, moving[0] = [face()], [body()], False
    recognizer.vector = np.array([1., 0.])
    pipeline.tracker.update = lambda _: [TrackedFace(1, body())]
    for index in range(3, 6):
        observation = pipeline.process(original, index)["faces"][0]
        assert observation["face_locked"] is (index == 5)


def test_active_identity_cannot_lock_twice_but_inactive_lock_does_not_block(setup):
    pipeline, faces, _, _, _, image = setup
    tracks = [TrackedFace(1, body()), TrackedFace(2, body((260, 20, 400, 380)))]
    pipeline.tracker.update = lambda _: tracks
    faces.faces = [face(), face((300, 30, 340, 80))]
    result = lock(pipeline, image)
    assert [item["face_locked"] for item in result["faces"]] == [True, False]
    assert pipeline.body_states[2].confirmations == 0
    for index in range(3, 6):
        pipeline.process(image, index)
    assert pipeline.body_states[2].confirmations == 0
    tracks.pop(0)
    result = lock(pipeline, image, 6)
    assert result["faces"][0]["face_locked"] and pipeline.body_states[1].face_locked


def test_near_gallery_tie_cannot_lock_when_saved_margin_is_zero(setup):
    pipeline, _, _, recognizer, _, image = setup
    pipeline.gallery.add("NearAlice", np.array([.99, .1]))
    result = lock(pipeline, image)
    observation = result["faces"][0]
    assert not observation["face_locked"] and observation["margin"] < .06
    assert observation["status"] == "PENDING" and len(recognizer.calls) == 3
