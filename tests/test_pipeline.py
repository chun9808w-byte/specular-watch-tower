"""End-to-end association/gating tests with deterministic model stand-ins.

ByteTrack, the quality gate, gallery, EMA and pipeline orchestration are real.
No model weights or camera are needed.
"""

import json

import numpy as np
import pytest

from chokepoint.config import AppConfig
from chokepoint.identity import Gallery
from chokepoint.pipeline import Pipeline
from chokepoint.types import Detection


class SyntheticDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame):
        return list(self.detections)


class SyntheticRecognizer:
    def __init__(self):
        self.calls = 0
        self.embedding = np.array([1.0, 0.0], np.float32)

    def embed(self, frame, keypoints):
        self.calls += 1
        return self.embedding.copy()


def detection(box=(50, 40, 150, 160), score=0.95):
    box = np.asarray(box, np.float32)
    # Preserve eye/nose/mouth layout when testing smaller or shifted boxes.
    relative = np.array(
        [[0.3, 1 / 3], [0.7, 1 / 3], [0.5, 13 / 24], [0.35, 0.75], [0.65, 0.75]], np.float32
    )
    points = box[:2] + relative * (box[2:] - box[:2])
    return Detection(box, score, points)


@pytest.fixture
def frame():
    return np.zeros((200, 200, 3), np.uint8)


def make_pipeline(
    detections,
    *,
    every_n_frames=1,
    min_samples=3,
    confirm_matches=2,
    lock_authorized=False,
    ema_alpha=0.25,
    acquisition_every_n_frames=None,
):
    config = AppConfig.model_validate(
        {
            "quality": {"min_face_size": 20, "min_blur_variance": 0, "edge_margin_px": 0},
            "recognition": {
                "every_n_frames": every_n_frames,
                "min_samples": min_samples,
                "confirm_matches": confirm_matches,
                "lock_authorized": lock_authorized,
                "ema_alpha": ema_alpha,
                "acquisition_every_n_frames": (
                    every_n_frames
                    if acquisition_every_n_frames is None
                    else acquisition_every_n_frames
                ),
            },
            "roi": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        }
    )
    gallery = Gallery("synthetic-model")
    gallery.add("Alice", np.array([1.0, 0.0]))
    detector = SyntheticDetector(detections)
    recognizer = SyntheticRecognizer()
    return Pipeline(config, detector, recognizer, gallery), detector, recognizer


def test_quality_failure_never_invokes_recognizer(frame):
    pipeline, _, recognizer = make_pipeline([detection(box=(90, 90, 100, 100))])
    result = pipeline.process(frame, 0)
    assert len(result["faces"]) == 1
    face = result["faces"][0]
    assert "tiny_face" in face["quality"]["reasons"]
    assert not face["quality"]["accepted"]
    assert not face["embedded"]
    assert face["identity"] is None
    assert face["samples"] == 0
    assert recognizer.calls == 0


def test_roi_excludes_faces_before_tracking_and_recognition(frame):
    inside, outside = detection(), detection(box=(0, 0, 30, 30))
    pipeline, detector, recognizer = make_pipeline([inside, outside])
    result = pipeline.process(frame, 0)
    assert result["detections_in_roi"] == 1
    assert len(result["faces"]) == 1
    assert result["faces"][0]["bbox"] == inside.bbox.tolist()
    assert recognizer.calls == 1
    detector.detections = [outside]
    result = pipeline.process(frame, 1)
    assert result["detections_in_roi"] == 0
    assert result["faces"] == []
    assert recognizer.calls == 1


def test_low_confidence_detection_reaches_bytetrack_and_keeps_track(frame, monkeypatch):
    pipeline, detector, recognizer = make_pipeline([detection()])
    initial = pipeline.process(frame, 0)["faces"][0]
    low_confidence = detection(score=0.3)
    detector.detections = [low_confidence]
    forwarded = []
    actual_update = pipeline.tracker.update

    def observe_update(detections):
        forwarded.extend(detections)
        return actual_update(detections)

    monkeypatch.setattr(pipeline.tracker, "update", observe_update)
    result = pipeline.process(frame, 1)
    assert forwarded == [low_confidence]
    assert len(result["faces"]) == 1
    face = result["faces"][0]
    assert face["track_id"] == initial["track_id"]
    assert face["detection_score"] == pytest.approx(0.3)
    assert "low_detection_score" in face["quality"]["reasons"]
    assert not face["embedded"]
    assert recognizer.calls == 1


def test_cadence_and_confirmation_use_only_recognition_observations(frame):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=2,
        min_samples=3,
        confirm_matches=2,
    )
    faces = [pipeline.process(frame, index)["faces"][0] for index in range(9)]
    assert len({face["track_id"] for face in faces}) == 1
    assert [face["embedded"] for face in faces] == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    assert [face["samples"] for face in faces] == [1, 1, 2, 2, 3, 3, 4, 4, 5]
    assert [face["identity"] for face in faces] == [
        None,
        None,
        None,
        None,
        "Alice",
        "Alice",
        "Alice",
        "Alice",
        "Alice",
    ]
    assert recognizer.calls == 5


def test_reset_removes_identity_and_embedding_cadence_from_previous_stream(frame):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        min_samples=3,
        confirm_matches=2,
    )
    for index in range(10):
        result = pipeline.process(frame, index)
    assert result["faces"][0]["identity"] == "Alice"
    assert recognizer.calls == 4
    pipeline.reset()
    restarted = pipeline.process(frame, 0)["faces"][0]
    assert restarted["identity"] is None
    assert restarted["samples"] == 1
    assert restarted["embedded"]
    assert recognizer.calls == 5


def test_authorization_locks_recognition_after_confirmed_evidence(frame):
    pipeline, _, recognizer = make_pipeline([detection()], lock_authorized=True)
    results = [pipeline.process(frame, index) for index in range(8)]
    faces = [result["faces"][0] for result in results]
    assert [face["status"] for face in faces] == ["PENDING"] * 2 + ["AUTHORIZED"] * 6
    assert [face["decision_changed"] for face in faces] == [False] * 2 + [True] + [False] * 5
    assert all(face["recognition_locked"] for face in faces[2:])
    assert all(not face["embedded"] for face in faces[3:])
    assert recognizer.calls == 3
    assert all(not result["_decision_embeddings"] for result in results)
    pipeline.reset()
    fresh = pipeline.process(frame, 0)["faces"][0]
    assert fresh["status"] == "PENDING" and fresh["samples"] == 1
    assert not fresh["recognition_locked"] and recognizer.calls == 4
    assert fresh["track_generation"] == 1


def test_one_missed_frame_forgets_authorization_and_cadence_even_with_same_id(frame):
    pipeline, detector, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        lock_authorized=True,
    )
    for index in range(10):
        authorized = pipeline.process(frame, index)["faces"][0]
    assert authorized["status"] == "AUTHORIZED" and recognizer.calls == 3
    detector.detections = []
    assert pipeline.process(frame, 10)["faces"] == []
    assert pipeline.tracklets.get(authorized["track_id"]) is None
    detector.detections = [detection()]
    returned = pipeline.process(frame, 11)["faces"][0]
    assert returned["track_id"] == authorized["track_id"]
    assert returned["track_generation"] > authorized["track_generation"]
    assert returned["status"] == "PENDING" and returned["identity"] is None
    assert not returned["recognition_locked"]
    assert returned["samples"] == 1 and returned["embedded"]
    assert recognizer.calls == 4


def test_unknown_requires_five_accepted_samples_and_recovers_without_repeat_entry(frame):
    pipeline, detector, recognizer = make_pipeline(
        [detection()],
        lock_authorized=True,
        ema_alpha=1,
    )
    recognizer.embedding = np.array([0.0, 1.0], np.float32)
    results = []
    for index in range(7):
        detector.detections = [detection(score=0.3 if index == 2 else 0.95)]
        results.append(pipeline.process(frame, index))
    assert results[2]["faces"][0]["samples"] == 2
    assert [result["faces"][0]["status"] for result in results] == (
        ["PENDING"] * 5 + ["UNAUTHORIZED"] * 2
    )
    unknown = results[5]["faces"][0]
    assert unknown["samples"] == 5 and unknown["decision_changed"]
    assert not unknown["recognition_locked"]
    vector = results[5]["_decision_embeddings"][unknown["track_id"]]
    np.testing.assert_array_equal(vector, [0.0, 1.0])
    assert not results[6]["faces"][0]["decision_changed"]
    assert results[6]["_decision_embeddings"] == {}
    public = {key: value for key, value in results[5].items() if not key.startswith("_")}
    json.dumps(public, allow_nan=False)
    recognizer.embedding = np.array([1.0, 0.0], np.float32)
    assert pipeline.process(frame, 7)["faces"][0]["status"] == "PENDING"
    recovered = pipeline.process(frame, 8)["faces"][0]
    assert recovered["status"] == "AUTHORIZED" and recovered["recognition_locked"]
    assert recognizer.calls == 8


def test_empty_gallery_and_gray_similarity_never_create_unknown_decisions(frame):
    pipeline, _, recognizer = make_pipeline([detection()], lock_authorized=True)
    pipeline.gallery = Gallery("synthetic-model")
    for index in range(7):
        result = pipeline.process(frame, index)
        assert result["faces"][0]["status"] == "PENDING"
        assert result["_decision_embeddings"] == {}
    assert recognizer.calls == 7
    pipeline.reset()
    pipeline.gallery.add("Alice", np.array([1.0, 0.0]))
    recognizer.embedding = np.array([0.4, np.sqrt(0.84)], np.float32)
    for index in range(7):
        result = pipeline.process(frame, index)
        assert result["faces"][0]["status"] == "PENDING"
        assert not result["faces"][0]["recognition_locked"]
        assert result["_decision_embeddings"] == {}


def test_configured_authorization_threshold_and_long_frame_gap_are_honored(frame):
    pipeline, _, recognizer = make_pipeline([detection()], lock_authorized=True)
    pipeline.config.recognition.threshold = 0.45
    recognizer.embedding = np.array([0.46, np.sqrt(1 - 0.46**2)], np.float32)
    for index in range(4):
        result = pipeline.process(frame, index)
    assert result["faces"][0]["status"] == "AUTHORIZED"
    assert recognizer.calls == 3
    after_gap = pipeline.process(frame, 100)["faces"][0]
    assert after_gap["status"] == "PENDING" and after_gap["samples"] == 1
    assert after_gap["embedded"] and not after_gap["recognition_locked"]
    assert after_gap["track_generation"] > result["faces"][0]["track_generation"]
    assert recognizer.calls == 4


def test_missing_track_changes_only_its_visible_continuity_generation(frame):
    first = detection(box=(40, 50, 100, 150))
    second = detection(box=(100, 50, 160, 150))
    pipeline, detector, recognizer = make_pipeline([first, second], lock_authorized=True)
    for index in range(4):
        result = pipeline.process(frame, index)
    old_first, old_second = result["faces"]
    assert old_first["status"] == old_second["status"] == "AUTHORIZED"
    assert recognizer.calls == 6
    detector.detections = [second]
    continuing = pipeline.process(frame, 4)["faces"][0]
    assert continuing["track_id"] == old_second["track_id"]
    assert continuing["track_generation"] == old_second["track_generation"]
    assert continuing["recognition_locked"] and recognizer.calls == 6
    detector.detections = [first, second]
    returned = pipeline.process(frame, 5)["faces"]
    by_id = {face["track_id"]: face for face in returned}
    assert by_id[old_first["track_id"]]["track_generation"] > old_first["track_generation"]
    assert by_id[old_first["track_id"]]["status"] == "PENDING"
    assert by_id[old_second["track_id"]]["track_generation"] == old_second["track_generation"]
    assert by_id[old_second["track_id"]]["status"] == "AUTHORIZED"


def test_fast_acquisition_authorizes_third_clean_frame_with_post_cadence_three(frame):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
    )
    faces = [pipeline.process(frame, index)["faces"][0] for index in range(6)]
    assert [face["status"] for face in faces] == ["PENDING"] * 2 + ["AUTHORIZED"] * 4
    assert [face["embedded"] for face in faces] == [True, True, True, False, False, False]
    assert [face["samples"] for face in faces] == [1, 2, 3, 3, 3, 3]
    assert recognizer.calls == 3


def test_fast_acquisition_candidate_flip_still_requires_recent_agreement(frame):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
        ema_alpha=1,
    )
    pipeline.gallery.add("Bob", np.array([0.0, 1.0]))
    for index in range(2):
        assert pipeline.process(frame, index)["faces"][0]["status"] == "PENDING"
    recognizer.embedding = np.array([0.0, 1.0], np.float32)
    flipped = pipeline.process(frame, 2)["faces"][0]
    assert flipped["samples"] == 3 and flipped["status"] == "PENDING"
    confirmed = pipeline.process(frame, 3)["faces"][0]
    assert confirmed["status"] == "AUTHORIZED" and confirmed["identity"] == "Bob"
    assert recognizer.calls == 4


def test_fast_acquisition_rejected_quality_never_counts_as_clean_evidence(frame):
    pipeline, detector, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
    )
    faces = []
    for index in range(4):
        detector.detections = [detection(score=0.3 if index == 1 else 0.95)]
        faces.append(pipeline.process(frame, index)["faces"][0])
    assert [face["samples"] for face in faces] == [1, 1, 2, 3]
    assert [face["status"] for face in faces] == ["PENDING"] * 3 + ["AUTHORIZED"]
    assert not faces[1]["embedded"] and recognizer.calls == 3


@pytest.mark.parametrize("empty_gallery", [False, True])
def test_pending_fast_burst_is_bounded_then_uses_post_cadence(frame, empty_gallery):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
    )
    if empty_gallery:
        pipeline.gallery = Gallery("synthetic-model")
    else:
        recognizer.embedding = np.array([0.4, np.sqrt(0.84)], np.float32)
    faces = [pipeline.process(frame, index)["faces"][0] for index in range(11)]
    assert all(face["status"] == "PENDING" for face in faces)
    assert [face["embedded"] for face in faces] == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    assert recognizer.calls == 7


def test_unknown_uses_normal_cadence_after_initial_fast_burst(frame):
    pipeline, _, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
    )
    recognizer.embedding = np.array([0.0, 1.0], np.float32)
    faces = [pipeline.process(frame, index)["faces"][0] for index in range(8)]
    assert [face["status"] for face in faces] == ["PENDING"] * 4 + ["UNAUTHORIZED"] * 4
    assert [face["embedded"] for face in faces] == [True] * 5 + [False, False, True]
    assert not faces[-1]["recognition_locked"] and recognizer.calls == 6


def test_lost_track_must_complete_fresh_fast_acquisition(frame):
    pipeline, detector, recognizer = make_pipeline(
        [detection()],
        every_n_frames=3,
        acquisition_every_n_frames=1,
        lock_authorized=True,
    )
    for index in range(3):
        first = pipeline.process(frame, index)["faces"][0]
    assert first["status"] == "AUTHORIZED"
    detector.detections = []
    assert pipeline.process(frame, 3)["faces"] == []
    detector.detections = [detection()]
    faces = [pipeline.process(frame, index)["faces"][0] for index in range(4, 7)]
    assert [face["status"] for face in faces] == ["PENDING", "PENDING", "AUTHORIZED"]
    assert [face["samples"] for face in faces] == [1, 2, 3]
    assert faces[0]["track_generation"] > first["track_generation"]
    assert recognizer.calls == 6


def test_new_track_relinks_strong_session_before_full_gallery_search(frame, monkeypatch):
    from chokepoint.sessions import SessionCache

    pipeline, _, recognizer = make_pipeline([detection()], lock_authorized=True)
    cache = SessionCache()
    cache.confirm("Alice", np.array([1, 0]), "model-and-gallery")
    pipeline.session_cache, pipeline.session_namespace = cache, lambda: "model-and-gallery"
    pipeline.access_check = lambda _: {"allowed": True}

    def no_full_search(*args, **kwargs):
        raise AssertionError("A session hit must not scan the master gallery")

    monkeypatch.setattr(pipeline.gallery, "match", no_full_search)
    first = pipeline.process(frame, 0)
    face = first["faces"][0]
    assert face["identity"] == "Alice" and face["status"] == "AUTHORIZED"
    assert face["session_relinked"] and face["recognition_source"] == "session"
    assert face["samples"] == 1 and face["recognition_locked"]
    assert first["_authorized_embeddings"] == {}
    assert pipeline.process(frame, 1)["faces"][0]["session_relinked"]
    assert recognizer.calls == 1


@pytest.mark.parametrize("reason", ["missing", "namespace", "denied", "ambiguous", "expired"])
def test_session_miss_uses_normal_full_verification(frame, monkeypatch, reason):
    from chokepoint.sessions import SessionCache

    clock = [0.0]
    pipeline, _, recognizer = make_pipeline([detection()], lock_authorized=True)
    cache = SessionCache(ttl_seconds=1, clock=lambda: clock[0])
    if reason != "missing":
        cache.confirm("Alice", np.array([1, 0]), "namespace")
    if reason == "ambiguous":
        cache.confirm("Lookalike", np.array([1, 0.001]), "namespace")
    if reason == "expired":
        clock[0] = 1
    pipeline.session_cache = cache
    pipeline.session_namespace = "different" if reason == "namespace" else "namespace"
    pipeline.access_check = lambda _: reason != "denied"
    full_searches = []
    actual = pipeline.gallery.match

    def search(*args, **kwargs):
        full_searches.append(True)
        return actual(*args, **kwargs)

    monkeypatch.setattr(pipeline.gallery, "match", search)
    results = [pipeline.process(frame, index) for index in range(4)]
    faces = [result["faces"][0] for result in results]
    assert [face["status"] for face in faces] == ["PENDING", "PENDING", "AUTHORIZED", "AUTHORIZED"]
    assert not any(face["session_relinked"] for face in faces)
    assert len(full_searches) == recognizer.calls == 3
    vector = results[2]["_authorized_embeddings"][faces[2]["track_id"]]
    np.testing.assert_allclose(vector, [1, 0])
    assert results[3]["_authorized_embeddings"] == {}
    assert cache.snapshot()["count"] == (
        0 if reason in {"missing", "expired"} else 2 if reason == "ambiguous" else 1
    )


def test_session_matching_waits_for_a_clean_crop(frame):
    from chokepoint.sessions import SessionCache

    pipeline, detector, recognizer = make_pipeline([detection(score=0.6)], lock_authorized=True)
    pipeline.gate.min_detection_score = 0.9
    cache = SessionCache()
    cache.confirm("Alice", np.array([1, 0]), "namespace")
    pipeline.session_cache, pipeline.session_namespace = cache, "namespace"
    first = pipeline.process(frame, 0)["faces"][0]
    assert first["status"] == "PENDING" and not first["embedded"]
    assert cache.snapshot()["stats"]["rejoin_hits"] == 0
    detector.detections = [detection()]
    clean = pipeline.process(frame, 1)["faces"][0]
    assert clean["status"] == "AUTHORIZED" and clean["session_relinked"]
    assert recognizer.calls == 1


def test_disabling_track_lock_uses_full_verification_instead_of_fast_session_path(frame):
    from chokepoint.sessions import SessionCache

    pipeline, _, _ = make_pipeline([detection()], lock_authorized=False)
    cache = SessionCache()
    cache.confirm("Alice", np.array([1, 0]), "namespace")
    pipeline.session_cache, pipeline.session_namespace = cache, "namespace"
    face = pipeline.process(frame, 0)["faces"][0]
    assert face["status"] == "PENDING" and face["samples"] == 1
    assert not face["session_relinked"]


@pytest.mark.parametrize(
    "box",
    [
        (30, 50, 100, 150),
        (31, 30, 100, 150),
        (90, 50, 170, 150),
        (50, 90, 150, 170),
        (0, 0, 200, 200),
        (20, 50, 100, 150),
    ],
)
def test_deadzone_rejects_touching_boxes_before_tracking(frame, monkeypatch, box):
    pipeline, _, recognizer = make_pipeline([detection(box=box)], lock_authorized=True)
    pipeline.config.quality.edge_margin_px = 30
    seen = []
    actual = pipeline.tracker.update

    def update(detections):
        seen.extend(detections)
        return actual(detections)

    monkeypatch.setattr(pipeline.tracker, "update", update)
    result = pipeline.process(frame, 0)
    assert result["faces"] == [] and seen == []
    assert recognizer.calls == 0
    assert result["_authorized_embeddings"] == result["_decision_embeddings"] == {}


def test_deadzone_accepts_interior_box_and_filters_a_frame_without_interior(frame):
    pipeline, _, recognizer = make_pipeline([detection(box=(31, 31, 169, 169))])
    pipeline.config.quality.edge_margin_px = 30
    assert len(pipeline.process(frame, 0)["faces"]) == 1
    assert recognizer.calls == 1
    tiny = np.zeros((60, 60, 3), np.uint8)
    assert pipeline.process(tiny, 1)["faces"] == []
    assert recognizer.calls == 1
