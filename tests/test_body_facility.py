"""Security reviews reuse current YOLO bodies without running the HOG fallback."""

import numpy as np
import pytest

from chokepoint.facility import CameraZone, FacilityMonitor, FacilitySettings

STAMP = "2026-11-02T10:00:00+08:00"
BODY = {"bbox": [100, 20, 220, 350], "detection_score": 0.94}


def frame():
    return np.zeros((400, 400, 3), np.uint8)


def zone():
    return CameraZone(
        id="rack", name="Server rack",
        polygon=[(.2, .6), (.7, .6), (.7, .95), (.2, .95)],
    )


def observation(**overrides):
    return {
        "tracking_kind": "body", "bbox": BODY["bbox"], "track_id": 17,
        "face_visible": False, "face_bbox": None, "status": "AUTHORIZED",
        "identity": "STU-1", "access_allowed": True, "recognition_locked": True,
        "samples": 5, "similarity": .81, "appearance_pending": False,
    } | overrides


def monitor(**settings):
    def forbidden_factory():
        pytest.fail("Supplied YOLO detections must not instantiate HOG")

    return FacilityMonitor(
        settings=FacilitySettings(**settings), detector_factory=forbidden_factory,
        clock=lambda: 0,
    )


def test_armed_yolo_person_without_face_triggers_current_body_review_without_hog():
    service = monitor(armed=True)
    result = service.process(
        frame(), [], "cam", "Lab", timestamp=STAMP, detected_bodies=[BODY],
    )
    assert result["detector"] == "yolo_onnx"
    assert result["sampled"]
    finding, = result["findings"]
    assert finding["detector"] == "yolo_onnx"
    assert finding["type"] == "after_hours_intrusion"
    assert finding["bbox"] == BODY["bbox"]
    assert finding["face_bbox"] is None
    assert finding["identity"] is None
    assert finding["status"] == "UNIDENTIFIED"


def test_explicit_empty_yolo_result_never_runs_hog_or_reuses_previous_bodies():
    service = monitor(armed=True)
    first = service.process(frame(), [], "cam", "Lab", detected_bodies=[BODY], now=0)
    assert first["findings"]
    empty = service.process(frame(), [], "cam", "Lab", detected_bodies=[], now=1)
    assert empty["sampled"]
    assert empty["detector"] == "yolo_onnx"
    assert empty["human_boxes"] == empty["findings"] == []


def test_denied_face_verified_body_still_triggers_zone_while_facing_away():
    service = monitor()
    denied = observation(access_allowed=False, face_bbox=[130, 30, 180, 90])
    result = service.process(
        frame(), [denied], "cam", "Lab", zones=[zone()], timestamp=STAMP,
        detected_bodies=[BODY],
    )
    finding, = result["findings"]
    assert finding["type"] == "restricted_zone"
    assert finding["track_id"] == 17
    assert finding["identity"] == "STU-1"
    assert finding["bbox"] == BODY["bbox"]
    assert finding["face_bbox"] is None  # Not a stale crop from the previous face sighting.
    assert finding["status"] == "UNAUTHORIZED"


def test_current_body_face_crop_and_public_profile_are_retained_in_review():
    service = monitor(armed=True)
    face_box = [130, 30, 180, 90]
    person = observation(face_visible=True, face_bbox=face_box,
                         profile={"name": "Alex", "private_embedding": np.ones(512)})
    result = service.process(
        frame(), [person], "cam", "Lab", detected_bodies=[BODY], timestamp=STAMP,
    )
    finding, = result["findings"]
    assert finding["face_bbox"] == face_box
    assert finding["bbox"] == BODY["bbox"]
    assert finding["profile"] == {"name": "Alex"}


@pytest.mark.parametrize("person", [
    observation(status="PENDING", access_allowed=False),
    observation(status="AUTHORIZED", access_allowed=False, appearance_pending=True),
    observation(status="UNAUTHORIZED", access_allowed=False, appearance_pending=True),
])
def test_pending_and_appearance_candidates_never_claim_identity_or_denied_zone(person):
    service = monitor(armed=True)
    result = service.process(
        frame(), [person], "cam", "Lab", zones=[zone()], detected_bodies=[BODY],
    )
    finding, = result["findings"]
    assert finding["type"] == "after_hours_intrusion"
    assert finding["identity"] is None
    assert finding["status"] == "UNIDENTIFIED"
    service.observe_faces("cam", "Lab", [person])
    assert service.snapshot()["count"] == 0


@pytest.mark.parametrize("bodies,people", [
    ([BODY], [observation(), observation(identity="STU-2", track_id=18)]),
    ([BODY, BODY], [observation()]),
    ([BODY], [observation(bbox=[90, 10, 230, 360])]),
])
def test_ambiguous_or_nonidentical_body_associations_do_not_attach_identity(bodies, people):
    service = monitor(armed=True)
    result = service.process(frame(), people, "cam", "Lab", detected_bodies=bodies)
    assert result["sampled"]
    assert result["findings"]
    assert all(finding["identity"] is None for finding in result["findings"])


def test_preserved_body_track_metadata_can_key_its_current_observation():
    service = monitor(armed=True)
    result = service.process(
        frame(), [observation(bbox=[101, 20, 221, 350])], "cam", "Lab",
        detected_bodies=[BODY | {"track_id": 17}],
    )
    assert result["findings"][0]["identity"] == "STU-1"
    assert result["findings"][0]["bbox"] == BODY["bbox"]


def test_body_observation_is_never_mistaken_for_a_face_in_hog_fallback():
    class Detector:
        def detect(self, image):
            return [BODY]

    service = FacilityMonitor(detector_factory=Detector)
    result = service.process(
        frame(), [observation(access_allowed=False)], "cam", "Lab", zones=[zone()],
    )
    assert result["sampled"]
    assert result["findings"] == []
    assert result["detector"] == "opencv_hog_cpu"


def test_supplied_body_reviews_respect_sampling_and_do_not_reuse_skipped_boxes():
    service = monitor()
    first = service.process(
        frame(), [observation()], "cam", "Lab", zones=[zone()], detected_bodies=[BODY], now=0,
    )
    assert first["sampled"]
    skipped = service.process(
        frame(), [observation(access_allowed=False)], "cam", "Lab", zones=[zone()],
        detected_bodies=[BODY], now=.1,
    )
    assert not skipped["sampled"]
    assert skipped["findings"] == skipped["human_boxes"] == []
    resumed = service.process(
        frame(), [observation(access_allowed=False)], "cam", "Lab", zones=[zone()],
        detected_bodies=[BODY], now=.5,
    )
    assert resumed["findings"][0]["type"] == "restricted_zone"


@pytest.mark.parametrize("options,zones", [
    ({}, []),
    ({"armed": True, "human_detection_enabled": False}, [zone()]),
])
def test_disabled_monitoring_does_not_sample_supplied_bodies(options, zones):
    service = monitor(**options)
    result = service.process(
        frame(), [], "cam", "Lab", zones=zones, detected_bodies=[BODY],
    )
    assert not result["sampled"]
    assert result["findings"] == result["human_boxes"] == []


def test_stale_policy_generation_cannot_publish_supplied_bodies_or_claim_cooldown():
    service = monitor(armed=True)
    old = service.generation
    service.configure(FacilitySettings(armed=True, presence_timeout_seconds=5))
    result = service.process(
        frame(), [], "cam", "Lab", detected_bodies=[BODY], expected_generation=old,
    )
    assert not result["sampled"]
    assert result["findings"] == result["human_boxes"] == []
    assert not service._cooldowns
    fresh = service.process(
        frame(), [], "cam", "Lab", detected_bodies=[BODY],
        expected_generation=service.generation,
    )
    assert fresh["findings"]
