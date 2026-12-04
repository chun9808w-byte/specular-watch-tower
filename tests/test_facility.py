import threading

import numpy as np
import pytest
from pydantic import ValidationError

from chokepoint.facility import CameraZone, FacilityMonitor, FacilitySettings, HOGPeopleDetector

STAMP = "2026-11-02T10:00:00+08:00"
BODY = {"bbox": [100, 20, 220, 350], "detection_score": 1.2}


def face(status="AUTHORIZED", identity="STU-1", allowed=True, bbox=None):
    return {
        "identity": identity,
        "status": status,
        "access_allowed": allowed,
        "bbox": bbox or [130, 30, 180, 90],
        "track_id": 1,
        "samples": 5,
        "similarity": 0.7 if identity else 0.2,
        "profile": {
            "name": "Alex",
            "student_id": "STU-1",
            "role": "Student",
            "lab_session": "Monday",
        },
    }


def zone(**kwargs):
    return CameraZone(
        id="rack",
        name="Server rack",
        polygon=[(0.2, 0.6), (0.7, 0.6), (0.7, 0.95), (0.2, 0.95)],
        **kwargs,
    )


def frame():
    return np.zeros((400, 400, 3), np.uint8)


class Detector:
    def __init__(self, boxes=None):
        self.boxes = [BODY] if boxes is None else boxes
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return self.boxes


def monitor(boxes=None, **kwargs):
    detector = Detector(boxes)
    service = FacilityMonitor(detector_factory=lambda: detector, clock=lambda: 0, **kwargs)
    return service, detector


def test_recent_presence_deduplicates_across_cameras_and_expires_each_sighting():
    service, _ = monitor()
    service.observe_faces("a", "Front", [face()], now=0, timestamp=STAMP)
    service.observe_faces("b", "Rear", [face()], now=20, timestamp=STAMP)
    result = service.snapshot(now=25)
    assert result["count"] == 1
    assert result["estimated"] is True
    assert result["label"] == "Recently seen"
    person = result["people"][0]
    assert person["name"] == "Alex"
    assert [c["camera_id"] for c in person["cameras"]] == ["b", "a"]
    assert person["seconds_since_seen"] == 5
    assert service.snapshot(now=30)["people"][0]["cameras"][0]["camera_id"] == "b"
    assert service.snapshot(now=50)["count"] == 0


@pytest.mark.parametrize(
    "observation",
    [
        face("PENDING", None),
        face("UNAUTHORIZED", None, False),
        face(allowed=False),
        {"identity": "STU-1", "status": "AUTHORIZED"},
    ],
)
def test_pending_unknown_denied_and_missing_policy_never_count_as_authorized_presence(observation):
    service, _ = monitor()
    service.observe_faces("a", "Lab", [observation], timestamp=STAMP)
    assert service.snapshot()["count"] == 0


def test_presence_forget_identity_camera_and_reset_are_scoped():
    service, _ = monitor()
    service.observe_faces("a", "Front", [face()], timestamp=STAMP)
    service.observe_faces("b", "Rear", [face()], timestamp=STAMP)
    service.forget_camera("a")
    assert len(service.snapshot()["people"][0]["cameras"]) == 1
    service.forget_identity("STU-1")
    assert service.snapshot()["count"] == 0
    service.observe_faces("a", "Front", [face()], timestamp=STAMP)
    service.reset()
    assert service.snapshot()["count"] == 0


def test_presence_is_bounded_and_snapshot_copies_do_not_mutate_live_state(monkeypatch):
    service, _ = monitor()
    monkeypatch.setattr(service, "MAX_PEOPLE", 2)
    monkeypatch.setattr(service, "MAX_CAMERAS", 2)
    for i in range(4):
        service.observe_faces(str(i), "Lab", [face(identity=str(i))], timestamp=STAMP)
    assert [p["identity"] for p in service.snapshot()["people"]] == ["2", "3"]
    for i in range(4):
        service.observe_faces(str(i), "Lab", [face(identity="3")], timestamp=STAMP)
    result = service.snapshot()
    assert len(result["people"][-1]["cameras"]) == 2
    result["people"][-1]["cameras"].clear()
    assert len(service.snapshot()["people"][-1]["cameras"]) == 2


def test_shorter_presence_timeout_applies_without_reobserving_people():
    service, _ = monitor()
    service.observe_faces("a", "Lab", [face()], now=0, timestamp=STAMP)
    service.configure(FacilitySettings(presence_timeout_seconds=5))
    assert service.snapshot(now=5)["count"] == 0


@pytest.mark.parametrize(
    "polygon",
    [
        [(0, 0), (1, 1), (1, 0), (0, 1)],
        [(0, 0), (1, 0), (0.5, 0)],
        [(0, 0), (1, 0), (float("nan"), 1)],
        [(0, 0), (1, 0), (1.1, 1)],
        [(0, 0), (1, 0), (1, 1), (0, 0)],
        [(0, 0), (1, 0), (0, 1), (0.5, 0), (0.6, 0.1)],
    ],
)
def test_polygon_validation_rejects_degenerate_or_self_intersecting_regions(polygon):
    with pytest.raises(ValidationError):
        CameraZone(name="Rack", polygon=polygon)


def test_zone_and_settings_validation_are_strict_and_accept_concave_polygons():
    CameraZone(name="Rack", polygon=[(0, 0), (1, 0), (1, 1), (0.5, 0.5), (0, 1)])
    with pytest.raises(ValidationError):
        CameraZone(name="   ", polygon=[(0, 0), (1, 0), (0, 1)])
    with pytest.raises(ValidationError):
        FacilitySettings(human_detection_fps=float("inf"))
    with pytest.raises(ValidationError):
        FacilitySettings(unknown_option=True)
    assert FacilitySettings(active_lab_session="  Monday  ").active_lab_session == "Monday"


def test_body_detection_is_lazy_disabled_without_armed_or_zones():
    service, detector = monitor()
    assert not service.process(frame(), [face()], "a", "Lab", timestamp=STAMP)["sampled"]
    assert not service.process(
        frame(), [], "a", "Lab", zones=[zone(enabled=False)], timestamp=STAMP
    )["sampled"]
    assert detector.calls == 0
    service.configure(FacilitySettings(armed=True, human_detection_enabled=False))
    assert not service.process(frame(), [], "a", "Lab", timestamp=STAMP)["sampled"]
    assert detector.calls == 0


def test_armed_mode_detects_person_without_any_visible_face_and_does_not_claim_identity():
    service, detector = monitor(settings=FacilitySettings(armed=True))
    result = service.process(frame(), [], "a", "Lab", timestamp=STAMP, now=0)
    finding = result["findings"][0]
    assert result["sampled"]
    assert finding["type"] == "after_hours_intrusion"
    assert finding["status"] == "UNIDENTIFIED"
    assert finding["identity"] is None
    assert finding["face_bbox"] is None
    assert finding["identity_verified"] is False
    assert finding["bbox"] == BODY["bbox"]
    assert detector.calls == 1


def test_sampling_skip_does_not_reuse_body_boxes_or_trigger_findings_with_new_faces():
    service, detector = monitor()
    first = service.process(frame(), [face()], "a", "Lab", zones=[zone()], timestamp=STAMP, now=0)
    assert first["sampled"]
    assert first["findings"] == []
    second = service.process(
        frame(),
        [face("UNAUTHORIZED", None, False)],
        "a",
        "Lab",
        zones=[zone()],
        timestamp=STAMP,
        now=0.1,
    )
    assert second["sampled"] is False
    assert second["human_boxes"] == second["findings"] == []
    third = service.process(
        frame(),
        [face("UNAUTHORIZED", None, False)],
        "a",
        "Lab",
        zones=[zone()],
        timestamp=STAMP,
        now=0.5,
    )
    assert len(third["findings"]) == 1
    assert detector.calls == 2


@pytest.mark.parametrize("denied", [face("UNAUTHORIZED", None, False), face(allowed=False)])
def test_restricted_zone_uses_person_footpoint_and_confirmed_denied_face(denied):
    service, _ = monitor()
    result = service.process(frame(), [denied], "a", "Lab", zones=[zone()], timestamp=STAMP)
    assert len(result["findings"]) == 1
    finding = result["findings"][0]
    assert finding["type"] == "restricted_zone"
    assert finding["zone_id"] == "rack"
    assert finding["status"] == "UNAUTHORIZED"
    assert finding["face_bbox"] == denied["bbox"]


@pytest.mark.parametrize(
    "observations", [[], [face()], [face("PENDING", None, False)], [face("PENDING", None, True)]]
)
def test_unidentified_authorized_or_pending_people_do_not_become_confirmed_zone_breaches(
    observations,
):
    service, _ = monitor()
    assert (
        service.process(frame(), observations, "a", "Lab", zones=[zone()], timestamp=STAMP)[
            "findings"
        ]
        == []
    )


def test_a_face_alone_inside_a_zone_is_never_treated_as_a_body_or_footpoint():
    service, _ = monitor(boxes=[])
    assert (
        service.process(
            frame(),
            [face("UNAUTHORIZED", None, False)],
            "a",
            "Lab",
            zones=[zone()],
            timestamp=STAMP,
        )["findings"]
        == []
    )


def test_body_outside_zone_or_face_below_upper_half_cannot_trigger_zone_breach():
    service, _ = monitor(boxes=[{"bbox": [100, 20, 220, 200]}])
    assert (
        service.process(
            frame(),
            [face("UNAUTHORIZED", None, False)],
            "a",
            "Lab",
            zones=[zone()],
            timestamp=STAMP,
        )["findings"]
        == []
    )
    service.reset()
    assert (
        service.process(
            frame(),
            [face("UNAUTHORIZED", None, False, [130, 250, 180, 290])],
            "a",
            "Lab",
            zones=[zone()],
            timestamp=STAMP,
        )["findings"]
        == []
    )


@pytest.mark.parametrize(
    "boxes,faces",
    [
        ([BODY], [face("UNAUTHORIZED", None, False), face(bbox=[160, 35, 200, 95])]),
        ([BODY, {"bbox": [110, 10, 230, 360]}], [face("UNAUTHORIZED", None, False)]),
    ],
)
def test_ambiguous_face_body_associations_do_not_authorize_a_zone_breach(boxes, faces):
    service, _ = monitor(boxes=boxes)
    assert (
        service.process(frame(), faces, "a", "Lab", zones=[zone()], timestamp=STAMP)["findings"]
        == []
    )


def test_incidents_have_bounded_camera_zone_cooldown_and_expire_without_extension(monkeypatch):
    service, _ = monitor(settings=FacilitySettings(armed=True))
    unknown = face("UNAUTHORIZED", None, False)
    result = service.process(frame(), [unknown], "a", "Lab", zones=[zone()], timestamp=STAMP, now=0)
    assert len(result["findings"]) == 2
    assert (
        service.process(frame(), [unknown], "a", "Lab", zones=[zone()], timestamp=STAMP, now=599)[
            "findings"
        ]
        == []
    )
    assert (
        len(
            service.process(
                frame(), [unknown], "a", "Lab", zones=[zone()], timestamp=STAMP, now=600
            )["findings"]
        )
        == 2
    )
    monkeypatch.setattr(service, "MAX_COOLDOWNS", 2)
    for i in range(5):
        service.process(frame(), [], str(i), "Lab", timestamp=STAMP, now=600)
    assert len(service._cooldowns) == 2


def test_configuration_or_camera_removal_during_detection_discards_in_flight_findings():
    started, finish = threading.Event(), threading.Event()

    class BlockingDetector:
        def detect(self, image):
            started.set()
            assert finish.wait(2)
            return [BODY]

    for change in ("disarm", "remove", "policy_reset"):
        started.clear()
        finish.clear()
        service = FacilityMonitor(FacilitySettings(armed=True), detector_factory=BlockingDetector)
        result = []
        worker = threading.Thread(
            target=lambda: result.append(service.process(frame(), [], "a", "Lab", timestamp=STAMP))
        )
        worker.start()
        assert started.wait(2)
        if change == "disarm":
            service.configure(FacilitySettings(armed=False))
        elif change == "policy_reset":
            service.reset(clear_cooldowns=False)
        else:
            service.forget_camera("a")
        # The state lock is never held across CPU model work.
        assert service.snapshot()["count"] == 0
        finish.set()
        worker.join(2)
        assert not worker.is_alive()
        assert result[0]["findings"] == result[0]["human_boxes"] == []


def test_detector_camera_cache_is_bounded(monkeypatch):
    service, _ = monitor(settings=FacilitySettings(armed=True))
    monkeypatch.setattr(service, "MAX_CAMERAS", 2)
    for i in range(5):
        service.process(frame(), [], str(i), "Lab", timestamp=STAMP)
    assert len(service._detectors) == 2


def test_policy_reset_clears_presence_but_preserves_incident_cooldown():
    service, _ = monitor(settings=FacilitySettings(armed=True))
    service.observe_faces("a", "Lab", [face()], timestamp=STAMP)
    assert service.process(frame(), [], "a", "Lab", timestamp=STAMP, now=0)["findings"]
    service.reset(clear_cooldowns=False)
    assert service.snapshot()["count"] == 0
    assert service.process(frame(), [], "a", "Lab", timestamp=STAMP, now=1)["findings"] == []
    assert service.process(frame(), [], "a", "Lab", timestamp=STAMP, now=600)["findings"]
    service.reset()
    assert service.process(frame(), [], "a", "Lab", timestamp=STAMP, now=601)["findings"]


def test_old_policy_token_cannot_claim_cooldown_when_processing_starts_after_policy_edit():
    service, detector = monitor(settings=FacilitySettings(armed=True))
    token = service.generation
    service.configure(FacilitySettings(armed=True, presence_timeout_seconds=5))
    assert service.generation != token
    stale = service.process(
        frame(), [], "a", "Lab", timestamp=STAMP, now=0, expected_generation=token
    )
    assert stale["findings"] == stale["human_boxes"] == []
    assert not stale["sampled"]
    assert not service._cooldowns
    assert detector.calls == 0
    fresh = service.process(
        frame(),
        [],
        "a",
        "Lab",
        timestamp=STAMP,
        now=0,
        expected_generation=service.generation,
    )
    assert fresh["findings"]


def test_reliable_face_body_association_retains_only_public_profile_fields():
    service, _ = monitor(settings=FacilitySettings(armed=True))
    observation = face()
    observation["profile"]["private_embedding"] = np.ones(512)
    finding = service.process(frame(), [observation], "a", "Lab", timestamp=STAMP)["findings"][0]
    assert finding["profile"] == {
        "student_id": "STU-1",
        "name": "Alex",
        "role": "Student",
        "lab_session": "Monday",
    }
    assert finding["identity_verified"] is False


def test_invalid_body_boxes_are_ignored_and_annotation_preserves_source_frame():
    service, _ = monitor(
        boxes=[{"bbox": [0, 0, float("nan"), 100]}, {"bbox": [50, 50, 20, 100]}, BODY]
    )
    image = frame()
    result = service.process(image, [], "a", "Lab", settings={"armed": True}, timestamp=STAMP)
    assert len(result["human_boxes"]) == 1
    annotated = service.annotate(image, [zone()], result["human_boxes"])
    assert not image.any()
    assert annotated.any()
    assert result["human_boxes"][0]["detection_score"] == 1.2


def test_hog_detector_uses_bundled_classifier_and_small_frames_skip_unsafe_window():
    detector = HOGPeopleDetector()
    assert detector.detect(np.zeros((64, 32, 3), np.uint8)) == []
    assert detector._hog.checkDetectorSize()


def test_invalid_clock_or_naive_timestamp_is_rejected():
    service, _ = monitor()
    with pytest.raises(ValueError, match="finite"):
        service.snapshot(now=float("nan"))
    with pytest.raises(ValueError, match="timezone"):
        service.observe_faces("a", "Lab", [], timestamp="2026-11-02T10:00:00")
