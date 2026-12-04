"""New registrations cannot overwrite another person's profile or face references."""

import json
import sqlite3
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import chokepoint.dashboard_runtime as runtime
from chokepoint.config import AppConfig
from chokepoint.dashboard import create_app
from chokepoint.identity import Gallery
from chokepoint.models import FACE_TEMPLATE
from chokepoint.registry import PersonInput
from chokepoint.types import Detection


class EnrollmentDetector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return [Detection(np.array([16, 16, 128, 128], np.float32), .99, FACE_TEMPLATE + 16)]


class EnrollmentRecognizer:
    fingerprint = "test:enrollment-persistence:512"

    def __init__(self):
        self.calls = 0

    def embed(self, image, keypoints):
        self.calls += 1
        vector = np.zeros(512, np.float32)
        vector[int(image[0, 0, 0]) // 64] = 1
        return vector


@pytest.fixture
def enrollment(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.body.enabled = config.body_reid.enabled = False
    config.supervision.delivery_mode = "dashboard"
    config.quality.min_blur_variance = 0
    config.detector.path = tmp_path / "synthetic-detector.onnx"
    config.recognition.path = tmp_path / "synthetic-recognizer.onnx"
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.detector.path.write_bytes(b"synthetic detector injected in tests")
    config.recognition.path.write_bytes(b"synthetic recognizer injected in tests")
    detector, recognizer = EnrollmentDetector(), EnrollmentRecognizer()
    monkeypatch.setattr(runtime, "_models", lambda *args, **kwargs: (detector, recognizer))
    managers = []

    def open_manager():
        manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
        managers.append(manager)
        return manager

    manager = open_manager()
    yield SimpleNamespace(
        manager=manager, config=config, detector=detector, recognizer=recognizer,
        reopen=open_manager, state_path=tmp_path / "dashboard.json",
    )
    for manager in managers:
        manager.close()


def profile(student_id="S100", name="Person One", **changes):
    return PersonInput(student_id=student_id, name=name, lab_session="LAB-A", **changes)


def images(level=64):
    return [np.full((160, 160, 3), level, np.uint8) for _ in range(3)]


def seed_two(enrollment):
    manager = enrollment.manager
    manager.enroll("S100", images(64), profile())
    manager.enroll("S200", images(192), profile("S200", "Person Two"))


def durable_snapshot(enrollment):
    path = enrollment.config.recognition.gallery
    with sqlite3.connect(enrollment.manager._registry._path) as connection:
        people = connection.execute("SELECT * FROM registry_people ORDER BY identity").fetchall()
        audit = connection.execute("SELECT * FROM registry_audit ORDER BY id").fetchall()
    return path.read_bytes(), path.stat().st_mtime_ns, people, audit


def assert_before_inference(enrollment, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid enrollment reached model initialization")

    monkeypatch.setattr(enrollment.manager, "_ensure_models", forbidden)


def test_distinct_registrations_preserve_profiles_and_vectors_after_reload(enrollment):
    seed_two(enrollment)
    before = durable_snapshot(enrollment)
    stored = Gallery.load(enrollment.config.recognition.gallery, EnrollmentRecognizer.fingerprint)
    assert stored.counts() == {"S100": 3, "S200": 3}
    assert stored.master_embedding("S100")[1] == pytest.approx(1)
    assert stored.master_embedding("S200")[3] == pytest.approx(1)

    enrollment.manager.close()
    restored = enrollment.reopen()
    people = {person["identity"]: person for person in restored.people()}
    assert set(people) == {"S100", "S200"}
    assert people["S100"]["name"] == "Person One"
    assert people["S200"]["name"] == "Person Two"
    assert all(person["samples"] == 3 and person["enrollment_ready"] for person in people.values())
    with restored._process_lock:
        restored._ensure_models()
    assert restored._gallery.counts() == {"S100": 3, "S200": 3}
    assert enrollment.config.recognition.gallery.read_bytes() == before[0]
    with pytest.raises(RuntimeError):
        restored.enroll("S100", images(128), profile(name="Someone Else"))
    assert durable_snapshot(enrollment) == before


def test_duplicate_registration_rejects_before_models_and_preserves_exact_data(
    enrollment, monkeypatch,
):
    seed_two(enrollment)
    before = durable_snapshot(enrollment)
    calls = enrollment.detector.calls, enrollment.recognizer.calls
    assert_before_inference(enrollment, monkeypatch)
    with pytest.raises(RuntimeError):
        enrollment.manager.enroll("S100", images(128), profile(name="Different Person"))
    assert durable_snapshot(enrollment) == before
    assert (enrollment.detector.calls, enrollment.recognizer.calls) == calls
    assert enrollment.manager._gallery.counts() == {"S100": 3, "S200": 3}


def test_explicit_reference_addition_changes_only_selected_identity(enrollment):
    seed_two(enrollment)
    manager = enrollment.manager
    second_vector = manager._gallery.embedding_sum("S200")
    second_person = manager._registry.get("S200")
    result = manager.enroll("S100", images(128), profile(), update_existing=True)
    assert result["accepted"] == 3 and result["total_samples"] == 6
    assert manager._gallery.counts() == {"S100": 6, "S200": 3}
    expected = np.zeros(512, np.float32)
    expected[1] = expected[2] = 3
    np.testing.assert_array_equal(manager._gallery.embedding_sum("S100"), expected)
    np.testing.assert_array_equal(manager._gallery.embedding_sum("S200"), second_vector)
    assert manager._registry.get("S200") == second_person
    first = manager._registry.get("S100")
    assert (first["name"], first["student_id"], first["samples"]) == ("Person One", "S100", 6)
    assert Gallery.load(
        enrollment.config.recognition.gallery, EnrollmentRecognizer.fingerprint,
    ).counts() == {"S100": 6, "S200": 3}


def test_explicit_addition_requires_registered_identity(enrollment, monkeypatch):
    seed_two(enrollment)
    before = durable_snapshot(enrollment)
    assert_before_inference(enrollment, monkeypatch)
    with pytest.raises(KeyError):
        enrollment.manager.enroll(
            "missing", images(), profile("missing", "Unknown Person"), update_existing=True,
        )
    assert durable_snapshot(enrollment) == before


@pytest.mark.parametrize("changes", [
    {"name": "Different Person"}, {"student_id": "S300"}, {"lab_session": "LAB-B"},
    {"role": "Lecturer"}, {"access_enabled": False},
])
def test_reference_addition_cannot_change_profile(enrollment, monkeypatch, changes):
    seed_two(enrollment)
    before = durable_snapshot(enrollment)
    posted = PersonInput.model_validate({**profile().model_dump(), **changes})
    assert_before_inference(enrollment, monkeypatch)
    with pytest.raises(ValueError, match="Edit details"):
        enrollment.manager.enroll("S100", images(), posted, update_existing=True)
    assert durable_snapshot(enrollment) == before


def test_distinct_internal_identity_cannot_reuse_registered_student_id(
    enrollment, monkeypatch,
):
    seed_two(enrollment)
    before = durable_snapshot(enrollment)
    assert_before_inference(enrollment, monkeypatch)
    with pytest.raises(RuntimeError):
        enrollment.manager.enroll("other-internal-key", images(), profile(name="Another Person"))
    assert durable_snapshot(enrollment) == before


def test_legacy_enrollment_without_profile_still_appends(enrollment):
    manager = enrollment.manager
    assert manager.enroll("Legacy", images())["total_samples"] == 3
    assert manager.enroll("Legacy", images(128))["total_samples"] == 6
    assert manager._gallery.counts() == {"Legacy": 6}


def multipart_images():
    ok, encoded = cv2.imencode(".jpg", images()[0])
    assert ok
    return [("files", (f"pose-{index}.jpg", encoded.tobytes(), "image/jpeg"))
            for index in range(3)]


def test_api_duplicate_is_409_and_explicit_reference_mode_appends(enrollment):
    manager = enrollment.manager
    app = create_app(state_path=enrollment.state_path, manager=manager)
    data = {"identity": "S100", "profile": profile().model_dump_json()}
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        response = client.post("/api/people/enroll", data=data, files=multipart_images())
        assert response.status_code == 200 and response.json()["accepted"] == 3
        before = durable_snapshot(enrollment)
        response = client.post("/api/people/enroll", data=data, files=multipart_images())
        assert response.status_code == 409, response.text
        assert durable_snapshot(enrollment) == before
        response = client.post(
            "/api/people/enroll", data={**data, "update_existing": "true"},
            files=multipart_images(),
        )
        assert response.status_code == 200 and response.json()["total_samples"] == 6
        response = client.post(
            "/api/people/enroll", data={
                **data, "profile": profile(name="Changed Person").model_dump_json(),
                "update_existing": "true",
            }, files=multipart_images(),
        )
        assert response.status_code == 400 and "Edit details" in response.json()["detail"]
        response = client.post(
            "/api/people/enroll", data={
                "identity": "missing", "profile": profile("missing").model_dump_json(),
                "update_existing": "true",
            }, files=multipart_images(),
        )
        assert response.status_code == 404


@pytest.mark.parametrize("with_profile,mode,expected_kwargs", [
    (True, None, {"update_existing": False}),
    (True, "false", {"update_existing": False}),
    (True, "true", {"update_existing": True}),
    (False, None, {}),
])
def test_api_form_passes_explicit_mode_only_for_profile_registration(
    tmp_path, with_profile, mode, expected_kwargs,
):
    class SpyManager:
        calls = []

        def enroll(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"accepted": 3, "skipped": 0, "total_samples": 3}

        def close(self):
            pass

    manager = SpyManager()
    app = create_app(state_path=tmp_path / "dashboard.json", manager=manager)
    data = {"identity": "S100"}
    if with_profile:
        data["profile"] = json.dumps(profile().model_dump())
    if mode is not None:
        data["update_existing"] = mode
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        response = client.post("/api/people/enroll", data=data, files=multipart_images())
    assert response.status_code == 200, response.text
    args, kwargs = manager.calls[0]
    assert len(args) == (3 if with_profile else 2)
    assert kwargs == expected_kwargs
    assert args[0] == "S100" and len(args[1]) == 3
