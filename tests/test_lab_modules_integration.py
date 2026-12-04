"""Registration, access policy, facility settings and incident HTTP integration.

All camera frames and 512-D embeddings are synthetic; no real models or cameras
are opened and all records are created beneath pytest's temporary directory.
"""

import io
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import chokepoint.dashboard_runtime as runtime
from chokepoint.config import AppConfig
from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraInput
from chokepoint.facility import CameraZone, FacilitySettings
from chokepoint.models import FACE_TEMPLATE
from chokepoint.pipeline import Pipeline
from chokepoint.quality import QualityGate
from chokepoint.registry import PersonInput, PersonUpdate
from chokepoint.types import Detection


class Detector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def detect(self, frame):
        if not frame.any():
            return []
        return [Detection(np.array([16, 16, 128, 128], np.float32), 0.99, FACE_TEMPLATE + 16)]


class Recognizer:
    fingerprint = "synthetic:arcface:512"

    def __init__(self):
        self.calls = 0

    def embed(self, frame, points):
        self.calls += 1
        vector = np.zeros(512, np.float32)
        vector[0] = 1
        return vector


@pytest.fixture
def lab(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.quality.edge_margin_px = 0
    config.sessions.record_mode = "daily_and_sessions"
    config.detector.path = tmp_path / "synthetic-detector.onnx"
    config.recognition.path = tmp_path / "synthetic-arcface.onnx"
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.detector.path.write_bytes(b"fake model: detector injected")
    config.recognition.path.write_bytes(b"fake model: recognizer injected")
    config.quality.min_blur_variance = 0
    config.quality.min_face_size = 32
    config.supervision.delivery_mode = "dashboard"
    recognizer = Recognizer()
    monkeypatch.setattr(runtime, "_models", lambda *args: (Detector(), recognizer))
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    yield manager, config, recognizer
    manager.close()


def profile(**changes):
    return PersonInput(
        **dict(
            student_id="S100", name="Student One", role="Student", lab_session="LAB-A", **changes
        )
    )


def frame():
    return np.full((160, 160, 3), 127, np.uint8)


def jpeg():
    ok, encoded = cv2.imencode(".jpg", frame())
    assert ok
    return encoded.tobytes()


def incident(key=None, **changes):
    return {
        "id": key or uuid.uuid4().hex,
        "camera_id": "camera",
        "camera_name": "Lab",
        "camera_location": "North",
        "session_id": "stream",
        "epoch": 0,
        "track_id": 1,
        "time": datetime.now(UTC).isoformat(),
        "samples": 0,
        "similarity": None,
        "model_fingerprint": "synthetic",
        **changes,
    }


def test_webcam_reference_photos_use_lower_blur_cutoff_than_live_recognition(lab):
    manager, config, _ = lab
    manager._settings.app.quality.min_blur_variance = 40
    gray = (127 + np.indices((160, 160)).sum(axis=0) % 2).astype(np.uint8)
    soft = np.repeat(gray[:, :, None], 3, axis=2)
    detection = Detector().detect(soft)[0]
    live_gate = QualityGate(**manager._settings.app.quality.model_dump(exclude={"edge_margin_px"}))
    quality = live_gate.evaluate(soft, detection)
    assert 10 <= quality.metrics["blur_variance"] < 40
    assert quality.reasons == ("blurred_face",)
    result = manager.enroll("S100", [soft, soft.copy(), soft.copy()], profile())
    assert result["accepted"] == result["total_samples"] == 3
    assert result["skipped"] == 0 and result["rejections"] == []
    assert config.recognition.gallery.is_file()
    assert manager.people()[0]["enrollment_ready"]
    assert manager._settings.app.quality.min_blur_variance == 40
    assert not live_gate.evaluate(soft, detection).accepted
    rejected = manager.enroll(
        "S100", [frame(), frame(), frame()], profile(), update_existing=True
    )
    assert rejected["accepted"] == 0 and rejected["total_samples"] == 3
    assert all("blurred_face" in reason for reason in rejected["rejections"][:3])


def test_enrollment_blur_cutoff_honors_an_explicit_lower_setting():
    assert QualityGate.for_enrollment(min_blur_variance=0).min_blur_variance == 0


def test_multi_pose_enrollment_requires_three_clean_frames_and_sql_master_is_private(lab):
    manager, config, _ = lab
    with pytest.raises(ValueError):
        manager.enroll("S100", [frame(), frame()], profile())
    rejected = manager.enroll(
        "S100", [frame(), frame(), np.zeros((160, 160, 3), np.uint8)], profile()
    )
    assert rejected["accepted"] == 0 and manager.people() == []
    assert not config.recognition.gallery.exists()
    accepted = manager.enroll("S100", [frame(), frame(), frame()], profile())
    assert accepted["accepted"] == 3 and accepted["total_samples"] == 3
    people = manager.people()
    assert people[0]["student_id"] == "S100" and people[0]["name"] == "Student One"
    assert people[0]["role"] == "Student" and people[0]["lab_session"] == "LAB-A"
    assert people[0]["enrollment_ready"] and people[0]["embedding_dimension"] == 512
    assert "master_embedding" not in json.dumps(people) and "embedding_sum" not in json.dumps(
        people
    )
    with sqlite3.connect(manager._registry._path) as connection:
        blob, total, count = connection.execute(
            "SELECT master_embedding,embedding_sum,samples FROM registry_people "
            "WHERE identity='S100'"
        ).fetchone()
    vector = np.frombuffer(blob, dtype="<f4")
    assert vector.shape == (512,) and np.linalg.norm(vector) == pytest.approx(1)
    assert np.frombuffer(total, dtype="<f4")[0] == pytest.approx(3)
    assert count == 3
    restored = runtime.CameraManager(config, manager._state_path)
    try:
        assert restored.people()[0]["name"] == "Student One"
        assert restored.people()[0]["samples"] == 3
    finally:
        restored.close()


def test_registration_api_supports_profile_crud_and_multipart_pose_enrollment(lab):
    manager, _, _ = lab
    with TestClient(create_app(manager=manager), base_url="http://127.0.0.1:8765") as client:
        response = client.post("/api/people", json=profile().model_dump())
        assert response.status_code == 201
        assert client.get("/api/people").json()["people"][0]["samples"] == 0
        updated = client.put("/api/people/S100", json={"name": "Teaching Assistant", "role": "TA"})
        assert updated.status_code == 200 and updated.json()["role"] == "TA"
        assert client.put("/api/people/S100", json={"role": "Admin"}).status_code == 422
        files = [("files", (f"pose-{i}.jpg", io.BytesIO(jpeg()), "image/jpeg")) for i in range(3)]
        result = client.post(
            "/api/people/enroll",
            data={
                "identity": "S100", "update_existing": "true",
                "profile": json.dumps({field: updated.json()[field] for field in PersonInput.model_fields}),
            },
            files=files,
        )
        assert result.status_code == 200 and result.json()["accepted"] == 3
        assert client.get("/api/people").json()["people"][0]["name"] == "Teaching Assistant"
        assert client.put("/api/classes/LAB-A?enabled=false").status_code == 200
        assert client.get("/api/classes").json()["classes"][0]["access_enabled"] is False
        assert client.get("/api/registration-audit").json()["audit"]
        assert client.delete("/api/people/S100").status_code == 200
        assert client.get("/api/people").json()["people"] == []


def test_revocation_overrides_locked_identity_without_rerunning_embeddings_or_attendance(lab):
    manager, config, recognizer = lab
    manager.enroll("S100", [frame(), frame(), frame()], profile())
    pipeline = Pipeline(config, Detector(), recognizer, manager._gallery)
    for index in range(1, 4):
        result = pipeline.process(frame(), index)
    verified = result["faces"][0]
    assert verified["status"] == "AUTHORIZED" and verified["recognition_locked"]
    before = recognizer.calls
    manager.set_class_access("LAB-A", False)
    result = pipeline.process(frame(), 4)
    assert recognizer.calls == before
    manager._apply_access(result["faces"])
    denied = result["faces"][0]
    assert denied["status"] == "UNAUTHORIZED" and denied["event_type"] == "access_denied"
    assert denied["identity"] == "S100" and not denied["access_allowed"]
    camera = manager.add_camera(CameraInput(name="Lab", source_type="webcam", source="0"))
    internal = manager._cameras[camera["id"]]
    data = incident(
        event_type="access_denied",
        status="UNAUTHORIZED",
        identity="S100",
        profile=denied["profile"],
    )
    manager._submit_decisions(internal, [(data, None, frame(), denied["bbox"])])
    assert manager._decisions.flush()
    assert manager.attendance() == []
    assert manager.alerts()["alerts"][0]["event_type"] == "access_denied"
    manager.set_class_access("LAB-A", True)
    manager.update_person("S100", PersonUpdate(access_enabled=False))
    next_faces = pipeline.process(frame(), 5)["faces"]
    manager._apply_access(next_faces)
    assert next_faces[0]["status"] == "UNAUTHORIZED"
    manager.update_person("S100", PersonUpdate(access_enabled=True))
    permitted = pipeline.process(frame(), 6)["faces"]
    manager._apply_access(permitted)
    assert permitted[0]["status"] == "AUTHORIZED" and permitted[0]["access_allowed"]
    assert recognizer.calls == before


def test_facility_and_polygon_settings_are_hot_validated_and_persisted(lab):
    manager, config, recognizer = lab
    manager.enroll("S100", [frame(), frame(), frame()], profile())
    model_before = manager._recognizer
    camera = manager.add_camera(CameraInput(name="Lab", source_type="webcam", source="0"))
    zone = CameraZone(
        id="rack", name="Server rack", polygon=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    )
    with TestClient(create_app(manager=manager), base_url="http://127.0.0.1:8765") as client:
        options = FacilitySettings(armed=True, presence_timeout_seconds=45).model_dump()
        assert client.put("/api/facility", json=options).status_code == 200
        assert manager._recognizer is model_before and manager._recognizer is recognizer
        response = client.put(
            f"/api/cameras/{camera['id']}/zones", json=[zone.model_dump(mode="json")]
        )
        assert (
            response.status_code == 200 and response.json()["restricted_zones"][0]["id"] == "rack"
        )
        bad = {
            **zone.model_dump(mode="json"),
            "polygon": [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9], [0.9, 0.1]],
        }
        assert client.put(f"/api/cameras/{camera['id']}/zones", json=[bad]).status_code == 422
        assert (
            client.put(
                "/api/facility", json={**options, "human_detection_enabled": False}
            ).status_code
            == 400
        )
        assert client.get("/api/settings").json()["facility"]["armed"]
    restored = runtime.CameraManager(config, manager._state_path)
    try:
        assert restored.get_settings()["facility"]["presence_timeout_seconds"] == 45
        assert restored.snapshot()["cameras"][0]["restricted_zones"][0]["name"] == "Server rack"
    finally:
        restored.close()


def test_incident_http_named_images_are_no_store_and_body_only_stays_unidentified(lab):
    manager, _, _ = lab
    unknown_id, armed_id = uuid.uuid4().hex, uuid.uuid4().hex
    assert manager._decisions.submit_unknown(
        incident(unknown_id), np.r_[1.0, np.zeros(511)], frame(), [16, 16, 128, 128]
    )
    assert manager._decisions.submit_security(
        incident(
            armed_id,
            event_type="after_hours_intrusion",
            status="UNIDENTIFIED",
            reason="Human detected while armed",
        ),
        frame(),
    )
    assert manager._decisions.flush()
    with TestClient(create_app(manager=manager), base_url="http://127.0.0.1:8765") as client:
        armed = next(
            row for row in client.get("/api/alerts").json()["alerts"] if row["id"] == armed_id
        )
        assert armed["status"] == "UNIDENTIFIED" and armed["identity"] is None
        assert armed["type"] == "after_hours_intrusion"
        for kind in ("face", "frame", "person_context"):
            image = client.get(f"/api/alerts/{unknown_id}/image.jpg?kind={kind}")
            assert image.status_code == 200 and image.headers["cache-control"] == "no-store"
            assert (
                cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR) is not None
            )
        assert client.get(f"/api/alerts/{armed_id}/image.jpg?kind=face").status_code == 404
        assert client.get(f"/api/alerts/{armed_id}/image.jpg?kind=frame").status_code == 200
        assert client.get(f"/api/alerts/{unknown_id}/image.jpg?kind=raw").status_code == 422
        searched = client.get("/api/alerts?q=Human&event_type=after_hours_intrusion").json()[
            "alerts"
        ]
        assert [row["id"] for row in searched] == [armed_id]


def test_failed_sql_registration_restores_existing_gallery_and_publishes_no_profile(
    lab, monkeypatch
):
    manager, config, _ = lab
    manager.enroll("S100", [frame(), frame(), frame()], profile())
    original_counts = manager._gallery.counts()
    original_public = manager.people()

    def fail_sql(*args, **kwargs):
        raise sqlite3.OperationalError("simulated unavailable storage")

    monkeypatch.setattr(manager._registry, "record_enrollment", fail_sql)
    next_profile = PersonInput(student_id="S200", name="Student Two", role="Lecturer")
    with pytest.raises(sqlite3.OperationalError):
        manager.enroll("S200", [frame(), frame(), frame()], next_profile)
    from chokepoint.identity import Gallery

    saved = Gallery.load(config.recognition.gallery, manager._recognizer.fingerprint)
    assert saved.counts() == original_counts == {"S100": 3}
    assert manager._gallery.counts() == original_counts
    assert manager.people() == original_public
    assert manager._registry.get("S200") is None
