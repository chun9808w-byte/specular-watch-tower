"""Real pipeline -> worker -> SQLite -> HTTP checks with synthetic models only."""

import json
import time
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import chokepoint.dashboard_runtime as runtime
from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig
from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.models import FACE_TEMPLATE
from chokepoint.types import Detection


class Detector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def detect(self, image):
        return [Detection(np.array([16, 16, 128, 128], np.float32), 0.99, FACE_TEMPLATE + 16)]


class Recognizer:
    fingerprint = "integration:synthetic:model"

    def __init__(self):
        self.calls = 0
        self.vector = np.array([1, 0], np.float32)

    def embed(self, image, points):
        self.calls += 1
        return self.vector.copy()


class Frames:
    live = True
    is_alive = False

    def __init__(self, config):
        self.sequence = 0

    def __enter__(self):
        return self

    def read(self, stop):
        if self.sequence >= 12 or stop.is_set():
            return None
        self.sequence += 1
        return FramePacket(
            np.full((160, 160, 3), 127, np.uint8),
            self.sequence,
            0,
            datetime.now(UTC).isoformat(),
            time.perf_counter(),
        )

    def close(self, timeout=1):
        pass


def make_manager(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.quality.edge_margin_px = 0
    config.sessions.record_mode = "daily_and_sessions"
    config.detector.path = tmp_path / "detector.onnx"
    config.recognition.path = tmp_path / "recognizer.onnx"
    config.detector.path.write_bytes(b"synthetic injected model")
    config.recognition.path.write_bytes(b"synthetic injected model")
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.quality.min_blur_variance = 0
    config.quality.min_face_size = 32
    config.recognition.every_n_frames = 1
    config.supervision.delivery_mode = "dashboard"
    recognizer = Recognizer()
    monkeypatch.setattr(runtime, "_models", lambda *args: (Detector(), recognizer))
    monkeypatch.setattr(runtime, "FrameSource", Frames)
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.target_fps = 30
    manager.save_settings(settings)
    return manager, recognizer, config


def finished(manager):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if all(c["status"] == "ended" for c in manager.snapshot()["cameras"]):
            assert manager._decisions.flush(timeout=3)
            return
        time.sleep(0.01)
    raise AssertionError([c["status"] for c in manager.snapshot()["cameras"]])


def test_authorized_track_stops_embedding_and_records_one_daily_attendance(tmp_path, monkeypatch):
    manager, recognizer, _ = make_manager(tmp_path, monkeypatch)
    try:
        manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
        recognizer.calls = 0
        manager.add_camera(CameraInput(name="Door", source_type="webcam", source="0"))
        manager.start_all()
        finished(manager)
        camera = manager.snapshot()["cameras"][0]
        assert camera["frames"] == 12
        assert camera["faces"][0]["status"] == "AUTHORIZED"
        assert camera["faces"][0]["recognition_locked"]
        assert recognizer.calls == camera["recognition_calls"] == 3
        assert [row["identity"] for row in manager.attendance()] == ["Student A"]
        assert manager.alerts()["alerts"] == []
        assert "_decision_embeddings" not in json.dumps(manager.snapshot())
    finally:
        manager.close()


def test_unknown_five_clean_samples_create_one_cross_camera_review_alert(tmp_path, monkeypatch):
    manager, recognizer, _ = make_manager(tmp_path, monkeypatch)
    try:
        manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
        recognizer.vector = np.array([0, 1], np.float32)
        recognizer.calls = 0
        for index in range(2):
            camera = manager.add_camera(
                CameraInput(name=f"Door {index}", source_type="webcam", source=str(index))
            )
            manager.start_camera(camera["id"])
            manager._cameras[camera["id"]].thread.join(5)
        finished(manager)
        assert recognizer.calls == 24  # unknown tracks remain eligible to recover
        assert manager.attendance() == []
        alerts = manager.alerts()["alerts"]
        assert len(alerts) == 1
        assert alerts[0]["samples"] == 5
        assert alerts[0]["status"] == "UNAUTHORIZED"
        assert alerts[0]["delivery_status"] == "dashboard_only"
        assert alerts[0]["image_available"]
        assert not alerts[0]["acknowledged"]
    finally:
        manager.close()


def test_review_http_csv_privacy_acknowledgement_and_restart(tmp_path, monkeypatch):
    manager, _, config = make_manager(tmp_path, monkeypatch)
    now = datetime.now(UTC).isoformat()
    attendance_id, alert_id = uuid.uuid4().hex, uuid.uuid4().hex
    common = dict(
        time=now,
        camera_id="door",
        camera_name="Door",
        session_id="session",
        epoch=0,
        track_id=1,
        samples=5,
        model_fingerprint="synthetic",
        similarity=0.1,
    )
    assert manager._decisions.submit_authorized(
        {**common, "id": attendance_id, "identity": "=Student"}
    )
    assert manager._decisions.submit_unknown(
        {**common, "id": alert_id, "private_embedding": [1, 0]},
        np.array([0, 1]),
        np.full((100, 100, 3), 127, np.uint8),
        [-5, -5, 55, 55],
    )
    assert manager._decisions.flush(timeout=3)
    with TestClient(create_app(manager=manager), base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/attendance").json()["attendance"][0]["identity"] == "=Student"
        exported = client.get("/api/attendance.csv")
        assert exported.status_code == 200 and "'=Student" in exported.text
        assert "private_embedding" not in client.get("/api/alerts").text
        image = client.get(f"/api/alerts/{alert_id}/image.jpg")
        assert image.status_code == 200
        assert image.headers["cache-control"] == "no-store"
        enlarged = client.get(f"/api/alerts/{alert_id}/image.jpg?scale=2")
        assert enlarged.status_code == 200
        assert enlarged.headers["cache-control"] == "no-store"
        assert "enlarged.jpg" in enlarged.headers["content-disposition"]
        enlarged_shape = cv2.imdecode(
            np.frombuffer(enlarged.content, np.uint8), cv2.IMREAD_COLOR
        ).shape[:2]
        assert enlarged_shape == (200, 200)
        assert manager.alert_image(alert_id) == image.content
        assert client.get(f"/api/alerts/{alert_id}/image.jpg?scale=3").status_code == 422
        assert client.get(f"/api/alerts/{'0' * 32}/image.jpg?scale=2").status_code == 404
        assert cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (
            100,
            100,
        )
        assert (
            client.post(
                f"/api/alerts/{alert_id}/acknowledge",
                headers={"Origin": "https://untrusted.invalid"},
            ).status_code
            == 403
        )
        assert client.post(f"/api/alerts/{alert_id}/acknowledge").status_code == 200
        assert client.get("/api/alerts").json()["alerts"][0]["acknowledged"]
        assert client.get("/api/attendance?limit=1001").status_code == 422
        saved = client.get("/api/settings").json()
        invalid = json.loads(json.dumps(saved))
        invalid["app"]["supervision"]["webhook_url_env"] = "https://wrong-field.invalid"
        assert client.put("/api/settings?restart=true", json=invalid).status_code == 422
        assert client.get("/api/settings").json() == saved
    restored = runtime.CameraManager(config, tmp_path / "dashboard.json")
    try:
        assert len(restored.attendance()) == 1
        assert restored.alerts()["alerts"][0]["acknowledged"]
    finally:
        restored.close()


@pytest.mark.parametrize("unknown", [False, True])
def test_final_frame_queue_pressure_retries_after_eof(tmp_path, monkeypatch, unknown):
    manager, recognizer, _ = make_manager(tmp_path, monkeypatch)
    try:
        manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
        if unknown:
            recognizer.vector = np.array([0, 1], np.float32)

        class FinalFrameSource(Frames):
            def read(self, stop):
                if self.sequence >= (5 if unknown else 3):
                    return None
                return super().read(stop)

        monkeypatch.setattr(runtime, "FrameSource", FinalFrameSource)
        name = "submit_unknown" if unknown else "submit_authorized"
        original = getattr(manager._decisions, name)
        attempts = []

        def first_full(*args):
            attempts.append(args[0]["id"])
            return False if len(attempts) == 1 else original(*args)

        monkeypatch.setattr(manager._decisions, name, first_full)
        monkeypatch.setattr(manager._decisions, "submission_state", lambda event_id: "queue_full")
        camera = manager.add_camera(CameraInput(name="Door", source_type="webcam", source="0"))
        manager.start_camera(camera["id"])
        finished(manager)
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert manager._cameras[camera["id"]].pending_submissions == runtime.deque()
        assert len(manager.alerts()["alerts"] if unknown else manager.attendance()) == 1
    finally:
        manager.close()


def test_capture_stall_clears_authorized_lock_without_duplicate_daily_attendance(
    tmp_path, monkeypatch
):
    manager, recognizer, _ = make_manager(tmp_path, monkeypatch)
    try:
        manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
        recognizer.calls = 0
        camera = manager.add_camera(CameraInput(name="Door", source_type="webcam", source="0"))

        class StalledSource(Frames):
            def read(self, stop):
                if self.sequence == 4:
                    manager._cameras[camera["id"]].last_frame_monotonic -= 10
                return super().read(stop)

        monkeypatch.setattr(runtime, "FrameSource", StalledSource)
        original_session = manager._cameras[camera["id"]].session_id
        manager.start_camera(camera["id"])
        finished(manager)
        assert recognizer.calls == 4  # Three initial samples plus one strict session re-link.
        assert manager._cameras[camera["id"]].session_id != original_session
        assert len(manager.attendance()) == 1
    finally:
        manager.close()
