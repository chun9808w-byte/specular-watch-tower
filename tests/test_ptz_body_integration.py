"""PTZ API and body identity metadata integration without real cameras or models."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import chokepoint.dashboard_runtime as runtime
from chokepoint.config import AppConfig
from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraRecord


class FakePTZWorker:
    instances = []

    def __init__(self, config, **credentials):
        self.config = config
        self.home_position = credentials.pop("initial_home_position", None)
        self.at_home = credentials.pop("initial_at_home", True)
        self.scan_state = credentials.pop("initial_scan_state", None)
        self.auto_tracking = config.auto_tracking
        self.credentials = credentials
        self.calls = []
        self.closed = False
        self.instances.append(self)

    def snapshot(self):
        return {"enabled": True, "auto_tracking": self.auto_tracking,
                "at_home_position": self.at_home, "home_position": self.home_position,
                "scan_state": self.scan_state,
                "connected": False, "moving": False, "error": None, "presets": []}

    def submit_capture_home(self):
        self.calls.append(("capture_home",))
        return True

    def submit_move(self, pan, tilt, manual=False):
        self.calls.append(("move", pan, tilt, manual))
        return True

    def submit_home(self, manual=False):
        self.calls.append(("home", manual))
        return True

    def submit_probe(self):
        self.calls.append(("probe",))
        return True

    def set_auto_tracking(self, enabled):
        self.auto_tracking = enabled
        self.calls.append(("auto", enabled))

    def close(self):
        self.closed = True


@pytest.fixture
def ptz_api(tmp_path, monkeypatch):
    FakePTZWorker.instances = []
    monkeypatch.setattr(runtime, "TapoPTZWorker", FakePTZWorker)
    config = AppConfig(device="cpu")
    config.recognition.gallery = tmp_path / "gallery.npz"
    manager = runtime.CameraManager(config, tmp_path / "state.json")
    app = create_app(config, state_path=tmp_path / "state.json", manager=manager)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        yield client, manager


def add_camera(client, source="rtsp://localuser:localpass@camera.example:554/stream1"):
    response = client.post("/api/cameras", json={"name": "Door", "source_type": "rtsp", "source": source})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_movement_settings_apply_per_camera_and_invalid_values_do_not_change_them(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    options = {"enabled": True, "pan_step_degrees": 15, "tilt_step_degrees": 7,
               "deadzone_fraction": 0.3, "cooldown_seconds": 0.7,
               "settle_seconds": 0.5, "idle_home_seconds": 12}
    response = client.put(url, json=options)
    assert response.status_code == 200, response.text
    for key, value in options.items():
        assert response.json()["config"][key] == value
    assert client.post(url + "/command", json={"command": "right"}).status_code == 200
    assert ("move", 15, 0, True) in FakePTZWorker.instances[-1].calls
    for change in ({"deadzone_fraction": 0}, {"cooldown_seconds": 0.1},
                   {"pan_step_degrees": 46}, {"settle_seconds": 0.1}):
        assert client.put(url, json=change).status_code == 422
    assert client.get(url).json()["config"]["pan_step_degrees"] == 15
    persisted = json.loads(manager._state_path.read_text())
    assert persisted["cameras"][0]["ptz"]["deadzone_fraction"] == 0.3


def test_ptz_http_settings_and_manual_commands_use_fake_worker_and_hide_credentials(ptz_api):
    client, _ = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    response = client.get(url)
    assert response.status_code == 200
    assert response.json()["config"]["enabled"] is False
    assert response.json()["config"]["auto_tracking"] is False
    assert not FakePTZWorker.instances
    assert client.post(url + "/command", json={"command": "left"}).status_code == 400
    response = client.put(url, json={"enabled": True, "auto_tracking": True, "home_preset_id": "1"})
    assert response.status_code == 200, response.text
    assert response.json()["config"]["auto_tracking"] is True
    assert "localpass" not in response.text and "localuser" not in response.text
    worker = FakePTZWorker.instances[-1]
    assert worker.credentials == {"host": "camera.example", "username": "localuser", "password": "localpass"}
    for command in ("left", "right", "up", "down", "home", "probe"):
        result = client.post(url + "/command", json={"command": command})
        assert result.status_code == 200, result.text
        assert result.json()["accepted"] is True
        assert "localpass" not in result.text
    assert [call for call in worker.calls if call[0] != "auto"] == [
                            ("move", -10, 0, True), ("move", 10, 0, True),
                            ("move", 0, 5, True), ("move", 0, -5, True),
                            ("home", True), ("probe",)]
    assert client.post(url + "/command", json={"command": "unrelated"}).status_code == 422
    disabled = client.put(url, json={"enabled": False, "auto_tracking": False})
    assert disabled.status_code == 200, disabled.text
    assert worker.closed
    assert disabled.json()["config"]["enabled"] is False


def test_failed_ptz_enable_does_not_persist_bad_source_or_construct_worker(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client, "rtsp://camera.example/stream1")
    url = f"/api/cameras/{camera_id}/ptz"
    response = client.put(url, json={"enabled": True})
    assert response.status_code == 400
    assert not FakePTZWorker.instances
    assert manager._cameras[camera_id].record.ptz.enabled is False
    assert client.get(url).json()["config"]["enabled"] is False
    stored = json.loads(manager._state_path.read_text(encoding="utf-8"))
    assert stored["cameras"][0]["ptz"]["enabled"] is False


def test_movement_settings_and_disable_reenable_preserve_starting_position(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    assert client.put(url, json={"enabled": True}).status_code == 200
    original = FakePTZWorker.instances[-1]
    home = {"x": 15., "y": -8., "space": "native-position-space"}
    original.home_position = home
    original.at_home = False
    scan = {"scan_started": 123.0, "returning_home": True, "dwell_until": 0.0,
            "home_retry_at": 128.0, "manual_until": 0.0}
    original.scan_state = scan
    response = client.put(url, json={"pan_step_degrees": 15})
    assert response.status_code == 200, response.text
    replacement = FakePTZWorker.instances[-1]
    assert replacement is not original and original.closed
    assert replacement.home_position == home and not replacement.at_home
    assert replacement.scan_state == scan and replacement.scan_state is not scan
    assert client.put(url, json={"enabled": False, "auto_tracking": False}).status_code == 200
    assert client.put(url, json={"enabled": True}).status_code == 200
    assert FakePTZWorker.instances[-1].home_position == home
    assert not FakePTZWorker.instances[-1].at_home


def test_settings_replacement_does_not_restart_automatic_motion_on_stopped_camera(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    assert client.put(url, json={"enabled": True, "auto_tracking": True}).status_code == 200
    manager._cameras[camera_id].stop.set()
    response = client.put(url, json={"pan_step_degrees": 15})
    assert response.status_code == 200, response.text
    assert response.json()["config"]["auto_tracking"] is True
    assert response.json()["status"]["auto_tracking"] is False


def test_settings_do_not_replace_worker_during_automatic_excursion(ptz_api):
    client, _ = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    assert client.put(url, json={"enabled": True, "auto_tracking": True}).status_code == 200
    worker = FakePTZWorker.instances[-1]
    worker.at_home = False
    response = client.put(url, json={"pan_step_degrees": 15})
    assert response.status_code == 400, response.text
    assert not worker.closed and FakePTZWorker.instances[-1] is worker
    assert client.put(url, json={"auto_tracking": False}).status_code == 200
    assert client.put(url, json={"pan_step_degrees": 15}).status_code == 200
    assert worker.closed


def test_stop_cancels_automatic_commands_and_closed_manager_rejects_ptz(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    assert client.put(url, json={"enabled": True, "auto_tracking": True}).status_code == 200
    worker = FakePTZWorker.instances[-1]
    assert client.post(f"/api/cameras/{camera_id}/stop").status_code == 200
    assert ("auto", False) in worker.calls
    manager.close()
    assert client.get(url).status_code == 400


def test_ptz_status_exposes_model_tracking_and_manual_input_resets_it(ptz_api):
    client, manager = ptz_api
    camera_id = add_camera(client)
    url = f"/api/cameras/{camera_id}/ptz"
    assert client.put(url, json={"enabled": True, "auto_tracking": True}).status_code == 200
    camera = manager._cameras[camera_id]
    camera.ptz_tracking = {"mode": "follow_body", "target_track_id": 8}
    assert client.get(url).json()["status"]["tracking"]["mode"] == "follow_body"
    assert client.post(url + "/command", json={"command": "left"}).status_code == 200
    status = client.get(url).json()["status"]["tracking"]
    assert status == {"mode": "manual", "target_track_id": None}
    assert client.post(f"/api/cameras/{camera_id}/stop").status_code == 200
    assert client.get(url).json()["status"]["tracking"] == {}


def test_body_master_overlay_preserves_lock_without_duplicate_human_box():
    camera = SimpleNamespace(session_id="session", record=CameraRecord(name="test", source="rtsp://camera"))
    packet = SimpleNamespace(epoch=0, sequence=42, image=np.zeros((100, 100, 3), dtype=np.uint8))
    faces = [{"track_id": 1, "bbox": [5, 2, 50, 98], "status": "AUTHORIZED", "identity": "ID-1",
              "display_name": "Student", "tracking_kind": "body", "face_locked": True,
              "recognition_status": "RECOGNIZED", "recognition_locked": True,
              "face_visible": False, "face_bbox": None, "samples": 1}]
    metadata = runtime._overlay_metadata(camera, packet, {"faces": faces},
                                         {"human_boxes": [{"bbox": [5, 2, 50, 98]}]})
    assert metadata["faces"][0]["face_locked"] is True
    assert metadata["faces"][0]["recognition_status"] == "RECOGNIZED"
    assert metadata["faces"][0]["display_name"] == "Student"
    assert metadata["faces"][0]["face_bbox"] is None
    assert metadata["human_boxes"] == []


def test_locked_body_confirms_session_on_first_embedding_but_denied_or_pending_do_not():
    class Sessions:
        def __init__(self):
            self.confirmed, self.observed = [], []
        def confirm(self, identity, vector, namespace, **kwargs):
            self.confirmed.append((identity, vector, namespace, kwargs))
        def observe(self, identity, **kwargs):
            self.observed.append((identity, kwargs))
            return True

    sessions = Sessions()
    fake_manager = SimpleNamespace(_settings=SimpleNamespace(app=SimpleNamespace(sessions=SimpleNamespace(enabled=True))),
                                   _sessions=sessions, _session_namespace=lambda: "models")
    camera = SimpleNamespace(record=SimpleNamespace(id="cam", name="Door"), pipeline=None)
    vector = np.ones(512, dtype=np.float32)
    faces = [
        {"track_id": 1, "status": "AUTHORIZED", "identity": "student", "access_allowed": True,
         "face_locked": True, "samples": 1},
        {"track_id": 2, "status": "AUTHORIZED", "identity": "denied", "access_allowed": False,
         "face_locked": True, "samples": 1},
        {"track_id": 3, "status": "PENDING", "identity": "pending", "access_allowed": True,
         "face_locked": False, "samples": 1},
    ]
    runtime.CameraManager._observe_sessions(fake_manager, camera, faces, {1: vector, 2: vector, 3: vector}, 123.0)
    assert [entry[0] for entry in sessions.confirmed] == ["student"]
    assert [entry[0] for entry in sessions.observed] == ["student"]
    assert sessions.confirmed[0][1] is vector
