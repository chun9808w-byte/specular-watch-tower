"""HTTP integration checks without model downloads or camera access."""

import re
from copy import deepcopy

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from chokepoint.config import AppConfig  # noqa: E402
from chokepoint.dashboard import create_app  # noqa: E402
from chokepoint.dashboard_schema import CameraRecord, DashboardSettings  # noqa: E402


class FakeManager:
    """Exercise endpoint orchestration while keeping native inference out of tests."""

    def __init__(self):
        self.settings = DashboardSettings()
        self.cameras = {}
        self.calls = []
        self.closed = False
        self.enrollment = None
        self.failure = None

    def snapshot(self):
        return {"cameras": list(self.cameras.values()), "events": []}

    def get_settings(self):
        return self.settings.model_dump(mode="json")

    def is_capacity_only_change(self, settings):
        proposed, current = settings.model_dump(), self.settings.model_dump()
        new_cap = proposed["runtime"].pop("max_active_cameras")
        old_cap = current["runtime"].pop("max_active_cameras")
        return new_cap != old_cap and proposed == current

    def save_settings(self, settings):
        if self.is_capacity_only_change(settings):
            active = sum(
                c["status"] in {"running", "starting", "stopping"} for c in self.cameras.values()
            )
            if settings.runtime.max_active_cameras < active:
                raise ValueError("The new limit is below the active camera count")
        self.calls.append(("save_settings", settings.app.device))
        self.settings = settings.model_copy(deep=True)
        return self.get_settings()

    def add_camera(self, camera):
        if self.failure is not None:
            raise self.failure
        if len(self.cameras) >= 10:
            raise ValueError("At most 10 cameras can be registered")
        if not camera.source:
            raise ValueError("Camera source is required")
        record = CameraRecord(**camera.model_dump())
        self.cameras[record.id] = {**record.model_dump(mode="json"), "status": "stopped"}
        self.calls.append(("add_camera", record.id))
        return self.cameras[record.id]

    def update_camera(self, camera_id, camera):
        if camera_id not in self.cameras:
            raise KeyError(camera_id)
        self.cameras[camera_id].update(camera.model_dump(mode="json"))
        return self.cameras[camera_id]

    def delete_camera(self, camera_id):
        del self.cameras[camera_id]

    def start_camera(self, camera_id):
        self.calls.append(("start_camera", camera_id))
        self.cameras[camera_id]["status"] = "running"
        return self.cameras[camera_id]

    def stop_camera(self, camera_id):
        self.calls.append(("stop_camera", camera_id))
        self.cameras[camera_id]["status"] = "stopped"
        return self.cameras[camera_id]

    def start_all(self):
        return [self.start_camera(camera_id) for camera_id in self.cameras]

    def stop_all(self):
        self.calls.append(("stop_all",))
        for camera in self.cameras.values():
            camera["status"] = "stopped"

    def frame(self, camera_id):
        if camera_id not in self.cameras:
            raise KeyError(camera_id)
        return None

    def raw_frame(self, camera_id):
        return self.frame(camera_id)

    def people(self):
        return []

    def enroll(self, identity, images):
        self.enrollment = (identity, images)
        return {"identity": identity, "accepted": len(images), "skipped": 0}

    def delete_person(self, identity):
        self.calls.append(("delete_person", identity))

    def close(self):
        self.closed = True


@pytest.fixture
def api(tmp_path):
    manager = FakeManager()
    app = create_app(AppConfig(), state_path=tmp_path / "dashboard.json", manager=manager)
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as client:
        yield client, manager
    assert manager.closed


def camera_payload(index=0):
    return {"name": f"Camera {index}", "source_type": "webcam", "source": str(index)}


def add_camera(client, index=0):
    response = client.post("/api/cameras", json=camera_payload(index))
    assert response.status_code in (200, 201), response.text
    return response.json()


def test_explicit_device_query_is_validated_then_saved_through_runtime_override_api(
    api, monkeypatch
):
    client, manager = api
    calls = []
    original_save = manager.save_settings
    monkeypatch.setattr(
        manager, "validate_runtime_device", lambda device: calls.append(("validate", device)),
        raising=False,
    )

    def save(settings, *, device=None):
        calls.append(("save", device))
        settings = settings.model_copy(deep=True)
        settings.app.device = device
        return original_save(settings)

    monkeypatch.setattr(manager, "save_settings", save)
    response = client.put("/api/settings?device=cpu", json=manager.get_settings())
    assert response.status_code == 200, response.text
    assert response.json()["settings"]["app"]["device"] == "cpu"
    assert calls == [("validate", "cpu"), ("save", "cpu")]


def test_invalid_device_query_does_not_stop_cameras_even_with_restart(api, monkeypatch):
    client, manager = api
    camera = add_camera(client)
    client.post(f"/api/cameras/{camera['id']}/start")

    def unavailable(device):
        raise ValueError("TensorRT libraries are missing; run Run-TensorRT.cmd first.")

    monkeypatch.setattr(manager, "validate_runtime_device", unavailable, raising=False)
    before = list(manager.calls)
    response = client.put("/api/settings?device=tensorrt&restart=true", json=manager.get_settings())
    assert response.status_code == 400
    assert "Run-TensorRT.cmd" in response.json()["detail"]
    assert manager.calls == before
    assert manager.cameras[camera["id"]]["status"] == "running"


def test_camera_registration_limit_is_reported_without_starting_workers(api):
    client, manager = api
    for index in range(10):
        add_camera(client, index)
    response = client.post("/api/cameras", json=camera_payload(10))
    assert response.status_code == 400
    assert len(client.get("/api/state").json()["cameras"]) == 10
    assert all(camera["status"] == "stopped" for camera in manager.cameras.values())


@pytest.mark.parametrize(
    "source", ["https://192.0.2.10:8080", "http://192.0.2.10:8080/video", "rtsp://192.0.2.10/live"]
)
def test_ip_stream_selection_is_accepted_by_camera_endpoint(api, source):
    client, manager = api
    response = client.post(
        "/api/cameras",
        json={
            "name": "IP camera",
            "source_type": "ip_camera",
            "source": source,
        },
    )
    assert response.status_code == 201, response.text
    camera = response.json()
    assert camera["source_type"] == "ip_camera"
    assert manager.cameras[camera["id"]]["status"] == "stopped"


def test_real_registration_persists_ten_cameras_and_redacts_sources(tmp_path):
    # Registration is model-free, so use the production manager for its capacity
    # and persisted-state behavior rather than relying only on the test double.
    state_path = tmp_path / "dashboard.json"
    app = create_app(AppConfig(), state_path=state_path)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        for index in range(10):
            response = client.post(
                "/api/cameras",
                json={
                    "name": f"Camera {index}",
                    "source_type": "rtsp",
                    "source": f"rtsp://private_user:private_password@camera{index}.internal/live",
                },
            )
            assert response.status_code == 201
            assert response.json()["source"] == ""
            assert "private_password" not in response.text
        assert client.post("/api/cameras", json=camera_payload(10)).status_code == 400
        state = client.get("/api/state")
        assert state.status_code == 200
        assert len(state.json()["cameras"]) == 10
        assert "private_password" not in state.text
        export = client.get("/api/config/export")
        assert export.status_code == 200
        assert "private_password" not in export.text
    assert state_path.is_file()
    # Restarting the app restores registrations but never starts a worker.
    restored = create_app(AppConfig(), state_path=state_path)
    with TestClient(restored, base_url="http://127.0.0.1:8765") as client:
        cameras = client.get("/api/state").json()["cameras"]
        assert len(cameras) == 10
        assert all(camera["status"] == "stopped" for camera in cameras)


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "", "source_type": "webcam", "source": "0"},
        {"name": "Invalid", "source_type": "webcam", "source": "-1"},
        {"name": "Invalid", "source_type": "rtsp", "source": "https://example.test/live"},
        {"name": "Invalid", "source_type": "video", "source": "rtsp://example.test/live"},
        {"name": "Invalid", "source_type": "webcam", "source": "0", "unexpected": True},
    ],
)
def test_camera_validation_returns_422(api, payload):
    client, manager = api
    assert client.post("/api/cameras", json=payload).status_code == 422
    assert not manager.cameras


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://untrusted.example"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Origin": "https://127.0.0.1:8765"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Origin": "null"},
    ],
)
def test_cross_origin_writes_are_rejected_before_manager_changes(api, headers):
    client, manager = api
    response = client.post("/api/cameras", json=camera_payload(), headers=headers)
    assert response.status_code == 403
    assert not manager.calls


def test_same_origin_write_is_accepted_and_external_host_is_rejected(api):
    client, _ = api
    response = client.post(
        "/api/cameras",
        json=camera_payload(),
        headers={"Origin": "http://127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code in (200, 201)
    assert client.get("/api/state", headers={"Host": "untrusted.example"}).status_code == 400


def test_no_preview_returns_404_for_registered_or_unknown_camera(api):
    client, _ = api
    camera = add_camera(client)
    for camera_id in (camera["id"], "missing"):
        for name in ("frame.jpg", "snapshot.jpg"):
            response = client.get(f"/api/cameras/{camera_id}/{name}")
            assert response.status_code == 404


def test_stop_all_preserves_backend_partial_failure_report(api):
    client, manager = api
    manager.stop_all = lambda: {
        "stopped": ["first"],
        "errors": [{"camera_id": "second", "message": "Still stopping"}],
    }
    result = client.post("/api/cameras/stop-all")
    assert result.status_code == 200
    assert result.json()["errors"][0]["camera_id"] == "second"


def test_bad_uploads_do_not_reach_enrollment_manager(api):
    client, manager = api
    response = client.post(
        "/api/people/enroll",
        data={"identity": "student_001"},
        files={"files": ("broken.jpg", b"this is not an image", "image/jpeg")},
    )
    assert response.status_code == 400
    assert manager.enrollment is None


def test_valid_upload_is_decoded_for_enrollment(api):
    client, manager = api
    ok, encoded = cv2.imencode(".png", np.zeros((112, 112, 3), np.uint8))
    assert ok
    response = client.post(
        "/api/people/enroll",
        data={"identity": "student_001"},
        files={"files": ("face.png", encoded.tobytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    identity, images = manager.enrollment
    assert identity == "student_001"
    assert len(images) == 1
    assert images[0].shape == (112, 112, 3)


def test_settings_restart_stops_before_save_and_only_restarts_active_cameras(api):
    client, manager = api
    running, stopped, starting = [add_camera(client, index) for index in range(3)]
    manager.cameras[running["id"]]["status"] = "running"
    manager.cameras[starting["id"]]["status"] = "starting"
    manager.calls.clear()
    settings = deepcopy(client.get("/api/settings").json())
    settings["app"]["device"] = "cpu"
    response = client.put("/api/settings?restart=true", json=settings)
    assert response.status_code == 200, response.text
    assert manager.calls[:2] == [("stop_all",), ("save_settings", "cpu")]
    assert {call[1] for call in manager.calls if call[0] == "start_camera"} == {
        running["id"],
        starting["id"],
    }
    assert manager.cameras[stopped["id"]]["status"] == "stopped"


def test_invalid_settings_leave_workers_and_settings_unchanged(api):
    client, manager = api
    settings = client.get("/api/settings").json()
    settings["runtime"]["max_active_cameras"] = 11
    assert client.put("/api/settings?restart=true", json=settings).status_code == 422
    assert not manager.calls
    assert manager.settings.runtime.max_active_cameras == 1


@pytest.mark.parametrize("restart", ["false", "true"])
def test_capacity_only_update_never_stops_or_restarts_active_cameras(api, restart):
    client, manager = api
    manager.settings.runtime.max_active_cameras = 4
    camera = add_camera(client)
    manager.cameras[camera["id"]]["status"] = "running"
    manager.calls.clear()
    settings = client.get("/api/settings").json()
    settings["runtime"]["max_active_cameras"] = 10
    response = client.put(f"/api/settings?restart={restart}", json=settings)
    assert response.status_code == 200, response.text
    assert response.json()["restarted"] == response.json()["errors"] == []
    assert manager.calls == [("save_settings", "cpu")]
    assert manager.cameras[camera["id"]]["status"] == "running"
    assert manager.settings.runtime.max_active_cameras == 10


def test_capacity_below_active_count_is_rejected_without_stopping_cameras(api):
    client, manager = api
    manager.settings.runtime.max_active_cameras = 4
    for index in range(3):
        camera = add_camera(client, index)
        manager.cameras[camera["id"]]["status"] = "running"
    manager.calls.clear()
    settings = client.get("/api/settings").json()
    settings["runtime"]["max_active_cameras"] = 2
    assert client.put("/api/settings?restart=true", json=settings).status_code == 400
    assert manager.calls == []
    assert manager.settings.runtime.max_active_cameras == 4
    assert all(camera["status"] == "running" for camera in manager.cameras.values())


@pytest.mark.parametrize("mixed_change", [False, True])
def test_capacity_exception_does_not_allow_unchanged_or_mixed_active_settings(api, mixed_change):
    client, manager = api
    camera = add_camera(client)
    manager.cameras[camera["id"]]["status"] = "running"
    manager.calls.clear()
    settings = client.get("/api/settings").json()
    if mixed_change:
        settings["runtime"]["max_active_cameras"] = 9
        settings["runtime"]["target_fps"] = 5
    assert client.put("/api/settings", json=settings).status_code == 409
    assert manager.calls == []


def test_active_camera_settings_require_explicit_restart(api):
    client, manager = api
    camera = add_camera(client)
    manager.cameras[camera["id"]]["status"] = "running"
    manager.calls.clear()
    settings = client.get("/api/settings").json()
    settings["runtime"]["target_fps"] = 5
    assert client.put("/api/settings", json=settings).status_code == 409
    assert not manager.calls
    assert manager.cameras[camera["id"]]["status"] == "running"
    assert manager.settings.runtime.target_fps == 20


def test_validation_and_runtime_errors_do_not_echo_rtsp_credentials(api):
    client, manager = api
    secret = "rtsp://private_user:private_password@camera.internal/live"
    response = client.post(
        "/api/cameras", json={"name": "", "source_type": "rtsp", "source": secret}
    )
    assert response.status_code == 422
    assert "private_password" not in response.text
    manager.failure = RuntimeError(f"Cannot open {secret}")
    response = client.post("/api/cameras", json=camera_payload())
    assert response.status_code == 409
    assert "private_password" not in response.text
    manager.failure = ValueError(f"Invalid camera source {secret}")
    response = client.post("/api/cameras", json=camera_payload())
    assert response.status_code == 400
    assert "private_password" not in response.text
    manager.failure = Exception(f"Unexpected backend failure at {secret}")
    response = client.post("/api/cameras", json=camera_payload())
    assert response.status_code == 500
    assert "private_password" not in response.text


def test_static_dashboard_assets_are_local_and_served(api):
    client, _ = api
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    references = re.findall(r'(?:src|href)=["\']([^"\']+)["\']', response.text)
    assert not any(reference.startswith(("http://", "https://", "//")) for reference in references)
    assert "/assets/app.js" in references
    assert "/assets/styles.css" in references
    for path in ("/assets/app.js", "/assets/styles.css"):
        asset = client.get(path)
        assert asset.status_code == 200
        assert asset.content
