"""Named camera indices remain aligned with capture and never expose URL secrets."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from chokepoint import camera_devices
from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraRecord


def test_windows_names_keep_directshow_order_and_duplicate_devices(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return SimpleNamespace(stdout=json.dumps(["Z Camera", "A Camera", "A Camera"]))

    monkeypatch.setattr(camera_devices.subprocess, "run", run)
    devices = camera_devices._windows_devices()
    assert [(item["source"], item["name"]) for item in devices] == [
        ("0", "Z Camera"), ("1", "A Camera"), ("2", "A Camera"),
    ]
    assert all(item["backend"] == "dshow" for item in devices)
    assert calls[0][1]["timeout"] == 4 and calls[0][1]["check"]
    assert "860BB310-5D01-11D0-BD3B-00A0C911CE86" in calls[0][0][-1]


def test_linux_device_indices_are_not_renumbered(tmp_path, monkeypatch):
    for index, name in [(7, "USB Camera"), (2, "Built-in Camera")]:
        entry = tmp_path / f"video{index}"
        entry.mkdir()
        (entry / "name").write_text(name, encoding="utf-8")
    monkeypatch.setattr(camera_devices, "_SYS_VIDEO", tmp_path)
    devices = camera_devices._linux_devices()
    assert [(item["source"], item["name"]) for item in devices] == [
        ("2", "Built-in Camera"), ("7", "USB Camera"),
    ]


def test_enumeration_is_cached_defensive_and_refreshable(monkeypatch):
    calls = []
    monkeypatch.setattr(camera_devices.sys, "platform", "win32")
    monkeypatch.setattr(camera_devices, "_cache", None)

    def enumerate_devices():
        calls.append(True)
        return [{"index": 0, "source": "0", "name": "Webcam", "backend": "dshow"}]

    monkeypatch.setattr(camera_devices, "_windows_devices", enumerate_devices)
    first = camera_devices.get_camera_devices()
    first[0]["name"] = "mutated"
    for _ in range(30):
        assert camera_devices.get_camera_devices()[0]["name"] == "Webcam"
    assert len(calls) == 1
    camera_devices.get_camera_devices(refresh=True)
    assert len(calls) == 2


def test_device_failure_uses_safe_fallback_without_hardware_probing(monkeypatch):
    monkeypatch.setattr(camera_devices.sys, "platform", "win32")
    monkeypatch.setattr(camera_devices, "_cache", None)

    def timeout():
        raise subprocess.TimeoutExpired("enumeration", 4)

    monkeypatch.setattr(camera_devices, "_windows_devices", timeout)
    assert camera_devices.get_camera_devices() == []
    record = CameraRecord(name="Front", source_type="webcam", source="5")
    assert camera_devices.camera_source_name(record) == "Local camera 5"


def test_local_source_label_uses_os_name(monkeypatch):
    monkeypatch.setattr(camera_devices, "get_camera_devices", lambda: [
        {"source": "3", "name": "USB Video Device"},
    ])
    record = CameraRecord(name="Front", source_type="webcam", source="3")
    assert camera_devices.camera_source_name(record) == "USB Video Device"


@pytest.mark.parametrize("source,expected", [
    ("rtsp://alice:password@192.168.1.9:554/live?token=secret#key", "192.168.1.9:554/live"),
    ("http://alice:password@[::1]:8080/video?secret=yes", "[::1]:8080/video"),
    ("https://camera.example/stream/main?password=hidden", "camera.example/stream/main"),
])
def test_network_labels_remove_credentials_query_and_fragment(source, expected):
    record = CameraRecord(name="Front", source_type="ip_camera", source=source)
    assert camera_devices.camera_source_name(record) == expected
    assert camera_devices.camera_source_name(record, "http://user:pass@host/video?key=no") == (
        "host/video"
    )


def test_video_labels_hide_full_filesystem_path():
    record = CameraRecord(name="Clip", source_type="video", source="C:/Private/entrance.mp4")
    assert camera_devices.camera_source_name(record) == "entrance.mp4"


def test_camera_device_endpoint_returns_named_choices_and_refresh_flag(monkeypatch):
    calls = []

    def devices(refresh=False):
        calls.append(refresh)
        return [{"index": 2, "source": "2", "name": "USB Camera", "backend": "dshow"}]

    monkeypatch.setattr("chokepoint.dashboard.get_camera_devices", devices)
    manager = SimpleNamespace(close=lambda: None)
    with TestClient(create_app(manager=manager)) as client:
        response = client.get("/api/camera-devices?refresh=true")
    assert response.status_code == 200
    assert response.json()["devices"][0]["name"] == "USB Camera"
    assert calls == [True]
