"""Recorded-video uploads use managed storage without native model inference."""

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraRecord
from chokepoint import video_uploads


class UploadManager:
    def __init__(self):
        self.cameras = {}
        self.failure = None
        self.last_input = None

    def add_camera(self, camera):
        if self.failure:
            raise self.failure
        self.last_input = camera
        record = CameraRecord(**camera.model_dump()).model_dump(mode="json")
        self.cameras[record["id"]] = record
        return record

    def update_camera(self, camera_id, camera):
        if self.failure:
            raise self.failure
        if camera_id not in self.cameras:
            raise KeyError(camera_id)
        self.last_input = camera
        record = CameraRecord(id=camera_id, **camera.model_dump()).model_dump(mode="json")
        self.cameras[camera_id] = record
        return record

    def close(self):
        pass


@pytest.fixture
def api(tmp_path):
    manager = UploadManager()
    app = create_app(state_path=tmp_path / "dashboard.json", manager=manager)
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as client:
        yield client, manager, tmp_path / "uploads" / "videos"


@pytest.fixture
def recorded_video(tmp_path):
    path = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened(), "The test environment must support the MJPEG AVI encoder"
    try:
        for level in (40, 90, 150):
            writer.write(np.full((48, 64, 3), level, np.uint8))
    finally:
        writer.release()
    return path.read_bytes()


def upload(client, payload, *, filename="lecture.avi", data=None, headers=None):
    return client.post(
        "/api/cameras/upload-video",
        data={"name": "Lecture recording", **(data or {})},
        files={"file": (filename, payload, "video/x-msvideo")},
        headers=headers,
    )


def test_upload_registers_video_and_preserves_metadata(api, recorded_video):
    client, manager, root = api
    polygon = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    zones = [{"id": "desk", "name": "Desk", "polygon": polygon}]
    response = upload(client, recorded_video, data={
        "location": "Lab A", "enabled": "false", "roi": json.dumps(polygon),
        "restricted_zones": json.dumps(zones),
    })
    assert response.status_code == 201, response.text
    camera = response.json()
    stored = Path(camera["source"])
    assert stored.is_absolute() and stored.parent.parent == root
    assert stored.name == "lecture.avi" and stored.read_bytes() == recorded_video
    assert camera["source_type"] == "video"
    assert camera["name"] == "Lecture recording" and camera["location"] == "Lab A"
    assert camera["enabled"] is False and camera["roi"] == polygon
    assert camera["restricted_zones"][0]["id"] == "desk"
    assert len(manager.cameras) == 1
    assert "ptz" not in manager.last_input.model_fields_set


def test_repeated_filename_is_isolated_and_windows_path_is_sanitized(api, recorded_video):
    client, _, root = api
    responses = [upload(client, recorded_video, filename=r"..\private\lecture:one.avi")
                 for _ in range(2)]
    assert all(response.status_code == 201 for response in responses)
    paths = [Path(response.json()["source"]) for response in responses]
    assert paths[0] != paths[1]
    assert all(path.parent.parent == root and path.name == "lecture_one.avi" for path in paths)


@pytest.mark.parametrize("filename,payload,detail", [
    ("empty.mp4", b"", "empty"),
    ("broken.mp4", b"this is not a video", "Cannot read"),
    ("notes.txt", b"text file", "supported video"),
])
def test_invalid_recordings_do_not_leave_files(api, filename, payload, detail):
    client, manager, root = api
    response = upload(client, payload, filename=filename)
    assert response.status_code == 400, response.text
    assert detail in response.json()["detail"]
    assert not manager.cameras
    assert not root.exists() or not list(root.iterdir())


def test_oversized_upload_returns_413_and_cleans_storage(api, monkeypatch):
    client, manager, root = api
    monkeypatch.setattr(video_uploads, "MAX_VIDEO_BYTES", 100)
    response = upload(client, b"x" * 101)
    assert response.status_code == 413
    assert not manager.cameras and not list(root.iterdir())


@pytest.mark.parametrize("data", [
    {"roi": "not json"}, {"roi": "{}"}, {"roi": "[[2, 3]]"},
    {"restricted_zones": "not json"}, {"name": " "},
])
def test_invalid_metadata_is_rejected_before_storage(api, recorded_video, data):
    client, manager, root = api
    response = upload(client, recorded_video, data=data)
    assert response.status_code == 400, response.text
    assert not manager.cameras and not root.exists()


@pytest.mark.parametrize("failure,expected", [
    (ValueError("At most 10 cameras can be registered"), 400),
    (RuntimeError("Stop the camera first"), 409),
    (OSError("Disk error while saving camera"), 500),
])
def test_manager_failure_cleans_validated_recording(api, recorded_video, failure, expected):
    client, manager, root = api
    manager.failure = failure
    response = upload(client, recorded_video)
    assert response.status_code == expected, response.text
    assert not list(root.iterdir())


def test_upload_can_replace_existing_camera_without_duplicating(api, recorded_video):
    client, manager, root = api
    original = upload(client, recorded_video).json()
    response = upload(client, recorded_video, filename="replacement.avi", data={
        "camera_id": original["id"], "name": "New recording",
    })
    assert response.status_code == 201, response.text
    assert response.json()["id"] == original["id"] and len(manager.cameras) == 1
    assert Path(response.json()["source"]).name == "replacement.avi"
    assert Path(response.json()["source"]).parent.parent == root


def test_replacement_missing_camera_cleans_new_recording(api, recorded_video):
    client, _, root = api
    response = upload(client, recorded_video, data={"camera_id": "missing"})
    assert response.status_code == 404 and not list(root.iterdir())


def test_upload_obeys_same_origin_boundary(api, recorded_video):
    client, manager, root = api
    response = upload(client, recorded_video, headers={"origin": "https://elsewhere.example"})
    assert response.status_code == 403
    assert not manager.cameras and not root.exists()


def test_storage_reads_are_bounded_and_interrupted_write_is_removed(tmp_path):
    class FailingStream:
        calls = 0

        def read(self, size):
            assert size == video_uploads.UPLOAD_CHUNK_BYTES
            self.calls += 1
            if self.calls == 2:
                raise OSError("Upload interrupted")
            return b"partial video"

    root = tmp_path / "uploads"
    with pytest.raises(OSError, match="interrupted"):
        video_uploads.save_uploaded_video(FailingStream(), "lecture.mp4", root)
    assert not list(root.iterdir())


def test_delete_helper_only_deletes_owned_recordings(tmp_path, recorded_video):
    root = tmp_path / "uploads"
    stored = video_uploads.save_uploaded_video(io.BytesIO(recorded_video), "test.avi", root)
    outside = tmp_path / "original.avi"
    outside.write_bytes(recorded_video)
    unmanaged = root / "manual.avi"
    unmanaged.write_bytes(recorded_video)
    assert video_uploads.delete_managed_video(outside, root) is False
    assert video_uploads.delete_managed_video(unmanaged, root) is False
    assert video_uploads.delete_managed_video("relative.avi", root) is False
    assert outside.exists() and unmanaged.exists()
    assert video_uploads.delete_managed_video(stored, root) is True
    assert not stored.parent.exists()
    assert video_uploads.delete_managed_video(stored, root) is False
