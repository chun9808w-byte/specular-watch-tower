"""Exercise real registration/workers/resolution with a fake native decoder."""

import json
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest

pytest.importorskip("psutil")

import chokepoint.capture as capture  # noqa: E402
import chokepoint.dashboard_runtime as runtime  # noqa: E402
from chokepoint.config import AppConfig  # noqa: E402
from chokepoint.dashboard_schema import CameraInput  # noqa: E402


class EmptyDetector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def detect(self, image):
        return []


class UnusedRecognizer:
    fingerprint = "auto-source-test:model"

    def embed(self, image, keypoints):
        raise AssertionError("No face was detected; recognition must not run")


class NativeDecoderFactory:
    """Behave like VideoCapture while exposing the first-frame boundary."""

    def __init__(self):
        self.valid_urls = set()
        self.urls = []
        self.instances = []
        self.first_read_started = threading.Event()
        self.allow_first_frame = threading.Event()
        self.allow_later_frames = threading.Event()

    def __call__(self, value, *args, **kwargs):
        self.urls.append(value)
        decoder = FakeNativeDecoder(self, value)
        self.instances.append(decoder)
        return decoder

    def release_gates(self):
        self.allow_first_frame.set()
        self.allow_later_frames.set()


class FakeNativeDecoder:
    def __init__(self, factory, url):
        self.factory, self.url = factory, url
        self.reads = 0
        self.released = False

    def isOpened(self):
        # An open container is deliberately insufficient proof of video.
        return not self.released

    def read(self):
        self.reads += 1
        if self.url not in self.factory.valid_urls or self.released:
            return False, None
        if self.reads == 1:
            self.factory.first_read_started.set()
            allowed = self.factory.allow_first_frame.wait(3)
        else:
            allowed = self.factory.allow_later_frames.wait(3)
            time.sleep(0.005)
        if not allowed or self.released:
            return False, None
        level = 177 if self.reads == 1 else 99
        return True, np.full((96, 128, 3), level, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.detector.path = tmp_path / "detector.onnx"
    config.recognition.path = tmp_path / "recognizer.onnx"
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.detector.path.write_bytes(b"injected detector")
    config.recognition.path.write_bytes(b"injected recognizer")
    config.source.open_timeout_ms = config.source.read_timeout_ms = 100
    config.source.reconnect_attempts = 0
    state_path = tmp_path / "dashboard.json"
    native = NativeDecoderFactory()
    monkeypatch.setattr(capture.cv2, "VideoCapture", native)
    monkeypatch.setattr(runtime, "_models", lambda *args: (EmptyDetector(), UnusedRecognizer()))
    manager = runtime.CameraManager(config, state_path)
    yield manager, native, state_path, config
    native.release_gates()
    manager.close()
    assert not any(camera.active for camera in manager._cameras.values())


def wait_until(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Camera worker did not reach the expected state")


def public_camera(manager, camera_id):
    return next(camera for camera in manager.snapshot()["cameras"] if camera["id"] == camera_id)


def saved_source(path, camera_id):
    state = json.loads(path.read_text(encoding="utf-8"))
    return next(camera["source"] for camera in state["cameras"] if camera["id"] == camera_id)


def register(manager, source):
    camera = CameraInput(name="Phone", source_type="ip_camera", source=source)
    return manager.add_camera(camera)["id"]


@pytest.mark.parametrize(
    "origin",
    [
        "http://test-user:private-password@192.0.2.40:8080",
        "https://test-user:private-password@192.0.2.40:8443/",
    ],
)
def test_verified_video_fallback_is_saved_only_after_decoded_packet_and_survives_reload(
    setup, origin
):
    manager, native, state_path, config = setup
    resolved = urlsplit(origin)._replace(path="/video").geturl()
    native.valid_urls.add(resolved)
    camera_id = register(manager, origin)
    manager.start_camera(camera_id)
    assert native.first_read_started.wait(3)
    assert native.urls == [origin, resolved]
    assert saved_source(state_path, camera_id) == origin
    assert manager._cameras[camera_id].record.source == origin
    assert public_camera(manager, camera_id)["source_notice"] is None
    assert public_camera(manager, camera_id)["processed_frames"] == 0

    native.allow_first_frame.set()
    wait_until(lambda: public_camera(manager, camera_id)["processed_frames"] >= 1)
    assert saved_source(state_path, camera_id) == resolved
    assert manager._cameras[camera_id].record.source == resolved
    # Later native reads are blocked: this is the actual frame used for verification.
    assert manager.raw_frame(camera_id).mean() == 177
    public = public_camera(manager, camera_id)
    assert public["status"] == "running"
    assert public["source"] == ""
    assert public["source_notice"]
    assert "saved" in public["source_notice"].lower()
    assert "private-password" not in json.dumps(manager.snapshot())
    assert "test-user" not in json.dumps(manager.snapshot())
    assert urlsplit(resolved).scheme == urlsplit(origin).scheme
    assert urlsplit(resolved).netloc == urlsplit(origin).netloc

    native.release_gates()
    manager.stop_camera(camera_id)
    restored = runtime.CameraManager(config, state_path)
    try:
        assert restored._cameras[camera_id].record.source == resolved
        assert public_camera(restored, camera_id)["status"] == "stopped"
        assert "private-password" not in json.dumps(restored.snapshot())
    finally:
        restored.close()


def test_decodable_root_stream_is_preserved_without_a_video_probe(setup):
    manager, native, state_path, _ = setup
    origin = "http://192.0.2.40:8080/"
    native.valid_urls.add(origin)
    native.allow_first_frame.set()
    camera_id = register(manager, origin)
    manager.start_camera(camera_id)
    wait_until(lambda: public_camera(manager, camera_id)["processed_frames"] >= 1)
    assert native.urls == [origin]
    assert saved_source(state_path, camera_id) == origin
    assert manager._cameras[camera_id].record.source == origin
    assert public_camera(manager, camera_id)["source_notice"] is None
    assert manager.raw_frame(camera_id).mean() == 177


def test_open_but_undecodable_candidates_never_change_the_registration(setup):
    manager, native, state_path, _ = setup
    origin = "http://192.0.2.40:8080"
    camera_id = register(manager, origin)
    manager.start_camera(camera_id)
    wait_until(lambda: public_camera(manager, camera_id)["status"] == "error")
    assert native.urls == [origin, origin + "/video"]
    assert saved_source(state_path, camera_id) == origin
    assert manager._cameras[camera_id].record.source == origin
    public = public_camera(manager, camera_id)
    assert public["processed_frames"] == 0
    assert public["source_notice"] is None
    assert manager.raw_frame(camera_id) is None
    assert public["error"]


@pytest.mark.parametrize(
    "source",
    [
        "http://192.0.2.40:8080/vendor/mjpeg",
        "https://192.0.2.40:8443/?token=private-token",
        "http://192.0.2.40:8080/#stream",
        "rtsp://192.0.2.40:554/live",
    ],
)
def test_explicit_paths_queries_fragments_and_rtsp_are_not_rewritten(setup, source):
    manager, native, state_path, _ = setup
    camera_id = register(manager, source)
    manager.start_camera(camera_id)
    wait_until(lambda: public_camera(manager, camera_id)["status"] == "error")
    assert native.urls == [source]
    assert saved_source(state_path, camera_id) == source
    assert public_camera(manager, camera_id)["source_notice"] is None


@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_save_failure_rolls_back_once_and_video_continues(setup, monkeypatch, error_type):
    manager, native, state_path, _ = setup
    origin = "http://test-user:private-password@192.0.2.40:8080"
    resolved = origin + "/video"
    native.valid_urls.add(resolved)
    native.release_gates()
    camera_id = register(manager, origin)
    writes = []

    def fail_persist(*args, **kwargs):
        writes.append(manager._cameras[camera_id].record.source)
        raise error_type("Cannot save " + resolved)

    monkeypatch.setattr(manager, "_persist", fail_persist)
    manager.start_camera(camera_id)
    wait_until(lambda: public_camera(manager, camera_id)["processed_frames"] >= 3)
    assert writes == [resolved]
    assert saved_source(state_path, camera_id) == origin
    assert manager._cameras[camera_id].record.source == origin
    public = public_camera(manager, camera_id)
    assert public["status"] == "running"
    assert public["source_notice"]
    assert "could not" in public["source_notice"].lower()
    assert "private-password" not in json.dumps(manager.snapshot())
    assert manager._cameras[camera_id].source.resolved_source == resolved
    assert native.urls == [origin, resolved]
