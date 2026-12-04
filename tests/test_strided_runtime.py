"""Synthetic concurrency checks: preview progress is independent of inference."""

import copy
import queue
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

import chokepoint.dashboard_runtime as runtime
from chokepoint.body_models import BodyDetection
from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.identity import Gallery
from chokepoint.models import FACE_TEMPLATE
from chokepoint.types import Detection


def packet(sequence, epoch=0, decoded_at=None):
    return FramePacket(
        np.full((320, 240, 3), 127, np.uint8),
        sequence,
        epoch,
        datetime.now(UTC).isoformat(),
        time.perf_counter() if decoded_at is None else decoded_at,
    )


def test_preview_advances_while_detector_blocked_and_only_latest_strided_frame_runs(
    tmp_path, monkeypatch
):
    config = AppConfig(device="cpu")
    config.body.enabled = True
    config.quality.edge_margin_px = config.quality.min_blur_variance = 0
    config.quality.min_face_size = 32
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.supervision.delivery_mode = "dashboard"
    for index, section in enumerate((config.detector, config.recognition, config.body)):
        section.path = tmp_path / f"model-{index}.onnx"
        section.path.write_bytes(b"synthetic placeholder")
    blocked, release, published = threading.Event(), threading.Event(), threading.Event()
    frames = queue.Queue()

    class FaceDetector:
        session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        calls = 0

        def detect(self, image):
            self.calls += 1
            return [
                Detection(np.array([32, 24, 144, 136], np.float32), 0.99, FACE_TEMPLATE + [32, 24])
            ]

    class Recognizer:
        fingerprint = "synthetic:strided-runtime"
        calls = 0

        def embed(self, image, keypoints):
            self.calls += 1
            return np.array([1.0, 0.0], np.float32)

    class BodyDetector:
        calls = 0

        def detect(self, image):
            self.calls += 1
            if self.calls == 1:
                blocked.set()
                assert release.wait(5), "Test did not release the synthetic detector"
            return [BodyDetection(np.array([16, 8, 180, 312], np.float32), 0.99)]

    class Frames:
        live, is_alive = True, False

        def __init__(self, _):
            pass

        def __enter__(self):
            return self

        def read(self, stop):
            while not stop.is_set():
                try:
                    return frames.get(timeout=0.05)
                except queue.Empty:
                    continue
            return None

        def close(self, timeout=1):
            pass

    detector, recognizer, body = FaceDetector(), Recognizer(), BodyDetector()
    monkeypatch.setattr(runtime, "_models", lambda *_: (detector, recognizer))
    monkeypatch.setattr(runtime, "_tracking_models", lambda *_: (body, None))
    monkeypatch.setattr(runtime, "FrameSource", Frames)
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    original_publish = manager._publish_cpu_preview

    def publish(camera, frame):
        original_publish(camera, frame)
        if frame.sequence == 10:
            published.set()

    monkeypatch.setattr(manager, "_publish_cpu_preview", publish)
    try:
        settings = DashboardSettings.model_validate(manager.get_settings())
        settings.runtime.target_fps = settings.runtime.preview_fps = 30
        settings.runtime.inference_stride = 3
        manager.save_settings(settings)
        assert manager.enroll("Alice", [packet(0).image])["accepted"] == 1
        detector.calls = recognizer.calls = 0
        record = manager.add_camera(CameraInput(name="Synthetic", source_type="webcam", source="0"))
        manager.start_camera(record["id"])
        camera = manager._cameras[record["id"]]
        frames.put(packet(1))
        assert blocked.wait(3)
        for sequence in range(2, 11):
            frames.put(packet(sequence))
        frames.put(None)
        assert published.wait(3)
        assert not release.is_set() and camera.frames == 0
        assert camera.preview_frames > 1
        assert camera.preview_metadata["sequence"] > 1
        assert camera.preview_metadata["faces"] == []
        assert recognizer.calls == 0
        assert manager.sessions()["entered"] == manager.attendance() == []
        pump = camera.frame_pump
        with pump._condition:
            assert pump._pending.sequence == 10
            assert pump.sampled_frames == 10 and pump.skipped_frames == 6
            assert pump.superseded_frames == 2
        release.set()
        camera.thread.join(5)
        assert not camera.thread.is_alive()
        assert camera.status == "ended", camera.error
        assert camera.frames == body.calls == detector.calls == recognizer.calls == 2
        assert camera.source_sequence == 10
        assert manager.sessions()["entered"] == manager.attendance() == []
        assert camera.faces[0]["samples"] == 2
        assert not camera.faces[0]["face_locked"]
    finally:
        release.set()
        frames.put(None)
        manager.close()


@pytest.mark.parametrize("change", ["policy", "gallery", "reconnect", "pipeline_reset"])
def test_preview_predictions_clear_on_identity_context_changes(tmp_path, monkeypatch, change):
    manager = runtime.CameraManager(AppConfig(device="cpu"), tmp_path / "dashboard.json")
    monkeypatch.setattr(runtime, "_encode_preview", lambda *_: (b"synthetic-jpeg", {}))
    try:
        record = manager.add_camera(CameraInput(name="Synthetic", source_type="webcam", source="0"))
        camera = manager._cameras[record["id"]]
        pipeline = SimpleNamespace(gallery=Gallery("synthetic"), generation=0)
        pipeline.reset = lambda: setattr(pipeline, "generation", pipeline.generation + 1)
        camera.pipeline = pipeline
        first = packet(1, decoded_at=10)
        face = {
            "track_id": 1,
            "bbox": [16, 8, 180, 312],
            "tracking_kind": "body",
            "face_locked": True,
            "identity": "Alice",
            "status": "AUTHORIZED",
            "recognition_status": "RECOGNIZED",
            "samples": 3,
            "embedded": True,
        }
        camera.preview_prediction.observe(first, [face], manager._preview_context(camera, first))
        manager._publish_cpu_preview(camera, packet(2, decoded_at=10.1))
        assert camera.preview_metadata["faces"][0]["preview_predicted"]
        assert camera.preview_metadata["faces"][0]["display_name"] == "Alice"
        if change == "policy":
            manager._policy_changed()
        elif change == "gallery":
            manager._publish_gallery(Gallery("replacement"))
        elif change == "pipeline_reset":
            pipeline.reset()
        camera.preview_times.clear()  # Exercise invalidation, independent of preview pacing.
        manager._publish_cpu_preview(
            camera, packet(3, epoch=int(change == "reconnect"), decoded_at=10.2)
        )
        assert camera.preview_metadata["faces"] == []
        assert face["embedded"] and face["bbox"] == [16, 8, 180, 312]
        assert manager.sessions()["entered"] == manager.attendance() == []
    finally:
        manager.close()


def test_policy_change_during_jpeg_encoding_cannot_restore_stale_identity(tmp_path, monkeypatch):
    manager = runtime.CameraManager(AppConfig(device="cpu"), tmp_path / "dashboard.json")
    try:
        record = manager.add_camera(CameraInput(name="Synthetic", source_type="webcam", source="0"))
        camera = manager._cameras[record["id"]]
        camera.pipeline = SimpleNamespace(gallery=Gallery("synthetic"), generation=0)
        first = packet(1, decoded_at=10)
        face = {
            "track_id": 1,
            "bbox": [16, 8, 180, 312],
            "tracking_kind": "body",
            "face_locked": True,
            "identity": "Alice",
            "status": "AUTHORIZED",
        }
        camera.preview_prediction.observe(
            first, [copy.deepcopy(face)], manager._preview_context(camera, first)
        )

        def encode(*_):
            manager._policy_changed()
            return b"retired-context-jpeg", {}

        monkeypatch.setattr(runtime, "_encode_preview", encode)
        manager._publish_cpu_preview(camera, packet(2, decoded_at=10.1))
        assert camera.jpeg is None and camera.preview_metadata is None
        assert camera.preview_frames == 0
    finally:
        manager.close()
