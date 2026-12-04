"""Actual camera workers with synthetic models: motion, native batching and races."""

import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np

import chokepoint.dashboard_runtime as runtime
from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.identity import Gallery
from chokepoint.models import FACE_TEMPLATE
from chokepoint.types import Detection

STAMP = datetime(2026, 11, 2, tzinfo=UTC)
MARKERS = (9, 49, 89, 129)


class SyntheticDetector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def __init__(self, *, empty=False, block=False):
        self.empty = empty
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()

    def one(self, frame):
        if self.empty:
            return []
        index = MARKERS.index(int(frame[0, 0, 0]))
        x = 32 + index * 60
        return [
            Detection(np.array([x, 32, x + 112, 144], np.float32), 0.99, FACE_TEMPLATE + [x, 32])
        ]

    def detect(self, frame):
        self.calls.append([int(frame[0, 0, 0])])
        self.entered.set()
        assert self.release.wait(4), "Test must release synthetic inference"
        return self.one(frame)

    def detect_batch(self, frames):
        self.calls.append([int(frame[0, 0, 0]) for frame in frames])
        self.entered.set()
        assert self.release.wait(4), "Test must release synthetic inference"
        return [self.one(frame) for frame in frames]


class SyntheticRecognizer:
    fingerprint = "synthetic:optimized-runtime"

    def __init__(self):
        self.calls = 0

    def embed(self, frame, points):
        self.calls += 1
        index = MARKERS.index(int(frame[0, 0, 0]))
        return np.eye(4, dtype=np.float32)[index]


class NoHumans:
    def detect(self, frame):
        return []


@contextmanager
def lab(
    tmp_path,
    monkeypatch,
    *,
    batching=False,
    motion=False,
    empty=False,
    count=1,
    frames=8,
    block=False,
    armed=False,
):
    config = AppConfig(device="cpu")
    config.motion.enabled = motion
    config.motion.algorithm = "absdiff"
    config.motion.warmup_frames = 1
    config.motion.hold_seconds = 0
    config.motion.check_interval_seconds = 1
    config.quality.edge_margin_px = 0
    config.quality.min_face_size = 32
    config.quality.min_blur_variance = 0
    config.supervision.delivery_mode = "dashboard"
    config.source.open_timeout_ms = config.source.read_timeout_ms = 100
    config.detector.path = tmp_path / "det_10g.onnx"
    config.recognition.path = tmp_path / "w600k_r50.onnx"
    config.recognition.gallery = tmp_path / "gallery.npz"
    for path in (
        config.detector.path,
        config.detector.path.with_name("det_10g_batch.onnx"),
        config.recognition.path,
    ):
        path.write_bytes(b"synthetic injected model")
    gallery = Gallery(SyntheticRecognizer.fingerprint)
    for index in range(4):
        gallery.add(f"Synthetic Student {index}", np.eye(4, dtype=np.float32)[index])
    gallery.save(config.recognition.gallery)
    detector, recognizer = SyntheticDetector(empty=empty, block=block), SyntheticRecognizer()
    monkeypatch.setattr(runtime, "_models", lambda *args, **kwargs: (detector, recognizer))
    monkeypatch.setattr(runtime, "_tracking_models", lambda *args, **kwargs: (None, None))
    barrier = threading.Barrier(count) if count > 1 else None

    class Frames:
        live, is_alive = True, False

        def __init__(self, source_config):
            self.index = int(source_config.value)
            self.sequence = 0

        def __enter__(self):
            return self

        def read(self, stop):
            if self.sequence >= frames or stop.is_set():
                return None
            if barrier is not None:
                barrier.wait(timeout=4)
            self.sequence += 1
            return FramePacket(
                np.full((400, 400, 3), MARKERS[self.index], np.uint8),
                self.sequence,
                0,
                (STAMP + timedelta(seconds=self.sequence)).isoformat(),
                time.perf_counter(),
            )

        def capture_stats(self):
            return {"source_fps": 30, "source_decoded_frames": self.sequence}

        def close(self, timeout=1):
            pass

    monkeypatch.setattr(runtime, "FrameSource", Frames)
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    manager._session_stop.set()
    manager._session_thread.join(2)
    manager._sessions._clock = lambda: 100.0
    manager._facility._factory = NoHumans
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = count
    settings.runtime.inference_stride = 1
    settings.runtime.batching_enabled = batching
    settings.runtime.max_batch_size = 4
    settings.runtime.batch_wait_ms = 20
    settings.runtime.target_fps = settings.runtime.preview_fps = 30
    settings.facility.armed = armed
    manager.save_settings(settings)
    ids = [
        manager.add_camera(
            CameraInput(name=f"Synthetic camera {index}", source_type="webcam", source=str(index))
        )["id"]
        for index in range(count)
    ]
    try:
        yield SimpleNamespace(
            manager=manager, detector=detector, recognizer=recognizer, config=config, ids=ids
        )
    finally:
        detector.release.set()
        manager.close()


def finish(context):
    for camera in context.manager._cameras.values():
        camera.thread.join(6)
        assert not camera.thread.is_alive()
    state = context.manager.snapshot()
    for camera in state["cameras"]:
        assert camera["status"] == "ended", camera.get("error")
    assert context.manager._decisions.flush(2, include_delivery=False)
    return state


def test_empty_scene_counts_real_inferences_separately_from_quiet_cycles_without_records(
    tmp_path, monkeypatch
):
    with lab(tmp_path, monkeypatch, motion=True, empty=True) as context:
        manager = context.manager
        with manager._process_lock:
            manager._ensure_models()
        seed = manager._sessions.confirm(
            "Synthetic Student 0",
            np.eye(4, dtype=np.float32)[0],
            manager._session_namespace(),
            timestamp=STAMP.isoformat(),
        )
        manager.start_camera(context.ids[0])
        camera = finish(context)["cameras"][0]
        assert camera["frames"] == 8
        assert camera["inference_frames"] == len(context.detector.calls) == 1
        assert camera["motion_skipped_frames"] == 7
        assert camera["recognition_calls"] == context.recognizer.calls == 0
        assert camera["faces"] == []
        assert manager.sessions()["active"]["people"][0]["last_seen"] == seed["last_seen"]
        assert manager.attendance() == manager.sessions()["sessions"] == []
        assert manager.alerts()["alerts"] == []


def test_armed_mode_forces_fresh_inference_even_for_a_motionless_empty_scene(tmp_path, monkeypatch):
    with lab(tmp_path, monkeypatch, motion=True, empty=True, armed=True) as context:
        context.manager.start_camera(context.ids[0])
        camera = finish(context)["cameras"][0]
        assert camera["inference_frames"] == camera["frames"] == 8
        assert camera["motion_skipped_frames"] == 0
        assert len(context.detector.calls) == 8
        assert context.manager.attendance() == []


def test_four_camera_workers_reach_one_native_batch_and_keep_identities_and_boxes_separate(
    tmp_path, monkeypatch
):
    with lab(tmp_path, monkeypatch, batching=True, count=4, frames=6) as context:
        for camera_id in context.ids:
            context.manager.start_camera(camera_id)
        state = finish(context)
        assert any(len(call) == 4 for call in context.detector.calls)
        assert sum(map(len, context.detector.calls)) == 24
        assert len(context.detector.calls) < 24
        stats = state["runtime"]["batching"]["face"]
        assert stats["frames"] == 24 and stats["max_batch_size_seen"] == 4
        for index, camera_id in enumerate(context.ids):
            camera = next(item for item in state["cameras"] if item["id"] == camera_id)
            assert camera["frames"] == camera["inference_frames"] == 6
            assert camera["motion_skipped_frames"] == 0
            face = camera["faces"][0]
            assert face["status"] == "AUTHORIZED"
            assert face["identity"] == f"Synthetic Student {index}"
            assert face["bbox"] == [32 + index * 60, 32, 144 + index * 60, 144]
            assert face["samples"] == 3
        assert context.manager.attendance() == context.manager.sessions()["sessions"] == []


def test_stop_during_native_batch_cannot_publish_a_late_frame_and_settings_close_the_old_worker(
    tmp_path, monkeypatch
):
    with lab(tmp_path, monkeypatch, batching=True, block=True, frames=3) as context:
        manager = context.manager
        manager.start_camera(context.ids[0])
        assert context.detector.entered.wait(2)
        old_batcher = manager._face_batcher
        result = []

        def stop():
            result.append(manager.stop_camera(context.ids[0]))

        thread = threading.Thread(target=stop)
        thread.start()
        assert manager._cameras[context.ids[0]].stop.wait(1)
        context.detector.release.set()
        thread.join(3)
        assert not thread.is_alive() and result[0]["status"] == "stopped"
        camera = manager.snapshot()["cameras"][0]
        assert camera["frames"] == 0 and camera["faces"] == []
        assert manager.frame(context.ids[0]) is None
        settings = DashboardSettings.model_validate(manager.get_settings())
        settings.runtime.batch_wait_ms = 5
        manager.save_settings(settings)
        assert old_batcher.stats()["closed"] and not old_batcher.stats()["worker_alive"]
        assert manager._face_batcher is None
        assert manager.attendance() == []


def test_gallery_replacement_during_native_batch_uses_only_the_current_gallery(
    tmp_path, monkeypatch
):
    with lab(tmp_path, monkeypatch, batching=True, block=True, frames=6) as context:
        manager = context.manager
        manager.start_camera(context.ids[0])
        assert context.detector.entered.wait(2)
        replacement = Gallery(SyntheticRecognizer.fingerprint)
        replacement.add("Replacement Student", np.eye(4, dtype=np.float32)[0])
        with manager._process_lock:
            manager._replace_gallery(replacement)
        context.detector.release.set()
        state = finish(context)
        face = state["cameras"][0]["faces"][0]
        assert face["status"] == "AUTHORIZED"
        assert face["identity"] == "Replacement Student"
        assert all(event.get("identity") != "Synthetic Student 0" for event in state["events"])
        active = manager.sessions()["active"]["people"]
        assert [person["identity"] for person in active] == ["Replacement Student"]
        assert manager.attendance() == []
