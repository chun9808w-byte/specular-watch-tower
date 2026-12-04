import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("psutil")

import chokepoint.dashboard_runtime as runtime  # noqa: E402
from chokepoint.capture import FramePacket, resolve_source  # noqa: E402
from chokepoint.config import AppConfig  # noqa: E402
from chokepoint.dashboard_schema import CameraInput, DashboardSettings  # noqa: E402
from chokepoint.identity import Gallery  # noqa: E402
from chokepoint.models import FACE_TEMPLATE  # noqa: E402
from chokepoint.types import Detection  # noqa: E402


class FakeDetector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def detect(self, image):
        if not image.any():
            return []
        return [
            Detection(
                bbox=np.array([16, 16, 128, 128], np.float32),
                score=0.99,
                keypoints=FACE_TEMPLATE + [16, 16],
            )
        ]


class FakeRecognizer:
    fingerprint = "test:112:model"

    def embed(self, image, keypoints):
        return np.array([1, 0, 0], np.float32)


class WaitingSource:
    live = True
    is_alive = False

    def __init__(self, config):
        self.config = config

    def __enter__(self):
        return self

    def read(self, stop):
        stop.wait(2)
        return None

    def close(self, timeout=1):
        pass


@pytest.fixture
def manager(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.quality.edge_margin_px = 0
    config.sessions.record_mode = "daily_and_sessions"
    config.detector.path = tmp_path / "detector.onnx"
    config.recognition.path = tmp_path / "recognizer.onnx"
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.detector.path.write_bytes(b"injected detector")
    config.recognition.path.write_bytes(b"injected recognizer")
    config.quality.min_face_size = 32
    config.quality.min_blur_variance = 0
    # Legacy one-frame tests deliberately exercise unlocked recognition.
    config.recognition.lock_authorized = False
    config.recognition.min_samples = config.recognition.confirm_matches = 1
    config.recognition.every_n_frames = 1
    config.source.open_timeout_ms = config.source.read_timeout_ms = 100
    monkeypatch.setattr(runtime, "_models", lambda *args: (FakeDetector(), FakeRecognizer()))
    result = runtime.CameraManager(config, tmp_path / "dashboard.json")
    settings = DashboardSettings.model_validate(result.get_settings())
    settings.runtime.target_fps = 30
    settings.runtime.preview_fps = 15
    settings.runtime.inference_stride = 1
    result.save_settings(settings)
    yield result
    result.close()


def wait_until(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Worker did not reach the expected state before timeout")


def register(manager, **kwargs):
    return manager.add_camera(
        CameraInput(name="Entrance", source_type="webcam", source="0", **kwargs)
    )


def test_camera_persistence_masks_credentials_and_preserves_blank_source(manager):
    secret = "rtsp://student:my-password@192.0.2.40:554/private?token=hidden"
    public = manager.add_camera(CameraInput(name="Gate", source=secret))
    assert public["source"] == ""
    assert public["source_masked"] == "rtsp://192.0.2.40:554/…"
    assert "password" not in json.dumps(manager.snapshot())
    edited = manager.update_camera(public["id"], CameraInput(name="Main Gate", source=""))
    assert edited["has_source"]
    restored = runtime.CameraManager(manager._settings.app, manager._state_path)
    try:
        assert restored.snapshot()["cameras"][0]["name"] == "Main Gate"
        assert restored._cameras[public["id"]].record.source == secret
        assert restored.snapshot()["cameras"][0]["status"] == "stopped"
    finally:
        restored.close()


@pytest.mark.parametrize("saved_device", ["cuda", "tensorrt"])
def test_launch_device_override_bypasses_saved_gpu_setup_and_preserves_preference(
    manager, monkeypatch, saved_device
):
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.app.device = saved_device
    manager.save_settings(settings)
    calls = []

    def load(config, providers):
        calls.append((config.device, providers))
        return FakeDetector(), FakeRecognizer()

    monkeypatch.setattr(runtime, "_models", load)
    restored = runtime.CameraManager(
        manager._settings.app, manager._state_path, device_override="cpu"
    )
    try:
        restored._ensure_models()
        assert calls == [("cpu", ["CPUExecutionProvider"])]
        assert restored.snapshot()["runtime"]["requested_device"] == "cpu"
        expected = "cpu" if saved_device == "tensorrt" else saved_device
        assert restored.snapshot()["runtime"]["configured_device"] == expected
        restored.add_camera(CameraInput(name="Laptop", source_type="webcam", source="0"))
        saved = json.loads(manager._state_path.read_text(encoding="utf-8"))
        assert saved["settings"]["app"]["device"] == expected
    finally:
        restored.close()


def test_unrelated_settings_save_displays_cpu_and_preserves_explicit_cuda_preference(manager):
    manager._settings.app.device = "cuda"
    manager._device_override = "cpu"
    settings = DashboardSettings.model_validate(manager.get_settings())
    assert settings.app.device == "cpu"
    settings.runtime.target_fps = 12
    manager.save_settings(settings)
    assert manager.get_settings()["app"]["device"] == "cpu"
    assert manager._settings.app.device == "cuda"
    assert manager._device_override == "cpu"
    saved = json.loads(manager._state_path.read_text(encoding="utf-8"))
    assert saved["settings"]["app"]["device"] == "cuda"


@pytest.mark.parametrize("chosen", ["cpu", "cuda"])
def test_explicit_device_choice_replaces_launch_override_and_resets_shared_models(
    manager, monkeypatch, chosen
):
    import onnxruntime as ort

    monkeypatch.setattr(
        ort, "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    manager._device_override = "cpu"
    manager._detector, manager._recognizer = object(), object()
    manager.save_settings(DashboardSettings.model_validate(manager.get_settings()), device=chosen)
    assert manager._device_override is None
    assert manager.get_settings()["app"]["device"] == chosen
    assert manager._settings.app.device == chosen
    assert manager._detector is None and manager._recognizer is None
    saved = json.loads(manager._state_path.read_text(encoding="utf-8"))
    assert saved["settings"]["app"]["device"] == chosen


@pytest.mark.parametrize("failure", ["cpu_only", "missing_trt"])
def test_unavailable_device_choice_does_not_change_settings_override_or_saved_file(
    manager, monkeypatch, failure
):
    import onnxruntime as ort

    manager._device_override = "cpu"
    before = manager._state_path.read_bytes()
    available = ["CPUExecutionProvider"]
    if failure == "missing_trt":
        available += ["CUDAExecutionProvider", "TensorrtExecutionProvider"]
    monkeypatch.setattr(ort, "get_available_providers", lambda: available)
    chosen = "cuda" if failure == "cpu_only" else "tensorrt"
    with pytest.raises(ValueError, match="Run-CUDA.cmd|Choose CPU"):
        settings = DashboardSettings.model_validate(manager.get_settings())
        manager.save_settings(settings, device=chosen)
    assert manager._device_override == "cpu"
    assert manager._settings.app.device == "cpu"
    assert manager._state_path.read_bytes() == before


def test_failed_device_save_keeps_previous_override_and_models(manager, monkeypatch):
    manager._device_override = "cpu"
    detector, recognizer = object(), object()
    manager._detector, manager._recognizer = detector, recognizer

    def cannot_persist(**_kwargs):
        raise OSError("fixture storage failure")

    monkeypatch.setattr(manager, "_persist", cannot_persist)
    with pytest.raises(OSError, match="storage failure"):
        settings = DashboardSettings.model_validate(manager.get_settings())
        manager.save_settings(settings, device="cpu")
    assert manager._device_override == "cpu"
    assert manager._settings.app.device == "cpu"
    assert manager._detector is detector and manager._recognizer is recognizer


def test_registration_limit_counts_disabled_cameras(manager):
    for _ in range(10):
        register(manager, enabled=False)
    with pytest.raises(ValueError, match="At most 10"):
        register(manager)
    assert manager.snapshot()["metrics"]["registered_cameras"] == 10


def test_explicit_limit_starts_all_ten_cameras_with_one_shared_model_pair(manager, monkeypatch):
    shared_detector, shared_recognizer = FakeDetector(), FakeRecognizer()
    loads = []

    def load_models(*args):
        loads.append(1)
        return shared_detector, shared_recognizer

    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)
    monkeypatch.setattr(runtime, "_models", load_models)
    assert manager.get_settings()["runtime"]["max_active_cameras"] == 1
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = 10
    manager.save_settings(settings)
    ids = [register(manager)["id"] for _ in range(10)]
    try:
        result = manager.start_all()
        assert result["errors"] == []
        assert set(result["started"]) == set(ids)
        wait_until(lambda: all(manager._cameras[key].source is not None for key in ids))
        assert manager.snapshot()["metrics"]["running_cameras"] == 10
        assert len(loads) == 1
        pipelines = [manager._cameras[key].pipeline for key in ids]
        assert len({id(pipeline) for pipeline in pipelines}) == 10
        assert all(pipeline.detector is shared_detector for pipeline in pipelines)
        assert all(pipeline.recognizer is shared_recognizer for pipeline in pipelines)
        assert all(pipeline.gallery is manager._gallery for pipeline in pipelines)
    finally:
        manager.stop_all()


@pytest.mark.parametrize("new_cap", [2, 10])
def test_capacity_only_save_preserves_active_models_pipelines_and_tracks(
    manager, monkeypatch, new_cap
):
    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)
    initial = DashboardSettings.model_validate(manager.get_settings())
    initial.runtime.max_active_cameras = 4
    initial.app.source.value = "rtsp://test-user:private-password@192.0.2.40/live"
    manager.save_settings(initial)
    ids = [register(manager)["id"] for _ in range(2)]
    try:
        manager.start_all()
        wait_until(lambda: all(manager._cameras[key].source is not None for key in ids))
        models_before = manager._detector, manager._recognizer, manager._gallery
        cameras = [manager._cameras[key] for key in ids]
        pipelines = [camera.pipeline for camera in cameras]
        for pipeline in pipelines:
            face = pipeline.detector.detect(np.ones((160, 160, 3), np.uint8))[0]
            tracked = pipeline.tracker.update([face])[0]
            pipeline.tracklets.update(
                tracked.track_id, np.array([1, 0, 0], np.float32), 1, pipeline.gallery
            )
        threads = [camera.thread for camera in cameras]
        settings = DashboardSettings.model_validate(manager.get_settings())
        assert settings.app.source.value == ""
        settings.runtime.max_active_cameras = new_cap
        settings.app.detector.path = Path(os.path.relpath(settings.app.detector.path))
        assert manager.is_capacity_only_change(settings)
        saved = manager.save_settings(settings)
        assert saved["runtime"]["max_active_cameras"] == new_cap
        assert (manager._detector, manager._recognizer, manager._gallery) == models_before
        for camera, pipeline, thread in zip(cameras, pipelines, threads):
            assert camera.pipeline is pipeline
            assert camera.thread is thread and thread.is_alive()
            assert not camera.stop.is_set()
            assert pipeline.tracker._tracker.frame_id == 1
            assert pipeline.tracklets.get(1).samples == 1
        persisted = json.loads(manager._state_path.read_text(encoding="utf-8"))
        assert persisted["settings"]["runtime"]["max_active_cameras"] == new_cap
        assert persisted["settings"]["app"]["source"]["value"] == initial.app.source.value
    finally:
        manager.stop_all()


def test_capacity_only_save_rejects_a_limit_below_active_workers(manager, monkeypatch):
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = 2
    manager.save_settings(settings)
    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)
    ids = [register(manager)["id"] for _ in range(2)]
    try:
        manager.start_all()
        wait_until(lambda: all(manager._cameras[key].source is not None for key in ids))
        settings = DashboardSettings.model_validate(manager.get_settings())
        settings.runtime.max_active_cameras = 1
        with pytest.raises(ValueError, match="while 2 cameras are active"):
            manager.save_settings(settings)
        assert manager.get_settings()["runtime"]["max_active_cameras"] == 2
        assert all(manager._cameras[key].active for key in ids)
        assert all(not manager._cameras[key].stop.is_set() for key in ids)
    finally:
        manager.stop_all()


def test_active_limit_settings_and_source_isolation(manager, monkeypatch):
    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)
    monkeypatch.setenv("CHOKEPOINT_SOURCE", "rtsp://wrong:secret@bad-source")
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = 1
    manager.save_settings(settings)
    first, second = register(manager), register(manager)
    manager.start_camera(first["id"])
    wait_until(lambda: manager._cameras[first["id"]].source is not None)
    source = manager._cameras[first["id"]].source
    assert source.config.env == ""
    assert resolve_source(source.config) == 0
    with pytest.raises(ValueError, match="active camera limit") as limited:
        manager.start_camera(second["id"])
    assert "limit of 1" in str(limited.value)
    assert "Maximum active cameras in Performance (up to 10)" in str(limited.value)
    with pytest.raises(ValueError, match="Stop all cameras"):
        manager.save_settings(settings)
    with pytest.raises(ValueError, match="Stop the camera"):
        manager.update_camera(first["id"], CameraInput(name="Edited", source_type="webcam"))
    assert manager.stop_camera(first["id"])["status"] == "stopped"
    manager.start_camera(second["id"])
    assert manager.snapshot()["metrics"]["running_cameras"] == 1


def test_real_video_worker_produces_jpeg_and_ends_without_looping(manager, tmp_path):
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 160))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG encoder unavailable")
    for value in (100, 130, 160, 190):
        writer.write(np.full((160, 160, 3), value, np.uint8))
    writer.release()
    camera = manager.add_camera(CameraInput(name="Replay", source_type="video", source=str(path)))
    manager.start_camera(camera["id"])
    wait_until(lambda: manager.snapshot()["cameras"][0]["status"] == "ended")
    record = manager.snapshot()["cameras"][0]
    assert record["frames"] == 4
    jpeg = manager.frame(camera["id"])
    assert jpeg is not None
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (160, 160, 3)
    raw = manager.raw_frame(camera["id"])
    raw[:] = 0
    assert manager.raw_frame(camera["id"]).any()
    assert manager.snapshot()["runtime"]["models_loaded"]
    assert record["processed_frames"] == record["source_sequence"] == 4
    assert record["dropped_sequences"] == 0
    assert record["recognition_calls"] == 4
    assert 1 <= record["preview_frames"] < record["processed_frames"]
    assert record["timing_samples"]["preview_encode"] == record["preview_frames"]
    assert record["timing_samples"]["pipeline"] == 4
    assert record["timing_samples"]["rate_limit_wait"] == 4
    required = {
        "capture_wait",
        "model_queue_wait",
        "frame_age_at_inference",
        "detect_roi",
        "track",
        "quality",
        "recognize_match",
        "pipeline",
        "preview_encode",
        "publish",
        "decode_to_publish",
        "active_iteration",
        "rate_limit_wait",
    }
    for key in ("timings_ms", "timing_mean_ms", "timing_p95_ms"):
        assert required <= record[key].keys()
        assert all(
            isinstance(value, float) and np.isfinite(value) and value >= 0
            for value in record[key].values()
        )
    assert (
        record["timings_ms"]["decode_to_publish"] >= record["timings_ms"]["frame_age_at_inference"]
    )


def test_recorded_video_tracks_bodies_and_faces_without_live_stride_drops(
    manager, tmp_path, monkeypatch
):
    from chokepoint.body_models import BodyDetection

    class BodyDetector:
        calls = 0

        def detect(self, image):
            self.calls += 1
            return [BodyDetection(np.array([8, 4, 156, 316], np.float32), 0.99)]

    body = BodyDetector()
    monkeypatch.setattr(runtime, "_tracking_models", lambda *args: (body, None))
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.app.body.enabled = True
    settings.app.body.path = tmp_path / "body.onnx"
    settings.app.body.path.write_bytes(b"injected body detector")
    settings.runtime.inference_stride = 3
    manager.save_settings(settings)
    path = tmp_path / "body-face.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 320))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG encoder unavailable")
    for value in range(100, 180, 10):
        writer.write(np.full((320, 160, 3), value, np.uint8))
    writer.release()
    camera = manager.add_camera(CameraInput(name="Recording", source_type="video", source=str(path)))
    for replay in range(2):
        manager.start_camera(camera["id"])
        manager._cameras[camera["id"]].thread.join(5)
        record = manager.snapshot()["cameras"][0]
        assert record["status"] == "ended", record.get("error")
        assert record["frames"] == record["source_sequence"] == 8
        assert record["dropped_sequences"] == 0
        assert manager._cameras[camera["id"]].frame_pump is None
        assert body.calls == (replay + 1) * 8
        assert record["faces"][0]["tracking_kind"] == "body"
        assert record["recognition_calls"] > 0
        assert manager.preview_frame(camera["id"])[0] is not None


def test_uploaded_video_is_removed_only_after_its_last_camera_reference(manager, tmp_path):
    import uuid

    path = tmp_path / "uploads" / "videos" / uuid.uuid4().hex / "clip.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"managed recording")
    first = manager.add_camera(CameraInput(name="First", source_type="video", source=str(path)))
    second = manager.add_camera(CameraInput(name="Second", source_type="video", source=str(path)))
    manager.update_camera(first["id"], CameraInput(name="Renamed", source_type="video"))
    assert path.exists()
    manager.delete_camera(first["id"])
    assert path.exists()
    manager.delete_camera(second["id"])
    assert not path.exists()
    assert not path.parent.exists()


def test_replacing_video_cleans_managed_upload_but_keeps_external_file(manager, tmp_path):
    import uuid

    uploaded = tmp_path / "uploads" / "videos" / uuid.uuid4().hex / "uploaded.mp4"
    uploaded.parent.mkdir(parents=True)
    uploaded.write_bytes(b"managed recording")
    external = tmp_path / "original.mp4"
    external.write_bytes(b"user recording")
    camera = manager.add_camera(
        CameraInput(name="Recording", source_type="video", source=str(uploaded))
    )
    manager.update_camera(
        camera["id"], CameraInput(name="Recording", source_type="video", source=str(external))
    )
    assert not uploaded.exists()
    assert external.exists()
    manager.delete_camera(camera["id"])
    assert external.exists()


def test_uploaded_recording_survives_moving_saved_state(manager, tmp_path):
    import uuid

    relative = Path("uploads") / "videos" / uuid.uuid4().hex / "recording.mp4"
    original = tmp_path / relative
    original.parent.mkdir(parents=True)
    original.write_bytes(b"uploaded recording")
    camera = manager.add_camera(CameraInput(name="Recording", source_type="video", source=str(original)))
    saved = json.loads(manager._state_path.read_text(encoding="utf-8"))
    assert saved["cameras"][0]["source"] == relative.as_posix()
    moved = tmp_path / "moved"
    target = moved / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(original.read_bytes())
    (moved / "dashboard.json").write_text(json.dumps(saved), encoding="utf-8")
    restored = runtime.CameraManager(manager._settings.app, moved / "dashboard.json")
    try:
        assert restored._cameras[camera["id"]].record.source == str(target)
        restored.delete_camera(camera["id"])
        assert not target.exists()
        assert original.exists()
    finally:
        restored.close()


def test_replacing_ptz_camera_with_recording_disables_motor_control(manager, tmp_path):
    camera = manager.add_camera(CameraInput(
        name="Network camera", source_type="rtsp", source="rtsp://user:pass@camera/stream",
        ptz={"enabled": True, "auto_tracking": True},
    ))
    result = manager.update_camera(camera["id"], CameraInput(
        name="Recording", source_type="video", source=str(tmp_path / "clip.mp4"),
    ))
    ptz = manager.get_ptz(result["id"])["config"]
    assert not ptz["enabled"] and not ptz["auto_tracking"]
    assert manager._ensure_ptz(manager._cameras[camera["id"]]) is None


@pytest.mark.parametrize("quote", ['"', "'"])
def test_video_path_copied_with_enclosing_quotes_is_usable(quote):
    path = r"C:\Videos\A recording.mp4"
    camera = CameraInput(name="Recording", source_type="video", source=f" {quote}{path}{quote} ")
    assert camera.source == path


def test_enrollment_reports_rejections_and_deletion_resets_preview(manager):
    camera = register(manager)
    image = np.full((160, 160, 3), 127, np.uint8)
    result = manager.enroll("Student A", [image, np.zeros_like(image), np.zeros((2, 2), np.uint8)])
    assert result["accepted"] == 1
    assert result["skipped"] == 2
    assert len(result["rejections"]) == 2
    profile = manager.people()[0]
    assert {
        key: profile[key] for key in ("identity", "samples", "name", "role", "access_enabled")
    } == {
        "identity": "Student A",
        "samples": 1,
        "name": "Student A",
        "role": "Student",
        "access_enabled": True,
    }
    assert (
        Gallery.load(manager._settings.app.recognition.gallery, FakeRecognizer.fingerprint).size
        == 1
    )
    manager._cameras[camera["id"]].jpeg = b"old annotated identity"
    manager.delete_person("Student A")
    assert manager.people() == []
    assert manager.frame(camera["id"]) is None
    assert (
        Gallery.load(manager._settings.app.recognition.gallery, FakeRecognizer.fingerprint).size
        == 0
    )


def test_missing_weights_do_not_block_setup_snapshot(manager):
    manager._settings.app.detector.path.unlink()
    snapshot = manager.snapshot()
    assert not snapshot["runtime"]["models_ready"]
    assert snapshot["runtime"]["model_errors"]
    assert manager.people() == []
    with pytest.raises(RuntimeError, match="weights are missing"):
        manager.enroll("Student", [np.ones((160, 160, 3), np.uint8)])


def test_decoder_that_remains_alive_blocks_capacity_and_edits(manager, monkeypatch):
    class StuckSource(WaitingSource):
        is_alive = True

    monkeypatch.setattr(runtime, "FrameSource", StuckSource)
    monkeypatch.setattr(manager, "_shutdown_timeout", lambda: 0.01)
    first = register(manager)
    manager.start_camera(first["id"])
    wait_until(lambda: manager._cameras[first["id"]].source is not None)
    with pytest.raises(RuntimeError, match="still stopping"):
        manager.stop_camera(first["id"])
    assert manager.snapshot()["metrics"]["running_cameras"] == 1
    with pytest.raises(ValueError, match="Stop all cameras"):
        manager.save_settings(DashboardSettings.model_validate(manager.get_settings()))
    with pytest.raises(RuntimeError):
        manager.delete_camera(first["id"])
    manager._cameras[first["id"]].source.is_alive = False


def test_event_ring_is_bounded_and_identity_events_are_deduplicated(manager):
    camera_id = register(manager)["id"]
    camera = manager._cameras[camera_id]
    for track in range(220):
        camera.faces = [{"track_id": track, "identity": "Student A", "similarity": 0.9}]
        manager._record_events(camera, 0, "2026-10-31T00:00:00+00:00")
        manager._record_events(camera, 0, "2026-10-31T00:00:00+00:00")
    assert len(manager.snapshot()["events"]) == 200
    assert len(camera.seen) == 220


def test_worker_publishes_inside_gallery_transaction(manager, monkeypatch):
    published = threading.Event()
    checked = []

    class OneFrameSource(WaitingSource):
        def read(self, stop):
            if published.is_set():
                return None
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                1,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    original = manager._record_events

    def record(camera, epoch, timestamp):
        # This must run in the same transaction as inference, so a gallery
        # replacement cannot publish an identity after that identity is deleted.
        checked.append(manager._process_lock._is_owned())
        original(camera, epoch, timestamp)
        published.set()

    monkeypatch.setattr(runtime, "FrameSource", OneFrameSource)
    monkeypatch.setattr(manager, "_record_events", record)
    manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
    camera = register(manager)
    manager.start_camera(camera["id"])
    assert published.wait(2)
    manager.delete_person("Student A")
    assert checked == [True]
    assert manager.snapshot()["cameras"][0]["faces"] == []
    assert manager.frame(camera["id"]) is None
    assert manager.snapshot()["events"] == []


def test_two_workers_share_models_but_have_independent_tracks(manager, monkeypatch):
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = 2
    manager.save_settings(settings)
    loads = []

    def load_models(*args):
        loads.append(True)
        return FakeDetector(), FakeRecognizer()

    class OneFrameSource(WaitingSource):
        def __init__(self, config):
            super().__init__(config)
            self.delivered = False

        def read(self, stop):
            if self.delivered:
                return None
            self.delivered = True
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                1,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    monkeypatch.setattr(runtime, "_models", load_models)
    monkeypatch.setattr(runtime, "FrameSource", OneFrameSource)
    manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
    first = manager.add_camera(CameraInput(name="North", source_type="webcam", source="0"))
    second = manager.add_camera(CameraInput(name="South", source_type="webcam", source="1"))
    manager.start_all()
    wait_until(lambda: all(c["status"] == "ended" for c in manager.snapshot()["cameras"]))
    one, two = manager._cameras[first["id"]], manager._cameras[second["id"]]
    assert len(loads) == 1
    assert one.pipeline is not two.pipeline
    assert one.pipeline.tracker is not two.pipeline.tracker
    assert one.pipeline.tracklets is not two.pipeline.tracklets
    assert one.faces[0]["track_id"] == two.faces[0]["track_id"] == 1
    events = manager.snapshot()["events"]
    assert {event["camera_id"] for event in events} == {first["id"], second["id"]}


def test_saved_profiles_are_visible_before_models_load(manager, monkeypatch):
    stored = Gallery("previous-model")
    stored.add("Existing Student", np.array([1, 0, 0], np.float32))
    stored.save(manager._settings.app.recognition.gallery)

    def no_model_load(*args):
        raise AssertionError("Setup/status must not initialize a model")

    monkeypatch.setattr(runtime, "_models", no_model_load)
    restored = runtime.CameraManager(manager._settings.app, manager._state_path)
    try:
        profile = restored.people()[0]
        assert {
            key: profile[key] for key in ("identity", "samples", "name", "role", "enrollment_ready")
        } == {
            "identity": "Existing Student",
            "samples": 1,
            "name": "Existing Student",
            "role": "Student",
            "enrollment_ready": True,
        }
        assert restored.snapshot()["runtime"]["enrolled_count"] == 1
        assert not restored.snapshot()["runtime"]["models_loaded"]
        assert restored._gallery is None
    finally:
        restored.close()


def test_incompatible_gallery_has_recovery_guidance_and_is_preserved(manager):
    path = manager._settings.app.recognition.gallery
    stored = Gallery("previous-model")
    stored.add("Existing Student", np.array([1, 0, 0], np.float32))
    stored.save(path)
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="Gallery incompatible.*new gallery file"):
        manager.enroll("New Student", [np.full((160, 160, 3), 127, np.uint8)])
    assert path.read_bytes() == original
    assert "old gallery is preserved" in manager.snapshot()["runtime"]["model_errors"][0]


def test_timing_histories_and_stage_names_are_bounded(manager):
    camera_id = register(manager)["id"]
    camera = manager._cameras[camera_id]
    with manager._lock:
        for value in range(runtime.TIMING_HISTORY_LIMIT + 20):
            camera.record_timings({"pipeline": float(value)})
        camera.record_timings({"pipeline": float("nan"), "capture_wait": -1.0})
        camera.record_timings({f"unrecognized_stage_{index}": 1.0 for index in range(200)})
    result = manager.snapshot()["cameras"][0]
    assert result["timing_samples"] == {"pipeline": runtime.TIMING_HISTORY_LIMIT}
    assert result["timings_ms"]["pipeline"] == runtime.TIMING_HISTORY_LIMIT + 19
    assert set(camera.timing_history) == {"pipeline"}
    assert len(camera.timing_history["pipeline"]) == runtime.TIMING_HISTORY_LIMIT
    assert result["timing_mean_ms"]["pipeline"] < result["timing_p95_ms"]["pipeline"]
    assert result["timing_p95_ms"]["pipeline"] <= result["timings_ms"]["pipeline"]
    persisted = json.loads(manager._state_path.read_text(encoding="utf-8"))
    assert "timings_ms" not in persisted["cameras"][0]
    assert "raw" not in persisted["cameras"][0]


def test_telemetry_resets_on_start_and_camera_edit(manager, monkeypatch):
    monkeypatch.setattr(runtime, "FrameSource", WaitingSource)
    camera_id = register(manager)["id"]
    camera = manager._cameras[camera_id]
    with manager._lock:
        camera.record_timings({"pipeline": 20.0})
        camera.source_sequence = camera.dropped_sequences = camera.recognition_calls = 7
        camera.preview_frames = 4
    manager.start_camera(camera_id)
    wait_until(lambda: camera.source is not None)
    started = manager.snapshot()["cameras"][0]
    assert started["timings_ms"] == started["timing_p95_ms"] == {}
    assert started["source_sequence"] == started["dropped_sequences"] == 0
    assert started["recognition_calls"] == started["preview_frames"] == 0
    manager.stop_camera(camera_id)
    with manager._lock:
        camera.record_timings({"pipeline": 30.0})
        camera.source_sequence = 4
    edited = manager.update_camera(
        camera_id, CameraInput(name="Renamed", source_type="webcam", source="")
    )
    assert edited["timings_ms"] == edited["timing_samples"] == {}
    assert edited["source_sequence"] == edited["processed_frames"] == 0


def test_skipped_decoded_sequences_and_recognition_calls_are_counted(manager, monkeypatch):
    class SkippingSource(WaitingSource):
        def __init__(self, config):
            super().__init__(config)
            self.sequences = iter((3, 7, 8))

        def read(self, stop):
            sequence = next(self.sequences, None)
            if sequence is None:
                return None
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                sequence,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    monkeypatch.setattr(runtime, "FrameSource", SkippingSource)
    camera_id = register(manager)["id"]
    manager.start_camera(camera_id)
    wait_until(lambda: manager.snapshot()["cameras"][0]["status"] == "ended")
    result = manager.snapshot()["cameras"][0]
    assert result["source_sequence"] == 8
    assert result["processed_frames"] == result["recognition_calls"] == 3
    assert result["dropped_sequences"] == 5
    assert result["timing_samples"]["frame_age_at_inference"] == 3


def test_snapshot_does_not_acquire_the_model_lock(manager):
    register(manager)
    completed = threading.Event()

    def read_state():
        manager.snapshot()
        completed.set()

    with manager._process_lock:
        reader = threading.Thread(target=read_state, daemon=True)
        reader.start()
        assert completed.wait(2), "Snapshot waited for the model inference lock"
    reader.join(timeout=2)


def test_preview_work_does_not_block_another_cameras_inference(manager, monkeypatch):
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.max_active_cameras = 2
    manager.save_settings(settings)
    encoding_started, release_encoding = threading.Event(), threading.Event()

    class OneFrameSource(WaitingSource):
        def __init__(self, config):
            super().__init__(config)
            self.delivered = False

        def read(self, stop):
            if self.delivered:
                return None
            self.delivered = True
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                1,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    original = runtime._encode_preview
    first = register(manager)
    second = register(manager)

    def slow_preview(image, width, quality):
        assert not manager._process_lock._is_owned()
        if threading.current_thread().name == f"camera-{first['id'][:8]}":
            encoding_started.set()
            assert release_encoding.wait(3)
        return original(image, width, quality)

    monkeypatch.setattr(runtime, "FrameSource", OneFrameSource)
    monkeypatch.setattr(runtime, "_encode_preview", slow_preview)
    try:
        manager.start_camera(first["id"])
        assert encoding_started.wait(2)
        manager.start_camera(second["id"])
        wait_until(lambda: manager._cameras[second["id"]].frames == 1)
        assert manager.frame(second["id"]) is not None
    finally:
        release_encoding.set()
    wait_until(lambda: all(c["status"] == "ended" for c in manager.snapshot()["cameras"]))
    assert manager.frame(first["id"]) is not None


def test_gallery_change_during_preview_cannot_restore_deleted_identity(manager, monkeypatch):
    encoding_started, release_encoding = threading.Event(), threading.Event()

    class OneFrameSource(WaitingSource):
        def __init__(self, config):
            super().__init__(config)
            self.delivered = False

        def read(self, stop):
            if self.delivered:
                return None
            self.delivered = True
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                1,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    original = runtime._encode_preview

    def slow_preview(image, width, quality):
        preview = original(image, width, quality)
        encoding_started.set()
        assert release_encoding.wait(3)
        return preview

    monkeypatch.setattr(runtime, "FrameSource", OneFrameSource)
    monkeypatch.setattr(runtime, "_encode_preview", slow_preview)
    manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
    camera = register(manager)
    try:
        manager.start_camera(camera["id"])
        assert encoding_started.wait(2)
        assert manager._cameras[camera["id"]].faces[0]["identity"] == "Student A"
        manager.delete_person("Student A")
        assert manager._cameras[camera["id"]].faces == []
    finally:
        release_encoding.set()
    wait_until(lambda: manager._cameras[camera["id"]].status == "ended")
    assert manager.frame(camera["id"]) is None
    assert manager._cameras[camera["id"]].preview_frames == 0
    assert manager.snapshot()["events"] == []


@pytest.mark.parametrize("duration", [0.0, 0.005, 0.030, 0.100])
def test_frame_pacing_uses_a_deadline_and_short_sleeps(monkeypatch, duration):
    clock = SimpleNamespace(now=10.0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        # Model small scheduler overshoot; it must not accumulate into later
        # requested sleeps, which are recomputed against the absolute deadline.
        clock.now += seconds + 0.0005

    monkeypatch.setattr(
        runtime, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=sleep)
    )
    runtime._wait_until(threading.Event(), 10.0 + duration)
    assert all(0 < seconds <= 0.010 for seconds in clock.sleeps)
    assert 10.0 + duration <= clock.now <= 10.0 + duration + 0.000501


def test_frame_pacing_cancels_between_sleeps(monkeypatch):
    stop = threading.Event()
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        stop.set()

    monkeypatch.setattr(runtime, "time", SimpleNamespace(perf_counter=lambda: 10.0, sleep=sleep))
    runtime._wait_until(stop, 11.0)
    assert sleeps == [0.010]
    runtime._wait_until(stop, 11.0)
    assert sleeps == [0.010]


def test_matching_preview_budget_keeps_frames_despite_inference_jitter(manager, monkeypatch):
    class JitterDetector(FakeDetector):
        calls = 0

        def detect(self, image):
            self.calls += 1
            time.sleep(0.020 if self.calls % 2 else 0.001)
            return super().detect(image)

    class SixFrames(WaitingSource):
        def __init__(self, config):
            super().__init__(config)
            self.sequence = 0

        def read(self, stop):
            if self.sequence == 6:
                return None
            self.sequence += 1
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                self.sequence,
                0,
                "2026-10-31T00:00:00+00:00",
                time.perf_counter(),
            )

    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.preview_fps = settings.runtime.target_fps = 30
    manager.save_settings(settings)
    monkeypatch.setattr(runtime, "_models", lambda *args: (JitterDetector(), FakeRecognizer()))
    monkeypatch.setattr(runtime, "FrameSource", SixFrames)
    camera = register(manager)
    manager.start_camera(camera["id"])
    wait_until(lambda: manager._cameras[camera["id"]].status == "ended")
    observed = manager.snapshot()["cameras"][0]
    assert observed["processed_frames"] == observed["preview_frames"] == 6
