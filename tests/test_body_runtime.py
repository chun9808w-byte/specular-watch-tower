"""Body-mode worker, metadata, SQL isolation and evidence-image integration."""

import time
from datetime import UTC, datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

import chokepoint.dashboard_runtime as runtime
from chokepoint.body_models import BodyDetection
from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig, load_config
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.decisions import DecisionService
from chokepoint.models import FACE_TEMPLATE
from chokepoint.types import Detection


def test_optional_tracking_configuration_is_explicit_and_paths_are_config_relative(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("body:\n  enabled: true\n", encoding="utf-8")
    config = load_config(path)
    assert config.body.path == tmp_path / "models/yolo11n.onnx"
    assert config.body_reid.path == tmp_path / "models/osnet_x0_25.onnx"
    assert not config.body_reid.enabled
    assert not AppConfig().body.enabled
    with pytest.raises(ValidationError, match="requires body tracking"):
        AppConfig.model_validate({"body_reid": {"enabled": True}})
    with pytest.raises(ValidationError, match="Body threshold"):
        AppConfig.model_validate({"body": {"enabled": True, "score_threshold": 0.8}})


def test_missing_enabled_body_weight_is_not_reported_as_ready(tmp_path):
    config = AppConfig(device="cpu")
    config.body.enabled = True
    config.body.path = tmp_path / "missing-body.onnx"
    for section in (config.detector, config.recognition):
        section.path = tmp_path / f"{type(section).__name__}.onnx"
        section.path.write_bytes(b"synthetic model placeholder")
    config.recognition.gallery = tmp_path / "gallery.npz"
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    try:
        state = manager.snapshot()["runtime"]
        assert not state["models_ready"]
        assert state["tracking_mode"] == "body"
        assert "Body ONNX weights are missing." in state["model_errors"]
        with pytest.raises(RuntimeError, match="Body ONNX weights"):
            manager._ensure_models()
    finally:
        manager.close()


def test_worker_retains_verified_body_when_face_turns_away_without_extra_sql(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.body.enabled = True
    config.quality.edge_margin_px = 0
    config.quality.min_face_size = 32
    config.quality.min_blur_variance = 0
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.supervision.delivery_mode = "dashboard"
    for index, section in enumerate((config.detector, config.recognition, config.body)):
        section.path = tmp_path / f"model-{index}.onnx"
        section.path.write_bytes(b"injected synthetic model")

    class FaceDetector:
        session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        calls = 0

        def detect(self, frame):
            self.calls += 1
            return (
                [
                    Detection(
                        np.array([32, 24, 144, 136], np.float32), 0.99, FACE_TEMPLATE + [32, 24]
                    )
                ]
                if self.calls <= 3
                else []
            )

    class Recognizer:
        fingerprint = "synthetic:body-runtime"
        calls = 0

        def embed(self, frame, keypoints):
            self.calls += 1
            return np.array([1.0, 0.0], np.float32)

    class BodyDetector:
        def detect(self, frame):
            return [BodyDetection(np.array([16, 8, 180, 312], np.float32), 0.99)]

    class Frames:
        live, is_alive = True, False

        def __init__(self, config):
            self.sequence = 0

        def __enter__(self):
            return self

        def read(self, stop):
            if self.sequence >= 8 or stop.is_set():
                return None
            self.sequence += 1
            return FramePacket(
                np.full((320, 240, 3), 127, np.uint8),
                self.sequence,
                0,
                datetime.now(UTC).isoformat(),
                time.perf_counter(),
            )

        def close(self, timeout=1):
            pass

    detector, recognizer = FaceDetector(), Recognizer()
    monkeypatch.setattr(runtime, "_models", lambda *_: (detector, recognizer))
    monkeypatch.setattr(runtime, "_tracking_models", lambda *_: (BodyDetector(), None))
    monkeypatch.setattr(runtime, "FrameSource", Frames)
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    try:
        settings = DashboardSettings.model_validate(manager.get_settings())
        settings.runtime.target_fps = settings.runtime.preview_fps = 30
        settings.runtime.inference_stride = 1
        manager.save_settings(settings)
        assert (
            manager.enroll("Synthetic Student", [np.full((320, 240, 3), 127, np.uint8)])["accepted"]
            == 1
        )
        detector.calls = recognizer.calls = 0
        camera = manager.add_camera(
            CameraInput(name="Synthetic lab", source_type="webcam", source="0")
        )
        manager.start_camera(camera["id"])
        manager._cameras[camera["id"]].thread.join(5)
        state = manager.snapshot()["cameras"][0]
        assert state["status"] == "ended", state.get("error")
        assert state["frames"] == 8
        observation = state["faces"][0]
        assert observation["status"] == "AUTHORIZED" and observation["recognition_locked"]
        assert observation["tracking_kind"] == "body" and not observation["face_visible"]
        assert observation["bbox"] == [16, 8, 180, 312]
        assert observation["face_bbox"] is None
        assert observation["samples"] == recognizer.calls == detector.calls == 3
        assert observation["face_locked"] and observation["recognition_status"] == "RECOGNIZED"
        assert manager.sessions()["active"]["count"] == 1
        assert manager.attendance() == []
        sessions = manager.sessions()
        assert sessions["sessions"] == []
        assert len(sessions["entered"]) == 1 and sessions["entered"][0]["event"] == "ENTERED"
        assert manager._decisions.flush(2, include_delivery=False)
        assert manager.alerts()["alerts"] == []
        jpeg, overlay = manager.preview_frame(camera["id"])
        assert overlay["faces"][0]["tracking_kind"] == "body"
        assert overlay["faces"][0]["face_bbox"] is None
        assert overlay["faces"][0]["recognition_locked"]
        assert overlay["faces"][0]["face_locked"]
        assert overlay["faces"][0]["recognition_status"] == "RECOGNIZED"
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert np.all(decoded == 127)  # Body rectangles remain separate SVG metadata.
        assert "body_detect" in state["timings_ms"]
    finally:
        manager.close()


def test_unknown_body_evidence_keeps_distinct_face_person_and_full_frame(tmp_path):
    service = DecisionService(tmp_path / "events.sqlite3", tmp_path / "images")
    service.configure({"delivery_mode": "dashboard"})
    event = {
        "id": "body-evidence",
        "camera_id": "synthetic-camera",
        "track_id": 1,
        "time": datetime.now(UTC).isoformat(),
        "status": "UNAUTHORIZED",
        "samples": 5,
        "model_fingerprint": "synthetic-model",
    }
    image = np.zeros((240, 320, 3), np.uint8)
    image[10:220, 30:130] = [0, 180, 0]
    image[20:50, 55:85] = [0, 0, 220]
    try:
        assert service.submit_unknown(
            event, np.array([1.0, 0.0]), image, [55, 20, 85, 50], body_bbox=[30, 10, 130, 220]
        )
        assert service.flush(3, include_delivery=False)
        person = cv2.imdecode(np.frombuffer(service.image(event["id"]), np.uint8), 1)
        face = cv2.imdecode(np.frombuffer(service.image(event["id"], "face"), np.uint8), 1)
        full = cv2.imdecode(np.frombuffer(service.image(event["id"], "frame"), np.uint8), 1)
        assert person.shape[:2] == (210, 100)
        assert face.shape[:2] == (30, 30)
        assert full.shape[:2] == (240, 320)
    finally:
        service.close()
