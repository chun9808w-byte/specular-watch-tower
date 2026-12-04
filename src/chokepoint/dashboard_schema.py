"""Persisted local dashboard settings and camera registration contracts."""

from __future__ import annotations

import copy
import logging
import uuid
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from .config import AppConfig, PTZConfig, StrictConfig
from .facility import CameraZone, FacilitySettings


class RuntimeOptions(StrictConfig):
    max_active_cameras: int = Field(1, ge=1, le=10)
    target_fps: float = Field(20, ge=1, le=30)
    preview_fps: float = Field(20, ge=1, le=30)
    inference_stride: int = Field(3, ge=1, le=30)
    jpeg_quality: int = Field(80, ge=30, le=95)
    preview_width: int = Field(960, ge=320, le=1920)
    batching_enabled: bool = False
    max_batch_size: int = Field(4, ge=1, le=4)
    batch_wait_ms: float = Field(5, ge=0, le=20)


class DashboardSettings(StrictConfig):
    app: AppConfig = Field(default_factory=lambda: AppConfig.model_validate({
        "device": "cpu",
        "source": {"fps": 20},
        "detector": {"path": "models/scrfd_2.5g_bnkps.onnx", "score_threshold": 0.55},
        "body": {"enabled": True},
        "recognition": {"path": "models/w600k_mbf.onnx", "gallery": "data/gallery_mbf.npz"},
    }))
    runtime: RuntimeOptions = Field(default_factory=RuntimeOptions)
    facility: FacilitySettings = Field(default_factory=FacilitySettings)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_gpu_profile(cls, value):
        if not isinstance(value, dict):
            return value
        app, runtime = value.get("app"), value.get("runtime", {})
        if (
            not isinstance(app, dict) or not isinstance(runtime, dict)
            or app.get("device") not in {"auto", "tensorrt"}
            or "inference_stride" in runtime
        ):
            return value
        value = copy.deepcopy(value)
        app = value["app"]
        app["device"] = "cpu"
        previous_recognition = app.get("recognition", {})
        previous_model = str(previous_recognition.get("path", ""))
        keeps_mbf_gallery = previous_model.replace("\\", "/").rsplit("/", 1)[-1].lower() == (
            "w600k_mbf.onnx"
        )
        updates = {
            "source": {"fps": 20},
            "detector": {
                "path": "models/scrfd_2.5g_bnkps.onnx", "input_size": [416, 416],
                "score_threshold": .55,
            },
            "body": {"enabled": True, "input_size": [416, 416]},
            "motion": {"enabled": False},
            "quality": {"min_face_size": 40, "min_detection_score": .55},
            "recognition": {
                "path": "models/w600k_mbf.onnx", "family": "arcface",
                "gallery": "data/gallery_mbf.npz", "margin": .06, "confirm_matches": 3,
            },
        }
        if keeps_mbf_gallery:
            updates["recognition"].pop("path")
            updates["recognition"].pop("gallery")
        else:
            logging.getLogger(__name__).warning(
                "CPU mode now uses MobileFaceNet and its separate gallery. "
                "Enroll references for this model; the earlier model's gallery is preserved."
            )
        for name, settings in updates.items():
            app.setdefault(name, {}).update(settings)
        value.setdefault("runtime", {}).update(
            max_active_cameras=1, target_fps=20, preview_fps=20,
            inference_stride=3, batching_enabled=False,
        )
        return value

    @model_validator(mode="after")
    def armed_requires_human_detection(self):
        if self.facility.armed and not self.facility.human_detection_enabled:
            raise ValueError("Enable human detection before arming the lab")
        return self


class CameraInput(StrictConfig):
    name: str = Field(min_length=1, max_length=80)
    location: str = Field(default="", max_length=120)
    source_type: Literal["ip_camera", "rtsp", "webcam", "video"] = "rtsp"
    source: str = Field(default="", max_length=2048)
    roi: list[tuple[float, float]] = Field(default_factory=list)
    enabled: bool = True
    restricted_zones: list[CameraZone] = Field(default_factory=list, max_length=20)
    ptz: PTZConfig = Field(default_factory=PTZConfig)

    @model_validator(mode="before")
    @classmethod
    def normalize_copied_video_path(cls, value):
        if isinstance(value, dict) and value.get("source_type") == "video":
            source = value.get("source")
            if isinstance(source, str):
                source = source.strip()
                if len(source) >= 2 and source[0] == source[-1] and source[0] in {"\"", "'"}:
                    return {**value, "source": source[1:-1]}
        return value

    @model_validator(mode="after")
    def validate_camera(self):
        if not self.name.strip():
            raise ValueError("Camera name cannot be blank")
        # An empty source is allowed only for edits; add_camera rejects it.
        if self.source:
            if self.source_type == "ip_camera":
                self._validate_ip_stream()
            if self.source_type == "webcam" and not self.source.isdecimal():
                raise ValueError("Webcam source must be a nonnegative device index")
            if self.source_type == "rtsp" and not self.source.lower().startswith(
                ("rtsp://", "rtsps://")
            ):
                raise ValueError("RTSP source must start with rtsp:// or rtsps://")
            if self.source_type == "video" and "://" in self.source:
                raise ValueError("Video source must be a local file path")
        # Reuse the same normalized polygon validation as the recognition pipeline.
        AppConfig(roi=self.roi)
        if len({zone.id for zone in self.restricted_zones}) != len(self.restricted_zones):
            raise ValueError("Restricted zone IDs must be unique per camera")
        return self

    def _validate_ip_stream(self) -> None:
        message = (
            "IP stream source must be an absolute rtsp://, rtsps://, http:// or https:// "
            "URL with a hostname and an optional port from 1 to 65535. "
            "Encode spaces and special characters in credentials or paths."
        )
        if any(char.isspace() or ord(char) < 32 or 127 <= ord(char) <= 159 for char in self.source):
            raise ValueError(message)
        try:
            url = urlsplit(self.source)
            if (
                url.scheme not in {"rtsp", "rtsps", "http", "https"}
                or not url.netloc
                or not url.hostname
                or url.netloc.rsplit("@", 1)[-1].endswith(":")
                or (url.port is not None and not 1 <= url.port <= 65535)
            ):
                raise ValueError(message)
        except ValueError:
            raise ValueError(message) from None


class CameraRecord(CameraInput):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)


class PTZSettingsUpdate(StrictConfig):
    enabled: bool | None = None
    auto_tracking: bool | None = None
    home_preset_id: str | None = Field(None, min_length=1, max_length=64)
    pan_step_degrees: float | None = Field(None, gt=0, le=45)
    tilt_step_degrees: float | None = Field(None, gt=0, le=30)
    deadzone_fraction: float | None = Field(None, ge=0.05, le=0.9)
    cooldown_seconds: float | None = Field(None, ge=0.5, le=10)
    settle_seconds: float | None = Field(None, ge=0.4, le=5)
    idle_home_seconds: float | None = Field(None, ge=1, le=600)
    max_follow_seconds: float | None = Field(None, ge=1, le=30)
    home_dwell_seconds: float | None = Field(None, ge=1, le=60)


class PTZCommand(StrictConfig):
    command: Literal['up', 'down', 'left', 'right', 'home', 'probe']
