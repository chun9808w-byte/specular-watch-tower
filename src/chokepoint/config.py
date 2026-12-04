from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SourceConfig(StrictConfig):
    value: str | int = 0
    env: str = "CHOKEPOINT_SOURCE"
    live: bool | None = None
    fps: int = Field(30, ge=1, le=240)
    open_timeout_ms: int = Field(5000, ge=100, le=60000)
    read_timeout_ms: int = Field(5000, ge=100, le=60000)
    reconnect_attempts: int = Field(5, ge=0, le=100)
    reconnect_delay_seconds: float = Field(1.0, ge=0.1, le=30)


class PTZConfig(StrictConfig):
    """Per-camera motor options. Credentials are resolved locally at runtime."""

    enabled: bool = False
    auto_tracking: bool = False
    protocol: Literal["onvif"] = "onvif"
    host: str = Field("", max_length=253)
    port: int = Field(2020, ge=1, le=65535)
    username_env: str = Field("TAPO_USER", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    password_env: str = Field("TAPO_PASSWORD", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    home_preset_id: str = Field("1", min_length=1, max_length=64)
    cooldown_seconds: float = Field(0.5, ge=0.5, le=10)
    settle_seconds: float = Field(0.4, ge=0.4, le=5)
    idle_home_seconds: float = Field(8, ge=1, le=600)
    max_follow_seconds: float = Field(5, ge=1, le=30)
    home_dwell_seconds: float = Field(5, ge=1, le=60)
    lost_target_search_seconds: float = Field(3, ge=0, le=5)
    lost_target_max_steps: int = Field(3, ge=0, le=5)
    pan_step_degrees: float = Field(10, gt=0, le=45)
    tilt_step_degrees: float = Field(5, gt=0, le=30)
    deadzone_fraction: float = Field(0.4, ge=0.05, le=0.9)
    manual_override_seconds: float = Field(5, ge=5, le=60)
    invert_pan: bool = False
    invert_tilt: bool = False
    relative_move_units: Literal["auto", "degrees", "normalized"] = "auto"
    # Used for normalized relative spaces and continuous velocity. The C200's
    # degree-valued relative range is detected separately in auto mode.
    pan_units_per_degree: float = Field(1 / 180, gt=0, le=1)
    tilt_units_per_degree: float = Field(1 / 90, gt=0, le=1)
    request_timeout_seconds: float = Field(3, ge=0.5, le=10)


class DetectorConfig(StrictConfig):
    path: Path = Path("models/det_10g.onnx")
    input_size: tuple[int, int] = (416, 416)
    score_threshold: float = Field(0.1, ge=0.1, lt=1)
    nms_threshold: float = Field(0.4, gt=0, lt=1)

    @model_validator(mode="after")
    def valid_size(self):
        if any(v < 32 or v % 32 for v in self.input_size):
            raise ValueError("Detector width/height must be positive multiples of 32")
        return self


class TrackerConfig(StrictConfig):
    activation_threshold: float = Field(0.5, gt=0.1, lt=0.9)
    lost_track_buffer: int = Field(30, ge=1, le=600)
    matching_threshold: float = Field(0.8, gt=0, le=1)
    minimum_consecutive_frames: int = Field(1, ge=1, le=30)


class BodyConfig(DetectorConfig):
    enabled: bool = False
    path: Path = Path("models/yolo11n.onnx")
    nms_threshold: float = Field(0.45, gt=0, lt=1)


class BodyReIDConfig(StrictConfig):
    enabled: bool = False
    path: Path = Path("models/osnet_x0_25.onnx")
    similarity_threshold: float = Field(0.85, ge=0.5, le=1)
    margin: float = Field(0.1, ge=0.01, le=2)
    ttl_seconds: int = Field(30, ge=1, le=300)
    max_entries: int = Field(256, ge=1, le=2048)
    every_n_frames: int = Field(10, ge=1, le=120)


class MotionConfig(StrictConfig):
    enabled: bool = False
    algorithm: Literal["mog2", "absdiff"] = "mog2"
    width: int = Field(320, ge=64, le=640)
    pixel_threshold: float = Field(20, ge=1, le=255)
    min_changed_fraction: float = Field(0.01, ge=0.0001, le=1)
    check_interval_seconds: float = Field(1.0, ge=0.1, le=10)
    hold_seconds: float = Field(1.0, ge=0, le=30)
    warmup_frames: int = Field(3, ge=1, le=30)


class TensorRTConfig(StrictConfig):
    cache_path: Path = Path("runs/tensorrt-cache")
    fp16: bool = False
    workspace_mb: int = Field(512, ge=64, le=2048)
    builder_optimization_level: int = Field(0, ge=0, le=5, strict=True)
    timing_cache: bool = True


class QualityConfig(StrictConfig):
    edge_margin_px: int = Field(30, ge=0, le=512)
    min_face_size: int = Field(40, ge=8)
    min_detection_score: float = Field(0.55, ge=0, le=1)
    min_blur_variance: float = Field(40, ge=0)
    max_yaw_ratio: float = Field(0.35, gt=0)
    min_pitch_ratio: float = Field(0.15, ge=0, le=1)
    max_pitch_ratio: float = Field(0.85, ge=0, le=1)
    max_roll_degrees: float = Field(30, ge=0, le=90)

    @model_validator(mode="after")
    def valid_pitch(self):
        if self.min_pitch_ratio >= self.max_pitch_ratio:
            raise ValueError("min_pitch_ratio must be less than max_pitch_ratio")
        return self


class RecognitionConfig(StrictConfig):
    path: Path = Path("models/w600k_r50.onnx")
    family: Literal["arcface", "adaface"] = "arcface"
    gallery: Path = Path("data/gallery.npz")
    threshold: float = Field(0.45, ge=-1, le=1)
    margin: float = Field(0.06, ge=0, le=2)
    ema_alpha: float = Field(0.3, gt=0, le=1)
    min_samples: int = Field(3, ge=1)
    confirm_matches: int = Field(3, ge=1)
    max_idle_frames: int = Field(90, ge=1)
    every_n_frames: int = Field(3, ge=1)
    acquisition_every_n_frames: int = Field(1, ge=1, le=30)
    unknown_min_samples: int = Field(5, ge=3, le=100)
    unknown_threshold: float = Field(0.38, ge=-1, le=1)
    lock_authorized: bool = True

    @model_validator(mode="after")
    def valid_decisions(self):
        if self.unknown_threshold >= self.threshold:
            raise ValueError("Unknown threshold must be lower than the authorization threshold")
        if self.unknown_min_samples < self.min_samples:
            raise ValueError("Unknown samples must be at least the authorization sample count")
        if self.lock_authorized and self.min_samples < 3:
            raise ValueError("Locked authorization requires at least three clean samples")
        return self


class SessionConfig(StrictConfig):
    enabled: bool = True
    ttl_seconds: int = Field(900, ge=60, le=3600)
    max_sessions: int = Field(4096, ge=1, le=8192)
    rejoin_threshold: float = Field(0.65, ge=0.5, le=1)
    rejoin_margin: float = Field(0.12, ge=0.01, le=2)
    record_mode: Literal["expiry_only", "daily_and_sessions"] = "expiry_only"


class SupervisionConfig(StrictConfig):
    enabled: bool = True
    unknown_cooldown_seconds: int = Field(600, ge=1, le=86400)
    unknown_similarity_threshold: float = Field(0.6, gt=0, le=1)
    max_unknown_cache: int = Field(2048, ge=1, le=8192)
    delivery_mode: Literal["dashboard", "webhook", "telegram"] = "webhook"
    webhook_url_env: str = Field(
        "CHOKEPOINT_ALERT_WEBHOOK_URL",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    webhook_token_env: str = Field(
        "CHOKEPOINT_ALERT_WEBHOOK_TOKEN",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    telegram_bot_token_env: str = Field(
        "CHOKEPOINT_TELEGRAM_BOT_TOKEN",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    telegram_chat_id_env: str = Field(
        "CHOKEPOINT_TELEGRAM_CHAT_ID",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )
    image_retention_days: int = Field(7, ge=1, le=365)
    max_alert_images: int = Field(500, ge=1, le=5000)


class AppConfig(StrictConfig):
    device: Literal["auto", "cpu", "cuda"] = "cpu"
    source: SourceConfig = Field(default_factory=SourceConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    body: BodyConfig = Field(default_factory=BodyConfig)
    body_reid: BodyReIDConfig = Field(default_factory=BodyReIDConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    tensorrt: TensorRTConfig = Field(default_factory=TensorRTConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    recognition: RecognitionConfig = Field(default_factory=RecognitionConfig)
    supervision: SupervisionConfig = Field(default_factory=SupervisionConfig)
    sessions: SessionConfig = Field(default_factory=SessionConfig)
    # Normalized polygon, 3+ vertices. Empty means full frame.
    roi: list[tuple[float, float]] = Field(default_factory=list)
    output: Path = Path("runs/observations.jsonl")

    @field_validator("device", mode="before")
    @classmethod
    def migrate_retired_device(cls, value):
        # Accept saved installations without loading or downloading retired engines.
        return "cpu" if value == "tensorrt" else value

    @model_validator(mode="after")
    def valid_relationships(self):
        if (
            not self.body.enabled
            and self.detector.score_threshold > self.tracker.activation_threshold
        ):
            raise ValueError("Detector threshold must not exceed tracker activation threshold")
        if self.body.enabled and self.body.score_threshold > self.tracker.activation_threshold:
            raise ValueError("Body threshold must not exceed tracker activation threshold")
        if self.body_reid.enabled and not self.body.enabled:
            raise ValueError("Appearance Re-ID requires body tracking to be enabled")
        if self.roi:
            if len(self.roi) < 3 or any(not 0 <= v <= 1 for point in self.roi for v in point):
                raise ValueError("ROI must contain 3+ normalized vertices in [0,1]")
            area = (
                abs(
                    sum(
                        x1 * y2 - x2 * y1
                        for (x1, y1), (x2, y2) in zip(self.roi, self.roi[1:] + self.roi[:1])
                    )
                )
                / 2
            )
            if area < 1e-6:
                raise ValueError("ROI must have nonzero polygon area")
        return self


def load_config(path: Path) -> AppConfig:
    """Resolve file paths against the config directory, independent of cwd."""
    path = path.resolve()
    try:
        with path.open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML configuration; check indentation and field syntax") from exc
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping")
    config = AppConfig.model_validate(raw or {})
    for section, key in (
        (config.detector, "path"),
        (config.body, "path"),
        (config.body_reid, "path"),
        (config.tensorrt, "cache_path"),
        (config.recognition, "path"),
        (config.recognition, "gallery"),
        (config, "output"),
    ):
        value = getattr(section, key)
        if not value.is_absolute():
            setattr(section, key, (path.parent / value).resolve())
    source = config.source.value
    if isinstance(source, str) and not source.isdecimal() and "://" not in source:
        config.source.value = str((path.parent / source).resolve())
    return config
