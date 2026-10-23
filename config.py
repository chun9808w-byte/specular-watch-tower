"""Camera and pipeline settings, resolved relative to the project folder."""

import json
import os
import tempfile
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CAMERA_LOCK = threading.Lock()
DEFAULTS = {
    "camera_type": "usb",
    "camera_index": 0,
    "camera_rtsp_url": "",
    "camera_name": "",
    "match_threshold": 0.40,
    "match_margin": 0.06,
    "attendance_threshold": 0.45,
    "live_threshold": 0.80,
    "spoof_threshold": 0.30,
    "min_face_size": 80,
    "min_blur": 25.0,
    "detection_width": 960,
    "detector_threshold": 0.75,
    "ai_fps": 8.0,
    "confirm_frames": 4,
    "vote_window": 7,
    "unknown_grace_seconds": 1.5,
    "unknown_dwell_seconds": 15.0,
    "attendance_dwell_seconds": 5.0,
    "save_evidence": True,
    "evidence_limit": 1000,
}


def validate_config(cfg):
    for key in (
        "match_threshold",
        "match_margin",
        "attendance_threshold",
        "live_threshold",
        "spoof_threshold",
        "min_blur",
        "detector_threshold",
        "ai_fps",
        "unknown_grace_seconds",
        "unknown_dwell_seconds",
        "attendance_dwell_seconds",
    ):
        cfg[key] = float(cfg[key])
    for key in ("match_threshold", "attendance_threshold"):
        if not 0 < float(cfg[key]) <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    for key in (
        "match_margin",
        "live_threshold",
        "spoof_threshold",
        "detector_threshold",
    ):
        if not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if float(cfg["spoof_threshold"]) >= float(cfg["live_threshold"]):
        raise ValueError("Spoof threshold must be lower than live threshold")
    for key in (
        "min_face_size",
        "detection_width",
        "confirm_frames",
        "vote_window",
        "evidence_limit",
        "camera_index",
    ):
        if isinstance(cfg[key], bool) or int(cfg[key]) != float(cfg[key]):
            raise ValueError(f"{key} must be an integer")
        cfg[key] = int(cfg[key])
    for key in (
        "ai_fps",
        "unknown_grace_seconds",
        "unknown_dwell_seconds",
        "attendance_dwell_seconds",
    ):
        if not 0 < float(cfg[key]) <= 3600:
            raise ValueError(f"{key} must be positive and <= 3600")
    if not 1 <= cfg["confirm_frames"] <= cfg["vote_window"] <= 30:
        raise ValueError("Require 1 <= confirmation frames <= vote window <= 30")
    if not 16 <= cfg["min_face_size"] <= 1000:
        raise ValueError("Minimum face size must be 16–1000")
    if not 320 <= cfg["detection_width"] <= 3840:
        raise ValueError("Detection width must be 320–3840")
    if not 0 <= float(cfg["min_blur"]) <= 10000:
        raise ValueError("Blur threshold must be 0–10000")
    if not 0 <= cfg["evidence_limit"] <= 10000:
        raise ValueError("Evidence limit must be 0–10000")
    if cfg["camera_index"] < 0:
        raise ValueError("Camera index cannot be negative")
    if cfg["camera_type"] not in ("usb", "rtsp"):
        raise ValueError("Camera type must be usb or rtsp")
    if not isinstance(cfg["save_evidence"], bool):
        raise ValueError("save_evidence must be true or false")
    return cfg


def load_config():
    cfg = DEFAULTS.copy()
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg.update(data)
        return validate_config(cfg)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return DEFAULTS.copy()


def save_config(updates):
    cfg = load_config()
    cfg.update(updates)
    validate_config(cfg)
    fd, path = tempfile.mkstemp(dir=Path(CONFIG_PATH).parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        os.replace(path, CONFIG_PATH)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def list_available_cameras(max_index=5):
    import cv2 as cv

    available = []
    for i in range(max_index + 1):
        cap = cv.VideoCapture(i, cv.CAP_DSHOW if os.name == "nt" else cv.CAP_ANY)
        try:
            if cap.isOpened():
                available.append(i)
        finally:
            cap.release()
    return available


def open_camera(cfg=None):
    import cv2 as cv

    cfg = load_config() if cfg is None else cfg
    if cfg.get("camera_type") == "rtsp":
        # Timeouts must be provided when OPENING an FFmpeg stream.
        cap = cv.VideoCapture(
            cfg.get("camera_rtsp_url", ""),
            cv.CAP_FFMPEG,
            [cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv.CAP_PROP_READ_TIMEOUT_MSEC, 2000],
        )
    else:
        cap = cv.VideoCapture(
            int(cfg.get("camera_index", 0)),
            cv.CAP_DSHOW if os.name == "nt" else cv.CAP_ANY,
        )
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv.CAP_PROP_FPS, 30)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    return cap
