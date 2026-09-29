"""
Settings store for the chosen camera. Supports two source types:
  - "usb":  a local webcam, selected by index (0, 1, 2...)
  - "rtsp": a network IP camera (e.g. a Tapo C200), given as a full
            rtsp:// URL with credentials embedded.

open_camera() is the single place that knows how to open either kind,
so every other file just calls it instead of building cv2.VideoCapture
calls by hand.
"""
import json
import os

CONFIG_PATH = "config.json"
DEFAULTS = {
    "camera_type": "usb",      # "usb" or "rtsp"
    "camera_index": 0,          # used when camera_type == "usb"
    "camera_rtsp_url": "",      # used when camera_type == "rtsp"
    "camera_name": "",          # optional friendly label for the RTSP camera
}


def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                data = json.load(f)
            merged = DEFAULTS.copy()
            merged.update(data)
            return merged
        except (json.JSONDecodeError, OSError):
            pass
    return DEFAULTS.copy()


def save_config(updates):
    """Merges `updates` into the existing config instead of overwriting it,
    so switching camera type doesn't wipe out the other type's settings."""
    cfg = load_config()
    cfg.update(updates)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def list_available_cameras(max_index=5):
    import cv2 as cv
    available = []
    for i in range(max_index + 1):
        cap = cv.VideoCapture(i, cv.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            available.append(i)
            cap.release()
    return available


def open_camera(cfg=None):
    """Opens a cv2.VideoCapture for whichever camera type is configured.
    Callers should still check cap.isOpened() before using it."""
    import cv2 as cv
    if cfg is None:
        cfg = load_config()

    if cfg.get("camera_type") == "rtsp":
        url = cfg.get("camera_rtsp_url", "")
        cap = cv.VideoCapture(url, cv.CAP_FFMPEG)
        # Keep latency low on network streams — best-effort, ignored if unsupported.
        try:
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    index = cfg.get("camera_index", 0)
    return cv.VideoCapture(index, cv.CAP_DSHOW)