"""Coordinates are xyxy and landmarks are in full-frame pixel coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    bbox: np.ndarray
    score: float
    keypoints: np.ndarray


@dataclass(frozen=True)
class TrackedFace:
    track_id: int
    detection: Detection
