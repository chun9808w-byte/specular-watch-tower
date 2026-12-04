"""Small CPU motion gate for scheduling inference, never for identifying people.

The caller must force inference while visible people need tracking/verification
or security policy requires a fresh scan. Lack of motion is not an empty-room
claim. Periodic heartbeat scans also prevent a static scene from being ignored
indefinitely. This class stores only small grayscale images, not source frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionDecision:
    run_inference: bool
    motion_fraction: float
    reason: str


class MotionGate:
    """Compare each reduced frame with its predecessor and last inference frame.

    A reference that changes only after inference catches cumulative, gradual
    movement that a previous-frame-only difference can miss. Optional MOG2
    foreground detection runs on the same small grayscale image with shadows
    disabled, retaining that cumulative-difference safety check. Blurring and
    a minimum changed area reduce noise. A heartbeat bounds static-scene skips.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        algorithm: str = "absdiff",
        width: int = 320,
        pixel_threshold: float = 20,
        min_changed_fraction: float = 0.01,
        check_interval_seconds: float = 1.0,
        hold_seconds: float = 1.0,
        warmup_frames: int = 3,
    ) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("Motion enabled must be a boolean")
        if not isinstance(algorithm, str) or algorithm not in {"absdiff", "mog2"}:
            raise ValueError("Motion algorithm must be absdiff or mog2")
        if not isinstance(width, int) or isinstance(width, bool) or not 32 <= width <= 640:
            raise ValueError("Motion width must be an integer between 32 and 640")
        if not isinstance(warmup_frames, int) or isinstance(warmup_frames, bool):
            raise ValueError("Motion warmup frames must be a positive integer")
        if warmup_frames < 1:
            raise ValueError("Motion warmup frames must be a positive integer")
        values = [pixel_threshold, min_changed_fraction, check_interval_seconds, hold_seconds]
        try:
            finite = np.isfinite(values).all()
        except (TypeError, ValueError):
            finite = False
        if not finite:
            raise ValueError("Motion thresholds and intervals must be finite numbers")
        if not 0 < pixel_threshold <= 255:
            raise ValueError("Motion pixel threshold must be in (0, 255]")
        if not 0 < min_changed_fraction <= 1:
            raise ValueError("Motion changed fraction must be in (0, 1]")
        if check_interval_seconds <= 0 or hold_seconds < 0:
            raise ValueError("Motion heartbeat must be positive and hold cannot be negative")
        self.enabled = enabled
        self.algorithm = algorithm
        self.width = width
        self.pixel_threshold = float(pixel_threshold)
        self.min_changed_fraction = float(min_changed_fraction)
        self.check_interval_seconds = float(check_interval_seconds)
        self.hold_seconds = float(hold_seconds)
        self.warmup_frames = warmup_frames
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._source_shape: tuple[int, ...] | None = None
        self._last_frame_time: float | None = None
        self._last_inference: float | None = None
        self._last_motion: float | None = None
        self._frames = 0
        self._background = None

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        max_height = max(1, round(self.width * 9 / 16))
        scale = min(1.0, self.width / width, max_height / height)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _fraction(self, gray: np.ndarray, other: np.ndarray) -> float:
        difference = cv2.absdiff(gray, other)
        changed = cv2.countNonZero((difference > self.pixel_threshold).astype(np.uint8))
        return changed / gray.size

    def should_process(
        self, frame: np.ndarray, *, now: float | None = None, force: bool = False
    ) -> MotionDecision:
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or not frame.size
        ):
            raise ValueError("Motion detection requires a nonempty uint8 BGR frame")
        if not isinstance(force, bool):
            raise ValueError("Motion force must be a boolean")
        instant = time.monotonic() if now is None else float(now)
        if not np.isfinite(instant):
            raise ValueError("Motion clock must be finite")
        if not self.enabled:
            # Disabling gating also avoids grayscale/resize work.
            return MotionDecision(True, 0.0, "disabled")

        reset_reason = None
        if self._last_frame_time is not None and instant < self._last_frame_time:
            reset_reason = "clock_reset"
        elif self._source_shape is not None and frame.shape != self._source_shape:
            reset_reason = "shape_changed"
        if reset_reason is not None:
            self.reset()

        if force and self._previous is not None:
            # Tracking/security already requires inference. Keep the last image
            # as a conservative reference without paying for another CPU gate.
            self._frames += 1
            self._source_shape = frame.shape
            self._last_frame_time = self._last_inference = instant
            return MotionDecision(True, 0.0, "forced")

        gray = self._gray(frame)
        foreground_fraction = 0.0
        if self.algorithm == "mog2":
            if self._background is None:
                self._background = cv2.createBackgroundSubtractorMOG2(
                    history=120, varThreshold=16, detectShadows=False
                )
            foreground = self._background.apply(gray)
            foreground_fraction = cv2.countNonZero(foreground) / gray.size
        self._frames += 1
        self._source_shape = frame.shape
        self._last_frame_time = instant
        if self._previous is None:
            self._previous = gray
            self._reference = gray.copy()
            self._last_inference = instant
            return MotionDecision(True, 0.0, "forced" if force else reset_reason or "initial")

        fraction = max(
            self._fraction(gray, self._previous),
            self._fraction(gray, self._reference),
            foreground_fraction,
        )
        self._previous = gray
        moved = fraction >= self.min_changed_fraction
        if moved:
            self._last_motion = instant
        if force:
            reason = "forced"
        elif self._frames <= self.warmup_frames:
            reason = "warmup"
        elif moved:
            reason = "motion"
        elif self._last_motion is not None and instant - self._last_motion < self.hold_seconds:
            reason = "motion_hold"
        elif instant - self._last_inference >= self.check_interval_seconds:
            reason = "heartbeat"
        else:
            return MotionDecision(False, float(fraction), "idle")

        self._reference = gray.copy()
        self._last_inference = instant
        return MotionDecision(True, float(fraction), reason)
