"""Sequential files and a single-slot, reconnecting live frame reader."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit

import cv2
import numpy as np

from .config import SourceConfig

logger = logging.getLogger(__name__)
NETWORK_CAPTURE_ERROR = (
    "Could not read camera video. Use a direct RTSP/MJPEG stream URL; "
    "confirm the camera is running and the address/credentials are correct."
)


def resolve_source(config: SourceConfig, override: str | None = None) -> str | int:
    value = override if override is not None else os.environ.get(config.env, config.value)
    return int(value) if isinstance(value, str) and value.isdecimal() else value


@dataclass(frozen=True)
class FramePacket:
    image: np.ndarray
    sequence: int
    epoch: int
    captured_at: str
    decoded_at: float


class _PrefetchedCapture:
    """Return the frame used to verify a stream before reading another frame."""

    def __init__(self, capture, frame: np.ndarray):
        self._capture = capture
        self._frame = frame

    def isOpened(self):
        return self._capture.isOpened()

    def read(self):
        if self._frame is not None:
            frame, self._frame = self._frame, None
            return True, frame
        return self._capture.read()

    def release(self):
        self._frame = None
        self._capture.release()


class FrameSource:
    """Live mode drops superseded decoded frames; file mode consumes every frame.

    Timestamps describe local decode completion, not camera exposure time. Native
    decoder buffering is backend-dependent; this only bounds the application queue.
    """

    def __init__(self, config: SourceConfig, override: str | None = None):
        self.config = config
        self.value = resolve_source(config, override)
        self.original_source = self.value
        self.source_resolved = False
        self.resolution_notice: str | None = None
        self._resolution_attempted = False
        network = isinstance(self.value, str) and self.value.lower().startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        )
        self.live = (
            config.live if config.live is not None else (isinstance(self.value, int) or network)
        )
        self.network = network
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._packet: FramePacket | None = None
        self._error: Exception | None = None
        self._finished = False
        self._cap = None
        self._thread = None
        self._sequence = 0
        self._last_read = 0
        self._decode_times: deque[float] = deque(maxlen=60)

    def _open(self):
        return self._open_value(self.value)

    def _open_value(self, value):
        if self.network:
            # FFmpeg accepts these at open time; property setters after open do not.
            return cv2.VideoCapture(
                value,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    self.config.open_timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    self.config.read_timeout_ms,
                ],
            )
        if isinstance(value, int) and os.name == "nt":
            # Keep indices aligned with the DirectShow names shown in camera setup.
            capture = cv2.VideoCapture(value, cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_FPS, self.config.fps)
            return capture
        return cv2.VideoCapture(value)

    @property
    def resolved_source(self) -> str | int:
        """Effective source; callers must keep credential-bearing values private."""
        return self.value

    def _video_candidate(self) -> str | None:
        if not self.network or not isinstance(self.value, str) or self._resolution_attempted:
            return None
        try:
            url = urlsplit(self.value)
            if (
                url.scheme in {"http", "https"}
                and url.hostname
                and url.path in {"", "/"}
                and not url.query
                and not url.fragment
            ):
                return url._replace(path="/video").geturl()
        except ValueError:
            pass
        return None

    def _first_frame(self, cap):
        if self._stop.is_set() or not cap.isOpened() or self._stop.is_set():
            return None
        ok, frame = cap.read()
        if self._stop.is_set():
            return None
        if ok and isinstance(frame, np.ndarray) and frame.ndim in (2, 3) and frame.size:
            return frame
        return None

    def _open_live(self):
        """Verify a bare HTTP origin before trying its same-origin /video path.

        Explicit stream paths, query-based streams and RTSP never enter this
        resolver. An alternative is accepted only after an actual decoded frame.
        """
        if self._stop.is_set():
            return None
        candidate = self._video_candidate()
        cap = None
        try:
            cap = self._open()
            if self._stop.is_set():
                if cap is not None:
                    cap.release()
                return None
            if candidate is None:
                return cap
            frame = self._first_frame(cap)
            if frame is not None:
                return _PrefetchedCapture(cap, frame)
        except Exception:
            if candidate is None:
                if cap is not None:
                    cap.release()
                raise
        if cap is not None:
            cap.release()
        if self._stop.is_set():
            return None
        self._resolution_attempted = True
        cap = None
        try:
            cap = self._open_value(candidate)
            if self._stop.is_set():
                return None
            frame = self._first_frame(cap)
            if frame is None or self._stop.is_set():
                return None
            with self._condition:
                if self._stop.is_set():
                    return None
                self.value = candidate
                self.source_resolved = True
                self.resolution_notice = "Video stream address detected automatically."
            result, cap = _PrefetchedCapture(cap, frame), None
            return result
        except Exception:
            return None
        finally:
            if cap is not None:
                cap.release()

    def __enter__(self):
        if self.live:
            self._thread = threading.Thread(target=self._worker, daemon=True, name="capture")
            self._thread.start()
        else:
            self._cap = self._open()
            if not self._cap.isOpened():
                self._cap.release()
                raise RuntimeError("Cannot open video source; check the path or capture device.")
        return self

    def _make_packet(self, frame, epoch):
        # Live publication already holds this reentrant condition; sequential
        # file readers do not. Both paths update the same atomic capture stats.
        with self._condition:
            decoded_at = time.perf_counter()
            self._sequence += 1
            self._decode_times.append(decoded_at)
            return FramePacket(
                frame, self._sequence, epoch, datetime.now(UTC).isoformat(), decoded_at
            )

    def capture_stats(self) -> dict[str, int | float]:
        """Successful decoded packets, independent of processing/consumption.

        FPS uses at most the latest 60 monotonic decode-completion timestamps.
        It is zero before two decodes or after capture finishes/stops; the frame
        count remains available. No camera address or image data is exposed.
        """
        with self._condition:
            fps = 0.0
            if not self._stop.is_set() and not self._finished and len(self._decode_times) > 1:
                elapsed = self._decode_times[-1] - self._decode_times[0]
                if elapsed > 0:
                    fps = (len(self._decode_times) - 1) / elapsed
            return {"source_decoded_frames": self._sequence, "source_fps": fps}

    def _worker(self):
        failures, epoch = 0, -1
        cap = None
        try:
            while not self._stop.is_set():
                cap = self._open_live()
                if self._stop.is_set():
                    break
                if cap is not None and cap.isOpened():
                    epoch += 1
                    while not self._stop.is_set():
                        ok, frame = cap.read()
                        if not ok or self._stop.is_set():
                            break
                        failures = 0
                        with self._condition:
                            self._packet = self._make_packet(frame, epoch)
                            self._condition.notify_all()
                if cap is not None:
                    cap.release()
                    cap = None
                if self._stop.is_set():
                    break
                failures += 1
                if failures > self.config.reconnect_attempts:
                    raise RuntimeError(
                        "Live source unavailable after configured reconnect attempts."
                    )
                logger.warning("Live source interrupted; reconnect attempt %d", failures)
                self._stop.wait(self.config.reconnect_delay_seconds)
        except Exception:
            # Keep RTSP URLs, which may contain credentials, out of Python errors.
            with self._condition:
                if not self._stop.is_set():
                    self._error = RuntimeError(
                        NETWORK_CAPTURE_ERROR
                        if self.network
                        else "Live capture failed; check camera/network/backend settings."
                    )
        finally:
            try:
                if cap is not None:
                    cap.release()
            finally:
                with self._condition:
                    self._finished = True
                    self._condition.notify_all()

    def read(self, stop_event: threading.Event | None = None) -> FramePacket | None:
        if stop_event is not None and stop_event.is_set():
            return None
        if not self.live:
            ok, frame = self._cap.read()
            return self._make_packet(frame, 0) if ok else None
        with self._condition:
            while self._packet is None or self._packet.sequence == self._last_read:
                if self._stop.is_set() or (stop_event is not None and stop_event.is_set()):
                    return None
                if self._error:
                    raise self._error
                if self._finished:
                    return None
                self._condition.wait(timeout=0.5)
            packet = self._packet
            self._last_read = packet.sequence
            return packet

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self, timeout: float = 1):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        if self._cap is not None:
            self._cap.release()

    def __exit__(self, *_):
        self.close()
