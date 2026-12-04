from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from chokepoint.capture import NETWORK_CAPTURE_ERROR, FrameSource
from chokepoint.config import SourceConfig


class Capture:
    def __init__(self, opened=True, frames=(), on_read=None, stop_at_end=None):
        self.opened = opened
        self.frames = iter(frames)
        self.on_read = on_read
        self.stop_at_end = stop_at_end
        self.read_calls = 0
        self.released = False
        self.settings = []

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.settings.append((key, value))
        return True

    def read(self):
        self.read_calls += 1
        if self.on_read is not None:
            self.on_read()
        frame = next(self.frames, None)
        if frame is None:
            if self.stop_at_end is not None:
                self.stop_at_end.set()
            return False, None
        return True, frame

    def release(self):
        self.released = True


def frame(value):
    return np.full((8, 8, 3), value, np.uint8)


def source(value, **kwargs):
    return FrameSource(SourceConfig(value=value, env="", reconnect_attempts=0, **kwargs))


def install_captures(monkeypatch, values):
    calls = []
    captures = iter(values)

    def open_capture(value, *args):
        calls.append((value, args))
        item = next(captures)
        if callable(item):
            return item()
        return item

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    return calls


def test_usable_bare_origin_remains_unchanged_and_keeps_first_frame(monkeypatch):
    original = "http://192.0.2.10:8080/"
    reader = source(original)
    native = Capture(frames=[frame(10), frame(20)])
    calls = install_captures(monkeypatch, [native])
    capture = reader._open_live()
    assert [entry[0] for entry in calls] == [original]
    assert capture.read()[1].mean() == 10
    assert capture.read()[1].mean() == 20
    assert reader.value == reader.original_source == reader.resolved_source == original
    assert not reader.source_resolved and reader.resolution_notice is None
    capture.release()
    assert native.released


@pytest.mark.parametrize("original_opened", [False, True])
def test_failed_root_uses_only_verified_same_origin_video_preserving_credentials(
    monkeypatch, original_opened
):
    original = "https://student:encoded%40password@192.0.2.10:8080"
    expected = original + "/video"
    reader = source(original, open_timeout_ms=1000, read_timeout_ms=1500)
    homepage = Capture(opened=original_opened)
    video = Capture(frames=[frame(30), frame(40)])
    calls = install_captures(monkeypatch, [homepage, video])
    capture = reader._open_live()
    assert [entry[0] for entry in calls] == [original, expected]
    assert reader.original_source == original
    assert reader.value == reader.resolved_source == expected
    assert reader.source_resolved
    assert reader.resolution_notice == "Video stream address detected automatically."
    assert "student" not in reader.resolution_notice
    assert "password" not in reader.resolution_notice
    assert "https://" not in reader.resolution_notice
    assert capture.read()[1].mean() == 30
    assert capture.read()[1].mean() == 40
    assert homepage.released
    assert all(
        entry[1]
        == (
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500],
        )
        for entry in calls
    )
    capture.release()
    assert video.released


@pytest.mark.parametrize("frames", [[], [np.empty((0, 0, 3), np.uint8)]])
def test_opened_candidate_without_decodable_frame_does_not_change_source(monkeypatch, frames):
    original = "https://192.0.2.10:8080/"
    reader = source(original)
    homepage, candidate = Capture(opened=False), Capture(frames=frames)
    calls = install_captures(monkeypatch, [homepage, candidate])
    assert reader._open_live() is None
    assert [entry[0] for entry in calls] == [original, "https://192.0.2.10:8080/video"]
    assert reader.value == reader.original_source == original
    assert not reader.source_resolved and reader.resolution_notice is None
    assert homepage.released and candidate.released


@pytest.mark.parametrize(
    "cancel_at", ["original_open", "original_read", "candidate_open", "candidate_read"]
)
def test_cancellation_releases_captures_without_extra_calls_or_error(monkeypatch, cancel_at):
    reader = source("https://192.0.2.10:8080")
    homepage = Capture(opened=cancel_at == "original_read")
    candidate = Capture(frames=[frame(50)])

    def open_homepage():
        if cancel_at == "original_open":
            reader._stop.set()
        return homepage

    def open_candidate():
        if cancel_at == "candidate_open":
            reader._stop.set()
        return candidate

    if cancel_at == "original_read":
        homepage.on_read = reader._stop.set
    if cancel_at == "candidate_read":
        candidate.on_read = reader._stop.set
    calls = install_captures(monkeypatch, [open_homepage, open_candidate])
    reader._worker()
    assert len(calls) == (1 if cancel_at.startswith("original") else 2)
    assert homepage.released
    if cancel_at.startswith("candidate"):
        assert candidate.released
    if cancel_at.endswith("open"):
        assert (homepage if cancel_at.startswith("original") else candidate).read_calls == 0
    assert reader._error is None
    assert not reader.source_resolved
    assert reader.read() is None


def test_reconnect_uses_verified_effective_stream_and_preserves_epochs(monkeypatch):
    original = "https://192.0.2.10:8080"
    reader = source(original, reconnect_delay_seconds=0.1)
    reader.config.reconnect_attempts = 1
    homepage = Capture(opened=False)
    first = Capture(frames=[frame(10)])
    second = Capture(frames=[frame(20)], stop_at_end=reader._stop)
    calls = install_captures(monkeypatch, [homepage, first, second])
    reader._worker()
    assert [entry[0] for entry in calls] == [original, original + "/video", original + "/video"]
    packet = reader.read()
    assert packet.image.mean() == 20
    assert (packet.sequence, packet.epoch) == (2, 1)
    assert reader.source_resolved
    assert all(capture.released for capture in [homepage, first, second])


def test_unverified_alternative_is_attempted_only_once_across_retries(monkeypatch):
    original = "https://192.0.2.10:8080"
    reader = source(original, reconnect_delay_seconds=0.1)
    reader.config.reconnect_attempts = 1
    captures = [Capture(opened=False), Capture(), Capture(opened=False)]
    calls = install_captures(monkeypatch, captures)
    reader._worker()
    assert [entry[0] for entry in calls] == [original, original + "/video", original]
    assert reader.value == original and not reader.source_resolved
    assert reader.resolution_notice is None
    assert all(capture.released for capture in captures)


@pytest.mark.parametrize(
    "value",
    [
        "rtsp://192.0.2.10:554",
        "rtsps://192.0.2.10:322/",
        "http://192.0.2.10:8080/?action=stream",
        "https://192.0.2.10:8080/video",
        "http://192.0.2.10:8080/mjpeg",
        "http://192.0.2.10:8080/#controls",
        0,
        "clip.avi",
    ],
)
def test_explicit_paths_queries_rtsp_files_and_webcams_do_not_use_resolver(monkeypatch, value):
    reader = source(value)
    native = Capture(opened=False)
    calls = install_captures(monkeypatch, [native])
    capture = reader._open_live()
    assert capture is native
    assert len(calls) == 1 and calls[0][0] == value
    assert native.read_calls == 0
    assert reader.value == value and not reader.source_resolved
    capture.release()


def test_windows_webcam_uses_directshow_device_index_and_requests_source_fps(monkeypatch):
    reader = source(3, fps=20)
    native = Capture()
    calls = install_captures(monkeypatch, [native])
    monkeypatch.setattr("chokepoint.capture.os", SimpleNamespace(name="nt"))
    assert reader._open() is native
    assert calls == [(3, (cv2.CAP_DSHOW,))]
    assert native.settings == [(cv2.CAP_PROP_FPS, 20)]


def test_native_failures_are_actionable_and_never_expose_source_credentials(monkeypatch):
    original = "https://student:secret@192.0.2.10:8080"
    reader = source(original)
    homepage = Capture(opened=False)

    def fail():
        raise RuntimeError(f"Native decoder error at {original}/video")

    candidate = Capture(on_read=fail)
    install_captures(monkeypatch, [homepage, candidate])
    reader._worker()
    with pytest.raises(RuntimeError) as error:
        reader.read()
    assert str(error.value) == NETWORK_CAPTURE_ERROR
    assert "student" not in str(error.value) and "secret" not in str(error.value)
    assert reader.value == original and not reader.source_resolved
    assert homepage.released and candidate.released
