"""Capture-rate accounting without cameras, network streams, or face models."""

import json
import math
import threading

import numpy as np
import pytest

import chokepoint.capture as capture
from chokepoint.capture import FrameSource
from chokepoint.config import SourceConfig


def test_initial_capture_stats_are_numeric_and_reveal_no_source_or_frame():
    source = FrameSource(SourceConfig(value="http://user:private-password@192.0.2.40/video"))
    stats = source.capture_stats()
    assert stats == {"source_decoded_frames": 0, "source_fps": 0.0}
    assert "private-password" not in json.dumps(stats)
    stats["source_decoded_frames"] = 100
    assert source.capture_stats()["source_decoded_frames"] == 0


class FileDecoder:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        frame = next(self.frames, None)
        return (False, None) if frame is None else (True, frame)

    def release(self):
        self.released = True


def test_sequential_file_reads_record_decode_fps_and_keep_count_after_close(monkeypatch):
    frame = np.zeros((8, 8, 3), np.uint8)
    decoder = FileDecoder([frame, frame, frame])
    source = FrameSource(SourceConfig(value="unused.avi", env="", live=False))
    monkeypatch.setattr(source, "_open", lambda: decoder)
    ticks = iter([10.0, 10.1, 10.2])
    monkeypatch.setattr(capture.time, "perf_counter", lambda: next(ticks))
    with source:
        assert source.read().sequence == 1
        assert source.capture_stats() == {"source_decoded_frames": 1, "source_fps": 0.0}
        assert source.read().sequence == 2
        assert source.read().sequence == 3
        stats = source.capture_stats()
        assert stats["source_decoded_frames"] == 3
        assert stats["source_fps"] == pytest.approx(10)
        assert source.read() is None
        assert source.capture_stats()["source_decoded_frames"] == 3
    assert decoder.released
    assert source.capture_stats() == {"source_decoded_frames": 3, "source_fps": 0.0}


def test_live_decode_stats_advance_without_consumer_reads(monkeypatch):
    producer_waiting = threading.Event()
    allow_eof = threading.Event()
    frame = np.zeros((8, 8, 3), np.uint8)

    class LiveDecoder(FileDecoder):
        def read(self):
            ok, image = super().read()
            if not ok:
                producer_waiting.set()
                allow_eof.wait(2)
            return ok, image

    source = FrameSource(SourceConfig(value=0, env="", reconnect_attempts=0))
    decoder = LiveDecoder([frame, frame, frame])
    monkeypatch.setattr(source, "_open", lambda: decoder)
    ticks = iter([20.0, 20.05, 20.10])
    monkeypatch.setattr(capture.time, "perf_counter", lambda: next(ticks))
    try:
        source.__enter__()
        assert producer_waiting.wait(2)
        assert source._last_read == 0
        stats = source.capture_stats()
        assert stats["source_decoded_frames"] == 3
        assert stats["source_fps"] == pytest.approx(20)
        assert source.read().sequence == 3
        assert source.capture_stats() == stats
        allow_eof.set()
        source._thread.join(timeout=2)
        assert not source.is_alive
        assert source.capture_stats() == {"source_decoded_frames": 3, "source_fps": 0.0}
    finally:
        allow_eof.set()
        source.close()


def test_rolling_rate_uses_bounded_recent_decode_history(monkeypatch):
    source = FrameSource(SourceConfig(value=0, env=""))
    # Earlier slower frames must leave the window; the latest 60 run at 50 FPS.
    ticks = iter([float(index) for index in range(70)] + [70 + index * 0.02 for index in range(60)])
    monkeypatch.setattr(capture.time, "perf_counter", lambda: next(ticks))
    frame = np.zeros((8, 8, 3), np.uint8)
    for _ in range(130):
        source._make_packet(frame, 0)
    stats = source.capture_stats()
    assert stats["source_decoded_frames"] == 130
    assert stats["source_fps"] == pytest.approx(50)
    assert len(source._decode_times) <= 60


@pytest.mark.parametrize("ticks", [[1.0, 1.0], [2.0, 1.0]])
def test_nonpositive_timestamp_span_never_produces_invalid_fps(monkeypatch, ticks):
    source = FrameSource(SourceConfig(value=0, env=""))
    clock = iter(ticks)
    monkeypatch.setattr(capture.time, "perf_counter", lambda: next(clock))
    frame = np.zeros((8, 8, 3), np.uint8)
    for _ in ticks:
        source._make_packet(frame, 0)
    assert source.capture_stats() == {"source_decoded_frames": 2, "source_fps": 0.0}


def test_packet_sequences_and_stats_are_atomic_for_concurrent_producers():
    source = FrameSource(SourceConfig(value="unused.avi", env="", live=False))
    frame = np.zeros((8, 8, 3), np.uint8)
    sequences = []
    collection_lock = threading.Lock()
    start = threading.Barrier(5)

    def produce():
        start.wait(timeout=2)
        local = [source._make_packet(frame, 0).sequence for _ in range(200)]
        with collection_lock:
            sequences.extend(local)

    workers = [threading.Thread(target=produce, daemon=True) for _ in range(4)]
    for worker in workers:
        worker.start()
    start.wait(timeout=2)
    previous_count = 0
    while any(worker.is_alive() for worker in workers):
        stats = source.capture_stats()
        assert stats["source_decoded_frames"] >= previous_count
        assert math.isfinite(stats["source_fps"]) and stats["source_fps"] >= 0
        previous_count = stats["source_decoded_frames"]
    for worker in workers:
        worker.join(timeout=2)
        assert not worker.is_alive()
    assert sorted(sequences) == list(range(1, 801))
    assert source.capture_stats()["source_decoded_frames"] == 800
    assert len(source._decode_times) <= 60
