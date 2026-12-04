import threading
from types import SimpleNamespace

import numpy as np
import pytest

from chokepoint.frame_stride import BodyPreviewPrediction, StridedFramePump


def packet(sequence, timestamp=1, epoch=0):
    return SimpleNamespace(
        sequence=sequence,
        epoch=epoch,
        decoded_at=timestamp,
        image=np.zeros((200, 300, 3), np.uint8),
    )


def test_preview_advances_when_detector_never_consumes_and_queue_stays_one():
    frames = iter(packet(n) for n in range(1, 10))
    source = SimpleNamespace(read=lambda stop: next(frames, None))
    preview = []
    pump = StridedFramePump(
        source, threading.Event(), lambda p: preview.append(p.sequence), fps=100000, stride=3
    ).start()
    pump.thread.join(timeout=2)
    try:
        assert not pump.thread.is_alive()
        assert preview == list(range(1, 10))
        assert pump.skipped_frames == 6
        assert pump.superseded_frames == 2
        assert pump.read(threading.Event()).sequence == 7
        assert pump.read(threading.Event()) is None
    finally:
        pump.close()


def test_reconnect_immediately_schedules_new_epoch_and_read_errors_propagate():
    frames = iter([packet(1), packet(2), packet(3, epoch=1)])
    pump = StridedFramePump(
        SimpleNamespace(read=lambda stop: next(frames, None)),
        threading.Event(),
        lambda p: None,
        fps=100000,
    ).start()
    pump.thread.join(timeout=2)
    assert pump.read(threading.Event()).epoch == 1
    assert pump.skipped_frames == 1
    pump.close()

    def broken(stop):
        raise RuntimeError("decoder failed")

    pump = StridedFramePump(SimpleNamespace(read=broken), threading.Event(), lambda p: None).start()
    pump.thread.join(timeout=2)
    with pytest.raises(RuntimeError, match="decoder failed"):
        pump.read(threading.Event())
    pump.close()


def test_prediction_preserves_locked_body_but_never_creates_face_evidence():
    predictor = BodyPreviewPrediction()
    face = dict(
        track_id=1,
        bbox=[50, 10, 150, 180],
        tracking_kind="body",
        face_locked=True,
        status="AUTHORIZED",
        identity="Student",
        embedded=True,
        face_bbox=[70, 20, 110, 60],
    )
    predictor.observe(packet(1, 1), [face], ("same",))
    shifted = {**face, "bbox": [60, 10, 160, 180]}
    predictor.observe(packet(4, 1.15), [shifted], ("same",))
    output = predictor.faces(packet(5, 1.20), ("same",))
    assert output[0]["bbox"][0] > 60
    assert output[0]["identity"] == "Student" and output[0]["face_locked"]
    assert output[0]["face_bbox"] is None and not output[0]["embedded"]
    assert face["face_bbox"] == [70, 20, 110, 60] and face["embedded"]
    assert predictor.faces(packet(6, 2), ("same",)) == []
    assert predictor.faces(packet(6, 1.25), ("new-gallery",)) == []
    predictor.observe(packet(7, 1.3), [], ("same",))
    assert predictor.faces(packet(8, 1.35), ("same",)) == []
