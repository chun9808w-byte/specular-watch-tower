import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from chokepoint import cli
from chokepoint.capture import FrameSource, resolve_source
from chokepoint.config import AppConfig, SourceConfig, load_config


def test_live_reader_wait_can_be_cancelled_without_waiting_for_camera():
    import threading

    source = FrameSource(SourceConfig(value=0))
    stop = threading.Event()
    result = []
    reader = threading.Thread(target=lambda: result.append(source.read(stop)), daemon=True)
    reader.start()
    stop.set()
    reader.join(timeout=1)
    assert not reader.is_alive() and result == [None]


def test_close_wakes_waiting_live_reader():
    import threading

    source = FrameSource(SourceConfig(value=0))
    result = []
    reader = threading.Thread(target=lambda: result.append(source.read()), daemon=True)
    reader.start()
    source.close()
    reader.join(timeout=1)
    assert not reader.is_alive() and result == [None]


def test_config_paths_are_relative_to_yaml(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("source:\n  value: clips/demo.avi\n", encoding="utf-8")
    config = load_config(path)
    assert config.detector.path == tmp_path / "models" / "det_10g.onnx"
    assert config.source.value == str(tmp_path / "clips" / "demo.avi")


@pytest.mark.parametrize("value", [0, "0", "rtsp://camera/live"])
def test_config_preserves_camera_and_url(tmp_path, value):
    path = tmp_path / "settings.yaml"
    import yaml

    path.write_text(yaml.safe_dump({"source": {"value": value}}), encoding="utf-8")
    assert load_config(path).source.value == value


@pytest.mark.parametrize(
    "raw",
    [
        {"roi": [[0, 0], [0.5, 0.5], [1, 1]]},
        {"roi": [[-0.1, 0], [1, 0], [1, 1]]},
        {"detector": {"score_threshold": 0.8}},
        {"quality": {"min_pitch_ratio": 0.9, "max_pitch_ratio": 0.5}},
        {"recognition": {"every_n_frames": 0}},
        {"typo": True},
    ],
)
def test_config_rejects_invalid_settings(raw):
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_malformed_yaml_has_actionable_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("source: [", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_config(path)


def test_source_precedence(monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_SOURCE", "rtsp://camera/live")
    assert resolve_source(SourceConfig()) == "rtsp://camera/live"
    assert resolve_source(SourceConfig(), "2") == 2


def test_sequential_video_reads_all_frames(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    for level in (20, 80, 140, 200):
        writer.write(np.full((60, 80, 3), level, np.uint8))
    writer.release()
    packets = []
    with FrameSource(SourceConfig(value=str(path))) as source:
        while (packet := source.read()) is not None:
            packets.append(packet)
    assert [p.sequence for p in packets] == [1, 2, 3, 4]
    assert [p.epoch for p in packets] == [0] * 4
    assert [int(p.image.mean()) for p in packets] == pytest.approx([20, 80, 140, 200], abs=2)


class FakeCapture:
    def __init__(self, levels, stop=None):
        self.levels = iter(levels)
        self.stop = stop
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        level = next(self.levels, None)
        if level is None:
            if self.stop is not None:
                self.stop.set()
            return False, None
        return True, np.full((8, 8, 3), level, np.uint8)

    def release(self):
        self.released = True


def test_live_reader_has_one_latest_slot(monkeypatch):
    source = FrameSource(SourceConfig(value=0))
    cap = FakeCapture([1, 2, 3], stop=source._stop)
    monkeypatch.setattr(source, "_open", lambda: cap)
    source._worker()
    packet = source.read()
    assert packet.sequence == 3 and packet.image.mean() == 3
    assert source.read() is None
    assert cap.released


def test_reconnect_increments_epoch(monkeypatch):
    source = FrameSource(SourceConfig(value=0, reconnect_delay_seconds=0.1))
    first, second = FakeCapture([1]), FakeCapture([2], stop=source._stop)
    captures = iter([first, second])
    monkeypatch.setattr(source, "_open", lambda: next(captures))
    source._worker()
    packet = source.read()
    assert (packet.sequence, packet.epoch) == (2, 1)
    assert first.released and second.released


def test_auto_retries_failed_cuda_initialization(monkeypatch):
    calls = []
    sentinel = (object(), object())

    def build(config, providers):
        calls.append(providers)
        if providers[0] == "CUDAExecutionProvider":
            raise RuntimeError("CUDA runtime failed")
        return sentinel

    monkeypatch.setattr(cli, "_build_models", build)
    assert cli._models(
        AppConfig(device="auto"), ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == sentinel
    assert calls[-1] == ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="CUDA runtime failed"):
        cli._models(AppConfig(device="cuda"), ["CUDAExecutionProvider", "CPUExecutionProvider"])


def test_doctor_missing_models_returns_nonzero(tmp_path, capsys):
    config = AppConfig()
    config.detector.path = tmp_path / "missing-detector.onnx"
    config.recognition.path = tmp_path / "missing-recognizer.onnx"
    assert cli.doctor(config, ["CPUExecutionProvider"]) == 1
    assert '"available_providers"' in capsys.readouterr().out


def test_invalid_frame_limit_is_actionable(capsys):
    assert cli.main(["run", "--max-frames", "0"]) == 1
