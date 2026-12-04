import json

import pytest

from scripts.measure_live_fps import measure, sanitize_state, state_reader


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def payload(frames, *, status="running", epoch=0):
    return {
        "cameras": [
            {
                "id": "camera_1",
                "name": "PRIVATE CAMERA NAME",
                "status": status,
                "frames": frames,
                "source_sequence": frames * 2,
                "dropped_sequences": frames,
                "recognition_calls": frames // 3,
                "preview_frames": frames // 2,
                "stream_epoch": epoch,
                "source": "rtsp://private:secret@camera/stream",
                "faces": [{"identity": "PRIVATE IDENTITY"}],
                "timing_p95_ms": {"pipeline": 23.5, "publish": 1.0},
            }
        ],
        "runtime": {
            "active_providers": ["CPUExecutionProvider"],
            "enrolled_count": 3,
            "requested_device": "cpu",
        },
        "events": [{"identity": "PRIVATE EVENT IDENTITY"}],
    }


def test_real_elapsed_includes_request_time_and_reports_rolling_windows():
    clock = Clock()

    def read():
        clock.now += 0.2
        return payload(round(clock.now * 10))

    result = measure(
        10, 1, read_state=read, clock=clock, sleep=clock.sleep, cpu_sampler=lambda: 25.0
    )
    camera = result["cameras"][0]
    assert result["valid"]
    assert result["elapsed_s"] > 10
    assert result["wall_elapsed_s"] > result["elapsed_s"]
    assert camera["sustained_mean_fps"] == pytest.approx(10)
    assert camera["min_5s_window_fps"] == pytest.approx(10)
    assert all(window["elapsed_s"] >= 5 for window in camera["rolling_5s_windows"])
    assert camera["source_sequence_delta"] == camera["frames_delta"] * 2
    assert camera["timing_p95_ms"]["pipeline"] == 23.5
    assert result["system_cpu_mean_percent"] == 25.0
    saved = json.dumps(result)
    for secret in ("PRIVATE", "rtsp://", "secret", "faces", "events"):
        assert secret not in saved


def test_api_failure_marks_sustained_result_invalid_and_sanitizes_error():
    clock = Clock()
    calls = 0

    def read():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("http://private:secret@camera")
        return payload(round(clock.now * 10))

    result = measure(5, 1, read_state=read, clock=clock, sleep=clock.sleep)
    assert not result["valid"]
    assert result["api_failures"] == 1
    assert "api_unavailable" in result["cameras"][0]["invalid_reasons"]
    assert result["cameras"][0]["sustained_mean_fps"] is None
    assert "secret" not in json.dumps(result)


@pytest.mark.parametrize("change", ["reset", "stop", "missing"])
def test_camera_resets_stops_and_disappearing_invalidate_measurement(change):
    clock = Clock()

    def read():
        changed = clock.now >= 2
        data = payload(
            round(clock.now * 10),
            status="stopped" if changed and change == "stop" else "running",
            epoch=1 if changed and change == "reset" else 0,
        )
        if changed and change == "reset":
            data["cameras"][0]["frames"] = 1
        if changed and change == "missing":
            data["cameras"] = []
        return data

    result = measure(4, 1, read_state=read, clock=clock, sleep=clock.sleep)
    assert not result["valid"]
    camera = result["cameras"][0]
    assert not camera["valid"]
    assert camera["sustained_mean_fps"] is None
    expected = {"reset": "stream_reset", "stop": "camera_not_running", "missing": "camera_missing"}
    assert expected[change] in camera["invalid_reasons"]


def test_old_api_optional_counters_remain_null_without_invalidating_frame_fps():
    clock = Clock()

    def read():
        return {"cameras": [{"id": "old", "status": "running", "frames": int(clock.now * 5)}]}

    result = measure(2, 1, read_state=read, clock=clock, sleep=clock.sleep)
    camera = result["cameras"][0]
    assert result["valid"]
    assert camera["sustained_mean_fps"] == 5
    assert camera["source_sequence_delta"] is None
    assert "source_sequence_unavailable" in camera["warnings"]
    assert camera["min_5s_window_fps"] is None


def test_loopback_reader_rejects_credentials_and_nonlocal_sources():
    for url in (
        "http://example.com",
        "http://private:secret@localhost:8765",
        "http://localhost/other",
    ):
        with pytest.raises(ValueError, match="loopback"):
            state_reader(url)
    clean = sanitize_state(payload(4))
    assert "source" not in clean["cameras"]["camera_1"]
