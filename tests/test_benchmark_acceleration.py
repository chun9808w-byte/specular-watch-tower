import json

import cv2
import numpy as np
import pytest

from scripts import benchmark_acceleration as benchmark


@pytest.mark.parametrize("status", ["starting", "running", "reconnecting", "stopping"])
def test_idle_guard_refuses_camera_activity_independent_of_aggregate_counter(status):
    with pytest.raises(RuntimeError, match="became active"):
        benchmark.assert_idle({"metrics": {"running_cameras": 0}, "cameras": [{"status": status}]})


def test_idle_guard_refuses_nonzero_counter_and_allows_stopped_or_error_cameras():
    with pytest.raises(RuntimeError):
        benchmark.assert_idle({"metrics": {"running_cameras": 1}, "cameras": []})
    benchmark.assert_idle(
        {"metrics": {"running_cameras": 0}, "cameras": [{"status": "stopped"}, {"status": "error"}]}
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://user:password@127.0.0.1:8765",
        "file:///etc/config",
        "http://127.0.0.1:8765/?secret=x",
    ],
)
def test_read_only_benchmark_cannot_be_redirected_to_remote_or_credential_url(url):
    with pytest.raises(ValueError, match="loopback"):
        benchmark.local_base(url)


def test_raw_capacity_is_labeled_aggregate_batch_work_rather_than_camera_fps():
    summary = benchmark.summarize([20, 20, 20], batch=4)
    assert summary["mean_ms"] == summary["p95_ms"] == 20
    assert summary["aggregate_samples_per_second"] == 200
    assert not any("fps" in name for name in summary)


@pytest.mark.parametrize("samples", [[], [0], [1, -1], [np.nan], [np.inf]])
def test_invalid_timing_samples_cannot_produce_a_capacity_claim(samples):
    with pytest.raises(ValueError, match="positive finite"):
        benchmark.summarize(samples, batch=4)


def test_parity_compares_every_separate_input_and_rejects_batch_head_mixing():
    singles = [[np.full((3, 2), index, np.float32)] for index in range(4)]
    correctly_batched = [np.stack([item[0] for item in singles])]
    assert benchmark.parity(correctly_batched, singles)["passed"]
    mixed = [correctly_batched[0][[0, 2, 1, 3]]]
    assert not benchmark.parity(mixed, singles)["passed"]
    assert not benchmark.parity([np.full((4, 3, 2), np.nan)], singles)["passed"]


def test_parity_accepts_batch_one_reference_dimension_without_flattening_other_axes():
    singles = [[np.full((1, 2, 3), index, np.float32)] for index in range(4)]
    batch = [np.stack([item[0][0] for item in singles])]
    assert benchmark.parity(batch, singles)["passed"]
    assert not benchmark.parity([np.zeros((4, 2, 4))], singles)["passed"]


def test_public_image_fallback_requires_explicit_option_and_reports_its_use(monkeypatch, capsys):
    source = np.full((20, 30, 3), 120, np.uint8)
    encoded = cv2.imencode(".jpg", source)[1].tobytes()
    monkeypatch.setattr(benchmark, "read_idle", lambda *_: None)

    def request(url, *args):
        if url == benchmark.PUBLIC_SAMPLE:
            return encoded
        raise OSError("No snapshot")

    monkeypatch.setattr(benchmark, "request_bytes", request)
    with pytest.raises(RuntimeError, match="no public-image fallback"):
        benchmark.load_input("http://127.0.0.1:8765", "id")
    frame, description = benchmark.load_input("http://127.0.0.1:8765", "id", True)
    assert frame.shape == source.shape
    assert description["source"] == "official_public_t1_fallback"
    assert "public t1" in capsys.readouterr().out


def test_numeric_report_does_not_require_or_save_a_source_image(tmp_path):
    path = tmp_path / "check.json"
    report = benchmark.Report(path, {"status": "running", "rows": []})
    report.payload["rows"].append({"model": "fixture.onnx", "steady_mean_ms": 20})
    report.write()
    assert json.loads(path.read_text())["rows"][0]["steady_mean_ms"] == 20
    assert {item.name for item in tmp_path.iterdir()} == {"check.json"}


def test_preprocessing_matches_required_detector_contracts_without_changing_input():
    source = np.full((20, 40, 3), [10, 20, 30], np.uint8)
    before = source.copy()
    face = benchmark.blob(source, "scrfd", 32)
    body = benchmark.blob(source, "yolo", 32)
    assert face.shape == body.shape == (1, 3, 32, 32)
    np.testing.assert_allclose(face[0, :, 0, 0], (np.array([30, 20, 10]) - 127.5) / 128)
    np.testing.assert_allclose(body[0, :, 0, 0], np.full(3, 114 / 255), atol=1e-7)
    assert np.array_equal(source, before)
