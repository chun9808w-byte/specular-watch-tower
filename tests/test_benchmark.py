import numpy as np
import pytest

from scripts.benchmark_inference import _supports_size, summarize_ms


def test_latency_summary_reports_percentiles_and_stage_capacity():
    result = summarize_ms([10, 20, 30, 40, 50])
    assert result["samples"] == 5
    assert result["mean_ms"] == result["p50_ms"] == 30
    assert result["p95_ms"] == 48
    assert result["min_ms"] == 10
    assert result["max_ms"] == 50
    assert result["throughput_fps"] == pytest.approx(33.333)


@pytest.mark.parametrize("samples", [[], [0], [-1], [np.nan], [np.inf], [[1, 2]]])
def test_latency_summary_rejects_invalid_measurements(samples):
    with pytest.raises(ValueError):
        summarize_ms(samples)


def test_detector_size_support_distinguishes_fixed_and_dynamic_shapes():
    assert _supports_size([1, 3, "?", "?"], 480)
    assert _supports_size([1, 3, 640, 640], 640)
    assert not _supports_size([1, 3, 640, 640], 320)
    assert not _supports_size([1, 3, 480, 640], 480)
