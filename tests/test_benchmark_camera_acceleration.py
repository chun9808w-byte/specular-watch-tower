"""Counter validity and compatibility checks; no GPU or real-camera access."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.benchmark_camera_acceleration import (
    COUNTERS,
    PipelineCounters,
    counter_delta,
    measured_pipeline,
    parse_args,
    sanitized_sample,
    summarize_samples,
)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--workers", "0"],
        ["--workers", "11"],
        ["--duration", "4"],
        ["--duration", "nan"],
        ["--warmup", "-1"],
        ["--startup-timeout", "inf"],
        ["--target-fps", "0"],
        ["--preview-fps", "31"],
        ["--face-size", "630", "640"],
        ["--body-size", "0", "640"],
        ["--synthetic-recognition-faces", "11"],
        ["--recognition-cadence", "0"],
        ["--device", "auto"],
    ],
)
def test_invalid_benchmarks_are_rejected_before_camera_or_gpu_access(arguments):
    with pytest.raises(SystemExit) as error:
        parse_args([*arguments, "--output", "unused.json"])
    assert error.value.code == 2


def sample(second, *, inference_fps=24, cycle_fps=30, preview_fps=24):
    row = {field: 0 for field in COUNTERS}
    row.update(
        frames=round(second * cycle_fps),
        inference_frames=round(second * inference_fps),
        preview_frames=round(second * preview_fps),
        source_sequence=round(second * 30),
        motion_skipped_frames=round(second * (cycle_fps - inference_fps)),
        status="running",
        epoch=0,
        timing_p95_ms={"pipeline": 18.5},
    )
    return {
        "elapsed_s": second,
        "workers": {0: row},
        "batches": {
            "face": {
                "batches": round(second * 6),
                "frames": round(second * 24),
                "failures": 0,
                "max_batch_size_seen": 4,
                "last_batch_size": 4,
            }
        },
    }


def test_inference_fps_uses_real_gpu_counters_and_rolling_windows_instead_of_cycle_counts():
    samples = [sample(second) for second in range(11)]
    report = summarize_samples(samples, 24)
    worker = report["workers"][0]
    assert worker["inference_fps"] == 24
    assert worker["processing_cycle_fps"] == 30
    assert worker["preview_fps"] == 24
    assert worker["rolling_min_5s_inference_fps"] == 24
    assert worker["rolling_5s_windows"] == 6
    assert worker["counter_deltas"]["inference_frames"] == 240
    assert report["all_workers_meet_target_rolling_5s"]
    assert report["batch_counter_deltas"]["face"]["batches"] == 60
    assert report["batch_counter_deltas"]["face"]["frames"] == 240


def test_a_mid_measurement_slowdown_is_not_hidden_by_a_good_overall_average():
    samples = [sample(second) for second in range(11)]
    for second, item in enumerate(samples):
        item["workers"][0]["inference_frames"] = min(second, 5) * 30 + max(0, second - 5) * 18
    report = summarize_samples(samples, 24)
    assert report["workers"][0]["inference_fps"] == 24
    assert report["workers"][0]["rolling_min_5s_inference_fps"] == 18
    assert report["all_workers_meet_target_mean"]
    assert not report["all_workers_meet_target_rolling_5s"]


def test_engine_build_stalls_are_not_published_as_steady_state_fps_results():
    samples = [sample(second, inference_fps=0, cycle_fps=0, preview_fps=0) for second in range(11)]
    with pytest.raises(ValueError, match="stalled"):
        summarize_samples(samples, 24)


@pytest.mark.parametrize("mutation", ["reset", "missing", "stopped", "reconnected"])
def test_discontinuities_cannot_produce_a_valid_throughput_claim(mutation):
    samples = [sample(second) for second in range(7)]
    if mutation == "reset":
        samples[3]["workers"][0]["inference_frames"] = 0
    elif mutation == "missing":
        samples[3]["workers"].clear()
    elif mutation == "stopped":
        samples[3]["workers"][0]["status"] = "ended"
    else:
        samples[3]["workers"][0]["epoch"] = 1
    with pytest.raises(ValueError):
        summarize_samples(samples, 24)


def test_counter_delta_rejects_boolean_negative_and_reset_values():
    for first, last in ((True, 2), (0, -1), (5, 4), (1.5, 3)):
        with pytest.raises(ValueError):
            counter_delta(first, last, "inference_frames")


def test_measurement_wrapper_forwards_new_pipeline_kwargs_and_runs_real_synthetic_load_only():
    class Base:
        def __init__(self, config, *args, **kwargs):
            self.config = config
            self.recognizer = kwargs["recognizer"]
            self.marker = kwargs["marker"]

        def process(self, image, frame_index, **kwargs):
            assert kwargs == {"prepared": "prepared", "motion_decision": "decision"}
            return {
                "faces": [],
                "bodies": [],
                "detections_in_roi": 0,
                "timing_ms": {"recognize_match": 2, "pipeline": 10},
            }

    calls = []
    config = SimpleNamespace(source=SimpleNamespace(value="0"))
    counters = PipelineCounters()
    cls = measured_pipeline(Base, counters, 1, 3)
    instance = cls(
        config, marker=123, recognizer=SimpleNamespace(embed=lambda *args: calls.append(1))
    )
    for index in range(1, 7):
        result = instance.process(
            np.zeros((200, 200, 3), np.uint8),
            index,
            prepared="prepared",
            motion_decision="decision",
        )
        assert result["faces"] == []  # No fabricated verification/identity observations.
        assert result["timing_ms"]["pipeline"] >= 10
    assert len(calls) == 2
    assert counters.at(0, 6)["synthetic_embedding_calls"] == 2
    assert counters.at(0, 6)["real_embedding_calls"] == 0


def test_samples_whitelist_numeric_data_without_retaining_source_names_faces_or_embeddings():
    counters = PipelineCounters()
    counters.add(
        0,
        1,
        {
            field: 0
            for field in COUNTERS
            if field
            not in {
                "frames",
                "inference_frames",
                "motion_skipped_frames",
                "source_sequence",
                "dropped_sequences",
                "preview_frames",
                "recognition_calls",
            }
        },
    )
    camera = {field: 0 for field in COUNTERS}
    camera.update(
        id="private-id",
        name="Private name",
        source="rtsp://secret",
        faces=[{"identity": "Private identity", "embedding": [1, 0]}],
        frames=1,
        inference_frames=1,
        status="running",
        stream_epoch=0,
        timing_p95_ms={"pipeline": 1, "unknown_private_value": 2},
    )
    manager = SimpleNamespace(
        snapshot=lambda: {
            "cameras": [camera],
            "runtime": {
                "batching": {
                    "enabled": True,
                    "face": {"batches": 1, "frames": 1, "private": "secret"},
                }
            },
        }
    )
    result = sanitized_sample(manager, counters, {"private-id": 0}, 0)
    text = str(result)
    assert "Private" not in text and "secret" not in text and "private" not in text
    assert "identity" not in text and "'embedding':" not in text
    assert result["workers"][0]["inference_frames"] == 1
    assert result["workers"][0]["timing_p95_ms"] == {"pipeline": 1}
