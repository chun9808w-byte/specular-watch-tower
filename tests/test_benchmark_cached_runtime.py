import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.benchmark_cached_runtime as benchmark
from chokepoint.config import AppConfig
from scripts.benchmark_cached_runtime import (
    PipelineStats,
    assert_dashboard_idle,
    cached_source_factory,
    isolated_runtime,
    pipeline_with_synthetic_load,
    wait_ready,
)


def test_cached_source_uses_elapsed_slots_and_skips_superseded_frames():
    now = [10.0]
    frame = np.zeros((10, 10, 3), np.uint8)
    source = cached_source_factory(frame, fps=30, clock=lambda: now[0])(None)
    source.__enter__()
    stop = threading.Event()
    first = source.read(stop)
    now[0] += 1
    latest = source.read(stop)
    assert first.sequence == 1
    assert latest.sequence == 31
    assert latest.image is frame
    assert not source.is_alive
    source.close()
    assert source.read(stop) is None


def test_synthetic_load_runs_real_adapter_calls_without_fabricating_faces():
    calls = []

    class Base:
        def __init__(self, config, detector, recognizer, gallery):
            self.config, self.recognizer = config, recognizer

        def process(self, image, index):
            return {
                "faces": [],
                "detections_in_roi": 0,
                "timing_ms": {"pipeline": 1.0, "recognize_match": 0.0},
            }

    stats = PipelineStats()
    measured = pipeline_with_synthetic_load(Base, stats, 1)
    config = SimpleNamespace(
        source=SimpleNamespace(value="0"), recognition=SimpleNamespace(every_n_frames=3)
    )
    recognizer = SimpleNamespace(embed=lambda image, points: calls.append(points.copy()))
    pipeline = measured(config, None, recognizer, None)
    for index in range(1, 8):
        result = pipeline.process(np.zeros((160, 200, 3), np.uint8), index)
        assert result["faces"] == []
        assert result["detections_in_roi"] == 0
    assert len(calls) == 3
    assert stats.at(0, 7)["synthetic_embedding_calls"] == 3
    assert stats.at(0, 7)["real_faces_detected_max"] == 0
    assert stats.at(0, 7)["real_embedding_calls"] == 0
    assert result["timing_ms"]["recognize_match"] >= 0
    assert "identity" not in json.dumps(stats.at(0, 7))


def test_measured_pipeline_forwards_runtime_context_and_prepared_detection_keywords():
    context = {
        name: object() for name in ("session_cache", "body_detector", "body_reid", "stop_event")
    }
    process_context = {name: object() for name in ("motion_decision", "prepared")}
    extra_constructor, extra_process = object(), object()
    observed = {}

    class Base:
        def __init__(self, config, detector, recognizer, gallery, *args, **kwargs):
            self.config, self.recognizer = config, recognizer
            observed["constructor"] = args, kwargs

        def process(self, image, index, *args, **kwargs):
            observed["process"] = args, kwargs
            return {
                "faces": [],
                "detections_in_roi": 0,
                "timing_ms": {"pipeline": 7.5, "recognize_match": 0.0},
            }

    measured = pipeline_with_synthetic_load(Base, PipelineStats(), 0)
    config = SimpleNamespace(
        source=SimpleNamespace(value="0"), recognition=SimpleNamespace(every_n_frames=1)
    )
    pipeline = measured(config, None, None, None, extra_constructor, **context)
    result = pipeline.process(
        np.zeros((160, 200, 3), np.uint8), 1, extra_process, **process_context
    )
    assert observed["constructor"] == ((extra_constructor,), context)
    assert observed["process"] == ((extra_process,), process_context)
    assert result["timing_ms"]["pipeline"] == 7.5


def test_motion_skips_never_add_synthetic_graph_calls_or_gpu_time(monkeypatch):
    class Base:
        def __init__(self, config, detector, recognizer, gallery, **kwargs):
            self.config, self.recognizer = config, recognizer

        def process(self, image, index, **kwargs):
            assert kwargs["motion_decision"] == "idle"
            return {
                "faces": [],
                "detections_in_roi": 0,
                "inference_skipped": True,
                "timing_ms": {"pipeline": 0.75, "recognize_match": 0.0},
            }

    def forbidden(*args):
        raise AssertionError("A motion-gated frame must not add recognition graph work")

    monkeypatch.setattr(benchmark.time, "perf_counter", forbidden)
    config = SimpleNamespace(
        source=SimpleNamespace(value="0"), recognition=SimpleNamespace(every_n_frames=1)
    )
    stats = PipelineStats()
    measured = pipeline_with_synthetic_load(Base, stats, 2)
    pipeline = measured(config, None, SimpleNamespace(embed=forbidden), None)
    result = pipeline.process(np.zeros((160, 200, 3), np.uint8), 1, motion_decision="idle")
    assert result["inference_skipped"]
    assert result["timing_ms"] == {"pipeline": 0.75, "recognize_match": 0.0}
    assert stats.at(0, 1)["synthetic_embedding_calls"] == 0


def test_synthetic_duration_is_added_to_underlying_prepared_gpu_timing(monkeypatch):
    calls = []

    class Base:
        def __init__(self, config, detector, recognizer, gallery):
            self.config, self.recognizer = config, recognizer

        def process(self, image, index, *, prepared):
            assert prepared["elapsed_seconds"] == 0.9
            return {
                "faces": [],
                "detections_in_roi": 0,
                "timing_ms": {"pipeline": 942.5, "recognize_match": 4.5},
            }

    ticks = iter([10.0, 10.025])
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(ticks))
    config = SimpleNamespace(
        source=SimpleNamespace(value="0"), recognition=SimpleNamespace(every_n_frames=1)
    )
    recognizer = SimpleNamespace(embed=lambda *_: calls.append(1))
    measured = pipeline_with_synthetic_load(Base, PipelineStats(), 1)
    result = measured(config, None, recognizer, None).process(
        np.zeros((160, 200, 3), np.uint8), 1, prepared={"elapsed_seconds": 0.9}
    )
    assert len(calls) == 1
    assert result["timing_ms"]["pipeline"] == pytest.approx(967.5)
    assert result["timing_ms"]["recognize_match"] == pytest.approx(29.5)


@pytest.mark.parametrize("status", ["starting", "running", "stopping"])
def test_active_dashboard_is_rejected_without_stopping_it(status):
    with pytest.raises(RuntimeError, match="Stop dashboard cameras"):
        assert_dashboard_idle({"cameras": [{"status": status}]})


def test_isolation_restores_module_and_rejects_cpu_fallback():
    class Base:
        pass

    detector = SimpleNamespace(
        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    )
    original_source = object()

    def original_models(config, selected):
        return detector, detector

    module = SimpleNamespace(FrameSource=original_source, Pipeline=Base, _models=original_models)
    with isolated_runtime(module, np.zeros((10, 10, 3), np.uint8), 0):
        with pytest.raises(RuntimeError, match="CUDA did not activate"):
            module._models(SimpleNamespace(device="cuda"), ["CUDAExecutionProvider"])
    assert module.FrameSource is original_source
    assert module.Pipeline is Base
    assert module._models is original_models


def test_strict_model_wrapper_forwards_batch_factory_and_retains_cuda_requirement():
    observed = []
    factory, extra = object(), object()
    model = SimpleNamespace(
        session=SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
    )

    def original_models(config, selected, *args, **kwargs):
        observed.append((config, selected, args, kwargs))
        return model, model

    original_source = object()
    pipeline_before = type("Base", (), {})
    module = SimpleNamespace(
        FrameSource=original_source, Pipeline=pipeline_before, _models=original_models
    )
    selected = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cuda = SimpleNamespace(device="cuda")
    with isolated_runtime(module, np.zeros((10, 10, 3), np.uint8), 0) as (_, providers):
        assert module._models(cuda, selected, extra, detector_factory=factory) == (model, model)
        assert observed == [(cuda, selected, (extra,), {"detector_factory": factory})]
        assert providers["detector"][0] == "CUDAExecutionProvider"
        for device in ("auto", "cpu", "tensorrt"):
            with pytest.raises(RuntimeError, match="strict CUDA mode"):
                module._models(SimpleNamespace(device=device), selected, detector_factory=factory)
        assert len(observed) == 1
    assert module.FrameSource is original_source and module.Pipeline is pipeline_before
    assert module._models is original_models


def test_readiness_accepts_requested_worker_count():
    manager = SimpleNamespace(
        snapshot=lambda: {"cameras": [{"status": "running", "frames": 3} for _ in range(4)]}
    )
    wait_ready(manager, workers=4, timeout=0.1)


def test_cli_forwards_worker_count_and_rectangular_size_without_gpu(tmp_path, monkeypatch):
    calls = []
    settings = {"app": AppConfig().model_dump(mode="json")}
    monkeypatch.setattr(
        benchmark,
        "load_cached_frame",
        lambda *args: (
            np.zeros((2, 2, 3), np.uint8),
            settings,
            [],
            lambda: {"cameras": []},
        ),
    )

    def run(*args, **kwargs):
        calls.append(kwargs)
        return {"valid": True}

    monkeypatch.setattr(benchmark, "run_variant", run)
    path = tmp_path / "report.json"
    assert (
        benchmark.main(
            [
                "--workers",
                "4",
                "--detector-size",
                "640",
                "384",
                "--duration",
                "5",
                "--warmup",
                "0",
                "--output",
                str(path),
            ]
        )
        == 0
    )
    assert calls[0]["workers"] == 4
    assert calls[0]["detector_size"] == (640, 384)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["worker_count"] == 4
    assert report["detector_input"] == [640, 384]


@pytest.mark.parametrize("arguments", [["--workers", "0"], ["--detector-size", "640", "385"]])
def test_invalid_worker_count_and_geometry_fail_before_api(arguments, tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Invalid arguments must not access the dashboard")

    monkeypatch.setattr(benchmark, "load_cached_frame", forbidden)
    with pytest.raises(SystemExit) as error:
        benchmark.main([*arguments, "--output", str(tmp_path / "unused.json")])
    assert error.value.code == 2
