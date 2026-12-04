"""Measure actual isolated CameraManager workers on one RAM-only cached frame.

The production dashboard is read-only and must remain idle. This measures
cached compute throughput, not live camera/network/decode or identity accuracy.
No source frames, face observations, identities, or embedding vectors are saved.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from chokepoint.config import AppConfig
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.models import FACE_TEMPLATE

if __package__:
    from .benchmark_cached_runtime import (
        assert_dashboard_idle,
        cached_source_factory,
        load_cached_frame,
    )
else:
    from benchmark_cached_runtime import (
        assert_dashboard_idle,
        cached_source_factory,
        load_cached_frame,
    )

COUNTERS = (
    "frames",
    "inference_frames",
    "motion_skipped_frames",
    "source_sequence",
    "dropped_sequences",
    "preview_frames",
    "recognition_calls",
    "real_embedding_calls",
    "synthetic_embedding_calls",
    "quality_accepted",
    "face_detections",
    "body_detections",
    "tracked_observations",
)
TIMINGS = (
    "detect_roi",
    "body_detect",
    "recognize_match",
    "body_reid",
    "motion_gate",
    "model_queue_wait",
    "pipeline",
    "preview_encode",
    "decode_to_publish",
)
BATCH_FIELDS = (
    "batches",
    "frames",
    "max_batch_size_seen",
    "last_batch_size",
    "failures",
    "queue_size",
    "pending",
    "request_timeouts",
    "request_cancellations",
    "queue_rejections",
)


class PipelineCounters:
    def __init__(self):
        self._lock = threading.Lock()
        self._rows = {}

    def add(self, worker, frame_index, values):
        with self._lock:
            self._rows.setdefault(worker, deque(maxlen=256)).append((frame_index, dict(values)))

    def at(self, worker, frame_index):
        with self._lock:
            for index, values in reversed(self._rows.get(worker, ())):
                if index == frame_index:
                    return dict(values)
        raise RuntimeError("Could not align benchmark counters with a published frame")


def measured_pipeline(base, counters, synthetic_faces, recognition_cadence):
    class MeasuredPipeline(base):
        def __init__(self, config, *args, **kwargs):
            super().__init__(config, *args, **kwargs)
            self._benchmark_worker = int(config.source.value)
            self._benchmark_counts = {
                "real_embedding_calls": 0,
                "synthetic_embedding_calls": 0,
                "quality_accepted": 0,
                "face_detections": 0,
                "body_detections": 0,
                "tracked_observations": 0,
            }

        def process(self, image, frame_index, *args, **kwargs):
            result = super().process(image, frame_index, *args, **kwargs)
            counts = self._benchmark_counts
            if not result.get("inference_skipped"):
                if synthetic_faces and (frame_index - 1) % recognition_cadence == 0:
                    started = time.perf_counter()
                    for index in range(synthetic_faces):
                        shift = np.array(
                            [(image.shape[1] - 112) / 2 + index, (image.shape[0] - 112) / 2],
                            np.float32,
                        )
                        self.recognizer.embed(image, FACE_TEMPLATE + shift)
                        counts["synthetic_embedding_calls"] += 1
                    extra = (time.perf_counter() - started) * 1000
                    result["timing_ms"]["recognize_match"] += extra
                    result["timing_ms"]["pipeline"] += extra
                counts["real_embedding_calls"] += sum(
                    bool(face.get("embedded")) for face in result["faces"]
                )
                counts["quality_accepted"] += sum(
                    bool(face.get("quality", {}).get("accepted")) for face in result["faces"]
                )
                counts["face_detections"] += result.get("detections_in_roi", 0)
                counts["body_detections"] += len(result.get("bodies", ()))
                counts["tracked_observations"] += len(result["faces"])
            counters.add(self._benchmark_worker, frame_index, counts)
            return result

    return MeasuredPipeline


@contextmanager
def isolated_runtime(module, frame, device, synthetic_faces=0, recognition_cadence=3):
    original = module.FrameSource, module.Pipeline, module._models, module._tracking_models
    counters, providers = PipelineCounters(), {}
    expected = "TensorrtExecutionProvider" if device == "tensorrt" else "CUDAExecutionProvider"

    def verify(name, model):
        if model is None:
            return
        active = list(model.session.get_providers())
        if not active or active[0] != expected:
            raise RuntimeError(f"Strict {device} did not activate for benchmark {name}")
        providers[name] = active

    def models(config, selected, *args, **kwargs):
        if config.device != device:
            raise RuntimeError("Benchmark device changed unexpectedly")
        detector, recognizer = original[2](config, selected, *args, **kwargs)
        verify("face_detector", detector)
        verify("recognizer", recognizer)
        return detector, recognizer

    def tracking_models(config, selected, *args, **kwargs):
        detector, recognizer = original[3](config, selected, *args, **kwargs)
        verify("body_detector", detector)
        verify("body_reid", recognizer)
        return detector, recognizer

    module.FrameSource = cached_source_factory(frame, fps=30)
    module.Pipeline = measured_pipeline(original[1], counters, synthetic_faces, recognition_cadence)
    module._models, module._tracking_models = models, tracking_models
    try:
        yield counters, providers
    finally:
        module.FrameSource, module.Pipeline, module._models, module._tracking_models = original


def counter_delta(first, last, label):
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (first, last)
        )
        or last < first
    ):
        raise ValueError(f"Invalid or reset benchmark counter: {label}")
    return last - first


def summarize_samples(samples, target_fps):
    if len(samples) < 2 or samples[-1]["elapsed_s"] <= samples[0]["elapsed_s"]:
        raise ValueError("A positive measurement interval with two samples is required")
    elapsed = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"]
    indices = set(samples[0]["workers"])
    if any(set(sample["workers"]) != indices for sample in samples):
        raise ValueError("A cached benchmark worker disappeared")
    workers = []
    for index in sorted(indices):
        rows = [sample["workers"][index] for sample in samples]
        if any(row["status"] != "running" for row in rows):
            raise ValueError("A cached benchmark worker stopped during measurement")
        if len({row["epoch"] for row in rows}) != 1:
            raise ValueError("A cached benchmark worker reconnected during measurement")
        for previous, current in zip(rows, rows[1:]):
            for field in COUNTERS:
                counter_delta(previous[field], current[field], field)
        deltas = {
            field: counter_delta(rows[0][field], rows[-1][field], field) for field in COUNTERS
        }
        rolling = []
        start = 0
        for end in range(1, len(samples)):
            while (
                start + 1 < end and samples[end]["elapsed_s"] - samples[start + 1]["elapsed_s"] >= 5
            ):
                start += 1
            duration = samples[end]["elapsed_s"] - samples[start]["elapsed_s"]
            if duration >= 5:
                rolling.append(
                    (rows[end]["inference_frames"] - rows[start]["inference_frames"]) / duration
                )
        minimum = min(rolling) if rolling else None
        if deltas["inference_frames"] == 0 or any(value == 0 for value in rolling):
            raise ValueError(
                "A worker stalled during measurement; cold builds are not FPS evidence"
            )
        fps = deltas["inference_frames"] / elapsed
        workers.append(
            {
                "worker_index": index,
                "elapsed_seconds": elapsed,
                "inference_fps": fps,
                "processing_cycle_fps": deltas["frames"] / elapsed,
                "preview_fps": deltas["preview_frames"] / elapsed,
                "incoming_scheduled_fps": deltas["source_sequence"] / elapsed,
                "rolling_min_5s_inference_fps": minimum,
                "rolling_5s_windows": len(rolling),
                "counter_deltas": deltas,
                "timing_p95_ms": dict(rows[-1]["timing_p95_ms"]),
                "peak_rolling_p95_ms": {
                    key: max(row["timing_p95_ms"].get(key, 0) for row in rows) for key in TIMINGS
                },
                "meets_target_mean": fps >= target_fps,
                "meets_target_rolling_5s": minimum is not None and minimum >= target_fps,
            }
        )
    batch_deltas = {}
    for name in ("face", "body"):
        before, after = samples[0]["batches"].get(name), samples[-1]["batches"].get(name)
        if before is not None and after is not None:
            batch_deltas[name] = {
                "batches": counter_delta(before["batches"], after["batches"], "batches"),
                "frames": counter_delta(before["frames"], after["frames"], "batch frames"),
                "failures": counter_delta(before["failures"], after["failures"], "failures"),
                "largest_batch_seen": after["max_batch_size_seen"],
                "last_batch_size": after["last_batch_size"],
            }
    return {
        "elapsed_seconds": elapsed,
        "workers": workers,
        "batch_counter_deltas": batch_deltas,
        "all_workers_meet_target_mean": all(row["meets_target_mean"] for row in workers),
        "all_workers_meet_target_rolling_5s": all(
            row["meets_target_rolling_5s"] for row in workers
        ),
    }


def sanitized_sample(manager, counters, indices, elapsed):
    state = manager.snapshot()
    workers = {}
    for camera in state["cameras"]:
        index = indices[camera["id"]]
        row = {field: int(camera[field]) for field in COUNTERS if field in camera}
        row.update(counters.at(index, camera["frames"]))
        row.update(
            status=camera["status"],
            epoch=camera["stream_epoch"],
            timing_p95_ms={
                key: float(value)
                for key, value in camera.get("timing_p95_ms", {}).items()
                if key in TIMINGS
            },
        )
        workers[index] = row
    batches = {
        name: {field: int(value[field]) for field in BATCH_FIELDS if field in value}
        for name, value in (state["runtime"].get("batching") or {}).items()
        if name in {"face", "body"} and isinstance(value, dict)
    }
    return {"elapsed_s": elapsed, "workers": workers, "batches": batches}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-id")
    parser.add_argument("--device", choices=("cuda", "tensorrt"), default="tensorrt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--target-fps", type=float, default=24)
    parser.add_argument("--preview-fps", type=float, default=24)
    parser.add_argument("--face-size", type=int, nargs=2, default=(640, 640))
    parser.add_argument("--body-size", type=int, nargs=2, default=(640, 640))
    parser.add_argument("--batching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--trt-cache", type=Path, default=Path("runs/tensorrt-cache"))
    parser.add_argument("--synthetic-recognition-faces", type=int, default=0)
    parser.add_argument("--recognition-cadence", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 10:
        parser.error("Workers must be in [1,10]")
    if (
        not math.isfinite(args.duration)
        or args.duration < 5
        or not math.isfinite(args.warmup)
        or args.warmup < 0
        or not math.isfinite(args.startup_timeout)
        or args.startup_timeout <= 0
    ):
        parser.error("Use duration >=5, warmup >=0, and a positive finite startup timeout")
    if any(
        not math.isfinite(value) or not 1 <= value <= 30
        for value in (args.target_fps, args.preview_fps)
    ):
        parser.error("Processing and preview FPS must be in [1,30]")
    if not 0 <= args.synthetic_recognition_faces <= 10 or args.recognition_cadence < 1:
        parser.error("Synthetic faces must be in [0,10]; recognition cadence must be positive")
    if any(value < 32 or value % 32 for value in (*args.face_size, *args.body_size)):
        parser.error("Face/body dimensions must be positive multiples of 32")
    return args


def run_case(args, frame, original_settings, roi, check_idle, *, module=None):
    if module is None:
        import chokepoint.dashboard_runtime as module
    check_idle()
    with tempfile.TemporaryDirectory(prefix="chokepoint-camera-acceleration-") as temporary:
        directory = Path(temporary)
        config = AppConfig.model_validate(original_settings["app"])
        config.device = args.device
        config.detector.path = Path("models/scrfd_2.5g_bnkps.onnx").resolve()
        config.detector.input_size = tuple(args.face_size)
        config.recognition.path = Path("models/w600k_r50.onnx").resolve()
        config.recognition.family = "arcface"
        config.recognition.gallery = directory / "empty-gallery.npz"
        config.recognition.every_n_frames = args.recognition_cadence
        config.body.enabled, config.body_reid.enabled = True, False
        config.body.path = Path("models/yolo11n.onnx").resolve()
        config.body.input_size = tuple(args.body_size)
        config.motion.enabled = config.sessions.enabled = config.supervision.enabled = False
        config.source.env = ""
        config.output = directory / "unused.jsonl"
        config.tensorrt.cache_path = args.trt_cache.resolve()
        config.tensorrt.fp16 = args.fp16
        manager = None
        with isolated_runtime(
            module, frame, args.device, args.synthetic_recognition_faces, args.recognition_cadence
        ) as (counters, providers):
            try:
                manager = module.CameraManager(config, directory / "state.json")
                settings = DashboardSettings.model_validate(manager.get_settings())
                settings.runtime.target_fps = args.target_fps
                settings.runtime.preview_fps = args.preview_fps
                settings.runtime.max_active_cameras = args.workers
                settings.runtime.batching_enabled = args.batching
                settings.runtime.max_batch_size = 4
                settings.runtime.batch_wait_ms = 5
                settings.runtime.preview_width = 960
                settings.runtime.jpeg_quality = 80
                manager.save_settings(settings)
                indices = {}
                for index in range(args.workers):
                    camera = manager.add_camera(
                        CameraInput(
                            name=f"Cached worker {index + 1}",
                            source_type="webcam",
                            source=str(index),
                            roi=roi,
                        )
                    )
                    indices[camera["id"]] = index
                print(
                    f"Preparing {args.workers} isolated {args.device} CameraManager workers…",
                    file=sys.stderr,
                    flush=True,
                )
                manager.start_all()
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    check_idle()
                    cameras = manager.snapshot()["cameras"]
                    if any(camera["status"] == "error" for camera in cameras):
                        raise RuntimeError("An isolated worker failed; inspect model readiness")
                    if len(cameras) == args.workers and all(
                        camera["status"] == "running" and camera["inference_frames"] >= 3
                        for camera in cameras
                    ):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Isolated workers exceeded startup timeout")
                    time.sleep(0.1)
                warmup_end = time.monotonic() + args.warmup
                while time.monotonic() < warmup_end:
                    check_idle()
                    time.sleep(min(0.2, max(0, warmup_end - time.monotonic())))
                print(
                    f"Measuring {args.duration:g}s of cached compute; not live-camera FPS…",
                    file=sys.stderr,
                    flush=True,
                )
                started = time.monotonic()
                samples = [sanitized_sample(manager, counters, indices, 0.0)]
                next_sample = 1.0
                while True:
                    check_idle()
                    elapsed = time.monotonic() - started
                    if elapsed >= min(next_sample, args.duration):
                        samples.append(sanitized_sample(manager, counters, indices, elapsed))
                        if elapsed >= args.duration:
                            break
                        next_sample += 1
                    time.sleep(
                        min(
                            0.05,
                            max(0, min(next_sample, args.duration) - (time.monotonic() - started)),
                        )
                    )
                check_idle()
                result = summarize_samples(samples, args.target_fps)
                result.update(
                    model_providers=providers,
                    samples=samples,
                    models={
                        "face": "scrfd_2.5g_bnkps.onnx",
                        "recognizer": "w600k_r50.onnx",
                        "body": "yolo11n.onnx",
                    },
                    face_input=list(args.face_size),
                    body_input=list(args.body_size),
                    body_tracking=True,
                    motion_gating=False,
                    enrolled_count=0,
                    worker_count=args.workers,
                    device=args.device,
                    fp16=args.fp16,
                    batching_enabled=args.batching,
                    max_batch_size=4,
                    batch_wait_ms=5,
                    target_fps=args.target_fps,
                    preview_target_fps=args.preview_fps,
                    warmup_seconds=args.warmup,
                    synthetic_recognition_faces=args.synthetic_recognition_faces,
                    synthetic_recognition_cadence=args.recognition_cadence,
                    source_schedule_fps=30,
                    source_dimensions=[frame.shape[1], frame.shape[0]],
                    recognition_roi_enabled=bool(roi),
                )
                return result
            finally:
                if manager is not None:
                    manager.close()
                    if any(camera.active for camera in manager._cameras.values()):
                        raise RuntimeError("An isolated benchmark camera did not stop")


def main(argv=None):
    args = parse_args(argv)
    try:
        frame, settings, roi, read_dashboard = load_cached_frame(args.url, args.camera_id)
        result = run_case(
            args, frame, settings, roi, lambda: assert_dashboard_idle(read_dashboard())
        )
        report = {
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_kind": "RAM-only repeated cached dashboard snapshot",
            "accuracy_evaluated": False,
            "live_camera_fps": False,
            "limitations": [
                "No camera/network/decode, motion, identity-locking, or accuracy evaluation.",
                "The gallery is empty; real clean faces can cause repeated recognition work.",
                "Synthetic recognition runs the actual graph on synthetic landmarks; "
                "it creates no observations.",
                "Only isolated temporary empty databases are used. "
                "No frames, names, embeddings or stream URLs are saved.",
            ],
            "result": result,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "inference_fps": [worker["inference_fps"] for worker in result["workers"]],
                    "batch_counter_deltas": result["batch_counter_deltas"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    except Exception as exc:
        print(f"Cached acceleration benchmark aborted ({type(exc).__name__}).", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
