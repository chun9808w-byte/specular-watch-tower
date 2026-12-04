"""Repeatable CPU stage benchmarks using one in-memory frame.

This measures detection/embedding capacity, not live-camera FPS or recognition
accuracy. It never saves the input image, aligned crops, or embeddings. Run while
camera inference and other CPU workloads are idle for useful thread comparisons.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort

import chokepoint.models as models
from chokepoint.config import load_config
from chokepoint.quality import QualityGate

OFFICIAL_SAMPLE = (
    "https://raw.githubusercontent.com/deepinsight/insightface/v0.7/"
    "python-package/insightface/data/images/t1.jpg"
)
MAX_IMAGE_BYTES = 12 * 1024 * 1024


def summarize_ms(values: list[float]) -> dict:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Timing samples must be a nonempty finite sequence.")
    if np.any(samples <= 0):
        raise ValueError("Timing samples must be positive.")
    mean = float(samples.mean())
    return {
        "samples": int(samples.size),
        "mean_ms": round(mean, 3),
        "p50_ms": round(float(np.percentile(samples, 50)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "min_ms": round(float(samples.min()), 3),
        "max_ms": round(float(samples.max()), 3),
        "throughput_fps": round(1000 / mean, 3),
    }


def _measure(operation, warmup: int, iterations: int, observe=None):
    latest = None
    for _ in range(warmup):
        latest = operation()
    elapsed, observations = [], []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        latest = operation()
        elapsed.append((time.perf_counter_ns() - started) / 1_000_000)
        if observe is not None:
            observations.append(observe(latest))
    return summarize_ms(elapsed), observations, latest


def _request_bytes(url: str, limit: int, timeout: int = 5) -> bytes:
    request = Request(url, headers={"User-Agent": "Chokepoint-Inference-Benchmark/1"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Input exceeds the benchmark's size limit.")
    return payload


def _decode_image(payload: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or not image.size or image.shape[0] * image.shape[1] > 40_000_000:
        raise ValueError("Input is not a supported image within the image-size limit.")
    return image


def _dashboard_image(base_url: str, camera_id: str | None) -> np.ndarray:
    url = urlsplit(base_url)
    if (
        url.scheme not in {"http", "https"}
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
    ):
        raise ValueError("Dashboard URL must address the local loopback dashboard.")
    base_url = base_url.rstrip("/")
    if camera_id:
        ids = [camera_id]
    else:
        state = json.loads(_request_bytes(f"{base_url}/api/state", 2 * 1024 * 1024))
        cameras = sorted(
            state.get("cameras", []), key=lambda item: item.get("frames", 0), reverse=True
        )
        ids = [camera["id"] for camera in cameras[:3]]
    for selected in ids:
        try:
            return _decode_image(
                _request_bytes(
                    f"{base_url}/api/cameras/{quote(selected, safe='')}/snapshot.jpg",
                    MAX_IMAGE_BYTES,
                )
            )
        except Exception:
            continue
    raise ValueError("No cached camera snapshot is available.")


def _input_image(args) -> tuple[np.ndarray, str]:
    if args.image is not None:
        if args.image.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Input image exceeds the benchmark's size limit.")
        return _decode_image(args.image.read_bytes()), "local_image"
    try:
        return _dashboard_image(args.dashboard_url, args.camera_id), "cached_dashboard_snapshot"
    except Exception:
        if args.no_sample_fallback:
            raise RuntimeError(
                "No cached snapshot is available; provide --image or enable sample fallback."
            ) from None
        print(
            "No cached dashboard snapshot is available; using the official sample in memory.",
            flush=True,
        )
        try:
            return _decode_image(
                _request_bytes(OFFICIAL_SAMPLE, MAX_IMAGE_BYTES, timeout=15)
            ), "official_insightface_sample"
        except Exception:
            raise RuntimeError(
                "Cannot load the official sample; provide a local --image."
            ) from None


def _session(model_path: Path, threads: int, disable_spinning: bool = False):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if disable_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


@contextmanager
def _cpu_session_factory(threads: int, disable_spinning: bool = False):
    """Override only this standalone process; restore the app factory on exit."""
    previous = models._create_session
    models._create_session = lambda model_path, providers, log_severity_level=None: _session(
        model_path, threads, disable_spinning
    )
    try:
        yield
    finally:
        models._create_session = previous


def _supports_size(shape: list, size: int) -> bool:
    if len(shape) != 4:
        return False
    return all(not isinstance(value, int) or value <= 0 or value == size for value in shape[2:4])


def _hardware() -> dict:
    result = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "processor_identifier": os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        result.update(
            physical_cpu_count=psutil.cpu_count(logical=False),
            memory_total_gb=round(psutil.virtual_memory().total / 1024**3, 2),
        )
    except ImportError:
        pass
    return result


def run_benchmark(args) -> dict:
    config = load_config(args.config)
    if args.detector is not None:
        config.detector.path = args.detector.resolve()
    if args.recognizer is not None:
        config.recognition.path = args.recognizer.resolve()
    if not config.detector.path.is_file() or not config.recognition.path.is_file():
        raise ValueError(
            "Compatible detector and recognizer ONNX weights must already be installed."
        )
    image, source_kind = _input_image(args)
    cv2.setNumThreads(1)
    metadata_session = _session(config.detector.path, 1, args.disable_spinning)
    detector_input_shape = metadata_session.get_inputs()[0].shape
    del metadata_session
    gc.collect()
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "purpose": "CPU single-stage latency/capacity; not live-camera FPS or accuracy",
        "hardware": _hardware(),
        "runtime": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "available_providers": ort.get_available_providers(),
            "selected_providers": ["CPUExecutionProvider"],
            "opencv_threads": cv2.getNumThreads(),
            "inter_op_num_threads": 1,
            "execution_mode": "ORT_SEQUENTIAL",
            "graph_optimization": "ORT_ENABLE_ALL",
            "default_intra_op_threads_value": 0,
            "log_severity_level": 3,
            "spinning_disabled": args.disable_spinning,
        },
        "input": {"source_kind": source_kind, "width": image.shape[1], "height": image.shape[0]},
        "plan": {
            "warmup": args.warmup,
            "iterations": args.iterations,
            "intra_op_num_threads": args.threads,
            "detector_sizes": args.sizes,
        },
        "detector_input_shape": detector_input_shape,
        "detector": [],
        "recognizer": [],
        "notes": [
            "Each variant repeats the same in-memory image; no image or embeddings are written.",
            "Throughput is 1000/mean_ms for that stage alone, excluding capture, tracking, "
            "other faces, preview and waiting.",
            "Changing detector resolution can change small-face recall "
            "and downstream recognition quality.",
            "Use an idle machine; repeat measurements before treating "
            "small timing differences as meaningful.",
            "ORT warning/info logs, including stale output-metadata shape warnings, "
            "are suppressed to exclude logging overhead. Inference errors and "
            "the adapter's actual output-shape validation remain active.",
        ],
    }
    gate = QualityGate(**config.quality.model_dump(exclude={"edge_margin_px"}))
    for threads in args.threads:
        recognition_image = cv2.resize(image, (112, 112))
        recognition_points = models.FACE_TEMPLATE
        recognition_alignment = "compute_only_resized_frame_template"
        found_quality_face = False
        for size in args.sizes:
            row = {"intra_op_num_threads": threads, "input_size": [size, size]}
            if not _supports_size(detector_input_shape, size):
                row.update(
                    status="skipped",
                    reason="Requested size is unsupported by the model input shape.",
                )
                report["detector"].append(row)
                continue
            detector = None
            try:
                with _cpu_session_factory(threads, args.disable_spinning):
                    detector = models.SCRFD(
                        config.detector.path,
                        input_size=(size, size),
                        score_threshold=config.detector.score_threshold,
                        nms_threshold=config.detector.nms_threshold,
                        providers=["CPUExecutionProvider"],
                    )
                timing, counts, latest = _measure(
                    partial(detector.detect, image),
                    args.warmup,
                    args.iterations,
                    observe=len,
                )
                quality_faces = [face for face in latest if gate.evaluate(image, face).accepted]
                row.update(
                    status="ok",
                    **timing,
                    detection_counts=sorted(set(counts)),
                    quality_accepted_faces=len(quality_faces),
                )
                if quality_faces and not found_quality_face:
                    best = max(quality_faces, key=lambda face: face.score)
                    recognition_image, recognition_points = image, best.keypoints
                    recognition_alignment, found_quality_face = (
                        "quality_accepted_detected_face",
                        True,
                    )
                print(
                    f"Detector {size:3d}px threads={threads}: p50={timing['p50_ms']:.2f}ms "
                    f"p95={timing['p95_ms']:.2f}ms capacity={timing['throughput_fps']:.2f}fps "
                    f"faces={row['detection_counts']}",
                    flush=True,
                )
            except Exception as exc:
                row.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    reason="Model initialization or inference rejected this input contract.",
                )
                print(
                    f"Detector {size}px threads={threads}: failed ({type(exc).__name__})",
                    flush=True,
                )
            finally:
                del detector
                gc.collect()
            report["detector"].append(row)
        row = {
            "intra_op_num_threads": threads,
            "input_size": [112, 112],
            "alignment_source": recognition_alignment,
            "family": config.recognition.family,
        }
        recognizer = None
        try:
            with _cpu_session_factory(threads, args.disable_spinning):
                recognizer = models.ONNXRecognizer(
                    config.recognition.path,
                    family=config.recognition.family,
                    providers=["CPUExecutionProvider"],
                )
            timing, _, latest = _measure(
                partial(recognizer.embed, recognition_image, recognition_points),
                args.warmup,
                args.iterations,
            )
            row.update(status="ok", **timing, embedding_dimension=int(latest.size))
            print(
                f"Recognizer threads={threads}: p50={timing['p50_ms']:.2f}ms "
                f"p95={timing['p95_ms']:.2f}ms capacity={timing['throughput_fps']:.2f}fps",
                flush=True,
            )
        except Exception as exc:
            row.update(
                status="failed",
                error_type=type(exc).__name__,
                reason="Recognizer initialization or embedding inference failed.",
            )
            print(f"Recognizer threads={threads}: failed ({type(exc).__name__})", flush=True)
        finally:
            del recognizer
            gc.collect()
        report["recognizer"].append(row)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = (
        Path("config.local.yaml")
        if Path("config.local.yaml").is_file()
        else Path("config.example.yaml")
    )
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--recognizer", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-id")
    parser.add_argument("--no-sample-fallback", action="store_true")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 0])
    parser.add_argument(
        "--disable-spinning",
        action="store_true",
        help="Disable ORT intra/inter-op worker spinning; default keeps runtime behavior.",
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 480, 320])
    parser.add_argument(
        "--output", type=Path, default=Path("runs/performance/inference-benchmark.json")
    )
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0 or any(value < 0 for value in args.threads):
        parser.error("Iterations must be positive; warmup and thread counts must be nonnegative.")
    if any(value < 32 or value % 32 for value in args.sizes):
        parser.error("Detector sizes must be positive multiples of 32.")
    try:
        report = run_benchmark(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except Exception as exc:
        print(
            "Benchmark could not start. Check input availability, model paths "
            f"and the CPU ONNX runtime ({type(exc).__name__}).",
            flush=True,
        )
        return 1
    print(f"Saved numeric benchmark report: {args.output.resolve()}", flush=True)
    return 0 if any(row["status"] == "ok" for row in report["detector"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
