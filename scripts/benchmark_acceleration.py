"""Read-only cached-tensor CUDA/TensorRT comparison while the dashboard is idle.

Only numeric summaries and model hashes are written. No source frames, face
crops, embeddings, camera URLs, or identities are saved. Results measure raw
ONNX session work, not live camera FPS or the full recognition pipeline.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np

from chokepoint.device import select_providers, tensorrt_runtime_status
from chokepoint.models import _create_session

PUBLIC_SAMPLE = (
    "https://raw.githubusercontent.com/deepinsight/insightface/"
    "master/python-package/insightface/data/images/t1.jpg"
)
SPECS = {
    "scrfd25_batch": ("scrfd_2.5g_batch.onnx", "scrfd", True),
    "yolo": ("yolo11n.onnx", "yolo", True),
    "scrfd25": ("scrfd_2.5g_bnkps.onnx", "scrfd", False),
    "r50": ("w600k_r50.onnx", "recognizer", False),
    "mbf": ("w600k_mbf.onnx", "recognizer", False),
    "scrfd10": ("det_10g.onnx", "scrfd", False),
}
ACTIVE_STATES = {"starting", "running", "reconnecting", "stopping"}


def assert_idle(state):
    if state.get("metrics", {}).get("running_cameras", 0) or any(
        camera.get("status") in ACTIVE_STATES for camera in state.get("cameras", [])
    ):
        raise RuntimeError("Camera processing became active; aborting isolated GPU benchmark")


def local_base(value):
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Dashboard URL must be an unauthenticated loopback URL")
    return value.rstrip("/")


def request_bytes(url, limit=20 * 1024 * 1024):
    with urlopen(
        Request(url, headers={"User-Agent": "Chokepoint-Acceleration-Check/1"}), timeout=5
    ) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Benchmark response exceeds its size limit")
    return payload


def read_idle(base):
    state = json.loads(request_bytes(base + "/api/state", 2 * 1024 * 1024))
    assert_idle(state)


def load_input(base, camera_id, allow_public_fallback=False):
    read_idle(base)
    source = "cached_dashboard_snapshot"
    try:
        payload = request_bytes(
            base + "/api/cameras/" + quote(camera_id, safe="") + "/snapshot.jpg"
        )
    except Exception:
        if not allow_public_fallback:
            raise RuntimeError(
                "Cached snapshot unavailable; no public-image fallback was allowed"
            ) from None
        print("Cached snapshot unavailable; using the official public t1 image in RAM.", flush=True)
        source, payload = "official_public_t1_fallback", request_bytes(PUBLIC_SAMPLE)
    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or not frame.size or np.prod(frame.shape[:2]) > 40_000_000:
        raise ValueError("Unsupported benchmark image")
    read_idle(base)
    return frame, {
        "source": source,
        "shape": list(frame.shape),
        "encoded_sha256": hashlib.sha256(payload).hexdigest(),
    }


def variants(frame):
    """Different inputs expose batch-head mixing; these arrays are never saved."""
    return [
        frame.copy(),
        np.ascontiguousarray(frame[:, ::-1]),
        np.roll(frame, max(1, frame.shape[1] // 7), axis=1),
        cv2.convertScaleAbs(frame, alpha=0.72, beta=17),
    ]


def blob(frame, kind, size):
    if kind == "recognizer":
        # Fixed-shape compute probe only: resizing a whole scene is not face
        # alignment or an identity-quality experiment.
        return cv2.dnn.blobFromImage(
            frame, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    target_w, target_h = max(1, round(width * scale)), max(1, round(height * scale))
    padding = np.full((size, size, 3), 114 if kind == "yolo" else 0, np.uint8)
    left = (size - target_w) // 2 if kind == "yolo" else 0
    top = (size - target_h) // 2 if kind == "yolo" else 0
    padding[top : top + target_h, left : left + target_w] = cv2.resize(frame, (target_w, target_h))
    return cv2.dnn.blobFromImage(
        padding,
        1 / 255 if kind == "yolo" else 1 / 128,
        (size, size),
        (0, 0, 0) if kind == "yolo" else (127.5,) * 3,
        swapRB=True,
    )


def summarize(samples, batch):
    values = np.asarray(samples, np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Timing samples must be positive finite milliseconds")
    mean = float(values.mean())
    return {
        "iterations": len(values),
        "mean_ms": round(mean, 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "aggregate_samples_per_second": round(batch * 1000 / mean, 2),
    }


def parity(batched, singles):
    if not singles or not batched or len(batched) != len(singles[0]):
        return {"passed": False, "reason": "output_count"}
    if any(
        np.asarray(output).ndim < 1 or np.asarray(output).shape[0] != len(singles)
        for output in batched
    ):
        return {"passed": False, "reason": "batch_shape"}
    maximum = 0.0
    for sample, reference in enumerate(singles):
        for output, original in zip(batched, reference):
            original = np.asarray(original)
            actual = np.asarray(output)[sample]
            if original.ndim == actual.ndim + 1 and original.shape[0] == 1:
                original = original[0]
            if original.shape != actual.shape:
                return {"passed": False, "reason": "shape"}
            if not np.isfinite(actual).all() or not np.isfinite(original).all():
                return {"passed": False, "reason": "nonfinite"}
            maximum = max(maximum, float(np.max(np.abs(actual - original))))
            if not np.allclose(actual, original, rtol=1e-3, atol=1e-3):
                return {"passed": False, "reason": "numerical", "max_absolute_error": maximum}
    return {
        "passed": True,
        "max_absolute_error": maximum,
        "rtol": 1e-3,
        "atol": 1e-3,
        "distinct_inputs": len(singles),
    }


class Report:
    def __init__(self, path, payload):
        self.path, self.payload = path, payload
        self.lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.write()

    def write(self):
        with self.lock:
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self.payload, indent=2, allow_nan=False), encoding="utf-8"
            )
            temporary.replace(self.path)


def start_watchdog(base, report, stopped):
    def watch():
        while not stopped.wait(1):
            try:
                read_idle(base)
            except Exception:
                with report.lock:
                    report.payload["status"] = "aborted_camera_activity_or_unavailable_dashboard"
                    report.write()
                print(
                    "Dashboard no longer safely idle; aborting own benchmark process.", flush=True
                )
                os._exit(3)

    thread = threading.Thread(target=watch, name="acceleration-idle-watchdog", daemon=True)
    thread.start()
    return thread


def model_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_parity(actual, expected):
    if len(actual) != len(expected):
        return False
    unused = list(actual)
    for reference in expected:
        if not unused:
            return False
        distances = [float(np.max(np.abs(item.bbox - reference.bbox))) for item in unused]
        best = int(np.argmin(distances))
        selected = unused.pop(best)
        if distances[best] > 1.0 or abs(selected.score - reference.score) > 0.002:
            return False
        if (
            hasattr(reference, "keypoints")
            and np.max(np.abs(selected.keypoints - reference.keypoints)) > 1.0
        ):
            return False
    return True


def adapter_cases(frame, args, base, report):
    """Mirror live providers exactly: no benchmark-only TensorRT shape options."""
    from chokepoint.batch_models import BatchPersonDetector, BatchSCRFD
    from chokepoint.cli import _configured_providers
    from chokepoint.config import AppConfig

    images = variants(frame)
    for key, factory, name in (
        ("scrfd25_batch", BatchSCRFD, "scrfd_2.5g_batch.onnx"),
        ("yolo", BatchPersonDetector, "yolo11n.onnx"),
    ):
        if key not in args.models:
            continue
        references = None
        for execution in args.devices:
            read_idle(base)
            config = AppConfig(device=execution)
            config.tensorrt.cache_path = args.cache
            config.tensorrt.fp16 = args.fp16
            config.tensorrt.workspace_mb = 512
            providers = _configured_providers(config)
            print(
                json.dumps({"stage": "adapter_init", "model": name, "device": execution}),
                flush=True,
            )
            started = time.perf_counter()
            model = factory(
                Path("models") / name, input_size=(args.size, args.size), providers=providers
            )
            setup = (time.perf_counter() - started) * 1000
            if execution == "cuda":
                references = []
                for image in images:
                    read_idle(base)
                    references.append(model.detect(image))
            rows = []
            for batch in (1, 4):
                read_idle(base)
                first_started = time.perf_counter()
                result = model.detect_batch(images[:batch])
                first = (time.perf_counter() - first_started) * 1000
                same = (
                    all(
                        decoded_parity(actual, expected)
                        for actual, expected in zip(result, references[:batch])
                    )
                    if references is not None
                    else None
                )
                if same is False:
                    raise RuntimeError("Decoded adapter output differs from separate CUDA calls")
                for _ in range(args.warmup):
                    read_idle(base)
                    model.detect_batch(images[:batch])
                measured = []
                for _ in range(args.iterations):
                    read_idle(base)
                    tick = time.perf_counter_ns()
                    model.detect_batch(images[:batch])
                    measured.append((time.perf_counter_ns() - tick) / 1_000_000)
                row = {
                    "model": name,
                    "device": execution,
                    "batch": batch,
                    "input_size": [args.size, args.size],
                    "setup_ms": round(setup, 2),
                    "first_run_ms": round(first, 2),
                    "active_providers": model.session.get_providers(),
                    "full_adapter": summarize(measured, batch),
                    "detections_per_image": [len(item) for item in result],
                    "decoded_cuda_parity": same,
                    "explicit_shape_profiles": False,
                    "status": "passed",
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
            with report.lock:
                report.payload["rows"].extend(rows)
                report.write()
            del model
            gc.collect()


def benchmark_case(path, kind, batch, size, device, tensors, args, base, reference=None):
    read_idle(base)
    initial_hash = model_hash(path)
    distinct = len({hashlib.sha256(tensor.tobytes()).hexdigest() for tensor in tensors[:batch]})
    if distinct != batch:
        raise ValueError("Batch parity requires distinct preprocessed image tensors")
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    engines_before = {str(item) for item in cache.rglob("*.engine")}
    # Shape metadata is read with CPU only; no GPU work precedes the idle guard.
    cpu = _create_session(path, ["CPUExecutionProvider"], 3)
    input_name = cpu.get_inputs()[0].name
    del cpu
    height = width = 112 if kind == "recognizer" else size
    max_batch = 4 if path.name.endswith("_batch.onnx") or kind == "yolo" else 1
    options = {
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache),
        "trt_fp16_enable": args.fp16,
        "trt_max_workspace_size": 512 * 1024 * 1024,
        "trt_profile_min_shapes": f"{input_name}:1x3x{height}x{width}",
        "trt_profile_opt_shapes": f"{input_name}:{max_batch}x3x{height}x{width}",
        "trt_profile_max_shapes": f"{input_name}:{max_batch}x3x{height}x{width}",
    }
    providers = select_providers(device, tensorrt_options=options)
    started = time.perf_counter()
    session = _create_session(path, providers, 3)
    setup_ms = (time.perf_counter() - started) * 1000
    outputs = [item.name for item in session.get_outputs()]
    tensor = np.concatenate(tensors[:batch], axis=0)
    read_idle(base)
    first_started = time.perf_counter()
    result = session.run(outputs, {input_name: tensor})
    first_ms = (time.perf_counter() - first_started) * 1000
    check = parity(result, reference) if batch > 1 and reference else None
    if check is not None and not check["passed"]:
        raise RuntimeError("Distinct-input batch parity failed: " + json.dumps(check))
    for _ in range(args.warmup):
        read_idle(base)
        session.run(outputs, {input_name: tensor})
    elapsed = []
    for _ in range(args.iterations):
        read_idle(base)
        step = time.perf_counter_ns()
        session.run(outputs, {input_name: tensor})
        elapsed.append((time.perf_counter_ns() - step) / 1_000_000)
    single_outputs = None
    if batch == 1:
        single_outputs = []
        for value in tensors:
            read_idle(base)
            single_outputs.append(session.run(outputs, {input_name: value}))
    row = {
        "model": path.name,
        "model_sha256": initial_hash,
        "device": device,
        "batch": batch,
        "input_size": [width, height],
        "fp16": args.fp16 if device == "tensorrt" else False,
        "active_providers": session.get_providers(),
        "setup_ms": round(setup_ms, 2),
        "first_run_ms": round(first_ms, 2),
        "steady_raw_session": summarize(elapsed, batch),
        "engine_cache_files_after": len(list(cache.rglob("*.engine"))),
        "new_engine_cache_files": len(
            {str(item) for item in cache.rglob("*.engine")} - engines_before
        ),
        "batch_parity": check,
        "distinct_input_tensors": distinct,
        "status": "passed",
    }
    del session, result
    gc.collect()
    read_idle(base)
    if model_hash(path) != initial_hash:
        raise RuntimeError("Model changed while the benchmark was running; discard this case")
    return row, single_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-id", default="b929e3a1d68244c691661c2836ccb867")
    parser.add_argument("--allow-public-fallback", action="store_true")
    parser.add_argument("--models", nargs="+", choices=SPECS, default=list(SPECS))
    parser.add_argument(
        "--devices", nargs="+", choices=["cuda", "tensorrt"], default=["cuda", "tensorrt"]
    )
    parser.add_argument("--size", type=int, choices=[320, 640], default=640)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--opencv-threads", type=int, choices=range(1, 33), default=None)
    parser.add_argument(
        "--adapter-check",
        action="store_true",
        help="Check real batch adapters with live provider options instead of raw models",
    )
    parser.add_argument("--cache", type=Path, default=Path("runs/tensorrt-cache"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/acceleration/model-comparison.json")
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("Iterations must be positive and warmup nonnegative")
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    base = local_base(args.dashboard_url)
    frame, description = load_input(base, args.camera_id, args.allow_public_fallback)
    import onnxruntime as ort

    report = Report(
        args.output,
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "onnxruntime": ort.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "input": description,
            "scope": (
                "Raw ONNX session latency; excludes preprocessing/NMS/tracking/"
                "recognition scheduling/decode/preview"
            ),
            "tensor_recognizer_input": (
                "Whole scene resized to112; compute-only, not a face accuracy check"
            ),
            "capacity_units": "aggregate samples/s for each model/batch, never per-camera FPS",
            "tensorrt_preflight": tensorrt_runtime_status(ort),
            "rows": [],
            "status": "running",
        },
    )
    stopped = threading.Event()
    watchdog = start_watchdog(base, report, stopped)
    try:
        if args.adapter_check:
            report.payload["scope"] = (
                "Full batched adapter latency including resize/blob/decode/NMS; "
                "excludes scheduler/tracking/recognition/capture/preview"
            )
            adapter_cases(frame, args, base, report)
            with report.lock:
                report.payload["status"] = "completed"
                report.write()
            return
        transformed = variants(frame)
        for key in args.models:
            filename, kind, batched = SPECS[key]
            path = Path("models") / filename
            tensors = [blob(value, kind, args.size) for value in transformed]
            references = {}
            for batch in [1, 4] if batched else [1]:
                for execution in args.devices:
                    print(
                        json.dumps(
                            {
                                "stage": "starting",
                                "model": filename,
                                "batch": batch,
                                "device": execution,
                                "time": datetime.now(UTC).isoformat(),
                            }
                        ),
                        flush=True,
                    )
                    try:
                        row, singles = benchmark_case(
                            path,
                            kind,
                            batch,
                            args.size,
                            execution,
                            tensors,
                            args,
                            base,
                            references.get("cuda"),
                        )
                        if singles is not None:
                            references[execution] = singles
                    except Exception as error:
                        row = {
                            "model": filename,
                            "batch": batch,
                            "device": execution,
                            "status": "failed",
                            "error": str(error)[:1500],
                        }
                    with report.lock:
                        report.payload["rows"].append(row)
                        report.write()
                    print(json.dumps(row), flush=True)
        with report.lock:
            report.payload["status"] = "completed"
            report.write()
    finally:
        stopped.set()
        watchdog.join(5)


if __name__ == "__main__":
    main()
