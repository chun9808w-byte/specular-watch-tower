"""Compare CUDA detector shapes on cached camera frames without changing the app."""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

import cv2
import onnxruntime as ort
from benchmark_devices import CountedRecognizer
from benchmark_inference import _decode_image, _measure, _request_bytes, summarize_ms

import chokepoint.models as models
from chokepoint.config import load_config
from chokepoint.device import prepare_cuda_runtime
from chokepoint.identity import Gallery
from chokepoint.pipeline import Pipeline
from chokepoint.quality import QualityGate

SIZES = [(640, 640), (640, 384), (512, 288), (480, 480), (416, 256), (320, 320)]


def cached_frames(base):
    url = urlsplit(base)
    if url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.username or url.password:
        raise ValueError("Use the local dashboard URL.")
    base = base.rstrip("/")
    state = json.loads(_request_bytes(base + "/api/state", 2 * 1024 * 1024))
    if state.get("metrics", {}).get("running_cameras", 0):
        raise RuntimeError("Stop camera workers before measuring the GPU.")
    frames, rois = [], []
    for camera in state.get("cameras", []):
        try:
            frames.append(
                _decode_image(
                    _request_bytes(
                        f"{base}/api/cameras/{quote(camera['id'], safe='')}/snapshot.jpg",
                        12 * 1024 * 1024,
                    )
                )
            )
            rois.append(camera.get("roi", []))
        except Exception:
            continue
    if not frames:
        raise RuntimeError("No cached camera frames are available.")
    return frames, rois


def cuda_session(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads, options.inter_op_num_threads = 0, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA did not activate.")
    session.disable_fallback()
    return session


def verify_sessions(*sessions):
    if any("CUDAExecutionProvider" not in session.get_providers() for session in sessions):
        raise RuntimeError("CUDA did not remain active after inference.")


@contextmanager
def borrowed_sessions(detector_path, detector_session, recognizer_path, recognizer_session):
    previous = models._create_session

    def factory(path, providers, log_severity_level=None):
        if Path(path).resolve() == detector_path.resolve():
            return detector_session
        if Path(path).resolve() == recognizer_path.resolve():
            return recognizer_session
        raise ValueError("Unexpected model path.")

    models._create_session = factory
    try:
        yield
    finally:
        models._create_session = previous


def benchmark_shape(config, frames, rois, recognizer, detector_session, size, args):
    detector = models.SCRFD(
        config.detector.path,
        input_size=size,
        score_threshold=config.detector.score_threshold,
        nms_threshold=config.detector.nms_threshold,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    row = {"input_size": list(size), "input_geometry": []}
    for index, image in enumerate(frames):
        h, w = image.shape[:2]
        scale = min(size[0] / w, size[1] / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        row["input_geometry"].append(
            {
                "source_index": index,
                "source_size": [w, h],
                "resized_image_size": [rw, rh],
                "scale_xy": [rw / w, rh / h],
            }
        )
    gate = QualityGate(**config.quality.model_dump(exclude={"edge_margin_px"}))
    position = 0

    def detect():
        nonlocal position
        index = position % len(frames)
        position += 1
        return index, detector.detect(frames[index])

    timing, observations, _ = _measure(
        detect,
        args.warmup,
        args.iterations,
        observe=lambda value: (
            value[0],
            len(value[1]),
            sum(gate.evaluate(frames[value[0]], face).accepted for face in value[1]),
        ),
    )
    verify_sessions(detector_session, recognizer.session)
    row["detector"] = {
        **timing,
        "detection_counts": sorted({v[1] for v in observations}),
        "quality_accepted_counts": sorted({v[2] for v in observations}),
    }
    counted = CountedRecognizer(recognizer)
    pipelines = []
    for roi in rois:
        local = config.model_copy(deep=True)
        local.detector.input_size, local.roi = size, roi
        pipelines.append(Pipeline(local, detector, counted, Gallery(recognizer.fingerprint)))
    compute_images = [cv2.resize(image, (112, 112)) for image in frames]
    indices, position = [0] * len(frames), 0

    def process():
        nonlocal position
        index = position % len(frames)
        position += 1
        indices[index] += 1
        result = pipelines[index].process(frames[index], indices[index])
        actual = sum(face["embedded"] for face in result["faces"])
        synthetic = 0
        if indices[index] % config.recognition.every_n_frames == 0:
            synthetic = max(0, args.synthetic_embeddings - actual)
            for _ in range(synthetic):
                counted.embed(compute_images[index], models.FACE_TEMPLATE)
        return result, actual, synthetic

    timing, observations, _ = _measure(
        process,
        args.warmup,
        args.iterations,
        observe=lambda value: (
            len(value[0]["faces"]),
            sum(f["quality"]["accepted"] for f in value[0]["faces"]),
            value[1],
            value[2],
            value[0]["timing_ms"]["pipeline"],
        ),
    )
    verify_sessions(detector_session, recognizer.session)
    row["observed_pipeline"] = summarize_ms([value[4] for value in observations])
    actual, synthetic = sum(v[2] for v in observations), sum(v[3] for v in observations)
    row["pipeline_with_controlled_embedding"] = {
        **timing,
        "tracked_face_counts": sorted({v[0] for v in observations}),
        "quality_accepted_counts": sorted({v[1] for v in observations}),
        "actual_embedding_calls_measured": actual,
        "synthetic_embedding_calls_measured": synthetic,
        "embedding_calls_warmup": counted.calls - actual - synthetic,
        "total_faces_measured": sum(v[0] for v in observations),
    }
    row["status"] = "ok"
    print(
        f"{size[0]}x{size[1]}: detect p50/p95={row['detector']['p50_ms']:.2f}/"
        f"{row['detector']['p95_ms']:.2f} ms, controlled pipeline mean={timing['mean_ms']:.2f} ms "
        f"capacity={timing['throughput_fps']:.2f} FPS, real/synthetic embeds={actual}/{synthetic}",
        flush=True,
    )
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.example.yaml"))
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8765")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--synthetic-embeddings", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/performance/detector-size-benchmark.json")
    )
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1 or not 0 <= args.synthetic_embeddings <= 10:
        parser.error("Use nonnegative warmup, positive iterations and 0..10 synthetic embeddings.")
    try:
        config = load_config(args.config)
        frames, rois = cached_frames(args.dashboard_url)
        cv2.setNumThreads(12)
        prepare_cuda_runtime(ort)
        detector_session, recognizer_session = (
            cuda_session(config.detector.path),
            cuda_session(config.recognition.path),
        )
        rows = []
        with borrowed_sessions(
            config.detector.path, detector_session, config.recognition.path, recognizer_session
        ):
            recognizer = models.ONNXRecognizer(config.recognition.path, config.recognition.family)
            for size in SIZES:
                try:
                    rows.append(
                        benchmark_shape(
                            config, frames, rois, recognizer, detector_session, size, args
                        )
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "input_size": list(size),
                            "status": "error",
                            "error_type": type(exc).__name__,
                        }
                    )
                    print(f"{size}: failed ({type(exc).__name__})", flush=True)
                gc.collect()
        report = {
            "created_at": datetime.now(UTC).isoformat(),
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "cached_source_count": len(frames),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "detector_session_count": 1,
            "recognizer_session_count": 1,
            "detector_providers": detector_session.get_providers(),
            "recognizer_providers": recognizer_session.get_providers(),
            "recognizer_fingerprint": recognizer.fingerprint,
            "synthetic_embeddings_per_cadence_frame": args.synthetic_embeddings,
            "recognition_every_n_frames": config.recognition.every_n_frames,
            "quality": config.quality.model_dump(),
            "results": rows,
            "notes": [
                "All cached raw frames remain in RAM; no images or embeddings are saved.",
                "Capacity is single-worker inverse mean latency, not measured live FPS.",
                "All shapes borrow one real CUDA detector session; actual outputs are validated.",
                "Observed Pipeline gates/gallery remain unchanged. On cadence frames, missing "
                "embedding work is topped up using a resized112 compute-only input; counts "
                "are explicitly separated from actual face recognition.",
                "No-face snapshots cannot establish recognition accuracy or small-face recall.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Saved numeric size comparison: {args.output.resolve()}", flush=True)
        return 0 if any(row["status"] == "ok" for row in rows) else 1
    except Exception as exc:
        print(
            f"Benchmark could not start ({type(exc).__name__}); check cached frames and CUDA.",
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
