"""Compare CPU and CUDA in one runtime on one in-memory camera frame.

Run with the prepared GPU environment while camera processing is idle. Numeric
reports contain no images, crops, embeddings, camera URLs or enrolled identities.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import cv2
import onnxruntime as ort
from benchmark_inference import _hardware, _input_image, _measure

import chokepoint.models as models
from chokepoint.config import load_config
from chokepoint.identity import Gallery
from chokepoint.pipeline import Pipeline
from chokepoint.quality import QualityGate


class ProviderUnavailable(RuntimeError):
    pass


@contextmanager
def device_sessions(providers, disable_spinning):
    original = models._create_session

    def create(path, _providers, log_severity_level=None):
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 0, 1
        options.log_severity_level = 3
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if disable_spinning:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if providers[0] == "CUDAExecutionProvider":
            from chokepoint.device import prepare_cuda_runtime

            prepare_cuda_runtime(ort)
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if providers[0] not in session.get_providers():
            raise ProviderUnavailable("Requested provider did not activate.")
        if providers[0] == "CUDAExecutionProvider":
            session.disable_fallback()
        return session

    models._create_session = create
    try:
        yield
    finally:
        models._create_session = original


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CountedRecognizer:
    def __init__(self, recognizer):
        self.recognizer, self.calls = recognizer, 0

    def embed(self, image, keypoints):
        self.calls += 1
        return self.recognizer.embed(image, keypoints)


def benchmark_device(config, image, device, args):
    providers = (
        ["CPUExecutionProvider"]
        if device == "cpu"
        else [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    )
    row = {"device": device, "requested_providers": providers}
    if providers[0] not in ort.get_available_providers():
        return {**row, "status": "not_available", "reason": "Requested provider is not installed."}
    detector = recognizer = counted = pipeline = None
    try:
        with device_sessions(providers, args.disable_spinning):
            detector = models.SCRFD(
                config.detector.path,
                input_size=(640, 640),
                providers=providers,
                score_threshold=config.detector.score_threshold,
                nms_threshold=config.detector.nms_threshold,
            )
            recognizer = models.ONNXRecognizer(
                config.recognition.path,
                family=config.recognition.family,
                providers=providers,
            )
        row.update(
            active_detector_providers=detector.session.get_providers(),
            active_recognizer_providers=recognizer.session.get_providers(),
            detector_input_shape=detector.session.get_inputs()[0].shape,
            recognizer_input_shape=recognizer.session.get_inputs()[0].shape,
            recognizer_fingerprint=recognizer.fingerprint,
        )

        def verify_providers():
            if any(
                providers[0] not in model.session.get_providers()
                for model in (detector, recognizer)
            ):
                raise ProviderUnavailable(
                    "Requested provider did not remain active after inference."
                )

        timing, counts, faces = _measure(
            partial(detector.detect, image),
            args.warmup,
            args.iterations,
            observe=len,
        )
        verify_providers()
        gate = QualityGate(**config.quality.model_dump(exclude={"edge_margin_px"}))
        row["detector"] = {
            **timing,
            "detection_counts": sorted(set(counts)),
            "quality_accepted_faces": sum(gate.evaluate(image, f).accepted for f in faces),
        }
        embed_image, points = cv2.resize(image, (112, 112)), models.FACE_TEMPLATE
        alignment = "compute_only_resized_frame_template"
        if faces:
            embed_image, points = image, max(faces, key=lambda face: face.score).keypoints
            alignment = "highest_score_detected_face"
        timing, _, embedding = _measure(
            partial(recognizer.embed, embed_image, points),
            args.warmup,
            args.iterations,
        )
        verify_providers()
        row["recognizer"] = {
            **timing,
            "alignment_source": alignment,
            "embedding_dimension": int(embedding.size),
        }
        counted = CountedRecognizer(recognizer)
        pipeline = Pipeline(config, detector, counted, Gallery(recognizer.fingerprint))
        frame_index = 0

        def process():
            nonlocal frame_index
            frame_index += 1
            return pipeline.process(image, frame_index)

        def observe(result):
            return (
                len(result["faces"]),
                sum(face["quality"]["accepted"] for face in result["faces"]),
                sum(face["embedded"] for face in result["faces"]),
            )

        timing, observations, _ = _measure(process, args.warmup, args.iterations, observe)
        verify_providers()
        row["post_run_detector_providers"] = detector.session.get_providers()
        row["post_run_recognizer_providers"] = recognizer.session.get_providers()
        measured_embeds = sum(item[2] for item in observations)
        row["pipeline"] = {
            **timing,
            "tracked_face_counts": sorted({v[0] for v in observations}),
            "total_faces_measured": sum(v[0] for v in observations),
            "quality_accepted_counts": sorted({v[1] for v in observations}),
            "embedding_calls_measured": measured_embeds,
            "embedding_calls_warmup": counted.calls - measured_embeds,
        }
        row["status"] = "ok"
        for stage in ("detector", "recognizer", "pipeline"):
            values = row[stage]
            print(
                f"{device.upper()} {stage}: p50={values['p50_ms']:.2f}ms "
                f"p95={values['p95_ms']:.2f}ms capacity={values['throughput_fps']:.2f}fps",
                flush=True,
            )
    except Exception as exc:
        row.update(
            status="not_available" if isinstance(exc, ProviderUnavailable) else "error",
            error_type=type(exc).__name__,
            reason="Provider initialization or model inference failed.",
        )
        print(f"{device.upper()}: {row['status']} ({type(exc).__name__})", flush=True)
    finally:
        pipeline = counted = recognizer = detector = None
        gc.collect()
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.example.yaml"))
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-id")
    parser.add_argument("--no-sample-fallback", action="store_true")
    parser.add_argument("--disable-spinning", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("runs/performance/device-benchmark.json")
    )
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0:
        parser.error("Iterations must be positive and warmup nonnegative.")
    try:
        config = load_config(args.config)
        config.detector.input_size = (640, 640)
        image, source = _input_image(args)
        cv2.setNumThreads(1)
        report = {
            "created_at": datetime.now(UTC).isoformat(),
            "hardware": _hardware(),
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "available_providers": ort.get_available_providers(),
            "input": {"source_kind": source, "width": image.shape[1], "height": image.shape[0]},
            "model_sha256": {
                "detector": _sha256(config.detector.path),
                "recognizer": _sha256(config.recognition.path),
            },
            "settings": {
                "warmup": args.warmup,
                "iterations": args.iterations,
                "detector_size": [640, 640],
                "intra_op_num_threads": 0,
                "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL",
                "graph_optimization": "ORT_ENABLE_ALL",
                "log_severity_level": 3,
                "spinning_disabled": args.disable_spinning,
                "cuda_automatic_runtime_retry_to_cpu": False,
                "opencv_threads": 1,
                "roi": config.roi,
                "quality": config.quality.model_dump(),
                "recognition_every_n_frames": config.recognition.every_n_frames,
                "gallery_identities": 0,
            },
            "notes": [
                "CPU runs before CUDA in this same interpreter/runtime on one in-memory frame.",
                "Capacity is inverse mean stage latency; it is not measured live-camera FPS.",
                "Pipeline includes tracking, quality and configured embedding cadence; "
                "no capture/preview or rate cap.",
                "CUDA activation is required, but CPU graph-node fallback is allowed "
                "for unsupported/shape operations.",
                "Warning logs are suppressed; runtime errors and adapter output-shape "
                "validation remain active.",
            ],
            "devices": [
                benchmark_device(config, image, device, args) for device in ("cpu", "cuda")
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Saved numeric device comparison: {args.output.resolve()}", flush=True)
        return 0 if any(row["status"] == "ok" for row in report["devices"]) else 1
    except Exception as exc:
        print(
            f"Device benchmark could not start ({type(exc).__name__}). Check models and input.",
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
