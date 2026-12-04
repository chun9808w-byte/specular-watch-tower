from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .body_models import ONNXBodyReID, ONNXPersonDetector
from .capture import FrameSource
from .config import load_config
from .device import select_providers
from .identity import Gallery
from .models import SCRFD, ONNXRecognizer
from .pipeline import Pipeline
from .quality import QualityGate

logger = logging.getLogger(__name__)


def _build_models(config, providers, *, detector_factory=SCRFD):
    detector = detector_factory(
        config.detector.path,
        input_size=config.detector.input_size,
        score_threshold=config.detector.score_threshold,
        nms_threshold=config.detector.nms_threshold,
        providers=providers,
    )
    recognizer = ONNXRecognizer(
        config.recognition.path, family=config.recognition.family, providers=providers
    )
    logger.info("Active detector providers: %s", detector.session.get_providers())
    logger.info("Active recognizer providers: %s", recognizer.session.get_providers())
    return detector, recognizer


def _models(config, providers, *, detector_factory=None):
    if (
        detector_factory is None
        and config.device == "tensorrt"
        and config.detector.input_size[0] != config.detector.input_size[1]
    ):
        # Original SCRFD exports reuse '?' for both spatial dimension names.
        # TensorRT treats that as H==W. The prepared graph names H/W separately.
        from .batch_models import BatchSCRFD, bounded_batch_factory
        from .model_profiles import batch_detector_path

        config = config.model_copy(deep=True)
        config.detector.path = batch_detector_path(config.detector.path)
        detector_factory = bounded_batch_factory(BatchSCRFD, 1)

    def build(selected):
        return (
            _build_models(config, selected)
            if detector_factory is None
            else _build_models(config, selected, detector_factory=detector_factory)
        )

    try:
        return build(providers)
    except RuntimeError as exc:
        if config.device != "auto" or providers[0] != "CUDAExecutionProvider":
            raise
        logger.warning(
            "CUDA initialization failed (%s); auto mode is retrying CPU.", type(exc).__name__
        )
        return build(["CPUExecutionProvider"])


def _tracking_models(config, providers, *, person_factory=ONNXPersonDetector):
    """Optional models share the selected runtime; no Torch dependency at run time."""
    detector = recognizer = None
    if config.body.enabled:
        if not config.body.path.is_file():
            raise RuntimeError("Body ONNX weights are missing. See docs/BODY_TRACKING.md.")
        detector = person_factory(
            config.body.path,
            input_size=config.body.input_size,
            score_threshold=config.body.score_threshold,
            nms_threshold=config.body.nms_threshold,
            providers=providers,
        )
    if config.body_reid.enabled:
        if not config.body_reid.path.is_file():
            raise RuntimeError("OSNet ONNX weights are missing. See docs/BODY_TRACKING.md.")
        recognizer = ONNXBodyReID(config.body_reid.path, providers=providers)
    return detector, recognizer


def _configured_providers(config):
    if config.device != "tensorrt":
        return select_providers(config.device)
    options = config.tensorrt
    return select_providers(
        "tensorrt",
        tensorrt_options={
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(options.cache_path.resolve()),
            "trt_fp16_enable": options.fp16,
            "trt_max_workspace_size": options.workspace_mb * 1024 * 1024,
            "trt_builder_optimization_level": options.builder_optimization_level,
            "trt_timing_cache_enable": options.timing_cache,
        },
    )


def doctor(config, providers):
    import onnxruntime as ort

    report = {
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "selected_providers": providers,
        "models": {
            str(path): path.is_file() for path in (config.detector.path, config.recognition.path)
        },
        "gallery_exists": config.recognition.gallery.is_file(),
    }
    for enabled, path in (
        (config.body.enabled, config.body.path),
        (config.body_reid.enabled, config.body_reid.path),
    ):
        if enabled:
            report["models"][str(path)] = path.is_file()
    if all(report["models"].values()):
        detector, recognizer = _models(config, providers)
        report["active_detector_providers"] = detector.session.get_providers()
        report["active_recognizer_providers"] = recognizer.session.get_providers()
        # Execute each graph too: provider registration alone does not prove runtime readiness.
        detector.detect(np.zeros((640, 640, 3), np.uint8))
        from .models import FACE_TEMPLATE

        recognizer.embed(np.zeros((112, 112, 3), np.uint8), FACE_TEMPLATE)
        body, reid = _tracking_models(
            config, providers if config.device == "tensorrt" else detector.session.get_providers()
        )
        if body is not None:
            body.detect(np.zeros((640, 640, 3), np.uint8))
            report["active_body_providers"] = body.session.get_providers()
        if reid is not None:
            reid.embed(np.zeros((256, 128, 3), np.uint8), [0, 0, 128, 256])
            report["active_body_reid_providers"] = reid.session.get_providers()
        report["model_smoke_inference"] = "passed; not an accuracy check"
        if config.recognition.gallery.is_file():
            gallery = Gallery.load(config.recognition.gallery, recognizer.fingerprint)
            report["enrolled_identities"] = gallery.size
    print(json.dumps(report, indent=2))
    if not all(report["models"].values()):
        logger.error("Model files are missing. Follow docs/MODELS.md before running recognition.")
        return 1
    return 0


def enroll(args, config, detector, recognizer):
    root = args.input.resolve()
    if not root.is_dir():
        raise ValueError("Enrollment input must be a directory with one subdirectory per identity.")
    gallery = (
        Gallery.load(config.recognition.gallery, recognizer.fingerprint)
        if (args.append and config.recognition.gallery.is_file())
        else Gallery(recognizer.fingerprint)
    )
    gate = QualityGate.for_enrollment(**config.quality.model_dump(exclude={"edge_margin_px"}))
    accepted, skipped = 0, 0
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        identity_count = 0
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            # imdecode supports Windows Unicode paths without changing the image channels.
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                logger.warning("Skipping unreadable enrollment image: %s", path.name)
                skipped += 1
                continue
            faces = [
                d for d in detector.detect(frame) if d.score >= config.quality.min_detection_score
            ]
            if len(faces) != 1:
                logger.warning("Skipping %s: expected exactly one confident face", path.name)
                skipped += 1
                continue
            quality = gate.evaluate(frame, faces[0])
            if not quality.accepted:
                logger.warning("Skipping %s: %s", path.name, ", ".join(quality.reasons))
                skipped += 1
                continue
            gallery.add(directory.name, recognizer.embed(frame, faces[0].keypoints))
            identity_count += 1
            accepted += 1
        logger.info("Enrollment %s: %d images accepted", directory.name, identity_count)
    if not accepted:
        raise ValueError(
            "No enrollment image passed detection/quality checks; gallery was not written."
        )
    gallery.save(config.recognition.gallery)
    print(f"Saved {gallery.size} identities; {accepted} images accepted, {skipped} skipped.")
    return 0


def run(args, config, detector, recognizer):
    gallery = (
        Gallery.load(config.recognition.gallery, recognizer.fingerprint)
        if (config.recognition.gallery.is_file())
        else Gallery(recognizer.fingerprint)
    )
    if not gallery.size:
        logger.warning(
            "No enrolled identities; all tracks will remain unknown. Use 'enroll' first."
        )
    body, reid = (
        _tracking_models(
            config,
            _configured_providers(config)
            if config.device == "tensorrt"
            else detector.session.get_providers(),
        )
        if config.body.enabled
        else (None, None)
    )
    pipeline = Pipeline(config, detector, recognizer, gallery, body_detector=body, body_reid=reid)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    session_id, previous_epoch, count = str(uuid.uuid4()), None, 0
    with (
        config.output.open("a", encoding="utf-8") as output,
        FrameSource(config.source, args.source) as source,
    ):
        try:
            while args.max_frames is None or count < args.max_frames:
                packet = source.read()
                if packet is None:
                    break
                if packet.epoch != previous_epoch:
                    pipeline.reset()
                    previous_epoch = packet.epoch
                count += 1
                result = pipeline.process(packet.image, count)
                # Internal EMA vectors are only for dashboard cooldown matching.
                result.pop("_decision_embeddings", None)
                result.pop("_authorized_embeddings", None)
                result.update(
                    session_id=session_id,
                    stream_epoch=packet.epoch,
                    source_sequence=packet.sequence,
                    captured_at=packet.captured_at,
                )
                result["timing_ms"]["decode_to_result"] = (
                    time.perf_counter() - packet.decoded_at
                ) * 1000
                output.write(json.dumps(result, allow_nan=False) + "\n")
                output.flush()
                if not args.no_display:
                    cv2.imshow("Chokepoint baseline", pipeline.annotate(packet.image, result))
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                if count % 100 == 0:
                    logger.info(
                        "Processed %d frames; last pipeline %.1f ms",
                        count,
                        result["timing_ms"]["pipeline"],
                    )
        finally:
            if not args.no_display:
                cv2.destroyAllWindows()
    print(f"Processed {count} frames. Observations: {config.output}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local chokepoint face recognition baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("doctor", "enroll", "run", "dashboard"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--config", type=Path, default=Path("config.example.yaml"))
        sub.add_argument("--device", choices=["auto", "cpu", "cuda"])
        if command == "enroll":
            sub.add_argument("--input", type=Path, required=True)
            sub.add_argument("--append", action="store_true")
        if command == "run":
            sub.add_argument("--source", help="Webcam index, video path, or URL")
            sub.add_argument("--no-display", action="store_true")
            sub.add_argument("--max-frames", type=int)
        if command == "dashboard":
            sub.add_argument(
                "--host", choices=["127.0.0.1", "localhost", "::1"], default="127.0.0.1"
            )
            sub.add_argument("--port", type=int, default=8765)
            sub.add_argument("--state", type=Path, default=Path("data/dashboard.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if getattr(args, "max_frames", None) is not None and args.max_frames < 1:
            raise ValueError("--max-frames must be a positive integer")
        config = load_config(args.config)
        if args.device:
            config.device = args.device
        if args.command == "dashboard":
            if not 1 <= args.port <= 65535:
                raise ValueError("Dashboard port must be between 1 and 65535")
            try:
                from .dashboard import serve
            except ImportError as exc:
                raise RuntimeError(
                    "Install the dashboard extra: pip install -e '.[cpu,web,dev]'"
                ) from exc
            serve(
                config, args.state.resolve(), args.host, args.port,
                device_override=args.device,
            )
            return 0
        providers = _configured_providers(config)
        if args.command == "doctor":
            return doctor(config, providers)
        detector, recognizer = _models(config, providers)
        if args.command == "enroll":
            return enroll(args, config, detector, recognizer)
        return run(args, config, detector, recognizer)
    except KeyboardInterrupt:
        logger.info("Stopped.")
        return 130
    except (ValueError, OSError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
