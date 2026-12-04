"""Compare CameraManager workers on one RAM-only repeated camera snapshot.

The dashboard is read-only: only GET state/settings/snapshot requests are made.
All workers and temporary settings belong to isolated local managers. This is
cached compute capacity, not a live stream, network/decode, or accuracy benchmark.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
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
from urllib.parse import quote
from urllib.request import Request, urlopen

import cv2
import numpy as np

from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.models import FACE_TEMPLATE

if __package__:
    from .measure_live_fps import measure, state_reader
else:
    from measure_live_fps import measure, state_reader


def assert_dashboard_idle(state):
    active = {"starting", "running", "stopping", "reconnecting"}
    if state.get("metrics", {}).get("running_cameras", 0) or any(
        camera.get("status") in active for camera in state.get("cameras", [])
    ):
        raise RuntimeError("Stop dashboard cameras before this isolated GPU benchmark.")


def load_cached_frame(base_url, camera_id=None):
    read = state_reader(base_url)
    initial = read()
    assert_dashboard_idle(initial)
    cameras = initial.get("cameras", [])
    selected = next((camera for camera in cameras if camera["id"] == camera_id), None)
    if camera_id is None and cameras:
        selected = cameras[0]
    if selected is None:
        raise RuntimeError("Select a registered camera with an existing cached snapshot.")
    endpoint = base_url.rstrip("/") + "/api/cameras/" + quote(selected["id"], safe="")
    try:
        with urlopen(Request(endpoint + "/snapshot.jpg", method="GET"), timeout=10) as response:
            encoded = response.read(20 * 1024 * 1024 + 1)
        if len(encoded) > 20 * 1024 * 1024:
            raise ValueError("Snapshot exceeds the benchmark input limit")
        frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    except Exception as exc:
        raise RuntimeError(
            "A cached camera snapshot is required; no fallback image is used."
        ) from exc
    if frame is None or frame.shape != (1080, 1920, 3):
        raise RuntimeError("This comparison requires an existing cached 1920×1080 snapshot.")
    with urlopen(
        Request(base_url.rstrip("/") + "/api/settings", method="GET"), timeout=10
    ) as response:
        settings = json.load(response)
    assert_dashboard_idle(read())
    frame.setflags(write=False)
    return frame, settings, selected.get("roi", []), read


def cached_source_factory(frame, fps=30.0, clock=time.perf_counter):
    """Scheduled single-latest-frame source; elapsed slots determine its sequence."""

    class CachedSource:
        live = True
        is_alive = False
        source_resolved = False

        def __init__(self, config):
            self._closed = threading.Event()
            self.started = None
            self.last = 0

        def __enter__(self):
            self.started = clock()
            return self

        def read(self, stop):
            while not self._closed.is_set() and not stop.is_set():
                now = clock()
                sequence = 1 + math.floor(max(0.0, now - self.started) * fps)
                if sequence > self.last:
                    self.last = sequence
                    return FramePacket(
                        frame,
                        sequence,
                        0,
                        datetime.now(UTC).isoformat(),
                        self.started + (sequence - 1) / fps,
                    )
                stop.wait(max(0.0001, self.started + sequence / fps - now))
            return None

        def close(self, timeout=1):
            self._closed.set()

        def capture_stats(self):
            return {
                "source_kind": "scheduled_cached_frame",
                "source_decoded_frames": self.last,
                "source_fps": fps,
            }

    return CachedSource


class PipelineStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = {}

    def add(self, worker, frame_index, values):
        with self.lock:
            self.rows.setdefault(worker, deque(maxlen=240)).append((frame_index, dict(values)))

    def at(self, worker, frame_index):
        with self.lock:
            for index, values in reversed(self.rows.get(worker, ())):
                if index == frame_index:
                    return dict(values)
        raise RuntimeError("Could not align pipeline counters with a published frame.")


def pipeline_with_synthetic_load(base, stats, synthetic_faces):
    class MeasuredPipeline(base):
        def __init__(self, config, detector, recognizer, gallery, *args, **kwargs):
            super().__init__(config, detector, recognizer, gallery, *args, **kwargs)
            self._worker_index = int(config.source.value)
            self._benchmark_counts = {
                "synthetic_embedding_calls": 0,
                "real_embedding_calls": 0,
                "real_faces_detected_max": 0,
                "tracked_faces_max": 0,
            }

        def process(self, image, frame_index, *args, **kwargs):
            result = super().process(image, frame_index, *args, **kwargs)
            synthetic_ms = 0.0
            if (
                synthetic_faces
                and not result.get("inference_skipped", False)
                and (frame_index - 1) % self.config.recognition.every_n_frames == 0
            ):
                synthetic_started = time.perf_counter()
                for index in range(synthetic_faces):
                    shift = np.array(
                        [(image.shape[1] - 112) / 2 + index, (image.shape[0] - 112) / 2], np.float32
                    )
                    self.recognizer.embed(image, FACE_TEMPLATE + shift)
                    self._benchmark_counts["synthetic_embedding_calls"] += 1
                synthetic_ms = (time.perf_counter() - synthetic_started) * 1000
            # Synthetic load adds real graph work, never fabricated observations.
            result["timing_ms"]["recognize_match"] += synthetic_ms
            # The underlying pipeline may include GPU work prepared before
            # process() was entered. Keep that duration rather than replacing
            # it with this wrapper's wall time.
            result["timing_ms"]["pipeline"] += synthetic_ms
            counts = self._benchmark_counts
            counts["real_embedding_calls"] += sum(
                bool(face.get("embedded")) for face in result["faces"]
            )
            counts["real_faces_detected_max"] = max(
                counts["real_faces_detected_max"], result["detections_in_roi"]
            )
            counts["tracked_faces_max"] = max(counts["tracked_faces_max"], len(result["faces"]))
            stats.add(self._worker_index, frame_index, counts)
            return result

    return MeasuredPipeline


@contextmanager
def isolated_runtime(module, frame, synthetic_faces):
    original = module.FrameSource, module.Pipeline, module._models
    actual_models = original[2]
    stats, providers = PipelineStats(), {}

    def strict_models(config, selected, *args, **kwargs):
        if config.device != "cuda":
            raise RuntimeError("Cached comparison requires strict CUDA mode.")
        detector, recognizer = actual_models(config, selected, *args, **kwargs)
        for name, model in (("detector", detector), ("recognizer", recognizer)):
            active = model.session.get_providers()
            if not active or active[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA did not activate for both benchmark models.")
            providers[name] = list(active)
        return detector, recognizer

    module.FrameSource = cached_source_factory(frame)
    module.Pipeline = pipeline_with_synthetic_load(original[1], stats, synthetic_faces)
    module._models = strict_models
    try:
        yield stats, providers
    finally:
        module.FrameSource, module.Pipeline, module._models = original


def wait_ready(manager, workers=2, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        cameras = manager.snapshot()["cameras"]
        if any(camera["status"] == "error" for camera in cameras):
            raise RuntimeError("An isolated worker failed; verify strict CUDA model readiness.")
        if len(cameras) == workers and all(
            camera["status"] == "running" and camera["frames"] >= 3 for camera in cameras
        ):
            return
        time.sleep(0.1)
    raise RuntimeError("Isolated workers did not become ready before the startup timeout.")


def run_variant(
    module,
    label,
    frame,
    original_settings,
    roi,
    *,
    duration,
    warmup,
    synthetic_faces,
    check_idle,
    workers=2,
    detector_size=(640, 640),
):
    check_idle()
    with tempfile.TemporaryDirectory(prefix="chokepoint-cached-benchmark-") as directory:
        config = AppConfig.model_validate(original_settings["app"])
        config.detector.input_size = tuple(detector_size)
        config.device = "cuda"
        config.recognition.gallery = Path(directory) / "empty-gallery.npz"
        config.output = Path(directory) / "unused.jsonl"
        config.source.env = ""
        manager = None
        with isolated_runtime(module, frame, synthetic_faces) as (stats, providers):
            try:
                manager = module.CameraManager(config, Path(directory) / "isolated-state.json")
                settings = DashboardSettings.model_validate(manager.get_settings())
                settings.runtime.max_active_cameras = workers
                settings.runtime.target_fps = settings.runtime.preview_fps = 30
                settings.runtime.jpeg_quality, settings.runtime.preview_width = 80, 960
                manager.save_settings(settings)
                indices = {}
                for index in range(workers):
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
                    f"{label}: preparing {workers} isolated CUDA workers…",
                    file=sys.stderr,
                    flush=True,
                )
                manager.start_all()
                wait_ready(manager, workers=workers)
                time.sleep(warmup)
                check_idle()
                first_stats, last_stats = {}, {}

                def read_state():
                    state = manager.snapshot()
                    for camera in state["cameras"]:
                        row = stats.at(indices[camera["id"]], camera["frames"])
                        first_stats.setdefault(camera["id"], row)
                        last_stats[camera["id"]] = row
                    return state

                print(
                    f"{label}: measuring {duration:g}s; repeated cached frame, not live input…",
                    file=sys.stderr,
                    flush=True,
                )
                report = measure(duration, 1.0, read_state=read_state)
                check_idle()
                for name, model in (
                    ("detector", manager._detector),
                    ("recognizer", manager._recognizer),
                ):
                    active = model.session.get_providers()
                    if not active or active[0] != "CUDAExecutionProvider":
                        raise RuntimeError(
                            "A benchmark model fell back from CUDA during inference."
                        )
                    providers[name] = list(active)
                for camera in report["cameras"]:
                    camera_id = camera["camera_id"]
                    first, last = first_stats[camera_id], last_stats[camera_id]
                    camera.update(
                        worker_index=indices[camera_id],
                        synthetic_embedding_calls=last["synthetic_embedding_calls"]
                        - first["synthetic_embedding_calls"],
                        real_embedding_calls=last["real_embedding_calls"]
                        - first["real_embedding_calls"],
                        real_faces_detected_max=last["real_faces_detected_max"],
                        tracked_faces_max=last["tracked_faces_max"],
                    )
                report.update(
                    variant=label,
                    model_providers=dict(providers),
                    synthetic_recognition_load=bool(synthetic_faces),
                    synthetic_recognition_faces=synthetic_faces,
                    real_faces_detected=max(
                        c["real_faces_detected_max"] for c in report["cameras"]
                    ),
                    detector_input=list(config.detector.input_size),
                    worker_count=workers,
                    processing_target_fps=30,
                    preview_target_fps=30,
                    jpeg_quality=80,
                    preview_width=960,
                    warmup_seconds=warmup,
                    enrolled_count=0,
                )
                return report
            finally:
                if manager is not None:
                    manager.close()
                    with manager._lock:
                        if any(camera.active for camera in manager._cameras.values()):
                            raise RuntimeError(
                                "A benchmark worker did not stop; comparison aborted."
                            )
                        for camera in manager._cameras.values():
                            camera.pipeline = camera.source = camera.thread = None
                            camera.raw = camera.jpeg = None
                        manager._cameras.clear()
                        manager._detector = manager._recognizer = manager._gallery = None
                manager = None
                gc.collect()


def load_before_module(path):
    name = "chokepoint.runtime_before"
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ValueError("Cannot load the before-runtime module")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--camera-id")
    parser.add_argument("--before-module", type=Path)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--workers", type=int, default=2, help="Isolated workers, from 1 to 10")
    parser.add_argument(
        "--detector-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(640, 640),
        help="Detector tensor size; multiples of 32",
    )
    parser.add_argument("--synthetic-recognition-faces", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.duration)
        or args.duration < 5
        or not math.isfinite(args.warmup)
        or args.warmup < 0
    ):
        parser.error("Use at least 5 seconds of measurement and nonnegative warmup.")
    if not 0 <= args.synthetic_recognition_faces <= 10:
        parser.error("Synthetic recognition faces must be between 0 and 10.")
    if not 1 <= args.workers <= 10:
        parser.error("Workers must be between 1 and 10.")
    try:
        AppConfig(detector={"input_size": tuple(args.detector_size)})
    except ValueError:
        parser.error("Detector width and height must be positive multiples of 32.")
    try:
        frame, settings, roi, read_dashboard = load_cached_frame(args.url, args.camera_id)
        import chokepoint.dashboard_runtime as current

        variants = []
        if args.before_module:
            variants.append(("before", load_before_module(args.before_module)))
        variants.append(("current", current))
        results = []
        for label, module in variants:
            result = run_variant(
                module,
                label,
                frame,
                settings,
                roi,
                duration=args.duration,
                warmup=args.warmup,
                synthetic_faces=args.synthetic_recognition_faces,
                check_idle=lambda: assert_dashboard_idle(read_dashboard()),
                workers=args.workers,
                detector_size=tuple(args.detector_size),
            )
            result["runtime_module_sha256"] = hashlib.sha256(
                Path(module.__file__).read_bytes()
            ).hexdigest()
            results.append(result)
            gc.collect()
        report = {
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_kind": "RAM-only repeated cached dashboard snapshot",
            "input_dimensions": [1920, 1080],
            "source_schedule_fps": 30,
            "worker_count": args.workers,
            "detector_input": list(args.detector_size),
            "accuracy_evaluated": False,
            "limitations": [
                "Not a live camera, network/decode, movement, or accuracy benchmark.",
                "Frame age reflects scheduled cached-frame slots, not camera exposure latency.",
                (
                    "Synthetic recognition calls the actual ArcFace/AdaFace graph on synthetic "
                    "landmarks; it bypasses the quality gate, tracking, and gallery."
                ),
                (
                    "The isolated gallery is empty. No images, identities, embeddings, "
                    "or camera source URLs are saved."
                ),
            ],
            "recognition_cadence_frames": settings["app"]["recognition"]["every_n_frames"],
            "quality": settings["app"]["quality"],
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return 0 if all(result["valid"] for result in results) else 1
    except Exception as exc:
        print(f"Cached benchmark aborted ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
