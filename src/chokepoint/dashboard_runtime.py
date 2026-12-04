"""Local camera workers and shared inference state for the dashboard.

Registrations, galleries, attendance, and review alerts are persisted locally.
Live frames/previews remain in memory; only unknown-decision face crops are stored.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
import psutil

from .batch_models import BatchPersonDetector, BatchSCRFD, bounded_batch_factory
from .batching import MicroBatchDetector, PreparedBatchDetector
from .camera_devices import camera_source_name
from .capture import FrameSource
from .cli import _configured_providers, _models, _tracking_models
from .config import AppConfig
from .dashboard_paths import PROJECT_ROOT, resolve_settings_paths, settings_for_storage
from .dashboard_schema import CameraInput, CameraRecord, DashboardSettings
from .decisions import DecisionService
from .facility import CameraZone, FacilityMonitor, FacilitySettings
from .frame_stride import BodyPreviewPrediction, StridedFramePump
from .identity import Gallery
from .model_profiles import batch_detector_path, model_profiles
from .pipeline import Pipeline
from .ptz_controller import TapoPTZWorker
from .quality import QualityGate
from .registry import PersonInput, PersonUpdate, Registry
from .sessions import SessionCache
from .tracker_ptz_logic import PTZTracker
from .video_uploads import delete_managed_video

TIMING_HISTORY_LIMIT = 120
TIMING_STAGES = frozenset(
    {
        "capture_wait",
        "model_queue_wait",
        "frame_age_at_inference",
        "detect_roi",
        "motion_gate",
        "body_detect",
        "body_reid",
        "track",
        "quality",
        "recognize_match",
        "pipeline",
        "preview_annotate",
        "preview_resize",
        "preview_encode",
        "publish",
        "decode_to_publish",
        "active_iteration",
        "rate_limit_requested",
        "rate_limit_wait",
        "security",
    }
)


@contextmanager
def _cancellable_lock(lock, stop_event):
    """A stopped camera must not wait for another camera's engine build."""
    while True:
        if stop_event.is_set():
            raise CancelledError("Camera stopped while waiting for models")
        if lock.acquire(timeout=0.05):
            break
    try:
        if stop_event.is_set():
            raise CancelledError("Camera stopped while waiting for models")
        yield
    finally:
        lock.release()


def _wait_until(stop: threading.Event, deadline: float) -> None:
    """Pace frames without coarse Windows Event.wait timeout rounding.

    Python 3.11 time.sleep uses a high-resolution timer on Windows. Short,
    deadline-based sleeps release the CPU and check cancellation between sleeps.
    Recomputing the remainder avoids accumulating each sleep's scheduling delay.
    """
    while not stop.is_set():
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.010))


def _masked_source(record: CameraRecord) -> str:
    if record.source_type == "webcam":
        return f"Device {record.source}"
    if record.source_type == "video":
        return Path(record.source).name
    try:
        url = urlsplit(record.source)
        host = url.hostname or "configured camera"
        if ":" in host:
            host = f"[{host}]"
        port = f":{url.port}" if url.port else ""
        return f"{url.scheme}://{host}{port}/…"
    except ValueError:
        return "Configured RTSP camera"


def _encode_preview(frame, width, quality):
    """Resize/encode the original pixels; browser SVG draws all annotations."""
    started = time.perf_counter()
    image = frame
    if image.shape[1] > width:
        scale = width / image.shape[1]
        image = cv2.resize(image, (width, max(1, round(image.shape[0] * scale))))
    resized = time.perf_counter()
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return (encoded.tobytes() if ok else None), {
        "preview_resize": (resized - started) * 1000,
        "preview_encode": (time.perf_counter() - resized) * 1000,
    }


def _overlay_metadata(camera, packet, result, security):
    faces = []
    for face in result["faces"][:64]:
        item = {
                "bbox": [round(float(v), 1) for v in face["bbox"]],
                "status": face.get("status", "PENDING"),
                "display_name": str(face.get("display_name") or face.get("identity") or "")[:80],
                "access_allowed": face.get("access_allowed"),
                "recognition_locked": bool(face.get("recognition_locked")),
                "session_relinked": bool(face.get("session_relinked")),
                "track_id": int(face["track_id"]),
                "samples": int(face.get("samples", 0)),
                "tracking_kind": face.get("tracking_kind", "face"),
                "face_visible": bool(face.get("face_visible", True)),
                "face_bbox": [round(float(v), 1) for v in face["face_bbox"]]
                if face.get("face_bbox") is not None
                else None,
                "appearance_pending": bool(face.get("appearance_pending", False)),
                "preview_predicted": bool(face.get("preview_predicted", False)),
            }
        if face.get("tracking_kind") == "body" and "face_locked" in face:
            item["face_locked"] = bool(face["face_locked"])
            item["recognition_status"] = face.get("recognition_status", "UNRECOGNIZED")
        faces.append(item)
    return {
        "token": f"{camera.session_id}:{packet.epoch}:{packet.sequence}",
        "session_id": camera.session_id,
        "sequence": packet.sequence,
        "epoch": packet.epoch,
        "width": packet.image.shape[1],
        "height": packet.image.shape[0],
        "faces": faces,
        "roi": [[round(float(v), 4) for v in point] for point in camera.record.roi],
        "zones": [
            {
                "name": zone.name[:80],
                "enabled": zone.enabled,
                "polygon": [[round(float(v), 4) for v in point] for point in zone.polygon],
            }
            for zone in camera.record.restricted_zones
        ],
        "human_boxes": [
            {"bbox": [round(float(v), 1) for v in body["bbox"]]}
            for body in ([] if any(f.get("tracking_kind") == "body" for f in faces)
                         else security.get("human_boxes", [])[:64])
        ],
    }


@dataclass
class _Camera:
    record: CameraRecord
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    source: FrameSource | None = None
    frame_pump: StridedFramePump | None = None
    preview_prediction: BodyPreviewPrediction = field(default_factory=BodyPreviewPrediction)
    pipeline: Pipeline | None = None
    ptz_worker: TapoPTZWorker | None = None
    ptz_tracker: PTZTracker | None = None
    ptz_tracking: dict = field(default_factory=dict)
    ptz_home_state: dict | None = None
    status: str = "stopped"
    error: str | None = None
    security_error: str | None = None
    source_notice: str | None = None
    jpeg: bytes | None = None
    preview_metadata: dict | None = None
    raw: np.ndarray | None = None
    faces: list[dict] = field(default_factory=list)
    frames: int = 0
    fps: float = 0.0
    pipeline_ms: float = 0.0
    last_seen: str | None = None
    epoch: int | None = None
    last_frame_monotonic: float | None = None
    times: deque = field(default_factory=lambda: deque(maxlen=30))
    seen: OrderedDict = field(default_factory=OrderedDict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    timing_history: dict[str, deque] = field(default_factory=dict)
    source_sequence: int = 0
    dropped_sequences: int = 0
    recognition_calls: int = 0
    inference_frames: int = 0
    motion_skipped_frames: int = 0
    motion_reason: str = "disabled"
    preview_frames: int = 0
    preview_fps: float = 0.0
    preview_times: deque = field(default_factory=lambda: deque(maxlen=30))
    pending_submissions: deque = field(default_factory=lambda: deque(maxlen=64))
    pending_security: deque = field(default_factory=lambda: deque(maxlen=8))

    def record_timings(self, samples: dict[str, float]) -> None:
        """Record actual measurements while the caller holds the state lock.

        Preview timings are omitted on frames without a preview, never zero-filled.
        Stage names and per-stage samples are both bounded.
        """
        for stage, value in samples.items():
            value = float(value)
            if stage not in TIMING_STAGES or not np.isfinite(value) or value < 0:
                continue
            self.timings_ms[stage] = value
            self.timing_history.setdefault(stage, deque(maxlen=TIMING_HISTORY_LIMIT)).append(value)

    def reset_telemetry(self) -> None:
        self.timings_ms.clear()
        self.timing_history.clear()
        self.source_sequence = self.dropped_sequences = self.recognition_calls = 0
        self.inference_frames = self.motion_skipped_frames = 0
        self.motion_reason = "disabled"
        self.preview_frames, self.preview_fps = 0, 0.0
        self.preview_times.clear()
        self.preview_prediction = BodyPreviewPrediction()

    @property
    def active(self) -> bool:
        return bool(
            (self.thread is not None and self.thread.is_alive())
            or (self.source is not None and self.source.is_alive)
            or (self.frame_pump is not None and self.frame_pump.thread.is_alive())
        )


class CameraManager:
    """Independent per-camera tracking with one shared, serialized model pair.

    The process lock guards model, gallery, pipeline and enrollment operations.
    Preview rendering runs outside it, with a gallery token checked at publication.
    The state lock guards buffers and metadata; code requiring both always takes
    the process lock first. State reads never wait for a model inference.
    """

    MAX_CAMERAS = 10

    def __init__(self, config: AppConfig, state_path: Path, *, device_override: str | None = None):
        if device_override in {"auto", "tensorrt"}:
            device_override = "cpu"
        if device_override not in {None, "cpu", "cuda"}:
            raise ValueError("Unsupported dashboard device override")
        self._device_override = device_override
        self._lock = threading.RLock()
        self._process_lock = threading.RLock()
        self._state_path = Path(state_path).resolve()
        self._settings = DashboardSettings(app=config.model_copy(deep=True))
        self._cameras: dict[str, _Camera] = {}
        self._events: deque[dict] = deque(maxlen=200)
        self._detector = self._recognizer = self._gallery = None
        self._body_detector = self._body_reid = None
        self._face_batcher = self._body_batcher = None
        self._retired_batchers = []
        self._providers: list[str] = []
        self._model_errors: list[str] = []
        self._model_initialization = {
            "state": "idle",
            "stage": None,
            "elapsed_seconds": 0.0,
            "message": "Models initialize when a camera starts.",
        }
        self._model_initialization_started: float | None = None
        self._people: list[dict] = []
        self._started = time.monotonic()
        self._closed = False
        self._decision_error: str | None = None
        self._process = psutil.Process()
        self._registry = Registry(self._state_path.parent / "registry.sqlite3")
        self._policy_generation = 0
        if self._state_path.is_file():
            self._load_state()
        self._facility = FacilityMonitor()
        self._facility.configure(self._settings.facility)
        options = self._settings.app.sessions
        self._sessions = SessionCache(
            ttl_seconds=options.ttl_seconds,
            max_sessions=options.max_sessions,
            rejoin_threshold=options.rejoin_threshold,
            rejoin_margin=options.rejoin_margin,
            db_path=self._state_path.parent / "sessions.sqlite3",
        )
        self._gallery_namespace = uuid.uuid4().hex
        self._session_error: str | None = None
        self._session_stop = threading.Event()
        self._inspect_saved_gallery()
        self._decisions = DecisionService(
            self._state_path.parent / "supervision.sqlite3",
            self._state_path.parent / "alert_crops",
        )
        self._decisions.configure(
            {
                **self._settings.app.supervision.model_dump(),
                "security_cooldown_seconds": self._settings.facility.incident_cooldown_seconds,
            }
        )
        self._session_thread = threading.Thread(
            target=self._session_expiry_worker,
            daemon=True,
            name="session-expiry",
        )
        self._session_thread.start()

    def _inspect_saved_gallery(self) -> None:
        """Read stored counts without loading models or trusting them for inference.

        The saved fingerprint validates only the file's own format. Model loading
        separately checks it against the selected model before using embeddings.
        """
        self._people = []
        path = self._settings.app.recognition.gallery
        if not path.is_file():
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"].item()))
            stored = Gallery.load(path, metadata["model_fingerprint"])
        except Exception:
            self._model_errors = [
                "Saved gallery could not be read. Choose a new gallery file in Performance "
                "and enroll again; the old file is preserved."
            ]
            return
        self._people = [
            {"identity": identity, "samples": count} for identity, count in stored.counts().items()
        ]
        self._registry.sync_gallery(stored)

    def _session_namespace(self) -> str:
        return f"{getattr(self._recognizer, 'fingerprint', '')}:{self._gallery_namespace}"

    def _session_eligible(self, identity: str) -> bool:
        return self._registry.access(identity, self._settings.facility.active_lab_session)[
            "allowed"
        ]

    def _observe_sessions(self, camera, faces, embeddings, timestamp):
        if not self._settings.app.sessions.enabled:
            return
        for face in faces:
            if face.get("status") != "AUTHORIZED" or face.get("access_allowed") is not True:
                continue
            identity = face["identity"]
            vector = embeddings.get(face["track_id"])
            if vector is not None and (face.get("face_locked") or face.get("samples", 0) >= 3):
                self._sessions.confirm(
                    identity,
                    vector,
                    self._session_namespace(),
                    profile=face.get("profile"),
                    camera_id=camera.record.id,
                    camera_name=camera.record.name,
                    timestamp=timestamp,
                )
            present = self._sessions.observe(
                identity,
                camera_id=camera.record.id,
                camera_name=camera.record.name,
                profile=face.get("profile"),
                timestamp=timestamp,
            )

            # A full cache may have rejected the first confirmed vector. Retry
            # from the retained track EMA only while no session exists.
            if (
                vector is None
                and face.get("recognition_source") == "gallery"
                and (face.get("face_locked") or face.get("samples", 0) >= 3)
                and not present
            ):
                if camera.pipeline is not None:
                    retained = camera.pipeline.tracklets.embedding(face["track_id"])
                    if retained is not None:
                        self._sessions.confirm(
                            identity,
                            retained,
                            self._session_namespace(),
                            profile=face.get("profile"),
                            camera_id=camera.record.id,
                            camera_name=camera.record.name,
                            timestamp=timestamp,
                        )

    def _drain_session_expiries(self):
        self._sessions.expire()
        for event in self._sessions.pending_expired(limit=64):
            state = self._decisions.submission_state(event["session_id"])
            if state in {"saved", "duplicate"}:
                self._sessions.ack_expired(event["session_id"])
                continue
            if state != "queued":
                self._decisions.submit_session_expired(event)

    def _session_expiry_worker(self):
        while not self._session_stop.wait(0.25):
            try:
                self._drain_session_expiries()
                self._session_error = None
            except Exception:
                self._session_error = (
                    "Session summaries could not be queued; inspect local storage status."
                )

    def sessions(self, limit=200, query="", day="") -> dict:
        active = self._sessions.snapshot()
        completed = {
            row["session_id"]: row for row in self._decisions.sessions(limit, query=query, day=day)
        }
        completed.update({
            row["session_id"]: row
            for row in self._sessions.records("completed", limit, query=query, day=day)
        })
        return {
            "sessions": sorted(
                completed.values(), key=lambda row: row["expired_at"], reverse=True
            )[:limit],
            "entered": self._sessions.records("entered", limit, query=query, day=day),
            "active": active,
            "error": self._session_error,
        }

    def _load_state(self) -> None:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if data.get("version") != 1:
                raise ValueError("Unsupported version")
            settings = resolve_settings_paths(
                DashboardSettings.model_validate(data["settings"]),
                PROJECT_ROOT,
                data.get("project_root"),
            )
            records = [CameraRecord.model_validate(value) for value in data["cameras"]]
            for record in records:
                source = Path(record.source)
                if (
                    record.source_type == "video" and not source.is_absolute()
                    and len(source.parts) == 4 and source.parts[:2] == ("uploads", "videos")
                    and re.fullmatch(r"[0-9a-f]{32}", source.parts[2])
                ):
                    root = (self._state_path.parent / "uploads" / "videos").resolve()
                    candidate = (self._state_path.parent / source).resolve()
                    if candidate.parent != root / source.parts[2]:
                        raise ValueError("Invalid uploaded video source")
                    record.source = str(candidate)
            if len(records) > self.MAX_CAMERAS or len({c.id for c in records}) != len(records):
                raise ValueError("Invalid camera registrations")
            if any(not camera.source.strip() for camera in records):
                raise ValueError("Missing source")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Validation errors can include the raw persisted RTSP credentials.
            raise ValueError("Cannot load dashboard state; check the local state file.") from exc
        self._settings = settings
        self._cameras = {record.id: _Camera(record) for record in records}

    def _persist(self, settings=None, cameras=None) -> None:
        settings = self._settings if settings is None else settings
        cameras = self._cameras if cameras is None else cameras
        payload = {
            "version": 1,
            "project_root": str(PROJECT_ROOT),
            "settings": settings_for_storage(settings, PROJECT_ROOT),
            "cameras": [self._camera_for_storage(camera.record) for camera in cameras.values()],
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._state_path.parent,
                prefix=f".{self._state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._state_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _camera_for_storage(self, record: CameraRecord) -> dict:
        values = record.model_dump(mode="json")
        if record.source_type == "video":
            try:
                relative = Path(record.source).relative_to(
                    self._state_path.parent / "uploads" / "videos"
                )
            except ValueError:
                return values
            if len(relative.parts) == 2 and re.fullmatch(r"[0-9a-f]{32}", relative.parts[0]):
                values["source"] = (Path("uploads") / "videos" / relative).as_posix()
        return values

    def _get_camera(self, camera_id: str) -> _Camera:
        try:
            return self._cameras[camera_id]
        except KeyError:
            raise KeyError("Camera was not found.") from None

    def _public_camera(self, camera: _Camera) -> dict:
        record = camera.record
        capture_stats = getattr(camera.source, "capture_stats", None)
        capture = capture_stats() if capture_stats is not None else {}
        means, percentiles = {}, {}
        for stage, history in camera.timing_history.items():
            ordered = sorted(history)
            position = 0.95 * (len(ordered) - 1)
            lower = int(position)
            upper = min(lower + 1, len(ordered) - 1)
            percentiles[stage] = round(
                ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 3
            )
            means[stage] = round(sum(history) / len(history), 3)
        return {
            "id": record.id,
            "name": record.name,
            "location": record.location,
            "source_type": record.source_type,
            "source": "",
            "source_masked": _masked_source(record),
            "source_name": camera_source_name(record),
            "has_source": bool(record.source),
            "roi": [list(point) for point in record.roi],
            "restricted_zones": [zone.model_dump(mode="json") for zone in record.restricted_zones],
            "enabled": record.enabled,
            "status": camera.status,
            "error": camera.error,
            "source_notice": camera.source_notice,
            "security_error": camera.security_error,
            "fps": round(camera.fps, 2),
            "pipeline_ms": round(camera.pipeline_ms, 2),
            "frames": camera.frames,
            "faces": copy.deepcopy(camera.faces),
            "last_seen": camera.last_seen,
            "stream_epoch": camera.epoch,
            "session_id": camera.session_id,
            "timings_ms": {key: round(value, 3) for key, value in camera.timings_ms.items()},
            "timing_mean_ms": means,
            "timing_p95_ms": percentiles,
            "timing_samples": {key: len(history) for key, history in camera.timing_history.items()},
            "source_sequence": camera.source_sequence,
            "source_decoded_frames": capture.get("source_decoded_frames", 0),
            "source_fps": capture.get("source_fps", 0.0),
            "processed_frames": camera.frames,
            "dropped_sequences": camera.dropped_sequences,
            "recognition_calls": camera.recognition_calls,
            "inference_frames": camera.inference_frames,
            "inference_fps": round(camera.fps, 2),
            "motion_skipped_frames": camera.motion_skipped_frames,
            "inference_stride": self._settings.runtime.inference_stride,
            "stride_skipped_frames": camera.frame_pump.skipped_frames if camera.frame_pump else 0,
            "inference_queue_dropped": (
                camera.frame_pump.superseded_frames if camera.frame_pump else 0
            ),
            "motion_reason": camera.motion_reason,
            "pending_decisions": len(camera.pending_submissions),
            "preview_frames": camera.preview_frames,
            "preview_fps": round(camera.preview_fps, 2),
        }

    def get_settings(self) -> dict:
        with self._lock:
            result = self._settings.model_dump(mode="json")
            result["app"]["source"]["value"] = ""
            if self._device_override is not None:
                result["app"]["device"] = self._device_override
            return result

    def model_profiles(self):
        with self._lock:
            return model_profiles(self._settings.app, data_root=self._state_path.parent)

    def _normalize_settings(
        self, settings: DashboardSettings, *, preserve_launch_device: bool = True
    ) -> DashboardSettings:
        settings = settings.model_copy(deep=True)
        if settings.app.source.value == "":
            settings.app.source.value = self._settings.app.source.value
        if preserve_launch_device and self._device_override is not None:
            # The API displays the effective launch device. A capacity/quality
            # edit must not replace the saved PC preference with that override.
            settings.app.device = self._settings.app.device
        return resolve_settings_paths(settings, PROJECT_ROOT)

    def _capacity_only_change(self, settings: DashboardSettings) -> bool:
        proposed = settings.model_dump(mode="json")
        current = self._normalize_settings(self._settings).model_dump(mode="json")
        proposed_cap = proposed["runtime"].pop("max_active_cameras")
        current_cap = current["runtime"].pop("max_active_cameras")
        return proposed_cap != current_cap and proposed == current

    def is_capacity_only_change(self, settings: DashboardSettings) -> bool:
        with self._lock:
            return self._capacity_only_change(self._normalize_settings(settings))

    def validate_runtime_device(self, device: str) -> None:
        """Check an explicit choice without installing packages or loading models."""
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Choose CPU or NVIDIA CUDA.")
        if device in {"auto", "cpu"}:
            return
        import onnxruntime as ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" not in available:
            raise ValueError(
                "This runtime has no CUDA support. Close the dashboard and run "
                "Run-CUDA.cmd to prepare the GPU runtime."
            )

    def save_settings(self, settings: DashboardSettings, *, device: str | None = None) -> dict:
        with self._process_lock, self._lock:
            settings = self._normalize_settings(settings, preserve_launch_device=device is None)
            if device is not None:
                self.validate_runtime_device(device)
                settings.app.device = device
            active = sum(camera.active for camera in self._cameras.values())
            if device is None and self._capacity_only_change(settings):
                if settings.runtime.max_active_cameras < active:
                    raise ValueError(
                        "Cannot set the active camera limit to "
                        f"{settings.runtime.max_active_cameras} "
                        f"while {active} cameras are active. Stop a camera first."
                    )
                self._persist(settings=settings)
                self._settings = settings
                return self.get_settings()
            if active:
                raise ValueError("Stop all cameras before changing settings.")
            self._persist(settings=settings)
            self._settings = settings
            if device is not None:
                # Clear only after persistence succeeds, so failed saves leave
                # the running session and original preference unchanged.
                self._device_override = None
            self._sessions.configure(
                settings.app.sessions.model_dump(exclude={"enabled", "record_mode"})
            )
            self._sessions.invalidate(reason="settings_changed")
            self._gallery_namespace = uuid.uuid4().hex
            self._decisions.configure(
                {
                    **settings.app.supervision.model_dump(),
                    "security_cooldown_seconds": settings.facility.incident_cooldown_seconds,
                }
            )
            self._facility.configure(settings.facility)
            self._facility.reset()
            self._close_batchers()
            self._detector = self._recognizer = self._gallery = None
            self._body_detector = self._body_reid = None
            self._providers = []
            self._model_errors = []
            self._set_model_initialization(
                "idle", message="Models initialize when a camera starts."
            )
            self._inspect_saved_gallery()
            for camera in self._cameras.values():
                camera.pipeline = None
                camera.faces = []
                camera.jpeg = camera.raw = None
                camera.seen.clear()
            return self.get_settings()

    def add_camera(self, camera: CameraInput) -> dict:
        if not camera.source.strip():
            raise ValueError("A camera source is required.")
        record = CameraRecord(**camera.model_dump())
        with self._lock:
            if self._closed:
                raise ValueError("The camera manager is closed.")
            if len(self._cameras) >= self.MAX_CAMERAS:
                raise ValueError(f"At most {self.MAX_CAMERAS} cameras can be registered.")
            proposed = dict(self._cameras)
            proposed[record.id] = _Camera(record)
            self._persist(cameras=proposed)
            self._cameras = proposed
            return self._public_camera(self._cameras[record.id])

    def update_camera(self, camera_id: str, camera: CameraInput) -> dict:
        with self._lock:
            current = self._get_camera(camera_id)
            if current.active:
                raise ValueError("Stop the camera before editing it.")
            values = camera.model_dump()
            if "ptz" not in camera.model_fields_set:
                values["ptz"] = current.record.ptz.model_dump()
            if camera.source_type == "video":
                values["ptz"].update(enabled=False, auto_tracking=False)
            if not values["source"]:
                values["source"] = current.record.source
            # Revalidate a retained source if its source type was changed.
            replacement = _Camera(CameraRecord(id=camera_id, **values))
            proposed = dict(self._cameras)
            proposed[camera_id] = replacement
            self._persist(cameras=proposed)
            self._cameras = proposed
            self._remove_unused_video(current.record)
            if current.ptz_worker:
                current.ptz_worker.close()
            return self._public_camera(replacement)

    def delete_camera(self, camera_id: str) -> None:
        self.stop_camera(camera_id)
        with self._lock:
            camera = self._get_camera(camera_id)
            if camera.active:
                raise ValueError("The camera is still stopping and cannot be deleted.")
            proposed = dict(self._cameras)
            del proposed[camera_id]
            self._persist(cameras=proposed)
            self._cameras = proposed
            self._facility.forget_camera(camera_id)
            self._remove_unused_video(camera.record)
        if camera.ptz_worker:
            camera.ptz_worker.close()

    def _remove_unused_video(self, record: CameraRecord) -> None:
        """Release managed recordings only after their final reference is saved away."""
        if record.source_type != "video":
            return
        try:
            path = Path(record.source).resolve()
            if any(
                camera.record.source_type == "video"
                and Path(camera.record.source).resolve() == path
                for camera in self._cameras.values()
            ):
                return
            delete_managed_video(path, self._state_path.parent / "uploads" / "videos")
        except OSError:
            logger.warning("Could not remove an unused uploaded video.")

    @staticmethod
    def _ptz_connection(record):
        options = record.ptz
        source = urlsplit(record.source)
        host = options.host or source.hostname
        if not host or source.scheme not in {"rtsp", "rtsps", "http", "https"}:
            raise ValueError("PTZ requires a camera network address.")
        username = os.environ.get(options.username_env) or unquote(source.username or "")
        password = os.environ.get(options.password_env) or unquote(source.password or "")
        if not username or not password:
            raise ValueError("PTZ requires the local camera account in the camera source or environment.")
        return host, username, password

    def _ensure_ptz(self, camera):
        if camera.record.source_type == "video":
            return None
        if camera.ptz_worker is None and camera.record.ptz.enabled:
            options = camera.record.ptz
            host, username, password = self._ptz_connection(camera.record)
            home = camera.ptz_home_state
            retained = {} if home is None else {
                "initial_at_home": home.get("at_home_position", False),
                "initial_home_position": copy.deepcopy(home.get("home_position")),
                "initial_scan_state": copy.deepcopy(home.get("scan_state")),
            }
            camera.ptz_worker = TapoPTZWorker(
                options.model_copy(update={"auto_tracking": False}) if camera.stop.is_set() else options,
                host=host, username=username, password=password, **retained,
            )
            camera.ptz_tracker = PTZTracker(camera.ptz_worker, options)
        return camera.ptz_worker

    def get_ptz(self, camera_id):
        with self._lock:
            if self._closed:
                raise ValueError("The camera manager is closed.")
            camera = self._get_camera(camera_id)
            worker = self._ensure_ptz(camera)
            status = worker.snapshot() if worker else {
                "enabled": False, "auto_tracking": False, "moving": False, "connected": False,
                "status": "disabled", "presets": [], "error": None,
            }
            status["tracking"] = copy.deepcopy(camera.ptz_tracking)
            return {"config": camera.record.ptz.model_dump(), "status": status}

    @staticmethod
    def _reset_ptz_tracking(camera):
        if camera.ptz_tracker:
            camera.ptz_tracker.reset()
        if camera.ptz_worker:
            automatic = camera.ptz_worker.snapshot().get("auto_tracking", False)
            camera.ptz_worker.set_auto_tracking(automatic and not camera.stop.is_set())
        camera.ptz_tracking = {}

    def update_ptz(self, camera_id, changes):
        old_worker = None
        with self._lock:
            if self._closed:
                raise ValueError("The camera manager is closed.")
            camera = self._get_camera(camera_id)
            previous = camera.record
            options = previous.ptz.model_copy(update=changes)
            options = type(previous.ptz).model_validate(options.model_dump())
            if options.auto_tracking and not options.enabled:
                raise ValueError("Enable PTZ before enabling automatic tracking.")
            changed = {key for key in changes if getattr(options, key) != getattr(previous.ptz, key)}
            if changed - {"auto_tracking"} and camera.ptz_worker:
                state = camera.ptz_worker.snapshot()
                if state.get("moving") or state.get("pending"):
                    raise ValueError("Wait for the camera movement to finish before changing PTZ settings.")
                if state.get("auto_tracking") and (
                    not state.get("at_home_position", True)
                    or state.get("scan_phase") in {"following", "returning_home"}
                ):
                    raise ValueError("Wait for the camera to return home, or turn auto-tracking off before changing PTZ settings.")
            record = CameraRecord.model_validate({**previous.model_dump(), "ptz": options.model_dump()})
            if options.enabled:
                self._ptz_connection(record)
            camera.record = record
            try:
                self._persist()
            except Exception:
                camera.record = previous
                raise
            if changed <= {"auto_tracking"} and camera.ptz_worker:
                camera.ptz_worker.set_auto_tracking(options.auto_tracking)
                self._reset_ptz_tracking(camera)
            else:
                old_worker = camera.ptz_worker
                if old_worker:
                    camera.ptz_home_state = old_worker.snapshot()
                camera.ptz_worker = camera.ptz_tracker = None
                camera.ptz_tracking = {}
        if old_worker:
            old_worker.close()
        return self.get_ptz(camera_id)

    def command_ptz(self, camera_id, command):
        with self._lock:
            if self._closed:
                raise ValueError("The camera manager is closed.")
            camera = self._get_camera(camera_id)
            worker = self._ensure_ptz(camera)
            if worker is None:
                raise ValueError("Enable PTZ before sending a camera command.")
            options = camera.record.ptz
            movements = {"left": (-options.pan_step_degrees, 0), "right": (options.pan_step_degrees, 0),
                         "up": (0, options.tilt_step_degrees), "down": (0, -options.tilt_step_degrees)}
            if command in movements:
                accepted = worker.submit_move(*movements[command], manual=True)
            elif command == "home":
                accepted = worker.submit_home(manual=True)
            elif command == "probe":
                accepted = worker.submit_probe()
            else:
                raise ValueError("Unsupported PTZ command.")
            if accepted and command != "probe":
                self._reset_ptz_tracking(camera)
                camera.ptz_tracking = {"mode": "manual", "target_track_id": None}
            return {"accepted": bool(accepted), "status": worker.snapshot()}

    def _close_batchers(self):
        for batcher in (self._face_batcher, self._body_batcher):
            if batcher is not None and not batcher.close():
                self._retired_batchers.append(batcher)
        self._face_batcher = self._body_batcher = None

    def _set_model_initialization(self, state, *, stage=None, message=None):
        with self._lock:
            if state == "idle":
                self._model_initialization_started = None
            elif state == "preparing" and self._model_initialization["state"] != "preparing":
                self._model_initialization_started = time.perf_counter()
            started = self._model_initialization_started
            self._model_initialization = {
                "state": state,
                "stage": stage,
                "elapsed_seconds": round(time.perf_counter() - started, 1) if started else 0.0,
                "message": message,
            }

    def _model_initialization_snapshot(self):
        result = dict(self._model_initialization)
        if (
            result["state"] in {"preparing", "loading"}
            and self._model_initialization_started is not None
        ):
            result["elapsed_seconds"] = round(
                time.perf_counter() - self._model_initialization_started, 1
            )
        return result

    def _models_loaded(self):
        return (
            self._detector is not None
            and self._recognizer is not None
            and self._gallery is not None
            and (not self._settings.app.body.enabled or self._body_detector is not None)
            and (not self._settings.app.body_reid.enabled or self._body_reid is not None)
        )

    def _inference_config(self) -> AppConfig:
        """Apply a launch-only device without replacing the saved PC preference."""
        config = self._settings.app.model_copy(deep=True)
        if self._device_override is not None:
            config.device = self._device_override
        return config

    def _ensure_models(self, *, stop_event=None) -> None:
        # Callers hold only the process lock; no engine compilation is required.
        if stop_event is not None and stop_event.is_set():
            raise CancelledError("Model initialization cancelled by camera stop")
        if self._models_loaded():
            return
        self._set_model_initialization("preparing", stage="checking_models")
        try:
            self._retired_batchers = [
                b for b in self._retired_batchers if b.stats()["worker_alive"]
            ]
            if self._retired_batchers:
                raise RuntimeError(
                    "A previous native batch call is still stopping. Wait before restarting."
                )
            if stop_event is not None and stop_event.is_set():
                raise CancelledError("Model initialization cancelled by camera stop")
            self._set_model_initialization(
                "loading", stage="loading_models", message="Loading prepared model engines."
            )
            self._load_models()
        except CancelledError:
            self._set_model_initialization(
                "cancelled", message="Model preparation was cancelled."
            )
            raise
        except Exception:
            message = "Model preparation failed. Check model setup and hardware settings."
            with self._lock:
                if not self._model_errors:
                    self._model_errors = [message]
            self._set_model_initialization("error", message=message)
            raise
        self._set_model_initialization("ready", message="Models ready.")

    def _load_models(self) -> None:
        # All callers hold the process lock.
        self._retired_batchers = [b for b in self._retired_batchers if b.stats()["worker_alive"]]
        if self._retired_batchers:
            raise RuntimeError(
                "A previous native batch call is still stopping. Wait before restarting."
            )
        if self._models_loaded():
            return
        config = self._inference_config()
        if not config.detector.path.is_file() or not config.recognition.path.is_file():
            raise RuntimeError("Model weights are missing. Set compatible ONNX paths in Settings.")
        if config.body.enabled and not config.body.path.is_file():
            raise RuntimeError("Body ONNX weights are missing. See docs/BODY_TRACKING.md.")
        if config.body_reid.enabled and not config.body_reid.path.is_file():
            raise RuntimeError("OSNet ONNX weights are missing. See docs/BODY_TRACKING.md.")
        try:
            selected_providers = _configured_providers(config)
        except RuntimeError as exc:
            with self._lock:
                self._model_errors = [str(exc)]
            raise
        try:
            if self._settings.runtime.batching_enabled:
                batch_config = config.model_copy(deep=True)
                batch_config.detector.path = batch_detector_path(config.detector.path)
                detector, recognizer = _models(
                    batch_config, selected_providers,
                    detector_factory=bounded_batch_factory(
                        BatchSCRFD, self._settings.runtime.max_batch_size
                    ),
                )
            else:
                detector, recognizer = _models(config, selected_providers)
            actual = (
                detector.session.get_providers()
                if getattr(detector, "session", None)
                else selected_providers
            )
            optional_providers = actual
            body_detector, body_reid = (
                _tracking_models(
                    config, optional_providers,
                    person_factory=bounded_batch_factory(
                        BatchPersonDetector, self._settings.runtime.max_batch_size
                    ),
                )
                if self._settings.runtime.batching_enabled
                else _tracking_models(config, optional_providers)
            )
        except Exception as exc:
            with self._lock:
                self._model_errors = [
                    "Model initialization failed. Check the ONNX paths and runtime/device settings."
                ]
            raise RuntimeError(
                "Model initialization failed. Check the ONNX paths and runtime/device settings."
            ) from exc
        try:
            gallery = (
                Gallery.load(config.recognition.gallery, recognizer.fingerprint)
                if config.recognition.gallery.is_file()
                else Gallery(recognizer.fingerprint)
            )
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("Gallery model fingerprint"):
                message = (
                    "Gallery incompatible with the selected model. Choose a new gallery file "
                    "in Performance and enroll again; the old gallery is preserved."
                )
            else:
                message = (
                    "Gallery could not be loaded. Choose a new gallery file in Performance "
                    "and enroll again; the old gallery is preserved."
                )
            with self._lock:
                self._model_errors = [message]
            raise RuntimeError(message) from exc
        providers = []
        if getattr(detector, "session", None) is not None:
            providers = list(detector.session.get_providers())
        if self._settings.runtime.batching_enabled:
            options = self._settings.runtime
            batcher_class = (
                PreparedBatchDetector if hasattr(detector, "prepare") else MicroBatchDetector
            )
            self._face_batcher = batcher_class(
                detector,
                max_batch_size=options.max_batch_size,
                max_wait_ms=options.batch_wait_ms,
                request_timeout_seconds=30,
            )
            detector = self._face_batcher
            if body_detector is not None:
                batcher_class = (
                    PreparedBatchDetector
                    if hasattr(body_detector, "prepare")
                    else MicroBatchDetector
                )
                self._body_batcher = batcher_class(
                    body_detector,
                    max_batch_size=options.max_batch_size,
                    max_wait_ms=options.batch_wait_ms,
                    request_timeout_seconds=30,
                )
                body_detector = self._body_batcher
        with self._lock:
            self._detector, self._recognizer, self._gallery = detector, recognizer, gallery
            self._body_detector, self._body_reid = body_detector, body_reid
            self._providers = providers
            self._model_errors = []
            self._people = [
                {"identity": identity, "samples": count}
                for identity, count in gallery.counts().items()
            ]

    def start_camera(self, camera_id: str) -> dict:
        with self._lock:
            if self._closed:
                raise ValueError("The camera manager is closed.")
            camera = self._get_camera(camera_id)
            if camera.active:
                return self._public_camera(camera)
            if not camera.record.enabled:
                raise ValueError("Enable the camera before starting it.")
            active = sum(value.active for value in self._cameras.values())
            if active >= self._settings.runtime.max_active_cameras:
                raise ValueError(
                    f"The active camera limit of {self._settings.runtime.max_active_cameras} "
                    "has been reached. Increase Maximum active cameras in Performance "
                    "(up to 10), or stop another camera."
                )
            camera.stop = threading.Event()
            self._reset_ptz_tracking(camera)
            camera.session_id = uuid.uuid4().hex
            camera.source = camera.pipeline = None
            camera.status, camera.error = "starting", None
            camera.source_notice = None
            camera.jpeg = camera.raw = None
            camera.preview_metadata = None
            camera.faces, camera.frames, camera.fps, camera.pipeline_ms = [], 0, 0.0, 0.0
            camera.last_seen = camera.epoch = None
            camera.last_frame_monotonic = None
            camera.times.clear()
            camera.seen.clear()
            camera.reset_telemetry()
            camera.thread = threading.Thread(
                target=self._worker,
                args=(camera,),
                daemon=True,
                name=f"camera-{camera_id[:8]}",
            )
            camera.thread.start()
            return self._public_camera(camera)

    def _shutdown_timeout(self) -> float:
        source = self._settings.app.source
        return (source.open_timeout_ms + source.read_timeout_ms) / 1000 + 2

    def stop_camera(self, camera_id: str) -> dict:
        with self._lock:
            camera = self._get_camera(camera_id)
            if camera.ptz_worker:
                camera.ptz_worker.set_auto_tracking(False)
            self._reset_ptz_tracking(camera)
            if not camera.active:
                if camera.status not in {"ended", "error"}:
                    camera.status = "stopped"
                return self._public_camera(camera)
            camera.stop.set()
            camera.status = "stopping"
            source, thread = camera.source, camera.thread
        if source is not None and source.live:
            # A file capture is owned by the outer worker. Releasing it while
            # that worker is inside native read() is not safe on every backend.
            source.close(timeout=0)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._shutdown_timeout() + 1)
        with self._lock:
            if camera.active:
                camera.error = "The decoder or inference is still stopping. Wait before restarting."
                camera.status = "error"
                raise RuntimeError(camera.error)
            camera.status = "stopped"
            camera.error = None
            camera.faces = []
            camera.fps = 0.0
            return self._public_camera(camera)

    def start_all(self) -> dict:
        with self._lock:
            ids = [camera.record.id for camera in self._cameras.values() if camera.record.enabled]
        started, errors = [], []
        for camera_id in ids:
            try:
                self.start_camera(camera_id)
                started.append(camera_id)
            except (ValueError, RuntimeError) as exc:
                errors.append({"camera_id": camera_id, "message": str(exc)})
        return {"started": started, "errors": errors}

    def stop_all(self) -> dict:
        with self._lock:
            ids = list(self._cameras)
            # Signal every worker before joining any of them. Otherwise a camera
            # queued behind a cancelled engine build could begin the same build
            # again before stop_all reaches its individual stop call.
            for camera in self._cameras.values():
                if camera.active:
                    camera.stop.set()
                    camera.status = "stopping"
                if camera.ptz_worker:
                    camera.ptz_worker.set_auto_tracking(False)
        stopped, errors = [], []
        for camera_id in ids:
            try:
                self.stop_camera(camera_id)
                stopped.append(camera_id)
            except RuntimeError as exc:
                errors.append({"camera_id": camera_id, "message": str(exc)})
        return {"stopped": stopped, "errors": errors}

    def _camera_config(self, camera: _Camera) -> AppConfig:
        config = self._inference_config()
        config.roi = camera.record.roi
        config.source.value = camera.record.source
        config.source.env = ""
        config.source.live = camera.record.source_type != "video"
        config.source.fps = max(1, round(self._settings.runtime.target_fps))
        return config

    def _remember_resolved_source(self, camera: _Camera, source: FrameSource) -> None:
        """Persist a verified stream address once, after its first decoded frame.

        Discovery never runs while holding the manager locks. An unavailable disk
        must not stop an otherwise usable camera stream or cause repeated writes.
        """
        if not getattr(source, "source_resolved", False):
            return
        resolved = getattr(source, "resolved_source", None)
        if not isinstance(resolved, str):
            return
        with self._lock:
            if camera.source_notice is not None or resolved == camera.record.source:
                return
            previous = camera.record
            try:
                replacement = CameraRecord.model_validate(
                    {
                        **previous.model_dump(),
                        "source": resolved,
                    }
                )
                camera.record = replacement
                self._persist()
            except (OSError, ValueError):
                camera.record = previous
                camera.source_notice = (
                    "Video stream detected automatically, but the corrected address could not "
                    "be saved. Check permissions on the local dashboard state file."
                )
            else:
                camera.source_notice = "Video stream address detected and saved automatically."

    def _preview_context(self, camera, packet):
        pipeline = camera.pipeline
        return (camera.session_id, packet.epoch, id(pipeline), pipeline.generation,
                id(pipeline.gallery), self._policy_generation)

    def _publish_cpu_preview(self, camera, packet):
        """Publish display-only prediction without acquiring the inference lock."""
        with self._lock:
            if camera.stop.is_set() or camera.pipeline is None:
                return
            runtime = self._settings.runtime
            if camera.preview_times and (
                time.perf_counter() - camera.preview_times[-1] < 0.95 / runtime.preview_fps
            ):
                return
            context = self._preview_context(camera, packet)
            faces = camera.preview_prediction.faces(packet, context)
            metadata = _overlay_metadata(camera, packet, {"faces": faces}, {})
            width, quality = runtime.preview_width, runtime.jpeg_quality
        jpeg, timings = _encode_preview(packet.image, width, quality)
        with self._lock:
            if (jpeg is None or camera.stop.is_set()
                    or context != self._preview_context(camera, packet)):
                return
            camera.jpeg, camera.preview_metadata = jpeg, metadata
            camera.preview_frames += 1
            camera.preview_times.append(time.perf_counter())
            elapsed = camera.preview_times[-1] - camera.preview_times[0]
            camera.preview_fps = (len(camera.preview_times) - 1) / elapsed if elapsed > 0 else 0
            camera.record_timings(timings)

    def _worker(self, camera: _Camera) -> None:
        source = None
        pump = None
        failure = False
        ended = False
        last_preview = 0.0
        try:
            with _cancellable_lock(self._process_lock, camera.stop):
                if camera.stop.is_set():
                    return
                self._ensure_models(stop_event=camera.stop)
                if camera.stop.is_set():
                    return
                config = self._camera_config(camera)
                with self._lock:
                    worker = self._ensure_ptz(camera)
                    if worker:
                        worker.submit_capture_home()
                        worker.set_auto_tracking(camera.record.ptz.auto_tracking)
                camera.pipeline = Pipeline(
                    config,
                    self._detector,
                    self._recognizer,
                    self._gallery,
                    session_cache=self._sessions if config.sessions.enabled else None,
                    namespace=self._session_namespace,
                    access_check=self._session_eligible,
                    body_detector=self._body_detector,
                    body_reid=self._body_reid,
                    stop_event=camera.stop,
                    recognition_paused=lambda: bool(
                        camera.ptz_worker and camera.ptz_worker.is_camera_moving()
                    ),
                )
            if self._settings.app.supervision.enabled:
                self._submit_decisions(camera)
            source = FrameSource(config.source)
            with self._lock:
                camera.source = source
            source.__enter__()
            # Recorded video must reach inference sequentially, even when live
            # cameras use a stride and replace queued frames to keep previews fresh.
            if source.live and config.body.enabled and self._settings.runtime.inference_stride > 1:
                pump = StridedFramePump(
                    source, camera.stop, lambda packet: self._publish_cpu_preview(camera, packet),
                    fps=self._settings.runtime.target_fps,
                    stride=self._settings.runtime.inference_stride,
                )
                with self._lock:
                    camera.frame_pump = pump
                pump.start()
            while not camera.stop.is_set():
                iteration = time.perf_counter()
                packet = (pump or source).read(camera.stop)
                capture_done = time.perf_counter()
                if packet is None:
                    ended = not camera.stop.is_set()
                    break
                if camera.stop.is_set():
                    break
                self._remember_resolved_source(camera, source)
                # Copy outside the shared inference section so another camera can
                # use the models while this worker prepares its snapshot buffer.
                raw = packet.image.copy()
                prepared = motion_decision = None
                prepared_generation = None
                prepared_reset = False
                motion_gate_ms = 0.0
                prepared_inference_started = None
                if self._settings.runtime.batching_enabled:
                    # Permit requests from independent cameras to reach one
                    # native batch call. Track/gallery state stays serialized.
                    with self._process_lock:
                        if camera.stop.is_set():
                            break
                        pipeline = camera.pipeline
                        if packet.epoch != camera.epoch:
                            pipeline.reset()
                            prepared_reset = True
                        gate_started = time.perf_counter()
                        motion_decision = pipeline.check_motion(
                            packet.image, force=self._settings.facility.armed
                        )
                        motion_gate_ms = (time.perf_counter() - gate_started) * 1000
                        prepared_generation = pipeline.generation
                    if motion_decision.run_inference:
                        prepared_inference_started = time.perf_counter()
                        prepared = pipeline.detect_frame(packet.image)
                queue_started = time.perf_counter()
                with self._process_lock:
                    lock_acquired = time.perf_counter()
                    if camera.stop.is_set():
                        break
                    frame_now = time.perf_counter()
                    stalled = (
                        camera.last_frame_monotonic is not None
                        and frame_now - camera.last_frame_monotonic
                        > max(1.0, config.recognition.max_idle_frames / config.source.fps)
                    )
                    if packet.epoch != camera.epoch or stalled:
                        if not prepared_reset:
                            camera.pipeline.reset()
                        with self._lock:
                            self._reset_ptz_tracking(camera)
                            camera.seen.clear()
                            if stalled:
                                camera.session_id = uuid.uuid4().hex
                    inference_started = time.perf_counter()
                    samples = {
                        "capture_wait": (capture_done - iteration) * 1000,
                        "model_queue_wait": (lock_acquired - queue_started) * 1000,
                        # This is local decode age, not camera exposure/network latency.
                        "frame_age_at_inference": max(
                            0.0,
                            (prepared_inference_started or inference_started) - packet.decoded_at,
                        )
                        * 1000,
                    }
                    pipeline = camera.pipeline
                    result_gallery = pipeline.gallery
                    if self._settings.runtime.batching_enabled:
                        if pipeline.generation != prepared_generation:
                            gate_started = time.perf_counter()
                            motion_decision = pipeline.check_motion(packet.image, force=True)
                            motion_gate_ms += (time.perf_counter() - gate_started) * 1000
                        # reset() above must happen before detector preparation,
                        # while a policy/gallery change may reset only identity.
                        result = pipeline.process(
                            packet.image,
                            camera.frames + 1,
                            motion_decision=motion_decision,
                            prepared=prepared,
                        )
                    else:
                        gate_started = time.perf_counter()
                        motion_decision = pipeline.check_motion(
                            packet.image, force=self._settings.facility.armed
                        )
                        motion_gate_ms = (time.perf_counter() - gate_started) * 1000
                        result = pipeline.process(
                            packet.image, camera.frames + 1, motion_decision=motion_decision
                        )
                    result["timing_ms"]["motion_gate"] += motion_gate_ms
                    result["timing_ms"]["pipeline"] += motion_gate_ms
                    self._apply_access(result["faces"])
                    authorized_embeddings = result.pop("_authorized_embeddings", {})
                    self._observe_sessions(
                        camera, result["faces"], authorized_embeddings, packet.captured_at
                    )
                    result_policy = self._policy_generation
                    facility_generation = self._facility.generation
                    self._facility.observe_faces(
                        camera.record.id,
                        camera.record.name,
                        result["faces"],
                        timestamp=packet.captured_at,
                    )
                    decision_embeddings = result.pop("_decision_embeddings", {})
                    samples.update(result["timing_ms"])
                    now = time.monotonic()
                    # Publish identity decisions in the inference transaction.
                    # A gallery replacement clears them before taking effect.
                    publish_started = time.perf_counter()
                    with self._lock:
                        camera.raw = raw
                        camera.dropped_sequences += max(
                            0, packet.sequence - camera.source_sequence - 1
                        )
                        camera.source_sequence = packet.sequence
                        camera.recognition_calls += sum(
                            bool(face.get("embedded")) for face in result["faces"]
                        )
                        camera.frames += 1
                        skipped = result.get("inference_skipped", False)
                        camera.motion_skipped_frames += int(skipped)
                        camera.inference_frames += int(not skipped)
                        camera.motion_reason = result.get("motion", {}).get("reason", "disabled")
                        camera.faces = result["faces"]
                        camera.pipeline_ms = float(result["timing_ms"]["pipeline"])
                        if not skipped:
                            camera.times.append(now)
                        camera.fps = (
                            (len(camera.times) - 1) / (now - camera.times[0])
                            if (len(camera.times) > 1 and camera.times[-1] > camera.times[0])
                            else 0.0
                        )
                        camera.last_seen, camera.epoch = packet.captured_at, packet.epoch
                        if pump is not None:
                            camera.preview_prediction.observe(
                                packet, result["faces"], self._preview_context(camera, packet)
                            )
                        camera.last_frame_monotonic = time.perf_counter()
                        camera.status, camera.error = "running", None
                        decisions = self._record_events(camera, packet.epoch, packet.captured_at)
                    publish_ms = (time.perf_counter() - publish_started) * 1000
                # Queue disk/network work after releasing the shared inference lock.
                # Serialize automatic submissions with configuration changes.
                # Otherwise a retired worker could start moving after its
                # motion guard was detached from recognition.
                with self._lock:
                    tracker = camera.ptz_tracker
                    if tracker is not None and not camera.stop.is_set():
                        camera.ptz_tracking = tracker.update(
                            result["faces"], packet.image.shape,
                            frame_moving=result.get("recognition_paused", False),
                        )
                security_started = time.perf_counter()
                security = {"human_boxes": []}
                try:
                    security = self._facility.process(
                        raw,
                        result["faces"],
                        camera.record.id,
                        camera.record.name,
                        zones=camera.record.restricted_zones,
                        settings=self._settings.facility,
                        timestamp=packet.captured_at,
                        expected_generation=facility_generation,
                        detected_bodies=result["bodies"] if config.body.enabled else None,
                    )
                    camera.security_error = None
                    for finding in security["findings"]:
                        event = {
                            **finding,
                            "id": uuid.uuid4().hex,
                            "time": packet.captured_at,
                            "event_type": finding.get("event_type", finding.get("type")),
                            "camera_id": camera.record.id,
                            "camera_name": camera.record.name,
                            "camera_location": camera.record.location,
                            "session_id": camera.session_id,
                            "epoch": packet.epoch,
                            "track_id": finding.get("track_id", 0),
                            "samples": finding.get("samples", 0),
                            "identity": finding.get("identity"),
                        }
                        with self._lock:
                            if result_policy != self._policy_generation:
                                continue
                            self._events.appendleft(
                                {k: v for k, v in event.items() if k not in {"bbox", "face_bbox"}}
                            )
                        if self._settings.app.supervision.enabled:
                            self._submit_security(
                                camera,
                                [(event, raw, finding.get("bbox"), finding.get("face_bbox"))],
                            )
                except Exception:
                    camera.security_error = (
                        "Human security monitoring failed; "
                        "check camera visibility and CPU resources."
                    )
                samples["security"] = (time.perf_counter() - security_started) * 1000
                if self._settings.app.supervision.enabled:
                    self._submit_security(camera)
                    jobs = []
                    for decision in decisions or ():
                        face = next(
                            f for f in result["faces"] if f["track_id"] == decision["track_id"]
                        )
                        jobs.append(
                            (
                                decision,
                                decision_embeddings.get(decision["track_id"]),
                                raw,
                                {"face": face.get("face_bbox"), "body": face["bbox"]}
                                if face.get("tracking_kind") == "body"
                                else face["bbox"],
                            )
                        )
                    self._submit_decisions(camera, jobs)
                # CPU preview work can overlap the next camera's model inference.
                preview = None
                # Iteration starts are paced; inference completion times jitter.
                # Using completion times can discard nearly every other preview
                # even when processing and preview budgets are both 30 FPS.
                if (pump is None
                        and iteration - last_preview >= 1 / self._settings.runtime.preview_fps):
                    preview, preview_times = _encode_preview(
                        raw,
                        self._settings.runtime.preview_width,
                        self._settings.runtime.jpeg_quality,
                    )
                    if preview is not None:
                        samples.update(preview_times)
                    last_preview = iteration
                preview_publish_started = time.perf_counter()
                with self._lock:
                    # Enrollment/deletion may replace the gallery while JPEG work
                    # is in flight. Never restore a preview from that old gallery.
                    if (
                        preview is not None
                        and not camera.stop.is_set()
                        and camera.pipeline is pipeline
                        and pipeline.gallery is result_gallery
                        and result_policy == self._policy_generation
                    ):
                        camera.jpeg = preview
                        camera.preview_metadata = _overlay_metadata(
                            camera, packet, result, security
                        )
                        camera.preview_frames += 1
                        camera.preview_times.append(time.perf_counter())
                        camera.preview_fps = (
                            (len(camera.preview_times) - 1)
                            / (camera.preview_times[-1] - camera.preview_times[0])
                            if len(camera.preview_times) > 1
                            and camera.preview_times[-1] > camera.preview_times[0]
                            else 0.0
                        )
                    published = time.perf_counter()
                    samples.update(
                        publish=publish_ms + (published - preview_publish_started) * 1000,
                        decode_to_publish=max(0.0, published - packet.decoded_at) * 1000,
                        active_iteration=(published - iteration) * 1000,
                    )
                    camera.record_timings(samples)
                wait_started = time.perf_counter()
                deadline = iteration + (0 if pump else 1 / self._settings.runtime.target_fps)
                requested_ms = max(0.0, deadline - wait_started) * 1000
                _wait_until(camera.stop, deadline)
                waited_ms = (time.perf_counter() - wait_started) * 1000
                with self._lock:
                    camera.record_timings(
                        {"rate_limit_requested": requested_ms, "rate_limit_wait": waited_ms}
                    )
        except CancelledError:
            if not camera.stop.is_set():
                failure = True
                with self._lock:
                    camera.status, camera.error = "error", "Detector batching was cancelled."
        except Exception as exc:
            # Never expose decoder exceptions containing source credentials.
            failure = True
            with self._lock:
                message = (
                    str(exc)
                    if isinstance(exc, RuntimeError)
                    else (
                        "Camera processing failed. "
                        "Check source, model paths and runtime/device settings."
                    )
                )
                camera.error = re.sub(
                    r"(?i)\b(?:rtsps?|https?)://[^\s]+", "[camera source]", message
                )
                camera.status = "error"
        finally:
            if pump is not None:
                pump.close(timeout=self._shutdown_timeout())
            if source is not None:
                try:
                    source.close(timeout=self._shutdown_timeout())
                except Exception:
                    failure = True
                    with self._lock:
                        camera.error = (
                            "The decoder could not close cleanly. Check the capture backend."
                        )
                        camera.status = "error"
            if self._settings.app.supervision.enabled:
                self._submit_decisions(camera)
                self._submit_security(camera)
            with self._lock:
                if camera.ptz_worker:
                    camera.ptz_worker.set_auto_tracking(False)
                self._reset_ptz_tracking(camera)
                if source is not None and source.is_alive:
                    camera.status = "error"
                    camera.error = "The native decoder is still stopping. Wait before restarting."
                elif not failure:
                    camera.status = (
                        "stopped" if camera.stop.is_set() else ("ended" if ended else "stopped")
                    )
                camera.fps = 0.0
                camera.preview_fps = 0.0
                self._facility.forget_camera(camera.record.id)
                if camera.stop.is_set():
                    camera.faces = []

    def _submit_security(self, camera: _Camera, jobs=()) -> None:
        pending = list(camera.pending_security)
        camera.pending_security.clear()
        for event, frame, bbox, face_bbox in [*pending, *jobs]:
            try:
                queued = self._decisions.submit_security(event, frame, bbox, face_bbox)
                if not queued and self._decisions.submission_state(event["id"]) == "queue_full":
                    if len(camera.pending_security) >= camera.pending_security.maxlen:
                        self._decision_error = (
                            "Security retry buffer is full; inspect the incident history."
                        )
                        continue
                    if max(frame.shape[:2]) > 960:
                        scale = 960 / max(frame.shape[:2])
                        frame = cv2.resize(
                            frame,
                            (
                                max(1, round(frame.shape[1] * scale)),
                                max(1, round(frame.shape[0] * scale)),
                            ),
                        )
                        bbox = [v * scale for v in bbox] if bbox is not None else None
                        face_bbox = (
                            [v * scale for v in face_bbox] if face_bbox is not None else None
                        )
                    camera.pending_security.append((event, frame, bbox, face_bbox))
            except Exception:
                self._decision_error = (
                    "A security incident could not be queued; check local storage."
                )

    def _submit_decisions(self, camera: _Camera, jobs=()) -> None:
        """Retry transient queue pressure without rerunning recognition or GPU work."""
        pending = list(camera.pending_submissions)
        camera.pending_submissions.clear()
        for decision, vector, frame, bbox in [*pending, *jobs]:
            try:
                body_box = bbox.get("body") if isinstance(bbox, dict) else None
                face_box = bbox.get("face") if isinstance(bbox, dict) else bbox
                if decision.get("event_type") == "access_denied":
                    accepted = self._decisions.submit_security(
                        decision, frame, body_box if body_box is not None else face_box, face_box
                    )
                elif decision["status"] == "AUTHORIZED":
                    if self._settings.app.sessions.record_mode == "expiry_only":
                        continue
                    if not self._registry.access(
                        decision["identity"], self._settings.facility.active_lab_session
                    )["allowed"]:
                        continue
                    accepted = self._decisions.submit_authorized(decision)
                elif vector is not None:
                    accepted = (
                        self._decisions.submit_unknown(decision, vector, frame, face_box)
                        if body_box is None
                        else self._decisions.submit_unknown(
                            decision, vector, frame, face_box, body_bbox=body_box
                        )
                    )
                else:
                    continue
                if (
                    not accepted
                    and self._decisions.submission_state(decision["id"]) == "queue_full"
                ):
                    if len(camera.pending_submissions) == camera.pending_submissions.maxlen:
                        self._decision_error = (
                            "Decision retry buffer is full; some decisions need manual review."
                        )
                        continue
                    if decision["status"] == "UNAUTHORIZED":
                        # Retain a bounded crop, never an entire pending video frame.
                        if max(frame.shape[:2]) > 960:
                            ratio = 960 / max(frame.shape[:2])
                            bbox = (
                                {
                                    key: [value * ratio for value in box]
                                    if box is not None
                                    else None
                                    for key, box in bbox.items()
                                }
                                if isinstance(bbox, dict)
                                else [value * ratio for value in bbox]
                            )
                            frame = cv2.resize(
                                frame,
                                (
                                    max(1, round(frame.shape[1] * ratio)),
                                    max(1, round(frame.shape[0] * ratio)),
                                ),
                            )
                    else:
                        frame, bbox = None, None
                    camera.pending_submissions.append((decision, vector, frame, bbox))
            except Exception:
                self._decision_error = (
                    "A decision could not be queued; check alert storage and settings."
                )

    def _record_events(self, camera: _Camera, epoch: int, timestamp: str) -> list[dict]:
        decisions = []
        for face in camera.faces:
            identity = face.get("identity")
            status = face.get("status", "AUTHORIZED" if identity else "PENDING")
            # Verification belongs on the live face overlay, not in the record feed.
            if status == "PENDING":
                continue
            key = (epoch, face["track_id"], face.get("track_generation", 0), status, identity)
            if key in camera.seen:
                continue
            camera.seen[key] = None
            while len(camera.seen) > 2000:
                camera.seen.popitem(last=False)
            presence = None
            if (
                self._settings.app.sessions.enabled
                and status == "AUTHORIZED"
                and face.get("access_allowed") is True
                and face.get("event_type", "attendance") == "attendance"
            ):
                presence = self._sessions.claim_entry(identity)
            duplicate_entry = presence is not None and not presence["first_entry"]
            if duplicate_entry and self._settings.app.sessions.record_mode == "expiry_only":
                continue
            event = {
                "id": uuid.uuid4().hex,
                "time": timestamp,
                "camera_id": camera.record.id,
                "camera_name": camera.record.name,
                "camera_location": camera.record.location,
                "event_type": face.get(
                    "event_type", "unknown_review" if status == "UNAUTHORIZED" else "attendance"
                ),
                "profile": face.get("profile"),
                "reason": face.get("access_reason", "unrecognized"),
                "type": {"AUTHORIZED": "authorized", "UNAUTHORIZED": "unauthorized"}.get(
                    status, "pending"
                ),
                "status": status,
                "session_id": camera.session_id,
                "stream_epoch": epoch,
                "epoch": epoch,
                "identity": identity,
                "track_id": face["track_id"],
                "similarity": face.get("similarity"),
                "margin": face.get("margin"),
                "samples": face.get("samples", 0),
                "model_fingerprint": getattr(self._recognizer, "fingerprint", ""),
                "recognition_threshold": self._settings.app.recognition.threshold,
                "unknown_threshold": self._settings.app.recognition.unknown_threshold,
                "required_samples": self._settings.app.recognition.unknown_min_samples
                if status == "UNAUTHORIZED"
                else self._settings.app.recognition.min_samples,
                "message": {
                    "AUTHORIZED": "Identity confirmed",
                    "UNAUTHORIZED": "Access denied"
                    if face.get("event_type") == "access_denied"
                    else "Unrecognized after clean samples; supervisor review needed",
                }.get(status, "Verifying identity"),
            }
            if presence is not None:
                event["id"] = presence["session_id"]
                event["presence_session_id"] = presence["session_id"]
                event["event"] = "ENTERED"
                event["message"] = "Entered"
            if not duplicate_entry:
                self._events.appendleft(event)
            if status in {"AUTHORIZED", "UNAUTHORIZED"}:
                # Daily attendance has its own day/identity constraint. Keep
                # submitting new-track decisions in daily mode so a visit that
                # spans local midnight can receive the next day's attendance,
                # while the activity feed still shows one TTL session entry.
                decisions.append(event.copy())
        return decisions

    def attendance(self, limit: int = 200) -> list[dict]:
        return self._decisions.attendance(limit=limit)

    def alerts(self, limit: int = 200, **filters) -> dict:
        alerts = []
        for row in self._decisions.alerts(limit=limit, **filters):
            alerts.append(
                {
                    **row,
                    "review_status": row.get("status"),
                    "status": row.get("decision_status", "UNAUTHORIZED"),
                    "acknowledged": bool(row.get("acknowledged_at")),
                    "delivery_status": row.get("delivery_state", "not_configured"),
                    "image_available": bool(row.get("has_image")),
                }
            )
        status = self._decisions.status()
        status["webhook_configured"] = status.get("delivery_mode") == "webhook" and status.get(
            "delivery_configured", False
        )
        with self._lock:
            status["pending_camera_submissions"] = sum(
                len(c.pending_submissions) + len(c.pending_security) for c in self._cameras.values()
            )
        if self._decision_error:
            status["last_error"] = self._decision_error
        return {"alerts": alerts, "status": status}

    def alert_image(self, alert_id: str, kind=None) -> bytes | None:
        return self._decisions.image(alert_id, kind)

    def acknowledge_alert(self, alert_id: str) -> bool:
        return self._decisions.acknowledge(alert_id)

    def frame(self, camera_id: str) -> bytes | None:
        with self._lock:
            return self._get_camera(camera_id).jpeg

    def preview_frame(self, camera_id: str):
        with self._lock:
            camera = self._get_camera(camera_id)
            return camera.jpeg, copy.deepcopy(camera.preview_metadata)

    def raw_frame(self, camera_id: str) -> np.ndarray | None:
        with self._lock:
            image = self._get_camera(camera_id).raw
            return image.copy() if image is not None else None

    def people(self) -> list[dict]:
        with self._lock:
            counts = {person["identity"]: person["samples"] for person in self._people}
            return [
                {
                    **person,
                    "samples": counts.get(person["identity"], 0),
                    "enrollment_ready": counts.get(person["identity"], 0) > 0,
                }
                for person in self._registry.list_people()
            ]

    def _policy_changed(self):
        with self._lock:
            self._policy_generation += 1
            self._sessions.invalidate(reason="policy_changed")
            self._facility.reset(clear_cooldowns=False)
            for camera in self._cameras.values():
                self._reset_ptz_tracking(camera)
                camera.jpeg = None
                camera.preview_metadata = None
                camera.faces = []
                camera.seen.clear()
                camera.security_error = None

    def update_person(self, identity: str, profile: PersonUpdate) -> dict:
        with self._process_lock, self._lock:
            result = self._registry.update(identity, profile)
            self._policy_changed()
            return result

    def create_person(self, profile: PersonInput) -> dict:
        with self._process_lock, self._lock:
            identity = profile.student_id
            if self._registry.get(identity) is not None:
                raise ValueError("This student/staff ID is already registered.")
            result = self._registry.upsert(identity, profile)
            self._policy_changed()
            return result

    def classes(self) -> list[dict]:
        return self._registry.classes()

    def set_class_access(self, lab_session: str, enabled: bool) -> list[dict]:
        with self._process_lock, self._lock:
            self._registry.set_class_access(lab_session, enabled)
            self._policy_changed()
            return self.classes()

    def registration_audit(self, limit=200):
        return self._registry.audit(limit)

    def update_facility(self, options: FacilitySettings) -> dict:
        if options.armed and not options.human_detection_enabled:
            raise ValueError("Enable human detection before arming the lab.")
        with self._process_lock, self._lock:
            proposed = self._settings.model_copy(deep=True)
            proposed.facility = options
            self._persist(settings=proposed)
            self._settings = proposed
            self._decisions.configure(
                {
                    **proposed.app.supervision.model_dump(),
                    "security_cooldown_seconds": options.incident_cooldown_seconds,
                }
            )
            self._facility.configure(options)
            self._policy_changed()
            return options.model_dump(mode="json")

    def update_zones(self, camera_id: str, zones: list[CameraZone]) -> dict:
        if len(zones) > 20 or len({zone.id for zone in zones}) != len(zones):
            raise ValueError("Use at most 20 uniquely named zones per camera.")
        with self._process_lock, self._lock:
            camera = self._get_camera(camera_id)
            old = camera.record
            camera.record = CameraRecord.model_validate(
                {
                    **old.model_dump(),
                    "restricted_zones": zones,
                }
            )
            try:
                self._persist()
            except Exception:
                camera.record = old
                raise
            self._policy_changed()
            self._facility.forget_camera(camera_id)
            return self._public_camera(camera)

    def _apply_access(self, faces):
        for face in faces:
            if face.get("status") != "AUTHORIZED" or not face.get("identity"):
                continue
            access = self._registry.access(
                face["identity"], self._settings.facility.active_lab_session
            )
            face["access_allowed"] = access["allowed"]
            face["access_reason"] = access["reason"]
            face["profile"] = access["person"]
            face["display_name"] = (access["person"] or {}).get("name", face["identity"])
            if not access["allowed"]:
                face["status"] = "UNAUTHORIZED"
                face["event_type"] = "access_denied"

    def _replace_gallery(self, gallery: Gallery) -> None:
        gallery.save(self._settings.app.recognition.gallery)
        self._registry.sync_gallery(gallery)
        self._publish_gallery(gallery)

    def _publish_gallery(self, gallery: Gallery) -> None:
        self._gallery_namespace = uuid.uuid4().hex
        self._gallery = gallery
        with self._lock:
            self._people = [
                {"identity": identity, "samples": count}
                for identity, count in gallery.counts().items()
            ]
            self._policy_changed()
            for camera in self._cameras.values():
                if camera.pipeline is not None:
                    camera.pipeline.gallery = gallery
                    camera.pipeline.reset()
                camera.faces = []
                camera.jpeg = None
                camera.seen.clear()

    def enroll(
        self, identity: str, images: list[np.ndarray], profile: PersonInput | None = None,
        *, update_existing: bool = False,
    ) -> dict:
        identity = identity.strip()
        if not identity or len(identity) > 80:
            raise ValueError("Identity must contain 1 to 80 characters.")
        if not images or len(images) > 50:
            raise ValueError("Provide between 1 and 50 enrollment images.")
        if profile is not None and not 3 <= len(images) <= 5:
            raise ValueError("Capture or upload 3 to 5 reference images for registration.")
        with self._process_lock:
            if profile is not None:
                profile = PersonInput.model_validate(profile)
                current = self._registry.get(identity)
                if update_existing:
                    if current is None:
                        raise KeyError("The person is not registered.")
                    if any(
                        current[field] != value for field, value in profile.model_dump().items()
                    ):
                        raise ValueError(
                            "Use Edit details to change this person's profile. "
                            "Add references only updates their face photos."
                        )
                elif current is not None or any(
                    person["student_id"] == profile.student_id
                    for person in self._registry.list_people()
                ):
                    raise RuntimeError(
                        "This student/staff ID is already registered. "
                        "Use a unique ID for a new person, or Add references for that person."
                    )
            self._ensure_models()
            gallery = copy.deepcopy(self._gallery)
            gate = QualityGate.for_enrollment(
                **self._settings.app.quality.model_dump(exclude={"edge_margin_px"})
            )
            accepted, rejections = 0, []
            for index, image in enumerate(images, start=1):
                if (
                    not isinstance(image, np.ndarray)
                    or image.dtype != np.uint8
                    or image.ndim != 3
                    or image.shape[2] != 3
                    or not image.size
                ):
                    rejections.append(f"Image {index}: invalid BGR image.")
                    continue
                detections = [
                    face
                    for face in self._detector.detect(image)
                    if face.score >= self._settings.app.quality.min_detection_score
                ]
                if len(detections) != 1:
                    rejections.append(f"Image {index}: expected exactly one confident face.")
                    continue
                quality = gate.evaluate(image, detections[0])
                if not quality.accepted:
                    rejections.append(f"Image {index}: {', '.join(quality.reasons)}.")
                    continue
                try:
                    gallery.add(identity, self._recognizer.embed(image, detections[0].keypoints))
                except ValueError:
                    rejections.append(f"Image {index}: face alignment or embedding was invalid.")
                    continue
                accepted += 1
            if profile is not None and accepted < 3:
                return {
                    "accepted": 0,
                    "skipped": len(images),
                    "identity": identity,
                    "rejections": [
                        *rejections,
                        "At least 3 clean face images are required; enrollment was not saved.",
                    ],
                    "total_samples": self._gallery.counts().get(identity, 0),
                }
            if profile is not None and gallery.dimension != 512:
                raise ValueError("Registration requires a compatible 512-dimensional face model.")
            if accepted:
                if profile is not None:
                    # Keep the file and SQL master synchronized before publishing.
                    # Metadata/vector validation or a failed SQL commit restores the old file.
                    path = self._settings.app.recognition.gallery
                    gallery.save(path)
                    try:
                        self._registry.record_enrollment(identity, profile, gallery)
                    except Exception:
                        self._gallery.save(path)
                        raise
                    self._publish_gallery(gallery)
                else:
                    self._replace_gallery(gallery)
            return {
                "accepted": accepted,
                "skipped": len(rejections),
                "rejections": rejections,
                "identity": identity,
                "total_samples": gallery.counts().get(identity, 0),
            }

    def delete_person(self, identity: str) -> None:
        with self._process_lock:
            if not any(person["identity"] == identity for person in self._people):
                if self._registry.get(identity) is None:
                    raise KeyError("Person was not found.")
                self._registry.delete(identity)
                self._policy_changed()
                return
            self._ensure_models()
            gallery = copy.deepcopy(self._gallery)
            if identity in gallery.identities:
                gallery.remove(identity)
                self._replace_gallery(gallery)
            elif self._registry.get(identity) is None:
                raise KeyError("Person was not found.")
            self._registry.delete(identity)
            self._policy_changed()
            with self._lock:
                self._events = deque(
                    (event for event in self._events if event["identity"] != identity),
                    maxlen=200,
                )

    def snapshot(self) -> dict:
        import onnxruntime as ort

        available = ort.get_available_providers()
        with self._lock:
            cameras = [self._public_camera(camera) for camera in self._cameras.values()]
            active = [camera for camera in self._cameras.values() if camera.active]
            config = self._inference_config()
            errors = list(self._model_errors)
            if not config.detector.path.is_file():
                errors.append("Detector ONNX weights are missing.")
            if not config.recognition.path.is_file():
                errors.append("Recognition ONNX weights are missing.")
            if config.body.enabled and not config.body.path.is_file():
                errors.append("Body ONNX weights are missing.")
            if config.body_reid.enabled and not config.body_reid.path.is_file():
                errors.append("OSNet ONNX weights are missing.")
            return {
                "cameras": cameras,
                "events": copy.deepcopy(list(self._events)),
                "runtime": {
                    "requested_device": config.device,
                    "configured_device": self._settings.app.device,
                    "device_override": self._device_override,
                    "active_providers": list(self._providers),
                    "models_ready": config.detector.path.is_file()
                    and config.recognition.path.is_file()
                    and (not config.body.enabled or config.body.path.is_file())
                    and (not config.body_reid.enabled or config.body_reid.path.is_file()),
                    "models_loaded": self._detector is not None and self._recognizer is not None,
                    "model_initialization": self._model_initialization_snapshot(),
                    "model_errors": errors,
                    "tracking_mode": "body" if config.body.enabled else "face",
                    "appearance_reid_enabled": config.body_reid.enabled,
                    "batching": {
                        "enabled": self._settings.runtime.batching_enabled,
                        "face": self._face_batcher.stats() if self._face_batcher else None,
                        "body": self._body_batcher.stats() if self._body_batcher else None,
                    },
                    "gpu_available": "CUDAExecutionProvider" in available,
                    "available_providers": available,
                    "enrolled_count": len(self._people),
                },
                "metrics": {
                    "running_cameras": len(active),
                    "registered_cameras": len(cameras),
                    "total_fps": round(sum(camera.fps for camera in active), 2),
                    "avg_pipeline_ms": round(
                        sum(camera.pipeline_ms for camera in active) / len(active), 2
                    )
                    if active
                    else 0.0,
                    "cpu_percent": psutil.cpu_percent(interval=None),
                    "memory_mb": round(self._process.memory_info().rss / 1024**2, 1),
                    "gpu_utilization": None,
                    "gpu_memory_mb": None,
                    "uptime_seconds": round(time.monotonic() - self._started, 1),
                },
                "max_cameras": self.MAX_CAMERAS,
                "occupancy": self._facility.snapshot(),
                "sessions": {
                    **self._sessions.snapshot(),
                    "enabled": config.sessions.enabled,
                    "record_mode": config.sessions.record_mode,
                    "error": self._session_error,
                },
                "facility": {
                    **self._settings.facility.model_dump(mode="json"),
                    "detector": "yolo_onnx" if config.body.enabled else "opencv_hog_cpu",
                    "error": "; ".join(
                        f"{c.record.name}: {c.security_error}"
                        for c in self._cameras.values()
                        if c.security_error
                    )
                    or None,
                },
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.stop_all()
            deadline = time.perf_counter() + 2
            while (
                any(c.pending_submissions or c.pending_security for c in self._cameras.values())
                and time.perf_counter() < deadline
            ):
                for camera in self._cameras.values():
                    self._submit_decisions(camera)
                    self._submit_security(camera)
                time.sleep(0.01)
        finally:
            for camera in self._cameras.values():
                if camera.ptz_worker:
                    camera.ptz_worker.close()
            self._session_stop.set()
            self._session_thread.join(timeout=2)
            try:
                self._sessions.finalize()
                expiry_deadline = time.perf_counter() + 2
                while True:
                    self._drain_session_expiries()
                    if (
                        not self._sessions.pending_expired()
                        or time.perf_counter() >= expiry_deadline
                    ):
                        break
                    time.sleep(0.01)
            finally:
                self._close_batchers()
                self._decisions.close()
                self._sessions.close()
