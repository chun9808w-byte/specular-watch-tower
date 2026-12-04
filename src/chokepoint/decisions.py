"""Local daily attendance, cropped review alerts, and bounded optional delivery.

Unknown-face similarity is a notification cooldown, not proof of identity.
Embeddings remain in a bounded RAM cache. Cropped JPEGs live atomically inside
SQLite, with seven-day/500-incident image retention by default. Face, person
context, and full-frame evidence are encoded by the background local writer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import queue
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "unknown_cooldown_seconds": 600,
    "security_cooldown_seconds": 600,
    "unknown_similarity_threshold": 0.6,
    "max_unknown_cache": 2048,
    "image_retention_days": 7,
    "max_alert_images": 500,
    "delivery_mode": "webhook",
    "webhook_url_env": "CHOKEPOINT_ALERT_WEBHOOK_URL",
    "webhook_token_env": "CHOKEPOINT_ALERT_WEBHOOK_TOKEN",
    "telegram_bot_token_env": "CHOKEPOINT_TELEGRAM_BOT_TOKEN",
    "telegram_chat_id_env": "CHOKEPOINT_TELEGRAM_CHAT_ID",
}
KL = timezone(timedelta(hours=8), "Asia/Kuala_Lumpur")
MAX_IMAGE_BYTES = 256 * 1024
MAX_PERSON_SIDE = 960
MAX_ATTENDANCE_CACHE = 4096
MAX_SESSION_CACHE = 4096


@dataclass
class _Job:
    kind: str
    event: dict
    crop: np.ndarray | None = None
    claim: str | None = None
    image: bytes | None = None
    face_crop: np.ndarray | None = None
    frame_crop: np.ndarray | None = None
    media: dict | None = None
    security_key: tuple | None = None


@dataclass
class _Claim:
    namespace: str
    vector: np.ndarray
    expires: float  # Pending reservations use infinity, until local commit.


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DecisionService:
    """A bounded local writer and an independent durable-outbox sender.

    ``True`` means queued, not committed/delivered. Queue overflow and failures
    are visible in status(). close()/flush() return False if their timeout expires.
    Delivery waits for configure(). crops_dir is reserved for compatibility;
    private images are SQLite BLOBs.
    """

    def __init__(self, db_path: Path, crops_dir: Path):
        self._path = Path(db_path).resolve()
        self._crops_dir = Path(crops_dir).resolve()
        self._lock, self._db_lock = threading.RLock(), threading.RLock()
        self._queue: queue.Queue[_Job] = queue.Queue(maxsize=64)
        self._closing = threading.Event()
        self._configured = threading.Event()
        self._delivery_wakeup = threading.Event()
        self._delivery_active = False
        self._delivery_pending = 0
        self._closed = False
        self._options = dict(DEFAULTS)
        self._configuration_generation = 0
        self._clock = time.monotonic
        self._claims: OrderedDict[str, _Claim] = OrderedDict()
        # Queue64 + one local writer bound these reservations independently
        # of the configured completed-cooldown cache limit.
        self._reservations: dict[str, _Claim] = {}
        self._security_done: OrderedDict[tuple, float] = OrderedDict()
        self._security_pending: set[tuple] = set()
        self._attendance_done: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._attendance_pending: set[tuple[str, str]] = set()
        self._session_done: OrderedDict[str, None] = OrderedDict()
        self._session_pending: set[str] = set()
        self._pending: set[str] = set()
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._submissions: OrderedDict[str, str] = OrderedDict()
        self._next_retention = time.monotonic() + 3600
        self._stats = dict(
            queued=0,
            suppressed=0,
            queue_full=0,
            local_errors=0,
            delivery_errors=0,
            written_alerts=0,
            written_attendance=0,
            written_sessions=0,
            sessions_suppressed=0,
            duplicates=0,
            cache_evictions=0,
            local_retries=0,
            attendance_suppressed=0,
            attendance_db_checks=0,
        )
        self._last_error: str | None = None
        self._initialize()
        self._delivery_pending = self._read(
            "SELECT COUNT(*) AS count FROM alerts WHERE delivery_state='queued'"
        )[0]["count"]
        self._thread = threading.Thread(target=self._worker, name="local-decisions", daemon=True)
        self._delivery_thread = threading.Thread(
            target=self._delivery_worker, name="local-alert-delivery", daemon=True
        )
        self._thread.start()
        self._delivery_thread.start()

    def _connect(self):
        connection = sqlite3.connect(self._path, timeout=2)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self):
        connection = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("Unsupported decision database version")
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute("""CREATE TABLE IF NOT EXISTS attendance (
                    id TEXT NOT NULL, day TEXT NOT NULL, identity TEXT NOT NULL,
                    metadata TEXT NOT NULL, PRIMARY KEY(id,day), UNIQUE(day,identity))""")
                connection.execute("""CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, metadata TEXT NOT NULL,
                    image BLOB, status TEXT NOT NULL DEFAULT 'open', acknowledged_at TEXT,
                    delivery_state TEXT NOT NULL, delivery_attempts INTEGER NOT NULL DEFAULT 0,
                    delivery_error TEXT)""")
                connection.execute("SELECT id,day,identity,metadata FROM attendance LIMIT 0")
                connection.execute("SELECT metadata,delivery_state,image FROM alerts LIMIT 0")
                connection.execute("""CREATE TABLE IF NOT EXISTS presence_sessions (
                    session_id TEXT PRIMARY KEY, identity TEXT NOT NULL,
                    first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
                    expired_at TEXT NOT NULL, end_reason TEXT NOT NULL,
                    metadata TEXT NOT NULL)""")
                connection.execute("""CREATE INDEX IF NOT EXISTS presence_sessions_expired_idx
                    ON presence_sessions(expired_at)""")
                connection.execute("""CREATE INDEX IF NOT EXISTS presence_sessions_identity_idx
                    ON presence_sessions(identity)""")
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(alerts)")}
                for name in ("face_image", "frame_image"):
                    if name not in columns:
                        connection.execute(f"ALTER TABLE alerts ADD COLUMN {name} BLOB")
                connection.execute("PRAGMA user_version=1")
                self._retention(connection)
        except Exception as exc:
            raise RuntimeError(
                "Cannot initialize local decision storage; existing data was preserved."
            ) from exc
        finally:
            if connection is not None:
                connection.close()

    def configure(self, options: dict):
        if not isinstance(options, dict):
            raise ValueError("Decision options must be a mapping.")
        with self._lock:
            merged = {
                **self._options,
                **{key: value for key, value in options.items() if key in DEFAULTS},
            }
            if not isinstance(merged["enabled"], bool):
                raise ValueError("Decision enabled must be a boolean.")
            for key in (
                "unknown_cooldown_seconds",
                "security_cooldown_seconds",
                "image_retention_days",
            ):
                if (
                    not isinstance(merged[key], (int, float))
                    or not math.isfinite(merged[key])
                    or merged[key] <= 0
                ):
                    raise ValueError(f"{key} must be finite and positive.")
            threshold = merged["unknown_similarity_threshold"]
            if (
                not isinstance(threshold, (int, float))
                or not math.isfinite(threshold)
                or not -1 <= threshold <= 1
            ):
                raise ValueError("Unknown similarity threshold must be between -1 and 1.")
            for key, maximum in (("max_unknown_cache", 8192), ("max_alert_images", 5000)):
                value = merged[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 1 <= value <= maximum
                ):
                    raise ValueError(f"{key} must be between 1 and {maximum}.")
            if merged["delivery_mode"] not in {"dashboard", "webhook", "telegram"}:
                raise ValueError("Delivery mode must be dashboard, webhook, or telegram.")
            for key in (
                "webhook_url_env",
                "webhook_token_env",
                "telegram_bot_token_env",
                "telegram_chat_id_env",
            ):
                value = merged[key]
                if (
                    not isinstance(value, str)
                    or not value
                    or len(value) > 128
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
                ):
                    raise ValueError("Webhook configuration must use environment variable names.")
            retention_changed = any(
                merged[key] != self._options[key]
                for key in ("image_retention_days", "max_alert_images")
            )
            self._options = merged
            self._configuration_generation += 1
            self._expire()
            while len(self._claims) > merged["max_unknown_cache"]:
                self._claims.popitem(last=False)
                self._stats["cache_evictions"] += 1
        if retention_changed:
            self._prune_images()
        self._configured.set()
        self._delivery_wakeup.set()

    @staticmethod
    def _event(event, kind):
        if not isinstance(event, dict):
            raise ValueError("A decision event must be a mapping.")
        try:
            instant = datetime.fromisoformat(event.get("time", event.get("occurred_at")))
            if instant.utcoffset() is None:
                raise ValueError("Naive time")
        except (ValueError, TypeError, AttributeError):
            raise ValueError("Decision time must be a timezone-aware ISO timestamp.") from None
        result = {}
        for key in ("camera_id", "camera_name", "session_id", "model_fingerprint"):
            value = event.get(key, "")
            if not isinstance(value, str) or len(value) > 1024:
                raise ValueError("Decision identifiers must be bounded strings.")
            result[key] = value
        for key in ("track_id", "epoch", "samples"):
            value = event.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError("Decision counters must be nonnegative integers.")
            result[key] = int(value)
        score = event.get("similarity", event.get("score"))
        if score is not None and (
            not isinstance(score, (int, float, np.number))
            or not math.isfinite(score)
            or not -1 <= score <= 1
        ):
            raise ValueError("Decision similarity must be a finite cosine score or None.")
        result.update(
            time=instant.astimezone(UTC).isoformat(),
            similarity=float(score) if score is not None else None,
            identity=event.get("identity"),
            status=str(event.get("status", kind)),
            attendance_day=instant.astimezone(KL).date().isoformat(),
            attendance_timezone="Asia/Kuala_Lumpur",
        )
        if result["identity"] is not None and (
            not isinstance(result["identity"], str)
            or not result["identity"].strip()
            or len(result["identity"]) > 160
        ):
            raise ValueError("Identity must be a nonempty bounded string or None.")
        if result["identity"] is not None:
            result["identity"] = result["identity"].strip()
        for key in ("event_type", "zone_id", "zone_name", "reason", "camera_location"):
            value = event.get(key)
            if value is not None:
                if not isinstance(value, str) or len(value) > 512:
                    raise ValueError("Incident context must contain bounded strings.")
                result[key] = value
        profile = event.get("profile")
        if isinstance(profile, dict):
            result["profile"] = {
                key: profile[key]
                for key in ("student_id", "name", "role", "lab_session")
                if isinstance(profile.get(key), str) and len(profile[key]) <= 160
            }
        if event.get("image_kind") in {"face", "person_context"}:
            result["image_kind"] = event["image_kind"]
        # Only scalar threshold context is allowed. Arrays/embeddings/frame data
        # and arbitrary producer fields never enter the database or webhook.
        for key in (
            "recognition_threshold",
            "recognition_margin",
            "unknown_threshold",
            "threshold",
            "margin",
            "required_samples",
        ):
            value = event.get(key)
            if isinstance(value, (int, float, np.number)) and math.isfinite(value):
                result[key] = float(value)
        decision_id = event.get("decision_id", event.get("id"))
        if decision_id is None:
            payload = [
                kind,
                result["camera_id"],
                result["session_id"],
                result["epoch"],
                result["track_id"],
                result["identity"],
            ]
            if kind == "security":
                payload.extend((result.get("event_type"), result.get("zone_id"), result["time"]))
            decision_id = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        if not isinstance(decision_id, str) or not decision_id or len(decision_id) > 200:
            raise ValueError("Decision ID must be a nonempty bounded string.")
        result["id"] = decision_id
        return result

    @staticmethod
    def _unit(value):
        vector = np.asarray(value, np.float32)
        if vector.ndim != 1 or not 1 <= vector.size <= 4096 or not np.isfinite(vector).all():
            raise ValueError("Unknown cooldown requires a finite embedding vector.")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 1e-8:
            raise ValueError("Unknown embedding must have nonzero finite length.")
        return vector / norm

    @staticmethod
    def _crop(frame, bbox):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("Alert frame must be a uint8 BGR image.")
        box = np.asarray(bbox, np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Alert face box must contain four finite coordinates.")
        h, w = frame.shape[:2]
        x1, y1 = np.clip(np.floor(box[:2]), [0, 0], [w, h]).astype(int)
        x2, y2 = np.clip(np.ceil(box[2:]), [0, 0], [w, h]).astype(int)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Alert face box has no visible image area.")
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _person_crop(frame, bbox):
        """Visible full-height context centered on the face; no body is inferred."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or (frame.ndim != 3 or frame.shape[2] != 3 or not frame.size)
        ):
            raise ValueError("Alert frame must be a nonempty uint8 BGR image.")
        box = np.asarray(bbox, np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Alert face box must contain four finite coordinates.")
        h, w = frame.shape[:2]
        x1, y1 = np.clip(np.floor(box[:2]), [0, 0], [w, h]).astype(int)
        x2, y2 = np.clip(np.ceil(box[2:]), [0, 0], [w, h]).astype(int)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Alert face box has no visible image area.")
        width = min(w, max(math.ceil(h * 9 / 16), (x2 - x1) * 3))
        left = min(max(0, math.floor((x1 + x2) / 2 - width / 2)), w - width)
        crop = frame[:, left : left + width]
        if max(crop.shape[:2]) > MAX_PERSON_SIDE:
            ratio = MAX_PERSON_SIDE / max(crop.shape[:2])
            return cv2.resize(
                crop,
                (max(1, round(width * ratio)), max(1, round(h * ratio))),
                interpolation=cv2.INTER_AREA,
            )
        return crop.copy()

    def _expire(self):
        now = self._clock()
        self._claims = OrderedDict(
            (key, value) for key, value in self._claims.items() if value.expires > now
        )
        self._security_done = OrderedDict(
            (key, expiry) for key, expiry in self._security_done.items() if expiry > now
        )

    @staticmethod
    def _bounded_frame(frame):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or not frame.size
        ):
            raise ValueError("Incident frame must be a nonempty uint8 BGR image.")
        h, w = frame.shape[:2]
        if max(h, w) > MAX_PERSON_SIDE:
            ratio = MAX_PERSON_SIDE / max(h, w)
            return cv2.resize(
                frame,
                (max(1, round(w * ratio)), max(1, round(h * ratio))),
                interpolation=cv2.INTER_AREA,
            )
        return frame.copy()

    def _submission(self, event_id, state):
        self._submissions[event_id] = state
        self._submissions.move_to_end(event_id)
        while len(self._submissions) > 4096:
            self._submissions.popitem(last=False)

    def submission_state(self, event_id):
        """Per-event enqueue outcome, so callers can retry queue_full safely."""
        with self._lock:
            return self._submissions.get(event_id)

    def submit_unknown(
        self, event: dict, embedding: np.ndarray, frame: np.ndarray, bbox, *, body_bbox=None
    ) -> bool:
        data = self._event(event, "UNAUTHORIZED")
        data["identity"] = None
        data["image_kind"] = "person_context"
        vector = self._unit(embedding)
        crop = (
            self._bounded_frame(self._crop(frame, body_bbox))
            if body_bbox is not None
            else self._person_crop(frame, bbox)
        )
        namespace = str(event.get("namespace", data["model_fingerprint"]))
        if not namespace or len(namespace) > 2048:
            raise ValueError("Unknown alerts require a model fingerprint/namespace.")
        with self._lock:
            if self._closed or not self._options["enabled"]:
                self._submission(data["id"], "closed" if self._closed else "disabled")
                return False
            self._expire()
            if data["id"] in self._pending or data["id"] in self._seen:
                self._stats["suppressed"] += 1
                self._submission(data["id"], "suppressed")
                return False
            for claim in chain(self._claims.values(), self._reservations.values()):
                if (
                    claim.namespace == namespace
                    and claim.vector.shape == vector.shape
                    and float(claim.vector @ vector)
                    >= self._options["unknown_similarity_threshold"]
                ):
                    claim.vector = self._unit(0.75 * claim.vector + 0.25 * vector)
                    self._stats["suppressed"] += 1
                    self._submission(data["id"], "suppressed")
                    return False
            try:
                self._queue.put_nowait(
                    _Job(
                        "unknown",
                        data,
                        crop,
                        data["id"],
                        face_crop=self._bounded_frame(self._crop(frame, bbox)),
                        frame_crop=self._bounded_frame(frame),
                    )
                )
            except queue.Full:
                self._stats["queue_full"] += 1
                self._submission(data["id"], "queue_full")
                return False
            self._pending.add(data["id"])
            self._reservations[data["id"]] = _Claim(namespace, vector, math.inf)
            self._stats["queued"] += 1
            self._submission(data["id"], "queued")
            return True

    def submit_security(self, event: dict, frame: np.ndarray, bbox=None, face_bbox=None) -> bool:
        """Queue a human/zone/access incident without implying face identification.

        Identical camera/zone/type/identity incidents share a bounded cooldown.
        Cooldown begins after local commit, and failed writes release the claim.
        """
        data = self._event(event, "security")
        if data.get("event_type") not in {
            "after_hours_intrusion",
            "restricted_zone",
            "access_denied",
        }:
            raise ValueError("Unsupported security incident type.")
        data["status"] = "UNAUTHORIZED" if event.get("status") == "UNAUTHORIZED" else "UNIDENTIFIED"
        data["image_kind"] = "person_context"
        key = (data["event_type"], data["camera_id"], data.get("zone_id", ""), data["identity"])
        with self._lock:
            if self._closed or not self._options["enabled"]:
                self._submission(data["id"], "closed" if self._closed else "disabled")
                return False
            self._expire()
            if (
                data["id"] in self._pending
                or data["id"] in self._seen
                or key in self._security_pending
                or key in self._security_done
            ):
                self._stats["suppressed"] += 1
                self._submission(data["id"], "suppressed")
                return False
            full = self._bounded_frame(frame)
            context_box = face_bbox if face_bbox is not None else bbox
            crop = self._person_crop(frame, context_box) if context_box is not None else full
            face = (
                self._bounded_frame(self._crop(frame, face_bbox)) if face_bbox is not None else None
            )
            try:
                self._queue.put_nowait(
                    _Job("security", data, crop, face_crop=face, frame_crop=full, security_key=key)
                )
            except queue.Full:
                self._stats["queue_full"] += 1
                self._submission(data["id"], "queue_full")
                return False
            self._security_pending.add(key)
            self._pending.add(data["id"])
            self._stats["queued"] += 1
            self._submission(data["id"], "queued")
            return True

    def submit_authorized(self, event: dict) -> bool:
        data = self._event(event, "AUTHORIZED")
        if data["identity"] is None:
            raise ValueError("Authorized attendance requires an identity.")
        with self._lock:
            if self._closed or not self._options["enabled"]:
                self._submission(data["id"], "closed" if self._closed else "disabled")
                return False
            key = self._attendance_key(data)
            if key in self._attendance_pending or key in self._attendance_done:
                self._stats["attendance_suppressed"] += 1
                self._submission(data["id"], "suppressed")
                if key in self._attendance_done:
                    self._attendance_done.move_to_end(key)
                return False
            try:
                self._queue.put_nowait(_Job("authorized", data))
            except queue.Full:
                self._stats["queue_full"] += 1
                self._submission(data["id"], "queue_full")
                return False
            self._attendance_pending.add(key)
            self._stats["queued"] += 1
            self._submission(data["id"], "queued")
            return True

    @staticmethod
    def _session_event(event: dict) -> dict:
        """Whitelist an already-expired RAM session; never accept face vectors.

        The producer owns the monotonic TTL decision. Wall timestamps describe
        observations and expiry, not a measured physical exit from the room.
        """
        if not isinstance(event, dict):
            raise ValueError("An expired session must be a mapping.")
        session_id = event.get("session_id")
        identity = event.get("identity")
        for value, label in ((session_id, "Session ID"), (identity, "Identity")):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 200
                or any(ord(char) < 32 or ord(char) == 127 for char in value)
            ):
                raise ValueError(f"{label} must be a nonempty bounded string.")
        instants = {}
        for key in ("first_seen", "last_seen", "expired_at"):
            try:
                instant = datetime.fromisoformat(event[key])
                if instant.utcoffset() is None:
                    raise ValueError
                instants[key] = instant.astimezone(UTC)
            except (KeyError, ValueError, TypeError):
                raise ValueError("Session timestamps must be timezone-aware ISO values.") from None
        if not instants["first_seen"] <= instants["last_seen"] <= instants["expired_at"]:
            raise ValueError("Session timestamps must follow first_seen, last_seen, expired_at.")
        reason = event.get("end_reason", "ttl_expired")
        if reason not in {"ttl_expired", "shutdown"}:
            raise ValueError("A session summary records expiry or shutdown, not a physical exit.")
        data = {
            "id": session_id.strip(),
            "session_id": session_id.strip(),
            "identity": identity.strip(),
            **{key: instant.isoformat() for key, instant in instants.items()},
            "end_reason": reason,
            "exit_time": instants["last_seen"].isoformat(),
            "duration_seconds": (instants["last_seen"] - instants["first_seen"]).total_seconds(),
            "event_type": "session_expired",
            "physical_exit_confirmed": False,
            "day": instants["expired_at"].astimezone(KL).date().isoformat(),
            "timezone": "Asia/Kuala_Lumpur",
        }
        profile = event.get("profile")
        if isinstance(profile, dict):
            data["profile"] = {
                key: profile[key]
                for key in ("student_id", "name", "role", "lab_session")
                if isinstance(profile.get(key), str)
                and len(profile[key]) <= 160
                and not any(ord(char) < 32 or ord(char) == 127 for char in profile[key])
            }
        return data

    def submit_session_expired(self, event: dict) -> bool:
        """Enqueue a completed session without SQL, media work, or network I/O."""
        data = self._session_event(event)
        key = data["session_id"]
        with self._lock:
            if self._closed or not self._options["enabled"]:
                self._submission(key, "closed" if self._closed else "disabled")
                return False
            if key in self._session_pending or key in self._session_done:
                self._stats["sessions_suppressed"] += 1
                self._submission(key, "saved" if key in self._session_done else "queued")
                return False
            try:
                self._queue.put_nowait(_Job("session_expired", data))
            except queue.Full:
                self._stats["queue_full"] += 1
                self._submission(key, "queue_full")
                return False
            self._session_pending.add(key)
            self._pending.add(key)
            self._stats["queued"] += 1
            self._submission(key, "queued")
            return True

    @staticmethod
    def _attendance_key(data):
        return data["attendance_day"], data["identity"]

    def _attendance_exists(self, data):
        # First-key checks happen only on the background writer, never on the
        # camera submission path. SQLite's UNIQUE(day,identity) supplies its index.
        with self._lock:
            self._stats["attendance_db_checks"] += 1
        return bool(
            self._read(
                "SELECT 1 AS present FROM attendance WHERE day=? AND identity=? LIMIT 1",
                self._attendance_key(data),
            )
        )

    def _remember_attendance(self, data):
        key = self._attendance_key(data)
        self._attendance_done[key] = None
        self._attendance_done.move_to_end(key)
        while len(self._attendance_done) > MAX_ATTENDANCE_CACHE:
            self._attendance_done.popitem(last=False)

    @staticmethod
    def _encode(crop):
        h, w = crop.shape[:2]
        if max(h, w) > MAX_PERSON_SIDE:
            ratio = MAX_PERSON_SIDE / max(h, w)
            crop = cv2.resize(
                crop,
                (max(1, round(w * ratio)), max(1, round(h * ratio))),
                interpolation=cv2.INTER_AREA,
            )
        for _ in range(4):
            for quality in (80, 60, 40):
                ok, image = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok and image.nbytes <= MAX_IMAGE_BYTES:
                    return image.tobytes()
            h, w = crop.shape[:2]
            crop = cv2.resize(
                crop, (max(1, round(w * 0.8)), max(1, round(h * 0.8))), interpolation=cv2.INTER_AREA
            )
        raise RuntimeError("Could not encode a bounded review crop.")

    def _retention(self, connection):
        with self._lock:
            days, count = self._options["image_retention_days"], self._options["max_alert_images"]
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        has_media = "(image IS NOT NULL OR face_image IS NOT NULL OR frame_image IS NOT NULL)"
        if connection.execute(
            f"SELECT 1 FROM alerts WHERE {has_media} AND occurred_at<? LIMIT 1", (cutoff,)
        ).fetchone():
            connection.execute(
                "UPDATE alerts SET image=NULL,face_image=NULL,frame_image=NULL "
                f"WHERE {has_media} AND occurred_at<?",
                (cutoff,),
            )
        if connection.execute(
            f"SELECT 1 FROM alerts WHERE {has_media} LIMIT 1 OFFSET ?", (count,)
        ).fetchone():
            connection.execute(
                f"""UPDATE alerts SET image=NULL,face_image=NULL,frame_image=NULL
                WHERE {has_media} AND id IN
                (SELECT id FROM alerts WHERE {has_media}
                 ORDER BY rowid DESC LIMIT -1 OFFSET ?)""",
                (count,),
            )

    def _prune_images(self):
        with self._db_lock:
            connection = self._connect()
            try:
                with connection:
                    self._retention(connection)
                self._next_retention = time.monotonic() + 3600
            finally:
                connection.close()

    def _save(self, job, image=None):
        data = job.event
        with self._db_lock:
            connection = self._connect()
            try:
                with connection:
                    if job.kind == "session_expired":
                        cursor = connection.execute(
                            """INSERT INTO presence_sessions
                            (session_id,identity,first_seen,last_seen,expired_at,end_reason,metadata)
                            VALUES (?,?,?,?,?,?,?) ON CONFLICT(session_id) DO NOTHING""",
                            (
                                data["session_id"],
                                data["identity"],
                                data["first_seen"],
                                data["last_seen"],
                                data["expired_at"],
                                data["end_reason"],
                                json.dumps(data, allow_nan=False, ensure_ascii=False),
                            ),
                        )
                    elif job.kind == "authorized":
                        cursor = connection.execute(
                            "INSERT INTO attendance VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                            (
                                data["id"],
                                data["attendance_day"],
                                data["identity"],
                                json.dumps(data, allow_nan=False),
                            ),
                        )
                    else:
                        cursor = connection.execute(
                            """INSERT INTO alerts
                            (id,occurred_at,metadata,image,face_image,frame_image,delivery_state)
                            VALUES (?,?,?,?,?,?,'queued')
                            ON CONFLICT(id) DO NOTHING""",
                            (
                                data["id"],
                                data["time"],
                                json.dumps(data, allow_nan=False),
                                image,
                                (job.media or {}).get("face"),
                                (job.media or {}).get("frame"),
                            ),
                        )
                        if cursor.rowcount == 1 and image is not None:
                            self._retention(connection)
                inserted = cursor.rowcount == 1
                if inserted and job.kind not in {"authorized", "session_expired"}:
                    with self._lock:
                        self._delivery_pending += 1
                return inserted
            finally:
                connection.close()

    @staticmethod
    def _endpoint_valid(url):
        try:
            parts = urlsplit(url)
            return bool(
                parts.hostname
                and not parts.username
                and not parts.password
                and (
                    parts.scheme == "https"
                    or parts.scheme == "http"
                    and parts.hostname in {"localhost", "127.0.0.1", "::1"}
                )
                and (parts.port is None or 1 <= parts.port <= 65535)
            )
        except ValueError:
            return False

    def _delivery_update(self, alert_id, state, attempts, error=None):
        with self._db_lock:
            connection = self._connect()
            try:
                with connection:
                    previous = connection.execute(
                        "SELECT delivery_state FROM alerts WHERE id=?", (alert_id,)
                    ).fetchone()
                    connection.execute(
                        "UPDATE alerts SET delivery_state=?,delivery_attempts=?,delivery_error=? "
                        "WHERE id=?",
                        (state, attempts, error, alert_id),
                    )
                if (
                    previous is not None
                    and previous["delivery_state"] == "queued"
                    and state != "queued"
                ):
                    with self._lock:
                        self._delivery_pending = max(0, self._delivery_pending - 1)
            finally:
                connection.close()

    @staticmethod
    def _post(url, token, payload):
        headers = {"Content-Type": "application/json", "User-Agent": "Chokepoint-Local-Alerts/1"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = Request(
            url, data=json.dumps(payload, allow_nan=False).encode(), headers=headers, method="POST"
        )
        with build_opener(_NoRedirect).open(request, timeout=3) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError("Webhook rejected delivery")
            response.read(4096)

    @staticmethod
    def _telegram_valid(token, chat_id):
        return bool(
            re.fullmatch(r"[0-9]{1,20}:[A-Za-z0-9_-]{10,200}", token)
            and re.fullmatch(r"(?:-?[0-9]{1,25}|@[A-Za-z][A-Za-z0-9_]{4,63})", chat_id)
        )

    @staticmethod
    def _send_telegram(token, chat_id, data, images):
        """Upload media directly to Telegram using its official multipart API.

        The token never enters the stored payload, status, or exception text.
        HTTP 200 with a JSON ok:false is a delivery failure, too.
        """
        if not DecisionService._telegram_valid(token, chat_id):
            raise ValueError("Telegram destination configuration is invalid.")
        label = {
            "after_hours_intrusion": "After-hours human detection",
            "restricted_zone": "Restricted-zone breach",
            "access_denied": "Lab access denied",
        }.get(data.get("event_type"), "Unrecognized face")
        caption = (
            f"{label} — supervisor review required\n"
            f"Time: {data['time']}\n"
            f"Camera: {str(data.get('camera_name', ''))[:120]}\n"
            f"Location: {str(data.get('camera_location', ''))[:120]}\n"
            f"Zone: {str(data.get('zone_name', ''))[:80]}\n"
            f"Reason: {str(data.get('reason', ''))[:160]}\n"
            f"Alert ID: {data['id']}"
        )[:1024]
        photos = [(name, image) for name, image in images.items() if image is not None][:3]
        fields = {"chat_id": chat_id, "protect_content": "true"}
        if len(photos) >= 2:
            method = "sendMediaGroup"
            media = [{"type": "photo", "media": f"attach://{name}"} for name, _ in photos]
            media[0]["caption"] = caption
            fields["media"] = json.dumps(media, ensure_ascii=False)
        elif photos:
            method = "sendPhoto"
            fields.update(photo=f"attach://{photos[0][0]}", caption=caption)
        else:
            method = "sendMessage"
            fields["text"] = caption
        boundary = "chokepoint_" + uuid.uuid4().hex
        parts = []
        for name, value in fields.items():
            parts.append(
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n'
                    f"\r\n{value}\r\n"
                ).encode()
            )
        for name, image in photos:
            parts.append(
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                    f'filename="{name}.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
                ).encode()
                + image
                + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode())
        request = Request(
            f"https://api.telegram.org/bot{token}/{method}",
            data=b"".join(parts),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "Chokepoint-Local-Alerts/1",
            },
            method="POST",
        )
        with build_opener(_NoRedirect).open(request, timeout=3) as response:
            raw = response.read(65537)
            if not 200 <= response.status < 300 or len(raw) > 65536:
                raise RuntimeError("Telegram rejected delivery.")
            result = json.loads(raw)
            if not isinstance(result, dict) or result.get("ok") is not True:
                raise RuntimeError("Telegram rejected delivery.")

    def _deliver(self, data, image):
        payload = {
            **{key: value for key, value in data.items() if not key.startswith("_")},
            "alert_id": data["id"],
            "type": data.get("event_type", "unknown_review"),
            "review_label": "Security incident — human review required"
            if data.get("event_type")
            else "Unrecognized face — human review required",
            "identity_verified": False,
        }
        images = dict(data.get("_image_blobs", {}))
        if image is not None:
            images[data.get("image_kind", "face")] = image
        if image is not None:
            payload.update(
                image_content_type="image/jpeg",
                image_base64=base64.b64encode(image).decode("ascii"),
            )
        payload["images"] = {
            name: {"content_type": "image/jpeg", "base64": base64.b64encode(blob).decode("ascii")}
            for name, blob in images.items()
        }
        attempts = min(3, max(0, int(data.get("_prior_delivery_attempts", 0))))
        # Re-read the configuration generation, mode, environment names and
        # values on EVERY attempt. An in-flight request cannot be recalled,
        # but later retries must obey a newly selected dashboard-only mode.
        while True:
            with self._lock:
                options = dict(self._options)
                generation = self._configuration_generation
            if self._closing.is_set() or not options["enabled"]:
                return  # Keep the durable queued row for restart/re-enable.
            if options["delivery_mode"] == "dashboard":
                self._delivery_update(data["id"], "dashboard_only", attempts)
                return
            # Retention applies to outbound uploads as well as dashboard reads,
            # including a shorter retention setting selected between retries.
            if data.get("_delivery_image_time", data["time"]) < self._image_cutoff():
                images = {}
                payload.pop("image_content_type", None)
                payload.pop("image_base64", None)
                payload["images"] = {}
            telegram = options["delivery_mode"] == "telegram"
            if telegram:
                token = os.environ.get(options["telegram_bot_token_env"], "")
                destination = os.environ.get(options["telegram_chat_id_env"], "")
                configured = bool(token and destination)
                valid = self._telegram_valid(token, destination)
            else:
                destination = os.environ.get(options["webhook_url_env"], "")
                token = os.environ.get(options["webhook_token_env"], "")
                configured = bool(destination)
                valid = self._endpoint_valid(destination)
            if not configured:
                self._delivery_update(data["id"], "not_configured", attempts)
                return
            if not valid:
                error = (
                    "Telegram destination configuration is invalid."
                    if telegram
                    else "Webhook endpoint configuration is invalid."
                )
                self._delivery_update(data["id"], "failed", attempts, error)
                with self._lock:
                    self._stats["delivery_errors"] += 1
                    self._last_error = error
                return
            if attempts >= 3:
                break
            attempts += 1
            self._delivery_update(data["id"], "queued", attempts)
            with self._lock:
                changed = generation != self._configuration_generation
            if changed:
                # No request was sent; do not consume its attempt budget.
                attempts -= 1
                self._delivery_update(data["id"], "queued", attempts)
                continue
            try:
                if telegram:
                    self._send_telegram(token, destination, data, images)
                else:
                    self._post(destination, token, payload)
                self._delivery_update(data["id"], "sent", attempts)
                return
            except Exception:
                self._delivery_update(data["id"], "queued", attempts)
                if attempts < 3 and self._closing.wait(0.1 * attempts):
                    return
        service_name = "Telegram" if options["delivery_mode"] == "telegram" else "Webhook"
        error = f"{service_name} delivery did not complete; the local alert is preserved."
        self._delivery_update(data["id"], "failed", attempts, error)
        with self._lock:
            self._stats["delivery_errors"] += 1
            self._last_error = error

    def _delivery_worker(self):
        """HTTP never runs on the local attendance/crop writer."""
        while not self._closing.is_set():
            if not self._configured.wait(timeout=0.1):
                continue
            with self._lock:
                enabled = self._options["enabled"]
            if not enabled:
                self._delivery_wakeup.wait(timeout=0.2)
                self._delivery_wakeup.clear()
                continue
            try:
                rows = self._read(
                    "SELECT metadata,image,face_image,frame_image,delivery_attempts,occurred_at "
                    "FROM alerts "
                    "WHERE delivery_state='queued' ORDER BY rowid LIMIT 1"
                )
                if not rows:
                    self._delivery_wakeup.wait(timeout=0.2)
                    self._delivery_wakeup.clear()
                    continue
                data = json.loads(rows[0]["metadata"])
                data["_prior_delivery_attempts"] = rows[0]["delivery_attempts"]
                data["_delivery_image_time"] = rows[0]["occurred_at"]
                data["_image_blobs"] = {
                    key: rows[0][column]
                    for key, column in (("face", "face_image"), ("frame", "frame_image"))
                    if rows[0][column] is not None
                }
                with self._lock:
                    self._delivery_active = True
                self._deliver(data, rows[0]["image"])
            except Exception:
                with self._lock:
                    self._stats["delivery_errors"] += 1
                    self._last_error = (
                        "Alert delivery state could not be updated; local alerts are preserved."
                    )
                self._closing.wait(0.2)
            finally:
                with self._lock:
                    self._delivery_active = False

    def _worker(self):
        while True:
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._closing.is_set():
                    return
                if time.monotonic() >= self._next_retention:
                    try:
                        self._prune_images()
                    except sqlite3.Error:
                        with self._lock:
                            self._stats["local_errors"] += 1
                            self._last_error = "Stored alert image retention could not be updated."
                    self._next_retention = time.monotonic() + 3600
                continue
            inserted = False
            try:
                is_alert = job.kind not in {"authorized", "session_expired"}
                image = self._encode(job.crop) if is_alert else None
                if is_alert:
                    job.media = {}
                    for kind, crop in (("face", job.face_crop), ("frame", job.frame_crop)):
                        if crop is not None:
                            job.media[kind] = self._encode(crop)
                inserted = self._save_with_retry(job, image)
                with self._lock:
                    reservation = self._reservations.pop(job.claim, None)
                    if job.kind == "authorized":
                        self._remember_attendance(job.event)
                    if job.kind == "session_expired":
                        key = job.event["session_id"]
                        self._session_done[key] = None
                        self._session_done.move_to_end(key)
                        while len(self._session_done) > MAX_SESSION_CACHE:
                            self._session_done.popitem(last=False)
                        self._submission(key, "saved" if inserted else "duplicate")
                    if inserted:
                        statistic = (
                            "written_sessions"
                            if job.kind == "session_expired"
                            else "written_attendance"
                            if job.kind == "authorized"
                            else "written_alerts"
                        )
                        self._stats[statistic] += 1
                        if reservation is not None:
                            reservation.expires = (
                                self._clock() + self._options["unknown_cooldown_seconds"]
                            )
                            self._claims[job.claim] = reservation
                            self._expire()
                            while len(self._claims) > self._options["max_unknown_cache"]:
                                self._claims.popitem(last=False)
                                self._stats["cache_evictions"] += 1
                        if job.security_key is not None:
                            self._security_done[job.security_key] = (
                                self._clock() + self._options["security_cooldown_seconds"]
                            )
                            self._expire()
                            while len(self._security_done) > self._options["max_unknown_cache"]:
                                self._security_done.popitem(last=False)
                    else:
                        self._claims.pop(job.claim, None)
                        self._stats["duplicates"] += 1
                    if is_alert:
                        self._seen[job.event["id"]] = None
                        while len(self._seen) > 4096:
                            self._seen.popitem(last=False)
                if inserted and is_alert:
                    self._delivery_wakeup.set()
            except Exception:
                with self._lock:
                    if not inserted:
                        self._reservations.pop(job.claim, None)
                        self._claims.pop(job.claim, None)
                    self._submission(job.event["id"], "failed")
                    self._stats["local_errors"] += 1
                    self._last_error = (
                        "A local decision could not be saved. "
                        "Check storage availability and permissions."
                    )
            finally:
                with self._lock:
                    self._pending.discard(job.event["id"])
                    if job.kind == "authorized":
                        self._attendance_pending.discard(self._attendance_key(job.event))
                    if job.kind == "session_expired":
                        self._session_pending.discard(job.event["session_id"])
                    if job.security_key is not None:
                        self._security_pending.discard(job.security_key)
                self._queue.task_done()

    def _save_with_retry(self, job, image):
        for attempt in range(3):
            try:
                if job.kind == "authorized" and self._attendance_exists(job.event):
                    return False
                return self._save(job, image)
            except Exception:
                if attempt == 2:
                    raise
                with self._lock:
                    self._stats["local_retries"] += 1
                time.sleep(0.025 * (attempt + 1))

    def _read(self, sql, parameters=()):
        try:
            with self._db_lock:
                connection = self._connect()
                try:
                    return [dict(row) for row in connection.execute(sql, parameters).fetchall()]
                finally:
                    connection.close()
        except sqlite3.Error as exc:
            raise RuntimeError("Cannot read local decisions.") from exc

    @staticmethod
    def _limit(limit):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("Result limit must be between 1 and 10000.")
        return limit

    def attendance(self, limit=200):
        rows = self._read(
            "SELECT day,metadata FROM attendance ORDER BY rowid DESC LIMIT ?", (self._limit(limit),)
        )
        return [{**json.loads(row["metadata"]), "day": row["day"]} for row in rows]

    def sessions(self, limit=200, query="", day=""):
        """Read completed sessions; active RAM sessions never enter this table."""
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("Session search must be at most 200 characters.")
        filters, parameters = [], []
        if query.strip():
            literal = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            searchable = (
                "session_id || ' ' || identity || ' ' || end_reason || ' ' || "
                "COALESCE(json_extract(metadata,'$.profile.name'),'') || ' ' || "
                "COALESCE(json_extract(metadata,'$.profile.student_id'),'') || ' ' || "
                "COALESCE(json_extract(metadata,'$.profile.role'),'') || ' ' || "
                "COALESCE(json_extract(metadata,'$.profile.lab_session'),'')"
            )
            filters.append(f"({searchable}) LIKE ? ESCAPE '\\'")
            parameters.append(f"%{literal}%")
        if day:
            try:
                if not isinstance(day, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                    raise ValueError
                start = datetime.fromisoformat(day).replace(tzinfo=KL)
                end = start + timedelta(days=1)
            except (ValueError, OverflowError):
                raise ValueError("Session day must be a valid YYYY-MM-DD date.") from None
            filters.append("expired_at>=? AND expired_at<?")
            parameters.extend((start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()))
        where = " WHERE " + " AND ".join(filters) if filters else ""
        rows = self._read(
            f"SELECT metadata FROM presence_sessions{where} ORDER BY rowid DESC LIMIT ?",
            (*parameters, self._limit(limit)),
        )
        return [json.loads(row["metadata"]) for row in rows]

    def alerts(self, limit=200, query="", day="", event_type=""):
        """Search the durable incident history before applying the result limit."""
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("Incident search must be at most 200 characters.")
        if event_type not in {
            "",
            "unknown_review",
            "after_hours_intrusion",
            "restricted_zone",
            "access_denied",
        }:
            raise ValueError("Unsupported incident filter.")
        filters, parameters = [], []
        if query.strip():
            literal = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            filters.append("metadata LIKE ? ESCAPE '\\'")
            parameters.append(f"%{literal}%")
        if day:
            try:
                if not isinstance(day, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                    raise ValueError
                start = datetime.fromisoformat(day).replace(tzinfo=KL)
                end = start + timedelta(days=1)
            except (ValueError, OverflowError):
                raise ValueError("Incident day must be a valid YYYY-MM-DD date.") from None
            filters.append("occurred_at>=? AND occurred_at<?")
            parameters.extend((start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()))
        if event_type:
            filters.append("COALESCE(json_extract(metadata,'$.event_type'),'unknown_review')=?")
            parameters.append(event_type)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        cutoff = self._image_cutoff()
        rows = self._read(
            f"""SELECT id,metadata,status,acknowledged_at,delivery_state,
            delivery_attempts,delivery_error,
            (image IS NOT NULL AND occurred_at>=?) AS has_image,
            (face_image IS NOT NULL AND occurred_at>=?) AS has_face,
            (frame_image IS NOT NULL AND occurred_at>=?) AS has_frame FROM alerts{where}
            ORDER BY rowid DESC LIMIT ?""",
            (cutoff, cutoff, cutoff, *parameters, self._limit(limit)),
        )
        result = []
        for row in rows:
            metadata = json.loads(row.pop("metadata"))
            metadata.setdefault("image_kind", "face")
            kinds = [metadata["image_kind"]] if row["has_image"] else []
            if row.pop("has_face"):
                kinds.append("face")
            if row.pop("has_frame"):
                kinds.append("frame")
            result.append(
                {
                    **metadata,
                    **row,
                    "available_image_kinds": list(dict.fromkeys(kinds)),
                    "decision_status": metadata.get("status", "UNAUTHORIZED"),
                    "type": metadata.get("event_type", "unknown_review"),
                }
            )
        return result

    def image(self, alert_id, kind=None):
        if kind not in {None, "person_context", "face", "frame"}:
            raise ValueError("Image kind must be person_context, face, or frame.")
        rows = self._read(
            "SELECT image,face_image,frame_image,metadata FROM alerts "
            "WHERE id=? AND occurred_at>=?",
            (alert_id, self._image_cutoff()),
        )
        if not rows:
            return None
        row = rows[0]
        if kind is None:
            return row["image"]
        if kind in {"face", "frame"} and row[f"{kind}_image"] is not None:
            return row[f"{kind}_image"]
        return (
            row["image"] if kind == json.loads(row["metadata"]).get("image_kind", "face") else None
        )

    def _image_cutoff(self):
        with self._lock:
            days = self._options["image_retention_days"]
        return (datetime.now(UTC) - timedelta(days=days)).isoformat()

    def acknowledge(self, alert_id):
        with self._db_lock:
            connection = self._connect()
            try:
                with connection:
                    cursor = connection.execute(
                        """UPDATE alerts SET status='acknowledged',
                        acknowledged_at=COALESCE(acknowledged_at,?) WHERE id=?""",
                        (datetime.now(UTC).isoformat(), alert_id),
                    )
                return cursor.rowcount > 0
            finally:
                connection.close()

    def status(self):
        with self._lock:
            self._expire()
            options = dict(self._options)
            url = os.environ.get(options["webhook_url_env"], "")
            telegram_configured = self._telegram_valid(
                os.environ.get(options["telegram_bot_token_env"], ""),
                os.environ.get(options["telegram_chat_id_env"], ""),
            )
            return {
                **self._stats,
                "queue_pending": self._queue.qsize(),
                "pending": self._queue.unfinished_tasks,
                "delivery_pending": self._delivery_pending,
                "delivery_active": self._delivery_active,
                "queue_capacity": 64,
                "errors": self._stats["local_errors"] + self._stats["delivery_errors"],
                "last_error": self._last_error,
                "worker_alive": self._thread.is_alive(),
                "delivery_worker_alive": self._delivery_thread.is_alive(),
                "enabled": options["enabled"],
                "configuration_generation": self._configuration_generation,
                "closed": self._closed,
                "unknown_cache_size": len(self._claims),
                "pending_unknown_reservations": len(self._reservations),
                "security_cooldown_size": len(self._security_done),
                "security_cooldown_seconds": options["security_cooldown_seconds"],
                "pending_security_reservations": len(self._security_pending),
                "attendance_cache_size": len(self._attendance_done),
                "pending_attendance_reservations": len(self._attendance_pending),
                "session_pending": len(self._session_pending),
                "session_cache_size": len(self._session_done),
                "attendance_timezone": "Asia/Kuala_Lumpur",
                "delivery_mode": options["delivery_mode"],
                "delivery_configured": options["delivery_mode"] == "dashboard"
                or (
                    telegram_configured
                    if options["delivery_mode"] == "telegram"
                    else self._endpoint_valid(url)
                ),
                "telegram_configured": telegram_configured,
                "telegram_bot_token_env": options["telegram_bot_token_env"],
                "telegram_chat_id_env": options["telegram_chat_id_env"],
                "webhook_url_env": options["webhook_url_env"],
                "webhook_token_env": options["webhook_token_env"],
                "webhook_token_configured": bool(os.environ.get(options["webhook_token_env"], "")),
                "image_retention_days": options["image_retention_days"],
                "max_alert_images": options["max_alert_images"],
            }

    def flush(self, timeout=5, include_delivery=True):
        deadline = time.monotonic() + timeout
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(min(remaining, 0.1))
        if include_delivery and self._configured.is_set():
            while time.monotonic() < deadline:
                with self._lock:
                    if not self._options["enabled"] or (
                        self._delivery_pending == 0 and not self._delivery_active
                    ):
                        return True
                time.sleep(0.005)
            return False
        return True

    def close(self, timeout=5):
        deadline = time.monotonic() + max(0, timeout)
        with self._lock:
            self._closed = True
            self._closing.set()
            self._delivery_wakeup.set()
        self._thread.join(timeout=max(0, deadline - time.monotonic()))
        self._delivery_thread.join(timeout=max(0, deadline - time.monotonic()))
        return not self._thread.is_alive() and not self._delivery_thread.is_alive()
