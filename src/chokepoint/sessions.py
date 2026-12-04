"""Verified RAM sessions with an optional durable entry ledger and recovery.

Live TTL uses monotonic time; restart recovery reconstructs it from UTC last_seen.
Entry/completion commits are immediate. Observation heartbeats are batched at
one-second intervals; crash uncertainty is about one second plus worker scheduling.
Face templates never leave RAM and recovered sessions require fresh verification.
"""

from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np

from .identity import Match, _unit
from .session_storage import SessionStorage


@dataclass
class _Session:
    session_id: str
    identity: str
    namespace: str
    first_seen: str
    last_seen: str
    first_monotonic: float
    last_monotonic: float
    embedding: np.ndarray | None
    profile: dict = field(default_factory=dict)
    cameras: OrderedDict = field(default_factory=OrderedDict)
    rejoin_eligible: bool = True
    entry_claimed: bool = False
    duplicate_entries_suppressed: int = 0


class SessionCache:
    """A small verified-identity tier in front of the full in-memory gallery."""

    MAX_PENDING = 8192
    MAX_CAMERAS = 10
    PROFILE_FIELDS = ("student_id", "name", "role", "lab_session")

    def __init__(
        self,
        ttl_seconds=900,
        max_sessions=4096,
        rejoin_threshold=0.65,
        rejoin_margin=0.12,
        *,
        clock=time.monotonic,
        wall_clock=lambda: datetime.now(UTC),
        db_path=None,
    ):
        self._lock = threading.RLock()
        self._clock = clock
        self._wall_clock = wall_clock
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self.active_sessions = self._sessions
        self._pending: OrderedDict[str, dict] = OrderedDict()
        self._storage = None
        self._dirty = set()
        self._last_heartbeat = self._clock()
        self._closed = False
        self._stats = {
            "rejoin_hits": 0,
            "rejoin_misses": 0,
            "capacity_rejections": 0,
            "sessions_started": 0,
            "duplicate_entries_suppressed": 0,
        }
        self.configure(
            {
                "ttl_seconds": ttl_seconds,
                "max_sessions": max_sessions,
                "rejoin_threshold": rejoin_threshold,
                "rejoin_margin": rejoin_margin,
            }
        )
        if db_path is not None:
            self._storage = SessionStorage(db_path)
            active, pending = self._storage.recover()
            self._pending.update((row["session_id"], row) for row in pending)
            instant = self._instant(None)
            for row in active:
                session = self._restore(row, instant)
                self._sessions[session.identity] = session
            self._expire(instant)

    def _restore(self, row, instant):
        wall = self._wall_clock().astimezone(UTC)
        first_age = max(0, (wall - datetime.fromisoformat(row["first_seen"])).total_seconds())
        last_age = max(0, (wall - datetime.fromisoformat(row["last_seen"])).total_seconds())
        return _Session(
            row["session_id"],
            row["identity"],
            "recovered",
            row["first_seen"],
            row["last_seen"],
            instant - first_age,
            instant - last_age,
            None,
            profile=self._profile(row.get("profile")),
            cameras=OrderedDict((camera["camera_id"], camera) for camera in row.get("cameras", [])),
            rejoin_eligible=False,
            entry_claimed=True,
            duplicate_entries_suppressed=row.get("duplicate_entries_suppressed", 0),
        )

    @staticmethod
    def _durable(session):
        return {
            "session_id": session.session_id,
            "identity": session.identity,
            "first_seen": session.first_seen,
            "last_seen": session.last_seen,
            "profile": copy.deepcopy(session.profile),
            "cameras": copy.deepcopy(list(session.cameras.values())),
            "duplicate_entries_suppressed": session.duplicate_entries_suppressed,
        }

    def _heartbeat(self, instant, force=False):
        if self._storage is None or not self._dirty:
            return
        if not force and instant - self._last_heartbeat < 1:
            return
        self._storage.heartbeat(
            [
                self._durable(self._sessions[identity])
                for identity in self._dirty
                if identity in self._sessions
            ]
        )
        self._dirty.clear()
        self._last_heartbeat = instant

    def configure(self, options: dict):
        if not isinstance(options, dict):
            raise ValueError("Session options must be a mapping.")
        allowed = {"ttl_seconds", "max_sessions", "rejoin_threshold", "rejoin_margin"}
        if set(options) - allowed:
            raise ValueError("Unknown session options.")
        with self._lock:
            values = {name: options.get(name, getattr(self, name, None)) for name in allowed}
            ttl = values["ttl_seconds"]
            if (
                isinstance(ttl, bool)
                or not isinstance(ttl, (int, float))
                or not math.isfinite(ttl)
                or not 1 <= ttl <= 86400
            ):
                raise ValueError("Session TTL must be finite and between 1 and 86400 seconds.")
            capacity = values["max_sessions"]
            if (
                isinstance(capacity, bool)
                or not isinstance(capacity, int)
                or not 1 <= capacity <= 8192
            ):
                raise ValueError("Session capacity must be between 1 and 8192.")
            for key, low, high in (("rejoin_threshold", 0.5, 1), ("rejoin_margin", 0.01, 2)):
                value = values[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not low <= value <= high
                ):
                    raise ValueError(f"{key} must be finite and between {low} and {high}.")
            for name, value in values.items():
                setattr(self, name, value)

    def _instant(self, value):
        value = self._clock() if value is None else value
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Session time must be a finite monotonic value.")
        return float(value)

    @staticmethod
    def _stamp(value):
        instant = datetime.now(UTC) if value is None else datetime.fromisoformat(value)
        if instant.utcoffset() is None:
            raise ValueError("Session timestamp must include a timezone.")
        return instant.astimezone(UTC).isoformat()

    @staticmethod
    def _identifier(value, label, maximum=160):
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > maximum
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"{label} must be a nonempty bounded string.")
        return value.strip()

    @classmethod
    def _profile(cls, value):
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("Session profile must be a mapping.")
        return {
            key: value[key]
            for key in cls.PROFILE_FIELDS
            if isinstance(value.get(key), str) and len(value[key]) <= 160
        }

    def _touch(self, session, instant, stamp, camera_id, camera_name, profile):
        if instant < session.last_monotonic:
            raise ValueError("Session time cannot move backwards.")
        metadata = self._profile(profile) if profile is not None else None
        if camera_id:
            camera_id = self._identifier(camera_id, "Camera ID")
            if not isinstance(camera_name, str) or len(camera_name) > 160:
                raise ValueError("Camera name must be a bounded string.")
        session.last_monotonic = instant
        session.last_seen = max(session.last_seen, stamp)
        if metadata is not None:
            session.profile = metadata
        if camera_id:
            session.cameras[camera_id] = {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "last_seen": stamp,
            }
            session.cameras.move_to_end(camera_id)
            while len(session.cameras) > self.MAX_CAMERAS:
                session.cameras.popitem(last=False)
        self._sessions.move_to_end(session.identity)
        self._dirty.add(session.identity)

    def _public(self, session, instant):
        return {
            "session_id": session.session_id,
            "identity": session.identity,
            **copy.deepcopy(session.profile),
            "profile": copy.deepcopy(session.profile),
            "first_seen": session.first_seen,
            "last_seen": session.last_seen,
            "seconds_since_seen": round(max(0, instant - session.last_monotonic), 1),
            "expires_in_seconds": round(
                max(0, self.ttl_seconds - (instant - session.last_monotonic)), 1
            ),
            "cameras": copy.deepcopy(list(session.cameras.values())),
            "rejoin_eligible": session.rejoin_eligible and session.embedding is not None,
            "duplicate_entries_suppressed": session.duplicate_entries_suppressed,
        }

    def _expire(self, instant):
        for identity, session in list(self._sessions.items()):
            if instant - session.last_monotonic < self.ttl_seconds:
                continue
            if len(self._pending) >= self.MAX_PENDING:
                continue  # Keep unrecorded expired entries, excluded from match/snapshot.
            self._complete(session, "ttl_expired")
        self._heartbeat(instant)

    def _complete(self, session, reason):
        expired_at = datetime.fromisoformat(session.last_seen) + timedelta(
            seconds=self.ttl_seconds if reason == "ttl_expired" else 0
        )
        summary = {
            **self._durable(session),
            "id": session.session_id,
            "expired_at": expired_at.isoformat(),
            "exit_time": session.last_seen,
            "end_reason": reason,
            "event_type": "session_completed",
            "physical_exit_confirmed": False,
            "ttl_seconds": self.ttl_seconds,
            "duration_seconds": max(
                0,
                (
                    datetime.fromisoformat(session.last_seen)
                    - datetime.fromisoformat(session.first_seen)
                ).total_seconds(),
            ),
        }
        if self._storage is not None:
            self._storage.complete(summary)
        self._pending[session.session_id] = summary
        self._sessions.pop(session.identity, None)
        self._dirty.discard(session.identity)

    def confirm(
        self,
        identity,
        embedding,
        namespace,
        *,
        profile=None,
        camera_id="",
        camera_name="",
        timestamp=None,
        now=None,
    ):
        """Seed/update a template only after the full verification and access gate."""
        identity = self._identifier(identity, "Identity")
        namespace = self._identifier(namespace, "Session model namespace", 512)
        vector = _unit(embedding).copy()
        if vector.size > 4096:
            raise ValueError("Session embedding dimension exceeds 4096.")
        metadata = self._profile(profile)
        stamp = self._stamp(timestamp)
        if camera_id:
            self._identifier(camera_id, "Camera ID")
            if not isinstance(camera_name, str) or len(camera_name) > 160:
                raise ValueError("Camera name must be a bounded string.")
        with self._lock:
            if self._closed:
                raise RuntimeError("Session cache is closed.")
            instant = self._instant(now)
            self._expire(instant)
            session = self._sessions.get(identity)
            if session is not None and instant < session.last_monotonic:
                raise ValueError("Session time cannot move backwards.")
            if session is not None and instant - session.last_monotonic >= self.ttl_seconds:
                self._stats["capacity_rejections"] += 1
                return None
            if session is None:
                if len(self._sessions) >= self.max_sessions:
                    self._stats["capacity_rejections"] += 1
                    return None
                session = _Session(
                    uuid.uuid4().hex,
                    identity,
                    namespace,
                    stamp,
                    stamp,
                    instant,
                    instant,
                    vector,
                    profile=metadata,
                )
                self._sessions[identity] = session
                self._touch(session, instant, stamp, camera_id, camera_name, profile)
                try:
                    if self._storage is not None:
                        saved = self._storage.begin(self._durable(session))
                        if saved["session_id"] != session.session_id:
                            session = self._restore(saved, instant)
                            self._sessions[identity] = session
                except Exception:
                    self._sessions.pop(identity, None)
                    self._dirty.discard(identity)
                    raise
                self._stats["sessions_started"] += 1
                self._dirty.discard(identity)
            session.namespace, session.embedding, session.rejoin_eligible = namespace, vector, True
            self._touch(session, instant, stamp, camera_id, camera_name, profile)
            return self._public(session, instant)

    def observe(
        self, identity, *, camera_id="", camera_name="", profile=None, timestamp=None, now=None
    ):
        """Refresh an existing permitted session without changing its face template."""
        stamp = self._stamp(timestamp)
        with self._lock:
            instant = self._instant(now)
            self._expire(instant)
            session = self._sessions.get(identity)
            if session is None or instant - session.last_monotonic >= self.ttl_seconds:
                return False
            self._touch(session, instant, stamp, camera_id, camera_name, profile)
            return True

    def claim_entry(self, identity, *, now=None):
        """Claim one activity entry after verification and the current access gate.

        Call once per newly recognized track, not once per frame. Camera workers
        share this atomic claim, so reconnects and different cameras reuse the
        same visit. Durable ENTERED was already committed by confirm().
        Missing sessions return None so capacity pressure can retain the legacy
        attendance path rather than silently dropping a verified entry.
        """
        with self._lock:
            instant = self._instant(now)
            self._expire(instant)
            session = self._sessions.get(identity)
            if session is None or instant - session.last_monotonic >= self.ttl_seconds:
                return None
            first_entry = not session.entry_claimed
            if first_entry:
                session.entry_claimed = True
            else:
                session.duplicate_entries_suppressed += 1
                self._stats["duplicate_entries_suppressed"] += 1
            return {"session_id": session.session_id, "first_entry": first_entry}

    def match(self, embedding, namespace, *, eligible=None, now=None):
        vector = _unit(embedding)
        with self._lock:
            instant = self._instant(now)
            self._expire(instant)
            candidates = []
            for session in self._sessions.values():
                if (
                    not session.rejoin_eligible
                    or session.embedding is None
                    or session.namespace != namespace
                    or session.embedding.shape != vector.shape
                    or instant - session.last_monotonic >= self.ttl_seconds
                ):
                    continue
                if eligible is not None:
                    try:
                        permitted = eligible(session.identity)
                    except Exception:
                        continue
                    if permitted is not True and not (
                        isinstance(permitted, dict) and permitted.get("allowed") is True
                    ):
                        continue
                candidates.append(session)
            if not candidates:
                self._stats["rejoin_misses"] += 1
                return Match(None, 0.0, 0.0)
            matrix = np.stack([session.embedding for session in candidates])
            scores = np.clip(matrix @ vector, -1, 1)
            order = np.argsort(-scores, kind="stable")
            best = float(scores[order[0]])
            separation = best - (float(scores[order[1]]) if len(order) > 1 else -1.0)
            identity = (
                candidates[int(order[0])].identity
                if best >= self.rejoin_threshold and separation >= self.rejoin_margin
                else None
            )
            self._stats["rejoin_hits" if identity else "rejoin_misses"] += 1
            return Match(identity, best, separation)

    def invalidate(self, identity=None, namespace=None, reason="policy_changed"):
        """Invalidate matching only; permission changes do not prove a physical exit."""
        with self._lock:
            for session in self._sessions.values():
                if identity is not None and session.identity != identity:
                    continue
                if namespace is not None and session.namespace != namespace:
                    continue
                session.embedding, session.rejoin_eligible = None, False

    def expire(self, now=None):
        with self._lock:
            self._expire(self._instant(now))
            return copy.deepcopy(list(self._pending.values()))

    def pending_expired(self, limit=1000):
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= self.MAX_PENDING
        ):
            raise ValueError("Pending session limit is out of range.")
        with self._lock:
            return copy.deepcopy(list(self._pending.values())[:limit])

    def ack_expired(self, session_id):
        with self._lock:
            if self._storage is not None and session_id in self._pending:
                self._storage.acknowledge(session_id)
            return self._pending.pop(session_id, None) is not None

    def records(self, kind="completed", limit=200, query="", day=""):
        if self._storage is None:
            return []
        return self._storage.records(kind, limit, query, day)

    def finalize(self):
        """Durably finish active visits on clean shutdown; this is an estimated exit."""
        with self._lock:
            if self._closed:
                return
            self._expire(self._instant(None))
            for session in list(self._sessions.values()):
                self._complete(session, "shutdown")
            self._closed = True

    def close(self):
        self.finalize()
        if self._storage is not None:
            self._storage.close()

    def snapshot(self, now=None):
        instant = self._instant(now)
        with self._lock:
            self._expire(instant)
            people = [
                self._public(session, instant)
                for session in self._sessions.values()
                if instant - session.last_monotonic < self.ttl_seconds
            ]
            return {
                "label": "Lab sessions",
                "estimated": True,
                "count": len(people),
                "people": people,
                "timeout_seconds": self.ttl_seconds,
                "ttl_seconds": self.ttl_seconds,
                "pending_expired": len(self._pending),
                "stats": dict(self._stats),
                "description": "Verified lab sessions retained until inactivity TTL expires.",
            }
