"""Bounded temporal votes, spatial/appearance association, and review events.

Visitor labels are short-lived session labels, never proof of identity. All
security events describe model observations and require human review.
"""

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

import config


@dataclass
class Detection:
    box: tuple
    status: str
    name: str = "Unknown"
    similarity: float = 0.0
    liveness: float = 0.0
    embedding: object = None
    reliable: bool = True
    quality: float = 0.0
    reason: str = ""
    crop: object = None
    track_id: int = 0
    label: str = ""
    confirmed: bool = False


@dataclass
class LogEvent:
    name: str
    status: str
    similarity: float
    liveness: float
    track_id: int = 0
    duration: float = 0.0
    crop: object = None
    details: dict = field(default_factory=dict)


def _unit(vector):
    if vector is None:
        return None
    vec = np.asarray(vector, dtype=np.float32).ravel()
    norm = np.linalg.norm(vec)
    if not np.isfinite(vec).all() or norm < 1e-8:
        return None
    return vec / norm


def _norm_dist(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2) / max(
        aw, ah, bw, bh, 1
    )


class _Track:
    def __init__(self, track_id, now, window):
        self.id = track_id
        self.first_seen = self.last_seen = now
        self.history = deque(maxlen=window)
        self.box = None
        self.embedding = None
        self.last_detection = None
        self.best = {}  # strongest crop per observation category
        self.logged = set()
        self.visitor = None
        self.unknown_since = None
        self.unknown_last = None

    def add(self, det, now):
        if now - self.last_seen > 0.75:
            self.history.clear()
            self.unknown_since = None
        self.box, self.last_seen, self.last_detection = det.box, now, det
        self.history.append(det)
        unit = _unit(det.embedding)
        if unit is not None:
            self.embedding = unit
        best = self.best.get(det.status)
        if det.crop is not None and (best is None or det.quality > best.quality):
            self.best[det.status] = det
        if det.status == "unknown" and det.reliable:
            if self.unknown_since is None:
                self.unknown_since = now
            self.unknown_last = now
        else:
            self.unknown_since = self.unknown_last = None


class FaceTracker:
    def __init__(self, match_threshold=0.40, cfg=None):
        self.cfg = {**config.DEFAULTS, **(cfg or {})}
        self.tracks = []
        self._next_id = self._next_visitor = 1
        self._name_last_event = {}
        self._unknown_entries = []

    def reset(self):
        self.tracks.clear()
        self._unknown_entries.clear()
        self._name_last_event.clear()

    def update(self, detections, now=None):
        now = time.monotonic() if now is None else now
        # Expire BEFORE association: a returning face must not revive a dead track.
        self.tracks = [t for t in self.tracks if now - t.last_seen <= 3.0]
        self._unknown_entries = [
            e for e in self._unknown_entries if now - e["seen"] <= 60.0
        ]
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                dist = _norm_dist(track.box, det.box)
                if dist > 1.2:
                    continue
                unit = _unit(det.embedding)
                appearance = 0.0
                if unit is not None and track.embedding is not None:
                    if unit.size != track.embedding.size:
                        continue
                    cosine = float(unit @ track.embedding)
                    if cosine < 0.15:
                        continue
                    appearance = 0.5 * (1 - cosine)
                pairs.append((dist + appearance, ti, di))
        pairs.sort()
        used_tracks, used_dets, touched = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            track = self.tracks[ti]
            track.add(detections[di], now)
            touched.append(track)
        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = _Track(self._next_id, now, self.cfg["vote_window"])
            self._next_id += 1
            track.add(det, now)
            self.tracks.append(track)
            touched.append(track)
        events = []
        for track in touched:
            events.extend(self._evaluate(track, now))
        if len(self._name_last_event) > 1000:
            self._name_last_event = {
                k: v for k, v in self._name_last_event.items() if now - v < 60
            }
        return events

    def _visitor(self, track, now):
        if track.visitor is None:
            unit = track.embedding
            if unit is not None:
                for entry in self._unknown_entries:
                    if (
                        entry["embedding"].size == unit.size
                        and float(unit @ entry["embedding"]) >= 0.65
                    ):
                        track.visitor = entry["label"]
                        entry["seen"] = now
                        return False
            track.visitor = f"Visitor-{self._next_visitor:03d}"
            self._next_visitor += 1
            if unit is not None:
                self._unknown_entries.append(
                    {"embedding": unit, "seen": now, "label": track.visitor}
                )
                self._unknown_entries = self._unknown_entries[-200:]
        return True

    def _event(self, track, status, name, now, duration=0):
        det = track.last_detection
        category = "unknown" if status == "unknown_dwell" else status
        sample = track.best.get(category, det)
        return LogEvent(
            name,
            status,
            det.similarity,
            det.liveness,
            track.id,
            duration,
            sample.crop,
            {
                "box": list(sample.box),
                "reason": sample.reason,
                "sharpness": round(sample.quality, 2),
                "observed_seconds": round(now - track.first_seen, 2),
            },
        )

    def _evaluate(self, track, now):
        det = track.last_detection
        det.track_id = track.id
        need = self.cfg["confirm_frames"]
        votes = Counter(
            (d.status, d.name if d.status == "known" else "")
            for d in track.history
            if d.reliable
        )
        current = (det.status, det.name if det.status == "known" else "")
        count = votes[current]
        majority = count >= need and count > len(track.history) / 2
        det.confirmed = majority and det.reliable
        events = []
        prefix = f"T{track.id}"
        det.label = f"{prefix} CHECKING"
        if det.status == "known":
            det.label = (
                f"{prefix} {det.name}"
                if det.confirmed
                else f"{prefix} CONFIRMING {count}/{need}"
            )
            if det.confirmed:
                track.unknown_since = None
                if ("known", det.name) not in track.logged:
                    track.logged.add(("known", det.name))
                    if now - self._name_last_event.get(det.name, -1e12) >= 10:
                        events.append(self._event(track, "known", det.name, now))
                        self._name_last_event[det.name] = now
        elif det.status == "unknown":
            if (
                det.confirmed
                and now - track.first_seen >= self.cfg["unknown_grace_seconds"]
            ):
                if "unknown" not in track.logged:
                    is_new = self._visitor(track, now)
                    track.logged.add("unknown")
                    if is_new:
                        events.append(self._event(track, "unknown", track.visitor, now))
                duration = (
                    now - track.unknown_since if track.unknown_since is not None else 0
                )
                det.label = f"{prefix} {track.visitor} {duration:.1f}s"
                if (
                    duration >= self.cfg["unknown_dwell_seconds"]
                    and "unknown_dwell" not in track.logged
                ):
                    track.logged.add("unknown_dwell")
                    events.append(
                        self._event(
                            track, "unknown_dwell", track.visitor, now, duration
                        )
                    )
                    det.label += " REVIEW"
                for entry in self._unknown_entries:
                    if entry["label"] == track.visitor:
                        entry["seen"] = now
            else:
                det.label = f"{prefix} UNKNOWN? {count}/{need}"
        elif det.status == "spoof":
            det.label = (
                f"{prefix} SPOOF?" if not det.confirmed else f"{prefix} SPOOF ALERT"
            )
            if det.confirmed and "spoof" not in track.logged:
                track.logged.add("spoof")
                events.append(self._event(track, "spoof", "Unverified", now))
        elif det.status == "poor_quality":
            det.label = f"{prefix} {det.reason}"
            if (
                det.reason == "TOO FAR"
                and now - track.first_seen >= 1.5
                and sum(d.reason == "TOO FAR" for d in track.history) >= need
                and "far_face" not in track.logged
            ):
                track.logged.add("far_face")
                event = self._event(track, "poor_quality", "Unverified", now)
                event.status = "far_face"
                events.append(event)
        else:
            det.label = f"{prefix} {det.reason or 'UNCERTAIN'}"
        return events
