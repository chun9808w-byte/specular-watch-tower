"""Current-frame face/body pairing and tentative, camera-local appearance hints.

Body appearance is not face verification: a cache hit only suggests which
identity should be confirmed when a clean face is next available. Never use an
``AppearanceMatch`` by itself to authorize access or record attendance.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from .types import Detection


def _box(value) -> np.ndarray | None:
    try:
        box = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        return None
    return box


def associate_faces_to_bodies(
    tracked_bodies,
    faces: list[Detection],
    *,
    min_face_overlap: float = 0.8,
    max_head_fraction: float = 0.5,
    ambiguity_margin: float = 0.1,
) -> dict[int, Detection]:
    """Pair current detections without allowing one face/body to name two people.

    A face is small relative to its body, so ordinary face/body IoU is not a
    useful containment score. Require its center in the upper part of the body
    and a large intersection divided by *face* area instead. When overlapping
    bodies are similarly plausible, or multiple faces compete for one body,
    return no association for that body rather than guessing an identity.

    ``tracked_bodies`` use the same ``track_id``/``detection.bbox`` interface as
    ByteTracker results. Only boxes from this exact frame may be supplied.
    """
    for label, value, upper in (
        ("min_face_overlap", min_face_overlap, 1),
        ("max_head_fraction", max_head_fraction, 1),
        ("ambiguity_margin", ambiguity_margin, 1),
    ):
        if not np.isfinite(value) or not 0 <= value <= upper:
            raise ValueError(f"{label} must be finite and between zero and {upper}")
    if min_face_overlap == 0 or max_head_fraction == 0:
        raise ValueError("Face overlap and head fraction must be positive")

    bodies: dict[int, np.ndarray] = {}
    duplicate_ids: set[int] = set()
    for tracked in tracked_bodies:
        track_id = tracked.track_id
        if not isinstance(track_id, (int, np.integer)) or isinstance(track_id, bool):
            continue
        box = _box(tracked.detection.bbox)
        if box is None:
            continue
        track_id = int(track_id)
        if track_id in bodies:
            duplicate_ids.add(track_id)
        else:
            bodies[track_id] = box
    for track_id in duplicate_ids:
        bodies.pop(track_id, None)

    proposals: dict[int, list[Detection]] = {}
    for face in faces:
        face_box = _box(face.bbox)
        if face_box is None:
            continue
        center = (face_box[:2] + face_box[2:]) / 2
        face_area = float(np.prod(face_box[2:] - face_box[:2]))
        candidates = []
        for track_id, body in bodies.items():
            head_bottom = body[1] + max_head_fraction * (body[3] - body[1])
            if not (body[0] <= center[0] <= body[2] and body[1] <= center[1] <= head_bottom):
                continue
            intersection = np.maximum(
                np.minimum(face_box[2:], body[2:]) - np.maximum(face_box[:2], body[:2]), 0
            )
            overlap = float(np.prod(intersection)) / face_area
            if overlap >= min_face_overlap:
                candidates.append((overlap, track_id))
        candidates.sort(reverse=True)
        if not candidates:
            continue
        # A tie is always ambiguous, including when ambiguity_margin is zero.
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] <= ambiguity_margin:
            continue
        proposals.setdefault(candidates[0][1], []).append(face)
    return {track_id: matched[0] for track_id, matched in proposals.items() if len(matched) == 1}


def _unit(embedding: np.ndarray) -> np.ndarray:
    value = np.asarray(embedding, dtype=np.float32)
    if value.ndim != 1 or value.size < 2 or not np.isfinite(value).all():
        raise ValueError("Appearance embedding must be a finite vector with at least two values")
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("Appearance embedding must have nonzero finite length")
    return value / norm


@dataclass(frozen=True)
class AppearanceMatch:
    """Tentative candidate requiring face confirmation, never an access decision."""

    identity: str
    similarity: float
    margin: float
    age_seconds: float
    requires_face_confirmation: bool = True


@dataclass
class _AppearanceEntry:
    embedding: np.ndarray
    last_seen: float


class AppearanceCache:
    """Bounded in-memory hints from face-verified bodies within one camera.

    Instantiate once per camera/pipeline and reset on reconnect. Call
    ``remember`` only for a body whose identity was established by a face; never
    feed an appearance-only candidate back as new evidence. Expired prototypes
    are dropped, and identities currently visible on another track are excluded
    from matches to prevent duplicate appearance claims.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 30,
        max_entries: int = 256,
        threshold: float = 0.85,
        margin: float = 0.1,
        update_alpha: float = 0.25,
    ):
        if not np.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Appearance TTL must be finite and positive")
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("Appearance cache capacity must be a positive integer")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Appearance cosine threshold must be between zero and one")
        if not np.isfinite(margin) or not 0 <= margin <= 2:
            raise ValueError("Appearance match margin must be between zero and two")
        if not np.isfinite(update_alpha) or not 0 < update_alpha <= 1:
            raise ValueError("Appearance update alpha must be in (0, 1]")
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = max_entries
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.update_alpha = float(update_alpha)
        self._entries: dict[str, _AppearanceEntry] = {}
        self._dimension: int | None = None

    @property
    def size(self) -> int:
        return len(self._entries)

    @staticmethod
    def _now(now: float | None) -> float:
        instant = time.monotonic() if now is None else float(now)
        if not np.isfinite(instant):
            raise ValueError("Appearance cache clock must be finite")
        return instant

    def reset(self) -> None:
        self._entries.clear()
        self._dimension = None

    def expire(self, *, now: float | None = None) -> None:
        instant = self._now(now)
        self._entries = {
            identity: entry for identity, entry in self._entries.items()
            if 0 <= instant - entry.last_seen < self.ttl_seconds
        }
        if not self._entries:
            self._dimension = None

    def _check_dimension(self, embedding: np.ndarray) -> None:
        if self._dimension is not None and len(embedding) != self._dimension:
            raise ValueError("Appearance embedding dimension changed; reset the camera cache")

    def remember(self, identity: str, embedding: np.ndarray, *, now: float | None = None) -> None:
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("Appearance identity must be a nonempty string")
        identity = identity.strip()
        vector = _unit(embedding)
        instant = self._now(now)
        self.expire(now=instant)
        self._check_dimension(vector)
        existing = self._entries.get(identity)
        if existing is not None:
            combined = self.update_alpha * vector + (1 - self.update_alpha) * existing.embedding
            # Opposite prototypes must not leave an invalid zero-length centroid.
            if float(np.linalg.norm(combined)) > 1e-8:
                vector = _unit(combined)
        elif len(self._entries) >= self.max_entries:
            oldest = min(self._entries, key=lambda key: self._entries[key].last_seen)
            del self._entries[oldest]
        self._entries[identity] = _AppearanceEntry(vector.copy(), instant)
        self._dimension = len(vector)

    def match(
        self,
        embedding: np.ndarray,
        *,
        active_identities: Iterable[str] = (),
        eligible: Callable[[str], bool] | None = None,
        now: float | None = None,
    ) -> AppearanceMatch | None:
        vector = _unit(embedding)
        instant = self._now(now)
        self.expire(now=instant)
        self._check_dimension(vector)
        active = set(active_identities)
        # Keep active/ineligible identities as distractors. Removing the best
        # appearance first could let a weaker runner-up inherit its name.
        candidates = list(self._entries.items())
        if not candidates:
            return None
        scores = np.clip(np.stack([entry.embedding for _, entry in candidates]) @ vector, -1, 1)
        order = np.argsort(-scores, kind="stable")
        best = float(scores[order[0]])
        second = float(scores[order[1]]) if len(order) > 1 else -1.0
        separation = best - second
        if best < self.threshold or separation < self.margin or separation <= 0:
            return None
        identity, entry = candidates[int(order[0])]
        if identity in active or (eligible is not None and not eligible(identity)):
            return None
        return AppearanceMatch(identity, best, separation, instant - entry.last_seen)
