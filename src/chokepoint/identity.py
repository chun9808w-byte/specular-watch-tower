"""Local enrollment gallery and conservative, session-local tracklet recognition."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("An embedding must be a nonempty, finite, one-dimensional vector.")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("An embedding must have nonzero finite length.")
    return vector / norm


@dataclass(frozen=True)
class Match:
    identity: str | None
    similarity: float
    margin: float


class Gallery:
    """One normalized centroid per identity, bound to one model/preprocessing contract.

    Enrollment sums retain their original magnitude so subsequent samples receive
    equal weight. Recognition uses cosine similarity, not a probability.
    """

    FORMAT_VERSION = 1

    def __init__(self, model_fingerprint: str):
        if not isinstance(model_fingerprint, str) or not model_fingerprint.strip():
            raise ValueError("A nonempty model fingerprint is required.")
        self.model_fingerprint = model_fingerprint
        self._sums: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self._dimension: int | None = None
        self._match_matrix: tuple[tuple[str, ...], np.ndarray] | None = None

    @property
    def identities(self) -> tuple[str, ...]:
        return tuple(sorted(self._sums))

    @property
    def size(self) -> int:
        return len(self._sums)

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def counts(self) -> dict[str, int]:
        """Return enrollment sample counts without exposing stored embeddings."""
        return {name: self._counts[name] for name in self.identities}

    def master_embedding(self, identity: str) -> np.ndarray:
        """Return a defensive copy of an identity's normalized enrollment centroid."""
        return _unit(self._sums[identity]).copy()

    def embedding_sum(self, identity: str) -> np.ndarray:
        """Return a copy of the sum used to weight future reference samples equally."""
        return self._sums[identity].copy()

    def remove(self, identity: str) -> None:
        if identity not in self._sums:
            raise KeyError(identity)
        del self._sums[identity]
        del self._counts[identity]
        self._match_matrix = None
        if not self._sums:
            self._dimension = None

    def _check_dimension(self, embedding: np.ndarray) -> None:
        if self._dimension is not None and embedding.size != self._dimension:
            raise ValueError(
                f"Embedding dimension {embedding.size} does not match gallery dimension "
                f"{self._dimension}. Use the same recognition model for enrollment and recognition."
            )

    def add(self, identity: str, embedding: np.ndarray) -> None:
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("An enrollment identity must be a nonempty string.")
        identity = identity.strip()
        embedding = _unit(embedding)
        self._check_dimension(embedding)
        combined = self._sums.get(identity, np.zeros_like(embedding)) + embedding
        _unit(combined)  # Reject a cancelling centroid before mutating enrollment.
        self._sums[identity] = combined
        self._counts[identity] = self._counts.get(identity, 0) + 1
        self._dimension = embedding.size
        self._match_matrix = None

    def match(self, embedding: np.ndarray, threshold: float = 0.5, margin: float = 0.08) -> Match:
        if not np.isfinite(threshold) or not -1 <= threshold <= 1:
            raise ValueError("Cosine threshold must be between -1 and 1.")
        if not np.isfinite(margin) or not 0 <= margin <= 2:
            raise ValueError("Cosine margin must be between 0 and 2.")
        embedding = _unit(embedding)
        self._check_dimension(embedding)
        if not self._sums:
            return Match(None, 0.0, 0.0)
        if self._match_matrix is None:
            names = self.identities
            self._match_matrix = (names, np.stack([_unit(self._sums[name]) for name in names]))
        names, centroids = self._match_matrix
        similarities = np.clip(centroids @ embedding, -1.0, 1.0)
        order = np.argsort(-similarities, kind="stable")
        best = float(similarities[order[0]])
        second = float(similarities[order[1]]) if len(order) > 1 else -1.0
        separation = best - second
        identity = names[int(order[0])] if best >= threshold and separation >= margin else None
        return Match(identity, best, separation)

    def save(self, path: Path) -> None:
        """Atomically replace a local NPZ file; embeddings are never pickled."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = self.identities
        metadata = json.dumps(
            {
                "format_version": self.FORMAT_VERSION,
                "model_fingerprint": self.model_fingerprint,
                "identities": names,
                "dimension": self._dimension,
            }
        )
        sums = (
            np.stack([self._sums[name] for name in names])
            if names
            else np.empty((0, 0), np.float32)
        )
        counts = np.asarray([self._counts[name] for name in names], dtype=np.int64)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, metadata=np.asarray(metadata), sums=sums, counts=counts)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, model_fingerprint: str) -> Gallery:
        try:
            with np.load(Path(path), allow_pickle=False) as data:
                if set(data.files) != {"metadata", "sums", "counts"}:
                    raise ValueError("Unexpected gallery fields.")
                metadata = json.loads(str(data["metadata"].item()))
                sums = np.asarray(data["sums"], dtype=np.float32)
                counts = data["counts"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read gallery {path}: {exc}") from exc
        if not isinstance(metadata, dict) or metadata.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported gallery format version; rebuild the enrollment gallery.")
        if metadata.get("model_fingerprint") != model_fingerprint:
            raise ValueError(
                "Gallery model fingerprint differs. Re-enroll with the selected recognition model."
            )
        names = metadata.get("identities")
        dimension = metadata.get("dimension")
        if (
            not isinstance(names, list)
            or any(
                not isinstance(name, str) or not name.strip() or name != name.strip()
                for name in names
            )
            or len(set(names)) != len(names)
            or sums.ndim != 2
            or counts.ndim != 1
            or len(sums) != len(names)
            or len(counts) != len(names)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts <= 0)
            or not np.isfinite(sums).all()
        ):
            raise ValueError("Invalid gallery arrays or identity metadata.")
        if names:
            if (
                not isinstance(dimension, int)
                or isinstance(dimension, bool)
                or dimension <= 0
                or sums.shape[1] != dimension
            ):
                raise ValueError("Invalid gallery embedding dimension.")
        elif dimension is not None or sums.shape != (0, 0):
            raise ValueError("Invalid empty gallery dimensions.")
        gallery = cls(model_fingerprint)
        gallery._dimension = dimension
        for index, name in enumerate(names):
            _unit(sums[index])
            gallery._sums[name] = sums[index].copy()
            gallery._counts[name] = int(counts[index])
        return gallery


@dataclass(frozen=True)
class TrackIdentity:
    identity: str | None
    samples: int
    similarity: float
    margin: float
    status: str = "PENDING"
    locked: bool = False
    source: str = "gallery"


@dataclass
class _Tracklet:
    embedding: np.ndarray
    last_seen_frame: int
    samples: int = 0
    candidate: str | None = None
    streak: int = 0
    failed_streak: int = 0
    result: TrackIdentity | None = None


class TrackletStore:
    """Normalized EMA per track; publish identity only after repeated agreement.

    ``alpha`` weights the newest normalized embedding. Only quality-approved
    observations should reach ``update``. IDs must be reset across stream sessions.
    A rejected match or changed candidate immediately removes the exposed identity.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        min_samples: int = 3,
        confirm_matches: int = 2,
        max_idle_frames: int = 90,
        unknown_min_samples: int = 5,
        unknown_threshold: float = 0.38,
        lock_authorized: bool = False,
    ):
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("EMA alpha must be greater than 0 and at most 1.")
        for name, value in (
            ("min_samples", min_samples),
            ("confirm_matches", confirm_matches),
            ("max_idle_frames", max_idle_frames),
            ("unknown_min_samples", unknown_min_samples),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if unknown_min_samples < 3:
            raise ValueError("unknown_min_samples must be at least 3.")
        if not np.isfinite(unknown_threshold) or not -1 <= unknown_threshold <= 1:
            raise ValueError("Unknown cosine threshold must be between -1 and 1.")
        self.alpha = alpha
        self.min_samples = min_samples
        self.confirm_matches = confirm_matches
        self.max_idle_frames = max_idle_frames
        self.unknown_min_samples = unknown_min_samples
        self.unknown_threshold = float(unknown_threshold)
        self.lock_authorized = bool(lock_authorized)
        self._tracks: dict[int, _Tracklet] = {}

    @staticmethod
    def _validate_frame(frame_index: int) -> None:
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
            raise ValueError("Frame index must be a nonnegative integer.")

    def update(
        self,
        track_id: int,
        embedding: np.ndarray,
        frame_index: int,
        gallery: Gallery,
        threshold: float = 0.5,
        margin: float = 0.08,
    ) -> TrackIdentity:
        self._validate_frame(frame_index)
        track = self._tracks.get(track_id)
        if track is not None and frame_index < track.last_seen_frame:
            raise ValueError(
                "Tracklet frame indices must not move backwards; reset on a new stream."
            )
        if (
            track is not None
            and frame_index - track.last_seen_frame <= self.max_idle_frames
            and track.result is not None
            and track.result.locked
        ):
            track.last_seen_frame = frame_index
            return track.result
        embedding = _unit(embedding)
        if track is None or frame_index - track.last_seen_frame > self.max_idle_frames:
            track = _Tracklet(embedding=embedding, last_seen_frame=frame_index)
        elif track.embedding.shape != embedding.shape:
            raise ValueError(
                "Embedding dimension changed within a track; reset the tracklet store."
            )
        else:
            combined = (1.0 - self.alpha) * track.embedding + self.alpha * embedding
            # Opposite vectors can cancel at alpha=.5. Replace with the current
            # observation rather than persisting NaNs or a zero embedding.
            track.embedding = _unit(combined) if np.linalg.norm(combined) > 1e-8 else embedding
        match = gallery.match(track.embedding, threshold=threshold, margin=margin)
        track.last_seen_frame = frame_index
        track.samples += 1
        # Collect candidate agreement from the first clean embedding; sample
        # count and the most recent agreement streak are independent gates.
        candidate = match.identity
        if candidate is None:
            track.candidate, track.streak = None, 0
        elif candidate == track.candidate:
            track.streak += 1
        else:
            track.candidate, track.streak = candidate, 1
        # An old sample budget is insufficient to accuse a newly uncertain
        # track. Require consecutive clean EMA comparisons below the unknown
        # boundary; gray-zone or qualifying matches break this failure streak.
        if gallery.size > 0 and candidate is None and match.similarity < self.unknown_threshold:
            track.failed_streak += 1
        else:
            track.failed_streak = 0
        identity = (
            candidate
            if track.samples >= self.min_samples and track.streak >= self.confirm_matches
            else None
        )
        status = "PENDING"
        if identity is not None:
            status = "AUTHORIZED"
        elif (
            gallery.size > 0
            and track.failed_streak >= self.unknown_min_samples
            and match.similarity < self.unknown_threshold
        ):
            status = "UNAUTHORIZED"
        track.result = TrackIdentity(
            identity,
            track.samples,
            match.similarity,
            match.margin,
            status=status,
            locked=status == "AUTHORIZED" and self.lock_authorized,
        )
        self._tracks[track_id] = track
        return track.result

    def get(self, track_id: int) -> TrackIdentity | None:
        track = self._tracks.get(track_id)
        return track.result if track is not None else None

    def relink(
        self, track_id: int, embedding: np.ndarray, frame_index: int, match: Match
    ) -> TrackIdentity:
        """Attach one strong crop to an already verified, eligible cached session.

        Samples remain the actual number collected on this new track. Prior
        session verification is represented by ``source``, never invented frames.
        The caller owns quality, namespace, TTL and current-permission checks.
        """
        self._validate_frame(frame_index)
        if not self.lock_authorized:
            raise ValueError("Session relinking requires authorized-track locking.")
        if not match.identity or not np.isfinite([match.similarity, match.margin]).all():
            raise ValueError("A verified session match is required for relinking.")
        vector = _unit(embedding)
        result = TrackIdentity(
            match.identity,
            1,
            match.similarity,
            match.margin,
            status="AUTHORIZED",
            locked=True,
            source="session",
        )
        self._tracks[track_id] = _Tracklet(
            embedding=vector.copy(),
            last_seen_frame=frame_index,
            samples=1,
            candidate=match.identity,
            streak=1,
            result=result,
        )
        return result

    def embedding(self, track_id: int) -> np.ndarray | None:
        """Return a detached EMA vector for internal decision deduplication only."""
        track = self._tracks.get(track_id)
        return track.embedding.copy() if track is not None else None

    def retain_visible(self, track_ids) -> set[int]:
        """Forget absent tracks after one missed processed frame.

        ByteTrack can reuse an ID after an occlusion. Fresh evidence is required
        when it reappears; its former identity, lock and EMA must not carry over.
        """
        visible = set(track_ids)
        removed = set(self._tracks) - visible
        for track_id in removed:
            del self._tracks[track_id]
        return removed

    def touch(self, track_id: int, frame_index: int) -> None:
        """Retain an existing visible track without counting a rejected crop."""
        self._validate_frame(frame_index)
        track = self._tracks.get(track_id)
        if track is not None:
            if frame_index < track.last_seen_frame:
                raise ValueError("Tracklet frame indices must not move backwards.")
            track.last_seen_frame = frame_index

    def expire(self, frame_index: int) -> None:
        self._validate_frame(frame_index)
        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if frame_index - track.last_seen_frame <= self.max_idle_frames
        }

    def reset(self) -> None:
        self._tracks.clear()
