"""Vectorised SFace gallery matching; competing scores are grouped by identity."""

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Match:
    name: str = "Unknown"
    score: float = -1.0
    runner_up: float = -1.0
    status: str = "unknown"


class Gallery:
    def __init__(self, people):
        self.names, vectors = [], []
        dimension = None
        for name, emb in people:
            vector = np.asarray(emb, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(vector).all() or norm <= 1e-8:
                continue
            if dimension is None:
                dimension = vector.size
            if vector.size != dimension:
                continue
            self.names.append(name)
            vectors.append(vector / norm)
        self.matrix = (
            np.stack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
        )

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        for name, vector in zip(self.names, self.matrix):
            label = name.encode("utf-8")
            digest.update(len(label).to_bytes(4, "little"))
            digest.update(label)
            digest.update(vector.tobytes())
        return digest.digest()

    def match(self, embedding, threshold=0.40, margin=0.06):
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if not self.names or not np.isfinite(vec).all() or norm <= 1e-8:
            return Match()
        if vec.size != self.matrix.shape[1]:
            return Match()
        scores = self.matrix @ (vec / norm)
        identity_scores = {}
        for name, score in zip(self.names, scores):
            identity_scores[name] = max(identity_scores.get(name, -1.0), float(score))
        ranked = sorted(identity_scores.items(), key=lambda item: item[1], reverse=True)
        name, score = ranked[0]
        runner = ranked[1][1] if len(ranked) > 1 else -1.0
        if score < threshold:
            return Match("Unknown", score, runner, "unknown")
        if score - runner < margin:
            return Match("Unknown", score, runner, "uncertain")
        return Match(name, score, runner, "known")
