"""ByteTrack association with current-frame detection metadata preserved.

The Supervision implementation also uses detections in (0.1, activation_threshold)
for its second association stage. Its new-track threshold is activation + 0.1.
See https://github.com/roboflow/supervision/blob/0.27.0/supervision/tracker/byte_tracker/core.py
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from .types import Detection, TrackedFace


class ByteTracker:
    """Track detection boxes; IDs describe a tracklet, never a verified identity.

    Face mode supplies SCRFD detections; body mode supplies person detections.
    Only bbox and score are used, so body tracking never fabricates landmarks.

    Call ``update([])`` for processed frames without detections so lost tracks
    age. Returned landmarks always belong to an input detection from that frame.
    Reset between independent streams or after reconnecting a camera.
    """

    def __init__(
        self,
        fps: float = 30,
        activation_threshold: float = 0.5,
        lost_track_buffer: int = 30,
        matching_threshold: float = 0.8,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        if not 0.1 < activation_threshold <= 0.9:
            raise ValueError("activation_threshold must be in (0.1, 0.9]")
        if not 0 < matching_threshold <= 1:
            raise ValueError("matching_threshold must be in (0, 1]")
        if lost_track_buffer < 1 or minimum_consecutive_frames < 1:
            raise ValueError("track buffer and minimum consecutive frames must be positive")
        self._tracker = sv.ByteTrack(
            frame_rate=max(1, round(fps)),
            track_activation_threshold=activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=matching_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
        )

    def update(self, detections: list[Detection]) -> list[TrackedFace]:
        boxes = np.asarray([d.bbox for d in detections], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray([d.score for d in detections], dtype=np.float32)
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Tracker detections must have finite boxes and scores")
        if np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError("Tracker boxes must have positive width and height")
        batch = sv.Detections(
            xyxy=boxes,
            confidence=scores,
            class_id=np.zeros(len(detections), dtype=int),
            data={"source_index": np.arange(len(detections), dtype=int)},
        )
        tracked = self._tracker.update_with_detections(batch)
        if not len(tracked):
            return []
        return [
            TrackedFace(track_id=int(track_id), detection=detections[int(index)])
            for track_id, index in zip(tracked.tracker_id, tracked.data["source_index"])
        ]

    def reset(self) -> None:
        self._tracker.reset()
