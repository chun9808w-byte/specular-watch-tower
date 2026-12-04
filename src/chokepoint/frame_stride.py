"""Bounded preview/inference scheduling; predictions are display-only evidence."""

from __future__ import annotations

import copy
import threading
import time

import numpy as np


class StridedFramePump:
    """Preview each sampled frame; offer every Nth frame through one latest slot.

    A slow detector never builds a backlog. The camera worker alone owns model,
    tracking and identity updates. This thread only captures and publishes JPEGs.
    """

    def __init__(self, source, stop_event, publish, *, fps=20, stride=3):
        self.source, self.stop_event, self.publish = source, stop_event, publish
        self.period, self.stride = 1 / max(1, fps), max(1, int(stride))
        self._halt = threading.Event()
        self._condition = threading.Condition()
        self._pending = None
        self._finished = False
        self._error = None
        self.sampled_frames = self.skipped_frames = self.superseded_frames = 0
        self.thread = threading.Thread(target=self._run, name="camera-preview", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        epoch, phase = None, 0
        try:
            while not self._halt.is_set() and not self.stop_event.is_set():
                started = time.perf_counter()
                packet = self.source.read(self._halt)
                if packet is None or self._halt.is_set() or self.stop_event.is_set():
                    break
                if packet.epoch != epoch:
                    epoch, phase = packet.epoch, 0
                scheduled = phase % self.stride == 0
                phase += 1
                with self._condition:
                    self.sampled_frames += 1
                    self.skipped_frames += int(not scheduled)
                    if scheduled:
                        self.superseded_frames += int(self._pending is not None)
                        self._pending = packet
                        self._condition.notify_all()
                self.publish(packet)
                self._halt.wait(max(0.0, started + self.period - time.perf_counter()))
        except Exception as exc:
            with self._condition:
                self._error = exc
        finally:
            with self._condition:
                self._finished = True
                self._condition.notify_all()

    def read(self, stop_event):
        with self._condition:
            while self._pending is None:
                if stop_event.is_set() or self._halt.is_set():
                    return None
                if self._error:
                    raise self._error
                if self._finished:
                    return None
                self._condition.wait(0.05)
            packet, self._pending = self._pending, None
            return packet

    def close(self, timeout=1):
        self._halt.set()
        with self._condition:
            self._condition.notify_all()
        self.thread.join(timeout=timeout)


class BodyPreviewPrediction:
    """Extrapolate recent body boxes, never faces or recognition evidence."""

    def __init__(self):
        self._context = None
        self._previous = {}
        self._faces = []
        self._time = 0.0
        self._sequence = None
        self._velocity = {}

    def observe(self, packet, faces, context):
        previous = self._previous if context == self._context else {}
        dt = packet.decoded_at - self._time
        self._velocity = {}
        for face in faces:
            key = face["track_id"]
            if key in previous and 0.001 < dt < 1.0:
                velocity = (np.asarray(face["bbox"]) - previous[key]) / dt
                # Bound visual travel; an ID jump must not fling a box across the screen.
                limit = max(packet.image.shape[:2]) * 0.5
                self._velocity[key] = np.clip(velocity, -limit, limit)
        self._previous = {f["track_id"]: np.asarray(f["bbox"]).copy() for f in faces}
        self._faces = copy.deepcopy(faces)
        self._context, self._time, self._sequence = context, packet.decoded_at, packet.sequence

    def faces(self, packet, context):
        age = packet.decoded_at - self._time
        if context != self._context or age < 0 or age > 0.6:
            return []
        height, width = packet.image.shape[:2]
        output = []
        for original in self._faces:
            face = copy.deepcopy(original)
            intermediate = packet.sequence != self._sequence
            if intermediate and face.get("tracking_kind") != "body":
                continue
            if intermediate:
                box = np.asarray(face["bbox"], dtype=float)
                box += self._velocity.get(face["track_id"], 0) * min(age, 0.2)
                box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                face["bbox"] = box.tolist()
                face["face_bbox"] = None
                face["keypoints"] = None
                face["face_visible"] = False
                face["embedded"] = False
                face["preview_predicted"] = True
            output.append(face)
        return output
