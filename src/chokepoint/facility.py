"""Recent verified presence and same-frame people detections for facility reviews.

SCRFD supplies face boxes, never body positions. Restricted-zone checks below
therefore use a separately detected person's foot point, and only fresh face/body
associations from the same image can attach a recognition decision to that body.
Current-frame YOLO bodies can be supplied by the face/body pipeline, avoiding a
second detector pass. The optional HOG fallback is a baseline for upright
pedestrians, not a guarantee that occluded or very small people will be detected.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Callable

import cv2
import numpy as np
from pydantic import Field, field_validator, model_validator

from .config import StrictConfig


class FacilitySettings(StrictConfig):
    armed: bool = False
    presence_timeout_seconds: int = Field(30, ge=5, le=600)
    active_lab_session: str = Field("", max_length=160)
    human_detection_enabled: bool = True
    human_detection_fps: float = Field(2, ge=0.2, le=5)
    incident_cooldown_seconds: int = Field(600, ge=1, le=86400)

    @field_validator("active_lab_session")
    @classmethod
    def trim_session(cls, value):
        return value.strip()


def _orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (
        abs(_orientation(a, b, p)) <= 1e-10
        and min(a[0], b[0]) - 1e-10 <= p[0] <= max(a[0], b[0]) + 1e-10
        and min(a[1], b[1]) - 1e-10 <= p[1] <= max(a[1], b[1]) + 1e-10
    )


def _intersects(a, b, c, d):
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    return (
        (ab_c * ab_d < 0 and cd_a * cd_b < 0)
        or _on_segment(a, b, c)
        or _on_segment(a, b, d)
        or _on_segment(c, d, a)
        or _on_segment(c, d, b)
    )


class CameraZone(StrictConfig):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=80)
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=32)
    enabled: bool = True

    @field_validator("name")
    @classmethod
    def valid_name(cls, value):
        if not value.strip():
            raise ValueError("Zone name cannot be blank")
        return value.strip()

    @model_validator(mode="after")
    def valid_polygon(self):
        points = self.polygon
        if any(not math.isfinite(v) or not 0 <= v <= 1 for p in points for v in p):
            raise ValueError("Zone vertices must be finite normalized coordinates in [0,1]")
        if len(set(points)) != len(points):
            raise ValueError("Zone vertices must be distinct; do not repeat the first point")
        edges = list(zip(points, points[1:] + points[:1]))
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)) / 2
        if area < 1e-6:
            raise ValueError("Zone polygon must have nonzero area")
        for i, (a, b) in enumerate(edges):
            for j in range(i + 1, len(edges)):
                if j == i + 1 or i == 0 and j == len(edges) - 1:
                    continue
                if _intersects(a, b, *edges[j]):
                    raise ValueError("Zone polygon must not intersect itself")
        return self


class HOGPeopleDetector:
    """OpenCV's bundled 64x128 upright-person classifier, on CPU only."""

    def __init__(self, max_width: int = 640):
        self.max_width = max_width
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[dict]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_width / width)
        image = (
            frame
            if scale == 1
            else cv2.resize(
                frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
            )
        )
        if image.shape[1] < 64 or image.shape[0] < 128:
            return []
        boxes, scores = self._hog.detectMultiScale(
            image, winStride=(8, 8), padding=(8, 8), scale=1.08, hitThreshold=0.5
        )
        result = []
        for (x, y, w, h), score in zip(boxes, scores):
            result.append(
                {
                    "bbox": [
                        float(x / scale),
                        float(y / scale),
                        float((x + w) / scale),
                        float((y + h) / scale),
                    ],
                    "detection_score": float(score),
                }
            )
        return result


@dataclass
class _DetectorState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    detector: object | None = None
    last_sample: float | None = None


class FacilityMonitor:
    """Bounded recent-sighting presence and throttled, same-frame security checks.

    ``detector_factory`` must return an object with ``detect(frame)`` producing
    dictionaries with full-frame xyxy ``bbox`` and optional ``detection_score``.
    Heavy work runs under only its camera's private lock. Call ``process`` outside
    the shared face-model lock. A sampling skip returns no cached body boxes.
    """

    MAX_PEOPLE = 4096
    MAX_CAMERAS = 10
    MAX_COOLDOWNS = 1024
    MAX_BODIES = 64

    def __init__(
        self,
        settings: FacilitySettings | dict | None = None,
        *,
        detector_factory: Callable = HOGPeopleDetector,
        clock: Callable = time.monotonic,
    ):
        self._lock = threading.RLock()
        self._clock = clock
        self._factory = detector_factory
        self._settings = self._validated_settings(settings)
        self._generation = 0
        self._people: OrderedDict[str, dict] = OrderedDict()
        self._detectors: OrderedDict[str, _DetectorState] = OrderedDict()
        self._cooldowns: OrderedDict[tuple, float] = OrderedDict()

    @staticmethod
    def _validated_settings(settings):
        if settings is None:
            return FacilitySettings()
        if isinstance(settings, FacilitySettings):
            return settings.model_copy(deep=True)
        return FacilitySettings.model_validate(settings)

    @property
    def generation(self):
        """Capture with the face-policy transaction and pass to ``process``."""
        with self._lock:
            return self._generation

    def configure(self, settings: FacilitySettings | dict):
        value = self._validated_settings(settings)
        with self._lock:
            if value != self._settings:
                self._settings = value
                self._generation += 1
                for state in self._detectors.values():
                    state.last_sample = None
            self._expire(self._instant(None))

    def _instant(self, now):
        value = self._clock() if now is None else now
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Facility monotonic time must be finite")
        return float(value)

    @staticmethod
    def _timestamp(timestamp):
        if timestamp is None:
            return datetime.now(UTC).isoformat()
        value = datetime.fromisoformat(timestamp)
        if value.utcoffset() is None:
            raise ValueError("Facility timestamp must include a timezone")
        return value.astimezone(UTC).isoformat()

    def _expire(self, now):
        ttl = self._settings.presence_timeout_seconds
        for identity, person in list(self._people.items()):
            person["observations"] = {
                key: value
                for key, value in person["observations"].items()
                if 0 <= now - value["monotonic"] < ttl
            }
            if not person["observations"]:
                del self._people[identity]
        for key, expires in list(self._cooldowns.items()):
            if now >= expires:
                del self._cooldowns[key]

    def observe_faces(
        self, camera_id: str, camera_name: str, faces: list[dict], now=None, timestamp=None
    ):
        instant = self._instant(now)
        stamp = self._timestamp(timestamp)
        with self._lock:
            self._expire(instant)
            for face in faces:
                identity = face.get("identity")
                if (
                    face.get("status") != "AUTHORIZED"
                    or face.get("appearance_pending") is True
                    or face.get("access_allowed") is not True
                    or not isinstance(identity, str)
                    or not identity.strip()
                    or len(identity) > 160
                ):
                    continue
                profile = face.get("profile") or {}
                if not isinstance(profile, dict):
                    profile = {}
                person = self._people.setdefault(
                    identity, {"identity": identity, "observations": {}}
                )
                for key in ("student_id", "name", "role", "lab_session"):
                    value = profile.get(
                        key, face.get(key, identity if key in {"student_id", "name"} else "")
                    )
                    person[key] = str(value)[:160]
                person["observations"][camera_id] = {
                    "camera_id": camera_id,
                    "camera_name": camera_name,
                    "monotonic": instant,
                    "last_seen": stamp,
                }
                # Even arbitrary callers cannot grow camera references per person without bound.
                while len(person["observations"]) > self.MAX_CAMERAS:
                    oldest = min(
                        person["observations"], key=lambda k: person["observations"][k]["monotonic"]
                    )
                    del person["observations"][oldest]
                self._people.move_to_end(identity)
                while len(self._people) > self.MAX_PEOPLE:
                    self._people.popitem(last=False)

    def snapshot(self, now=None):
        instant = self._instant(now)
        with self._lock:
            self._expire(instant)
            people = []
            for person in self._people.values():
                sightings = sorted(
                    person["observations"].values(), key=lambda x: x["monotonic"], reverse=True
                )
                people.append(
                    {key: value for key, value in person.items() if key != "observations"}
                    | {
                        "last_seen": sightings[0]["last_seen"],
                        "seconds_since_seen": round(max(0, instant - sightings[0]["monotonic"]), 1),
                        "cameras": [
                            {k: v for k, v in sighting.items() if k != "monotonic"}
                            for sighting in sightings
                        ],
                    }
                )
            return {
                "label": "Recently seen",
                "estimated": True,
                "count": len(people),
                "people": people,
                "timeout_seconds": self._settings.presence_timeout_seconds,
                "description": "Registered people recently seen; physical presence is an estimate.",
            }

    def forget_camera(self, camera_id: str):
        with self._lock:
            self._detectors.pop(camera_id, None)
            for identity, person in list(self._people.items()):
                person["observations"].pop(camera_id, None)
                if not person["observations"]:
                    del self._people[identity]
            self._cooldowns = OrderedDict(
                (key, expiry) for key, expiry in self._cooldowns.items() if key[0] != camera_id
            )

    def forget_identity(self, identity: str):
        with self._lock:
            self._people.pop(identity, None)

    def reset(self, *, clear_cooldowns=True):
        """Invalidate sightings and in-flight work; policy edits can keep alert cooldowns."""
        with self._lock:
            self._people.clear()
            self._detectors.clear()
            if clear_cooldowns:
                self._cooldowns.clear()
            self._generation += 1

    @staticmethod
    def _box(value, width, height):
        try:
            box = np.array(value, dtype=np.float64, copy=True)
            if box.shape != (4,) or not np.isfinite(box).all():
                return None
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            if box[2] <= box[0] or box[3] <= box[1]:
                return None
            return box.tolist()
        except (TypeError, ValueError):
            return None

    @classmethod
    def _associate_face(cls, body, faces, width, height):
        x1, y1, x2, y2 = body
        candidates = []
        for face in faces:
            # A tracked body's box is not a face or a new face/body association.
            if face.get("tracking_kind") == "body":
                continue
            box = cls._box(face.get("bbox"), width, height)
            if box is None:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y1 + (y2 - y1) * 0.5:
                candidates.append((face, box))
        # Crowded overlapping bodies/faces do not establish a reliable association.
        return candidates[0] if len(candidates) == 1 else (None, None)

    @classmethod
    def _associate_body(cls, body, faces, width, height):
        """Reuse only an exact current body observation, never a containment guess.

        A caller may preserve ByteTrack's ID in the supplied detector result.
        Otherwise the pipeline's unchanged detector box is its same-frame key.
        Duplicate observations and duplicate body assignments are rejected.
        """
        candidates = []
        body_track_id = body.get("track_id")
        for face in faces:
            if face.get("tracking_kind") != "body":
                continue
            track_box = cls._box(face.get("bbox"), width, height)
            if track_box is None:
                continue
            same_track = (
                body_track_id is not None
                and face.get("track_id") == body_track_id
            )
            if track_box != body["bbox"] and not same_track:
                continue
            face_box = (
                cls._box(face.get("face_bbox"), width, height)
                if face.get("face_visible") is True else None
            )
            candidates.append((face, face_box))
        if candidates:
            return candidates[0] if len(candidates) == 1 else (None, None)
        return cls._associate_face(body["bbox"], faces, width, height)

    def _claim(self, key, now, cooldown):
        expires = self._cooldowns.get(key)
        if expires is not None and now < expires:
            return False
        self._cooldowns[key] = now + cooldown
        self._cooldowns.move_to_end(key)
        while len(self._cooldowns) > self.MAX_COOLDOWNS:
            self._cooldowns.popitem(last=False)
        return True

    def process(
        self,
        frame,
        faces,
        camera_id,
        camera_name,
        zones=(),
        settings=None,
        timestamp=None,
        now=None,
        expected_generation=None,
        detected_bodies=None,
    ):
        """Review current-frame bodies; ``None`` selects the lazy HOG fallback.

        An explicit empty body list means YOLO detected no people in this image;
        it must not trigger another detector or reuse a previous frame's boxes.
        """
        supplied = detected_bodies is not None
        if supplied and not isinstance(detected_bodies, (list, tuple)):
            raise ValueError("Supplied human detections must be a list of current-frame boxes")
        detector_name = "yolo_onnx" if supplied else "opencv_hog_cpu"
        instant = self._instant(now)
        stamp = self._timestamp(timestamp)
        zones = [z if isinstance(z, CameraZone) else CameraZone.model_validate(z) for z in zones]
        zones = [z for z in zones if z.enabled]
        if len(zones) > 20:
            raise ValueError("A camera can have at most 20 enabled restricted zones")
        with self._lock:
            options = self._validated_settings(settings) if settings is not None else self._settings
            generation = self._generation
            empty = {
                "findings": [],
                "human_boxes": [],
                "sampled": False,
                "detector": detector_name,
            }
            if expected_generation is not None and expected_generation != generation:
                return empty
            if not options.human_detection_enabled or not (options.armed or zones):
                return empty
            state = self._detectors.get(camera_id)
            if state is None:
                state = _DetectorState()
                self._detectors[camera_id] = state
                while len(self._detectors) > self.MAX_CAMERAS:
                    self._detectors.popitem(last=False)
            self._detectors.move_to_end(camera_id)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Human detection requires a BGR frame")
        if frame.dtype != np.uint8 or not frame.size:
            raise ValueError("Human detection requires a nonempty uint8 frame")
        height, width = frame.shape[:2]
        with state.lock:
            if (
                state.last_sample is not None
                and 0 <= instant - state.last_sample < 1 / options.human_detection_fps
            ):
                return empty
            state.last_sample = instant
            if supplied:
                detected = detected_bodies
            else:
                if state.detector is None:
                    state.detector = self._factory()
                detected = state.detector.detect(frame)
        bodies = []
        for item in detected[: self.MAX_BODIES]:
            if not isinstance(item, dict):
                continue
            box = self._box(item.get("bbox"), width, height)
            if box is None:
                continue
            score = item.get("detection_score")
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                score = None
            body = {"bbox": box, "detection_score": score}
            if (
                supplied
                and isinstance((track_id := item.get("track_id")), int)
                and not isinstance(track_id, bool)
                and track_id >= 0
            ):
                body["track_id"] = track_id
            bodies.append(body)
        findings = []
        with self._lock:
            if generation != self._generation or self._detectors.get(camera_id) is not state:
                return empty
            self._expire(instant)
            associations = [
                self._associate_body(body, faces, width, height)
                if supplied else self._associate_face(body["bbox"], faces, width, height)
                for body in bodies
            ]
            for body, (face, face_box) in zip(bodies, associations):
                if face is not None and sum(other is face for other, _ in associations) > 1:
                    face, face_box = None, None
                confirmed = bool(
                    face
                    and (
                        face.get("tracking_kind") != "body"
                        or face.get("appearance_pending") is not True
                        and face.get("status") in {"AUTHORIZED", "UNAUTHORIZED"}
                    )
                )
                denied = bool(
                    face
                    and confirmed
                    and (
                        face.get("status") == "UNAUTHORIZED"
                        or face.get("status") == "AUTHORIZED"
                        and face.get("identity")
                        and face.get("access_allowed") is False
                    )
                )
                identity = face.get("identity") if confirmed else None
                base = {
                    "time": stamp,
                    "camera_id": camera_id,
                    "camera_name": camera_name,
                    "bbox": body["bbox"],
                    "face_bbox": face_box,
                    "track_id": face.get("track_id", 0) if face else 0,
                    "identity": identity,
                    "status": "UNAUTHORIZED" if denied else "UNIDENTIFIED",
                    "identity_verified": False,
                    "samples": face.get("samples", 0) if face else 0,
                    "similarity": face.get("similarity") if face else None,
                    "detector": detector_name,
                    "detection_score": body["detection_score"],
                }
                profile = face.get("profile") if face and identity else None
                if isinstance(profile, dict):
                    base["profile"] = {
                        key: value
                        for key in ("student_id", "name", "role", "lab_session")
                        if isinstance((value := profile.get(key)), str) and len(value) <= 160
                    }
                if options.armed and self._claim(
                    (camera_id, "after_hours_intrusion", ""),
                    instant,
                    options.incident_cooldown_seconds,
                ):
                    findings.append(
                        base
                        | {
                            "type": "after_hours_intrusion",
                            "zone_id": "",
                            "zone_name": "",
                            "reason": "A person was detected while Armed Mode was enabled.",
                        }
                    )
                if not denied:
                    continue
                x1, _, x2, y2 = body["bbox"]
                foot = ((x1 + x2) / 2 / width, y2 / height)
                for zone in zones:
                    polygon = np.asarray(zone.polygon, dtype=np.float32)
                    if cv2.pointPolygonTest(polygon, foot, False) < 0:
                        continue
                    if self._claim(
                        (camera_id, "restricted_zone", zone.id),
                        instant,
                        options.incident_cooldown_seconds,
                    ):
                        findings.append(
                            base
                            | {
                                "type": "restricted_zone",
                                "zone_id": zone.id,
                                "zone_name": zone.name,
                                "reason": "A denied person was detected in this zone.",
                            }
                        )
        return {
            "findings": findings,
            "human_boxes": bodies,
            "sampled": True,
            "detector": detector_name,
        }

    @staticmethod
    def annotate(image, zones=(), human_boxes=()):
        """Return an annotated copy. Body boxes must be from this exact source frame."""
        result = image.copy()
        height, width = result.shape[:2]
        for value in zones:
            zone = value if isinstance(value, CameraZone) else CameraZone.model_validate(value)
            if not zone.enabled:
                continue
            points = np.asarray(zone.polygon) * [width, height]
            cv2.polylines(result, [points.astype(np.int32)], True, (170, 80, 220), 2)
            x, y = points[0].astype(int)
            cv2.putText(
                result,
                zone.name,
                (x, max(16, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (170, 80, 220),
                1,
                cv2.LINE_AA,
            )
        for body in human_boxes:
            box = FacilityMonitor._box(body.get("bbox"), width, height)
            if box is None:
                continue
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(result, (x1, y1), (x2, y2), (220, 160, 40), 2)
            cv2.putText(
                result,
                "Person / CPU HOG",
                (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 160, 40),
                1,
                cv2.LINE_AA,
            )
        return result
