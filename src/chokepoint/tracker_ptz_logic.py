"""Model-driven centering and bounded lost-target search; no images are retained."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

_PRIORITY = {"UNAUTHORIZED": 0, "DENIED": 0, "PENDING": 1, "UNRECOGNIZED": 1}


@dataclass
class _Target:
    key: tuple
    track_id: str | int | None
    token: tuple
    status: str
    source: str
    center: tuple[float, float]
    head_offset: tuple[float, float] | None = None


def _box(value, width, height):
    try:
        if value is None or len(value) != 4:
            return None
        x1, y1, x2, y2 = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, (x1, y1, x2, y2))) or x1 >= x2 or y1 >= y2:
        return None
    # Preserve partially clipped body geometry to estimate a head outside view.
    if min(x2, width) <= max(x1, 0) or min(y2, height) <= max(y1, 0):
        return None
    return x1, y1, x2, y2


class PTZTracker:
    def __init__(self, worker, config, clock=time.monotonic):
        self.worker, self.config, self.clock = worker, config, clock
        self.reset()

    def reset(self):
        """Forget stream history without making any motor calls."""
        self._target_id = self._target_token = None
        self._last_target_seen = self._active_since = None
        self._home_requested = False
        self._home_retry_at = 0.0
        self._scan_started = None
        self._dwell_until = 0.0
        self._forced_home = False
        self._last_attempt_at = -math.inf
        self._previous_center = self._previous_seen = None
        self._head_offset = self._last_source = None
        self._search_direction = (0, 0)
        self._observed_motion = (0, 0)
        self._motion_seen = (None, None)
        self._search_steps = 0

    def _forget_target(self):
        self._target_id = self._target_token = None
        self._previous_center = self._previous_seen = None
        self._head_offset = self._last_source = None
        self._search_direction = (0, 0)
        self._observed_motion = (0, 0)
        self._motion_seen = (None, None)
        self._search_steps = 0

    def _option(self, name, default):
        if isinstance(self.config, Mapping):
            return self.config.get(name, default)
        return getattr(self.config, name, default)

    def _number(self, name, default, minimum=0):
        try:
            value = float(self._option(name, default))
            return value if math.isfinite(value) and value >= minimum else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _recognized(face):
        return (face.get("status") == "AUTHORIZED" or face.get("face_locked") is True
                or face.get("recognition_status") == "RECOGNIZED")

    def _candidates(self, observations, width, height):
        result = []
        for face in observations:
            if not isinstance(face, Mapping) or self._recognized(face):
                continue
            status = face.get("status", "PENDING")
            if status not in _PRIORITY:
                continue
            track_id = face.get("track_id")
            if not isinstance(track_id, (str, int)) or isinstance(track_id, bool):
                track_id = None
            generation = face.get("track_generation")
            token = (track_id, generation if isinstance(generation, (str, int)) else None)
            body = (
                _box(face.get("bbox"), width, height)
                if face.get("tracking_kind") == "body" else None
            )
            detected = _box(face.get("face_bbox"), width, height)
            if detected is None and body is None and face.get("tracking_kind") != "body":
                if face.get("face_visible") is not False:
                    detected = _box(face.get("bbox"), width, height)
            head_offset = None
            if detected is not None:
                x1, y1, x2, y2 = detected
                center = ((x1+x2)/2, (y1+y2)/2)
                if body is not None:
                    bx1, by1, bx2, by2 = body
                    if not (bx1 <= center[0] <= bx2
                            and by1 <= center[1] <= by1 + .45*(by2-by1)):
                        detected = None
                    else:
                        head_offset = (
                            (center[0]-bx1)/(bx2-bx1), (center[1]-by1)/(by2-by1),
                        )
            if detected is None:
                if body is None:
                    continue
                x1, y1, x2, y2 = body
                offset = self._head_offset if token == self._target_token else None
                hx, hy = offset or (.5, .2)
                center = (x1 + hx*(x2-x1), y1 + hy*(y2-y1))
            else:
                x1, y1, x2, y2 = detected
            center = (max(0, min(width, center[0])), max(0, min(height, center[1])))
            distance = (center[0]/width-.5)**2 + (center[1]/height-.5)**2
            key = (
                _PRIORITY[status],
                0 if token == self._target_token and track_id is not None else 1,
                distance, -(x2-x1)*(y2-y1), str(track_id), x1, y1, x2, y2,
            )
            result.append(_Target(
                key, track_id, token, status,
                "face" if detected is not None else "body", center, head_offset,
            ))
        return result

    def _remember(self, target, width, height, now, busy):
        center = (target.center[0]/width, target.center[1]/height)
        if target.token != self._target_token or target.track_id is None:
            self._forget_target()
        direction = [0, 0]
        motion = list(self._observed_motion)
        seen = list(self._motion_seen)
        for axis, position in enumerate(center):
            outward = -1 if position <= .2 else 1 if position >= .8 else 0
            if (not busy and self._previous_center is not None
                    and self._previous_seen is not None and 0 < now-self._previous_seen <= 1.5):
                delta = position-self._previous_center[axis]
                if abs(delta) >= .005:
                    motion[axis] = 1 if delta > 0 else -1
                    seen[axis] = now
            # Learn before the first motor step, including within the deadzone.
            # Retain that short-lived evidence across motor motion, never learning
            # velocity from camera-induced displacement. Search still requires an
            # actual last observation at the same image edge.
            evidence_age = now-seen[axis] if seen[axis] is not None else math.inf
            if evidence_age > self._number("lost_target_search_seconds", 3):
                motion[axis] = 0
            if outward and motion[axis] == outward:
                direction[axis] = outward
        self._target_id, self._target_token = target.track_id, target.token
        # Camera-induced motion must not become estimated target velocity.
        self._previous_center = None if busy else center
        self._previous_seen = None if busy else now
        self._last_target_seen, self._last_source = now, target.source
        if target.head_offset is not None:
            self._head_offset = target.head_offset
        self._search_direction = tuple(direction)
        self._observed_motion, self._motion_seen = tuple(motion), tuple(seen)
        self._search_steps = 0

    def _result(self, mode, target=None):
        return {
            "mode": mode,
            "target_track_id": target.track_id if target is not None else None,
            "target_status": target.status if target is not None else None,
            "target_source": target.source if target is not None else None,
            "target_center": list(target.center) if target is not None else None,
            "search_steps": self._search_steps, "command": None,
        }

    def _ready(self, snapshot, now):
        return (not snapshot.get("moving") and not snapshot.get("pending")
                and now-self._last_attempt_at >= self._number("cooldown_seconds", .5, .5))

    def _move(self, result, pan, tilt, now):
        self._last_attempt_at = now
        accepted = self.worker.submit_move(pan, tilt, manual=False)
        if accepted is not False:
            if self._scan_started is None:
                self._scan_started = now
            result.update(command="move", pan=pan, tilt=tilt)
            self._previous_center = self._previous_seen = None
        return accepted is not False

    def _request_home(self, result, now):
        self._last_attempt_at = now
        if self.worker.submit_home(manual=False) is not False:
            self._home_requested = True
            self._home_retry_at = now + 1.0
            self._forget_target()
            result["command"] = "home"
        return result

    def _scan_gate(self, snapshot, target, now, busy):
        # The actual motor worker owns the timer, including when inference stops
        # producing frames or this tracker is reset after a stream reconnect.
        phase = snapshot.get("scan_phase")
        if phase is not None:
            if phase in {"returning_home", "home_dwell"}:
                self._forget_target()
                result = self._result(phase)
                result.update({key: snapshot.get(key) for key in (
                    "scan_remaining_seconds", "home_dwell_remaining_seconds",
                )})
                return result
            return None

        # Retain the same bounded behavior for simpler/custom worker adapters.
        if self._home_requested:
            if snapshot.get("at_home_position") and not busy:
                self._home_requested = self._forced_home = False
                self._scan_started = None
                self._dwell_until = now + self._number("home_dwell_seconds", 5, 1)
            else:
                result = self._result("returning_home" if self._forced_home else "home")
                if not busy and now >= self._home_retry_at and self._ready(snapshot, now):
                    self._request_home(result, now)
                return result
        if now < self._dwell_until:
            result = self._result("home_dwell")
            result["home_dwell_remaining_seconds"] = round(self._dwell_until-now, 2)
            return result
        if (self._scan_started is None and target is not None
                and not snapshot.get("at_home_position", False)):
            self._scan_started = now
        if (self._scan_started is not None
                and now-self._scan_started >= self._number("max_follow_seconds", 5, 1)):
            self._forced_home = self._home_requested = True
            self._forget_target()
            # Replace a queued follow immediately, even during an active move;
            # the worker serializes this return after the current command.
            return self._request_home(self._result("returning_home"), now)
        return None

    @staticmethod
    def _proportional_step(position, deadzone_half, maximum):
        """Small corrections near center, full configured step at an image edge."""
        offset = position - .5
        if abs(offset) <= deadzone_half:
            return 0.0
        fraction = min(1.0, max(.1, 2 * abs(offset)))
        return math.copysign(maximum * fraction, offset)

    def update(self, faces, frame_shape, timestamp=None, *, frame_moving=False):
        now = float(self.clock() if timestamp is None else timestamp)
        if not math.isfinite(now):
            raise ValueError("PTZ tracking timestamp must be finite")
        snapshot = self.worker.snapshot()
        automatic = bool(snapshot.get("auto_tracking", self._option("auto_tracking", False)))
        if not automatic or not self._option("enabled", True):
            self.reset()
            return self._result("disabled")
        if self._active_since is None:
            self._active_since = now
        try:
            height, width = map(float, frame_shape[:2])
        except (TypeError, ValueError):
            self._forget_target()
            return self._result("waiting")
        if not all(map(math.isfinite, (height, width))) or min(height, width) <= 0:
            self._forget_target()
            return self._result("waiting")
        observations = [face for face in faces if isinstance(face, Mapping)]
        if any(face.get("track_id") == self._target_id and self._recognized(face)
               for face in observations):
            self._forget_target()
        candidates = self._candidates(observations, width, height)
        target = min(candidates, key=lambda item: item.key) if candidates else None
        override = bool(snapshot.get("manual_override", False))
        try:
            remaining = float(snapshot.get("manual_override_remaining", 0))
            override = override or not math.isfinite(remaining) or remaining > 0
        except (TypeError, ValueError):
            override = True
        if override:
            self._forget_target()
            self._scan_started = None
            self._dwell_until = 0.0
            self._home_requested = self._forced_home = False
            if target is not None:
                self._last_target_seen = now
            return self._result("manual", target)
        busy = bool(frame_moving or snapshot.get("moving") or snapshot.get("pending")
                    or any(face.get("recognition_paused") for face in observations))
        gated = self._scan_gate(snapshot, target, now, busy)
        if gated is not None:
            return gated
        if target is not None:
            self._remember(target, width, height, now, busy)
            result = self._result("follow_"+target.source, target)
            if busy or not self._ready(snapshot, now):
                return result
            half = min(1., self._number("deadzone_fraction", .4))/2
            nx, ny = target.center[0]/width, target.center[1]/height
            pan = self._proportional_step(nx, half, self._number("pan_step_degrees", 10))
            tilt = -self._proportional_step(ny, half, self._number("tilt_step_degrees", 5))
            if pan or tilt:
                self._move(result, pan, tilt, now)
            return result
        reference = (
            self._last_target_seen if self._last_target_seen is not None else self._active_since
        )
        elapsed = now-reference
        search_duration = min(
            self._number("lost_target_search_seconds", 3), self._number("idle_home_seconds", 8),
        )
        search_limit = min(10, int(self._number("lost_target_max_steps", 3)))
        if (self._target_id is not None and 0 <= elapsed < search_duration
                and any(self._search_direction) and self._search_steps < search_limit):
            result = self._result("searching")
            result.update(target_track_id=self._target_id, target_source=self._last_source)
            if not busy and self._ready(snapshot, now):
                dx, dy = self._search_direction
                if self._move(result, dx*self._number("pan_step_degrees", 10),
                              -dy*self._number("tilt_step_degrees", 5), now):
                    self._search_steps += 1
                    result["search_steps"] = self._search_steps
            return result
        if (not self._home_requested and not snapshot.get("at_home_position", False)
                and elapsed >= self._number("idle_home_seconds", 8)
                and not busy and self._ready(snapshot, now)):
            return self._request_home(self._result("home"), now)
        return self._result("home" if self._home_requested else "waiting")
