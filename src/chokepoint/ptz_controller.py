"""Bounded, asynchronous ONVIF motor control, independent of inference threads.

Constructing a worker does no network I/O. Automatic excursions have a worker
watchdog so a stalled inference loop cannot leave the doorway unattended.
"""

from __future__ import annotations

import importlib.util
import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .config import PTZConfig

_ERRORS = {
    "libraries": "ONVIF control libraries are missing. Run Setup.cmd to install camera control.",
    "profile": "The camera did not provide a usable ONVIF PTZ media profile.",
    "movement": "This camera does not advertise supported ONVIF pan/tilt movement.",
    "preset": "The configured home preset was not found. Save that preset in the camera app first.",
    "preset_rejected": (
        "The camera rejected the doorway preset. "
        "Save a working doorway preset in the camera app, then retry."
    ),
    "home_unconfirmed": (
        "The camera did not confirm reaching its saved home position. "
        "Check the camera position and control connection before retrying."
    ),
    "home_unavailable": (
        "The camera's starting position could not be saved. "
        "Check its ONVIF position support and connection before starting tracking."
    ),
    "connect": "PTZ connection failed. Check the camera account, ONVIF port and local network.",
    "command": "PTZ command failed. Check the camera account and camera control connection.",
}


class PTZControlError(RuntimeError):
    def __init__(self, code: str):
        self.code = code if code in _ERRORS else "command"
        super().__init__(_ERRORS[self.code])


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _space(spaces, name):
    for value in _field(spaces, name, []) or []:
        x, y = _field(value, "XRange"), _field(value, "YRange")
        try:
            bounds = tuple(float(_field(axis, edge)) for axis in (x, y) for edge in ("Min", "Max"))
            if (
                all(math.isfinite(v) for v in bounds)
                and bounds[0] < 0 < bounds[1] and bounds[2] < 0 < bounds[3]
            ):
                return str(_field(value, "URI")), bounds
        except (TypeError, ValueError):
            continue
    return None


class ONVIFPTZClient:
    """Synchronous adapter; instantiate/call only in the owned worker thread.

    Uses bundled WSDLs from onvif-zeep-async with Zeep's synchronous transport.
    This avoids an event loop on the AI thread and sets explicit request limits.
    """

    def __init__(self, config, *, host, username, password, stop_event=None, services=None):
        self.config = config.model_copy(deep=True)
        self._stop = stop_event or threading.Event()
        self._session = None
        if services is None:
            services = self._connect(host, username, password)
        self._ptz, media, device = services
        profiles = media.GetProfiles()
        self._profile = next(
            (p for p in profiles if _field(p, "PTZConfiguration") is not None), None
        )
        if self._profile is None:
            raise PTZControlError("profile")
        self._token = _field(self._profile, "token")
        configuration = _field(self._profile, "PTZConfiguration")
        options = self._ptz.GetConfigurationOptions(
            ConfigurationToken=_field(configuration, "token")
        )
        spaces = _field(options, "Spaces")
        self._absolute = _space(spaces, "AbsolutePanTiltPositionSpace")
        self._relative = _space(spaces, "RelativePanTiltTranslationSpace")
        self._continuous = _space(spaces, "ContinuousPanTiltVelocitySpace")
        self._model = "ONVIF camera"
        if device is not None:
            try:
                self._model = str(_field(device.GetDeviceInformation(), "Model", self._model))
            except Exception:
                pass
        self._presets = []
        self._preset_positions = {}
        self._read_presets()

    def _connect(self, host, username, password):
        try:
            import requests
            from zeep import Client, Settings
            from zeep.transports import Transport
            from zeep.wsse.username import UsernameToken

            spec = importlib.util.find_spec("onvif")
            roots = [Path(p) for p in (spec.submodule_search_locations or [])] if spec else []
            folders = [p for root in roots for p in (root / "wsdl", root, root.parent / "wsdl")]
            wsdl = next((p for p in folders if (p / "devicemgmt.wsdl").is_file()), None)
            if wsdl is None:
                raise PTZControlError("libraries")
            self._session = requests.Session()
            self._session.trust_env = False
            transport = Transport(
                session=self._session, timeout=self.config.request_timeout_seconds,
                operation_timeout=self.config.request_timeout_seconds,
            )
            token = UsernameToken(username, password, use_digest=True)
            bindings = {
                "devicemgmt": ("http://www.onvif.org/ver10/device/wsdl", "DeviceBinding"),
                "media": ("http://www.onvif.org/ver10/media/wsdl", "MediaBinding"),
                "ptz": ("http://www.onvif.org/ver20/ptz/wsdl", "PTZBinding"),
            }
            netloc = f"[{host}]:{self.config.port}" if ":" in host else f"{host}:{self.config.port}"

            def service(name, endpoint):
                parsed = urlsplit(endpoint)
                endpoint = urlunsplit((
                    parsed.scheme if parsed.scheme in {"http", "https"} else "http",
                    netloc, parsed.path, parsed.query, "",
                ))
                namespace, binding = bindings[name]
                client = Client(
                    str(wsdl / f"{name}.wsdl"), wsse=token, transport=transport,
                    settings=Settings(strict=False, xml_huge_tree=False),
                )
                return client.create_service(f"{{{namespace}}}{binding}", endpoint)

            device = service("devicemgmt", f"http://{netloc}/onvif/device_service")
            capabilities = device.GetCapabilities(Category=["All"])
            media_address = _field(_field(capabilities, "Media"), "XAddr")
            ptz_address = _field(_field(capabilities, "PTZ"), "XAddr")
            if not media_address or not ptz_address:
                raise PTZControlError("profile")
            return service("ptz", ptz_address), service("media", media_address), device
        except ImportError:
            raise PTZControlError("libraries") from None

    def _read_presets(self):
        values = self._ptz.GetPresets(ProfileToken=self._token) or []
        self._presets = [
            {"token": str(_field(value, "token", "")), "name": str(_field(value, "Name", ""))}
            for value in values[:32]
        ]
        self._preset_positions = {
            str(_field(value, "token", "")): self._position(_field(value, "PTZPosition"))
            for value in values[:32]
        }

    @staticmethod
    def _position(value):
        point = _field(value, "PanTilt")
        try:
            result = (float(_field(point, "x")), float(_field(point, "y")))
            return result if all(map(math.isfinite, result)) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def probe(self):
        self._read_presets()
        return {
            "model": self._model, "presets": list(self._presets),
            "relative_move": self._relative is not None,
            "continuous_move": self._continuous is not None,
            "relative_move_units": {
                "pan": self._relative_units(0), "tilt": self._relative_units(1),
            } if self._relative else None,
            "calibration": (
                "Relative movement uses camera units; normalized ratios require calibration."
            ),
        }

    def _relative_units(self, axis):
        selected = self.config.relative_move_units
        if selected != "auto":
            return selected
        # The C200 reports angular ranges even with TranslationGenericSpace:
        # x [-170,170], y [-32,35]. Treating these as normalized turns a 10-degree
        # request into a sub-degree no-op. Other cameras retain their calibrated
        # normalized mapping; a generic space URI alone does not identify units.
        if self._relative:
            bounds = self._relative[1][axis*2:axis*2+2]
            if self._model.strip().casefold() == "tapo c200" and max(map(abs, bounds)) > 1:
                return "degrees"
        return "normalized"

    @staticmethod
    def _vector(space, x, y):
        uri, (xmin, xmax, ymin, ymax) = space
        return {"x": max(xmin, min(xmax, x)), "y": max(ymin, min(ymax, y)), "space": uri}

    def moveMotor(self, pan, tilt):
        if self._relative is not None:
            x = (
                pan if self._relative_units(0) == "degrees"
                else pan*self.config.pan_units_per_degree
            )
            y = (
                tilt if self._relative_units(1) == "degrees"
                else tilt*self.config.tilt_units_per_degree
            )
            self._ptz.RelativeMove(
                ProfileToken=self._token,
                Translation={"PanTilt": self._vector(self._relative, x, y)},
            )
            return
        if self._continuous is None:
            raise PTZControlError("movement")
        x = pan * self.config.pan_units_per_degree
        y = tilt * self.config.tilt_units_per_degree
        # A device-side timeout bounds movement even if the connection disappears.
        # The finally Stop also covers a request that moved before raising.
        try:
            self._ptz.ContinuousMove(
                ProfileToken=self._token,
                Velocity={"PanTilt": self._vector(self._continuous, x, y)},
                Timeout=timedelta(seconds=1),
            )
            self._stop.wait(0.25)
        finally:
            self._ptz.Stop(ProfileToken=self._token, PanTilt=True, Zoom=False)

    def gotoHome(self):
        self._read_presets()
        if self.config.home_preset_id not in {p["token"] for p in self._presets}:
            raise PTZControlError("preset")
        try:
            self._ptz.GotoPreset(ProfileToken=self._token, PresetToken=self.config.home_preset_id)
        except Exception:
            raise PTZControlError("preset_rejected") from None
        self._wait_for_home()

    def _home_vector(self, value):
        if not isinstance(value, dict) or self._absolute is None:
            raise PTZControlError("home_unavailable")
        try:
            x, y = float(value["x"]), float(value["y"])
            uri, (xmin, xmax, ymin, ymax) = self._absolute
            if (
                not math.isfinite(x) or not math.isfinite(y)
                or not xmin <= x <= xmax or not ymin <= y <= ymax
                or value.get("space") != uri
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise PTZControlError("home_unavailable") from None
        return {"x": x, "y": y, "space": uri}

    def captureHome(self):
        """Read the starting position without moving or overwriting camera presets."""
        try:
            status = self._ptz.GetStatus(ProfileToken=self._token)
            point = _field(_field(status, "Position"), "PanTilt")
            if _field(_field(status, "MoveStatus"), "PanTilt") != "IDLE":
                raise PTZControlError("home_unavailable")
            return self._home_vector({
                "x": _field(point, "x"), "y": _field(point, "y"),
                "space": _field(point, "space"),
            })
        except PTZControlError:
            raise
        except Exception:
            raise PTZControlError("home_unavailable") from None

    def gotoPosition(self, position):
        point = self._home_vector(position)
        self._ptz.AbsoluteMove(ProfileToken=self._token, Position={"PanTilt": point})
        self._wait_for_home(expected=(point["x"], point["y"]))

    def _wait_for_home(self, timeout=15.0, expected=None):
        """Keep the movement guard until arrival, not merely the command ACK.

        Two idle readings prevent a transient status from releasing the guard.
        Preset coordinates, when present, must also match; some cameras report
        IDLE before the motor starts. All waits are interruptible on shutdown.
        """
        expected = (
            self._preset_positions.get(self.config.home_preset_id) if expected is None else expected
        )
        tolerances = tuple(
            1.0 if self._relative_units(axis) == "degrees" else .01 for axis in (0, 1)
        )
        deadline = time.monotonic() + timeout
        idle_readings = 0
        while not self._stop.wait(.2):
            if time.monotonic() >= deadline:
                break
            try:
                status = self._ptz.GetStatus(ProfileToken=self._token)
            except Exception:
                raise PTZControlError("home_unconfirmed") from None
            position = self._position(_field(status, "Position"))
            idle = _field(_field(status, "MoveStatus"), "PanTilt") == "IDLE"
            at_target = expected is None or (
                position is not None
                and all(abs(actual-target) <= tolerance for actual, target, tolerance
                        in zip(position, expected, tolerances, strict=True))
            )
            idle_readings = idle_readings + 1 if idle and at_target else 0
            if idle_readings >= 2:
                return
        raise PTZControlError("home_unconfirmed")

    def close(self):
        if self._session is not None:
            self._session.close()


@dataclass(frozen=True)
class _Command:
    kind: str
    pan: float = 0
    tilt: float = 0
    manual: bool = False


class TapoPTZWorker:
    """Latest-command-only queue, lazy connection, cooldown and movement guard."""

    def __init__(
        self, config: PTZConfig, *, host="", username="", password="", client_factory=None,
        clock=time.monotonic, initial_at_home=True, startup_home=True, initial_home_position=None,
        initial_scan_state=None,
    ):
        self.config = config.model_copy(deep=True)
        self._clock = clock
        self._condition = threading.Condition(threading.RLock())
        self._stop = threading.Event()
        self._factory = client_factory or (lambda: ONVIFPTZClient(
            self.config, host=host or self.config.host, username=username, password=password,
            stop_event=self._stop,
        ))
        self._redact = tuple(value for value in (username, password) if value)
        self._client = None
        self._pending = None
        self._active = False
        self._active_kind = None
        self._active_manual = False
        self._settle_until = 0.0
        self._last_start = -math.inf
        self._manual_until = 0.0
        self._at_home = bool(initial_at_home)
        self._startup_home = bool(startup_home)
        self._home_position = (
            dict(initial_home_position) if initial_home_position is not None else None
        )
        self._auto = bool(config.enabled and config.auto_tracking)
        self._scan_started = None
        self._returning_home = False
        self._dwell_until = 0.0
        self._home_retry_at = 0.0
        self._policy_generation = 0
        if isinstance(initial_scan_state, dict):
            for field in ("scan_started", "dwell_until", "home_retry_at", "manual_until"):
                value = initial_scan_state.get(field)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    setattr(self, "_" + field, float(value))
            self._returning_home = bool(initial_scan_state.get("returning_home", False))
        self._status = "idle"
        self._error = None
        self._probe = {}
        self._last_command = None
        self._dropped = 0
        self._thread = threading.Thread(target=self._run, name="camera-ptz", daemon=True)
        self._thread.start()

    @property
    def auto_enabled(self):
        with self._condition:
            return self._auto

    @property
    def at_home_position(self):
        with self._condition:
            return self._at_home

    @property
    def at_home(self):
        return self.at_home_position

    def set_auto_tracking(self, enabled):
        with self._condition:
            self._auto = bool(enabled and self.config.enabled and not self._stop.is_set())
            if not self._auto:
                self._cancel_scan()
            if (
                self._pending is not None and not self._pending.manual
                and self._pending.kind not in {"probe", "capture_home"}
                and (not self._auto or self._pending.kind == "move")
            ):
                self._pending = None
                self._dropped += 1
            self._condition.notify_all()
            return self._auto

    def _cancel_scan(self):
        """Called with the condition held; manual controls supersede automation."""
        self._scan_started = None
        self._returning_home = False
        self._dwell_until = self._home_retry_at = 0.0
        self._policy_generation += 1

    def _watchdog(self, now):
        """Run under the condition, independently of arrivals of video frames."""
        if (not self._auto or now < self._manual_until or self._stop.is_set()
                or self._manual_command_waiting()):
            return
        if not self._returning_home and now >= self._dwell_until:
            if self._scan_started is None and not self._at_home:
                self._scan_started = now
            if (self._scan_started is not None
                    and now - self._scan_started >= self.config.max_follow_seconds):
                self._returning_home = True
        if (self._returning_home and self._active_kind != "home"
                and now >= self._home_retry_at):
            if self._pending is None or self._pending.kind in {"move", "probe", "capture_home"}:
                if self._pending is not None:
                    self._dropped += 1
                self._pending = _Command("home")

    def _manual_command_waiting(self):
        return self._active_manual or (
            self._pending is not None and self._pending.manual
            and self._pending.kind in {"move", "home"}
        )

    def _scan_snapshot(self, now):
        if not self._auto:
            phase = "disabled"
        elif now < self._manual_until or self._manual_command_waiting():
            phase = "manual"
        elif self._returning_home:
            phase = "returning_home"
        elif now < self._dwell_until:
            phase = "home_dwell"
        else:
            phase = "following" if self._scan_started is not None else "idle"
        return {
            "scan_phase": phase,
            "scan_remaining_seconds": (
                round(max(0, self.config.max_follow_seconds - (now-self._scan_started)), 2)
                if self._scan_started is not None else None
            ),
            "home_dwell_remaining_seconds": round(max(0, self._dwell_until-now), 2),
            # Monotonic timestamps only transfer between workers in this process.
            "scan_state": {
                "scan_started": self._scan_started, "returning_home": self._returning_home,
                "dwell_until": self._dwell_until, "home_retry_at": self._home_retry_at,
                "manual_until": self._manual_until,
            },
        }

    def _submit(self, command):
        with self._condition:
            if self._stop.is_set():
                return False
            if command.kind not in {"probe", "capture_home"}:
                if not self.config.enabled:
                    return False
                if command.manual:
                    self._cancel_scan()
                    self._manual_until = self._clock() + self.config.manual_override_seconds
                elif (not self._auto or self._clock() < self._manual_until
                      or self._manual_command_waiting()):
                    return False
                else:
                    now = self._clock()
                    self._watchdog(now)
                    if command.kind == "move":
                        if self._returning_home or now < self._dwell_until:
                            return False
                        if self._scan_started is None:
                            self._scan_started = now
                    elif command.kind == "home":
                        self._returning_home = True
                        # Repeated frame requests must not defeat the retry delay.
                        if now < self._home_retry_at or self._active_kind == "home":
                            return False
            if self._pending is not None:
                self._dropped += 1
            self._pending = command
            self._condition.notify_all()
            return True

    def submit_move(self, pan, tilt, manual=False):
        pan, tilt = float(pan), float(tilt)
        if not math.isfinite(pan) or not math.isfinite(tilt):
            raise ValueError("PTZ steps must be finite numbers.")
        if abs(pan) > self.config.pan_step_degrees or abs(tilt) > self.config.tilt_step_degrees:
            raise ValueError("PTZ movement exceeds the configured small step size.")
        if pan == 0 and tilt == 0:
            return False
        return self._submit(_Command("move", pan, tilt, bool(manual)))

    def submit_home(self, manual=False):
        return self._submit(_Command("home", manual=bool(manual)))

    def submit_probe(self):
        return self._submit(_Command("probe", manual=True))

    def submit_capture_home(self):
        """Prepare the stream's fixed starting anchor without issuing a movement."""
        return self._submit(_Command("capture_home", manual=True))

    def is_camera_moving(self):
        with self._condition:
            return self._active or self._clock() < self._settle_until

    def _label(self, value, limit=80):
        value = re.sub(r"[\x00-\x1f\x7f]", "", str(value))
        value = re.sub(r"(?i)\b(?:rtsps?|https?)://\S+", "[redacted]", value)
        for secret in self._redact:
            value = value.replace(secret, "[redacted]")
        return value[:limit]

    def _probe_snapshot(self, probe):
        raw_units = probe.get("relative_move_units")
        units = {
            axis: raw_units.get(axis) if raw_units.get(axis) in {"degrees", "normalized"} else None
            for axis in ("pan", "tilt")
        } if isinstance(raw_units, dict) else None
        return {
            "model": self._label(probe.get("model", "ONVIF camera")),
            "relative_move": bool(probe.get("relative_move")),
            "continuous_move": bool(probe.get("continuous_move")),
            "relative_move_units": units,
            "presets": [
                {"token": self._label(p.get("token", ""), 64),
                 "name": self._label(p.get("name", ""))}
                for p in probe.get("presets", [])[:32] if isinstance(p, dict)
            ],
        }

    def snapshot(self):
        with self._condition:
            return {
                "enabled": self.config.enabled, "auto_tracking": self._auto,
                "at_home_position": self._at_home, "moving": self.is_camera_moving(),
                "manual_override_remaining": round(max(0, self._manual_until - self._clock()), 2),
                "manual_override": bool(self._manual_command_waiting()),
                "connected": self._client is not None, "status": self._status,
                "pending": self._pending.kind if self._pending is not None else None,
                "last_command": self._last_command, "dropped_commands": self._dropped,
                "home_source": "startup" if self._startup_home else "preset",
                "home_ready": self._home_position is not None if self._startup_home else True,
                "home_position": dict(self._home_position) if self._home_position else None,
                **self._scan_snapshot(self._clock()),
                "error": self._error, **self._probe,
            }

    def _run(self):
        try:
            while not self._stop.is_set():
                with self._condition:
                    self._watchdog(self._clock())
                    if self._pending is None:
                        self._condition.wait(0.2)
                        continue
                    if self._client is None:
                        self._status = "connecting"
                        connect = True
                    else:
                        connect = False
                        command = self._pending
                        if (command.kind not in {"probe", "capture_home"}
                                and not command.manual
                                and (not self._auto or self._clock() < self._manual_until)):
                            self._pending = None
                            continue
                        # Returning to the doorway takes priority over a user-
                        # configured slow follow cadence, while respecting the
                        # motor's minimum interval and stabilization guard.
                        cooldown = (.5 if command.kind == "home" and not command.manual
                                    else self.config.cooldown_seconds)
                        wait = max(self._last_start + cooldown,
                                   self._settle_until) - self._clock()
                        if command.kind not in {"probe", "capture_home"} and wait > 0:
                            self._condition.wait(min(wait, 0.2))
                            continue
                        self._pending = None
                        readonly = command.kind in {"probe", "capture_home"}
                        self._status = "probing" if readonly else "moving"
                        if not readonly:
                            self._active = True
                            self._active_kind = command.kind
                            self._active_manual = command.manual
                            self._last_start = self._clock()
                            # A failed request may still have moved the camera.
                            # Only a confirmed home completion restores this flag.
                            self._at_home = False
                        self._last_command = command.kind
                        policy_generation = self._policy_generation
                if connect:
                    client = None
                    try:
                        client = self._factory()
                        if self._startup_home and self._home_position is None:
                            position = client.captureHome()
                            with self._condition:
                                self._home_position = dict(position)
                        with self._condition:
                            self._client = client
                            self._error = None
                            self._status = "idle"
                    except Exception as exc:
                        if client is not None:
                            try:
                                client.close()
                            except Exception:
                                pass
                        with self._condition:
                            self._pending = None
                            code = exc.code if isinstance(exc, PTZControlError) else "connect"
                            self._error = _ERRORS[code]
                            self._status = "error"
                            if self._returning_home:
                                self._home_retry_at = self._clock() + 1.0
                    continue
                if self._stop.is_set():
                    break
                try:
                    if command.kind == "probe":
                        result = self._probe_snapshot(self._client.probe())
                        with self._condition:
                            self._probe = result
                    elif command.kind == "capture_home":
                        pass  # Captured during connection, before any movement.
                    elif command.kind == "home":
                        if self._startup_home:
                            if self._home_position is None:
                                raise PTZControlError("home_unavailable")
                            self._client.gotoPosition(dict(self._home_position))
                        else:
                            self._client.gotoHome()
                        with self._condition:
                            self._at_home = True
                            if (not command.manual and self._auto
                                    and policy_generation == self._policy_generation):
                                self._scan_started = None
                                self._returning_home = False
                                self._dwell_until = (self._clock() + self.config.settle_seconds
                                                     + self.config.home_dwell_seconds)
                    else:
                        self._client.moveMotor(
                            -command.pan if self.config.invert_pan else command.pan,
                            -command.tilt if self.config.invert_tilt else command.tilt,
                        )
                        with self._condition:
                            self._at_home = False
                    with self._condition:
                        self._error = None
                        self._status = "idle"
                except Exception as exc:
                    with self._condition:
                        code = exc.code if isinstance(exc, PTZControlError) else "command"
                        self._error = _ERRORS[code]
                        self._status = "error"
                        if command.kind == "home" and self._returning_home:
                            self._home_retry_at = self._clock() + 1.0
                finally:
                    with self._condition:
                        if command.kind not in {"probe", "capture_home"}:
                            self._settle_until = self._clock() + self.config.settle_seconds
                            self._active = False
                            self._active_kind = None
                            self._active_manual = False
                        self._condition.notify_all()
        finally:
            client = self._client
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            with self._condition:
                self._status = "closed"
                self._pending = None
                self._active = self._active_manual = False
                self._active_kind = None

    def close(self, timeout=1.0):
        self._stop.set()
        with self._condition:
            self._pending = None
            self._auto = False
            self._condition.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=max(0, min(float(timeout), 2)))
        return not self._thread.is_alive()
