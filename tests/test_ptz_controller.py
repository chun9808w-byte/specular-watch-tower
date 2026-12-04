import json
import threading
import time
from types import SimpleNamespace

import pytest

from chokepoint.config import PTZConfig
from chokepoint.dashboard_schema import PTZSettingsUpdate
from chokepoint.ptz_controller import ONVIFPTZClient, PTZControlError, TapoPTZWorker


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, worker, seconds):
        with worker._condition:
            self.value += seconds
            worker._condition.notify_all()


def wait_for(predicate):
    end = time.monotonic() + 2
    while not predicate():
        if time.monotonic() >= end:
            raise AssertionError("PTZ worker did not reach expected state")
        time.sleep(0.005)


class Client:
    def __init__(self, clock):
        self.clock = clock
        self.moves, self.homes, self.times = [], [], []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.fail = False
        self.closed = False
        self.probes = 0

    def moveMotor(self, pan, tilt):
        self.moves.append((pan, tilt))
        self.times.append(self.clock())
        self.entered.set()
        if self.block:
            self.release.wait(2)
        if self.fail:
            raise RuntimeError("SDK secret-password http://user:secret-password@camera.invalid")

    def gotoHome(self):
        self.homes.append(self.clock())

    def captureHome(self):
        return {"x": 0., "y": 0., "space": "absolute-space"}

    def gotoPosition(self, position):
        self.gotoHome()

    def probe(self):
        self.probes += 1
        return {"model": "C200", "presets": [{"token": "1", "name": "Home"}]}

    def close(self):
        self.closed = True


@pytest.fixture
def fixture_worker():
    clock = Clock()
    client = Client(clock)
    factory_calls = []

    def factory():
        factory_calls.append(threading.get_ident())
        return client

    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True), username="user", password="secret-password",
        client_factory=factory, clock=clock,
    )
    yield worker, client, clock, factory_calls
    client.release.set()
    worker.close()


def test_constructor_never_connects_or_moves_and_probe_is_read_only(fixture_worker):
    worker, client, _clock, connections = fixture_worker
    assert connections == []
    assert worker.snapshot()["at_home_position"] is True
    assert worker.submit_probe()
    wait_for(lambda: client.probes == 1)
    assert connections and connections[0] != threading.get_ident()
    assert client.moves == client.homes == []
    assert worker.snapshot()["presets"] == [{"token": "1", "name": "Home"}]
    assert not worker.is_camera_moving()


def test_watchdog_returns_without_frames_and_holds_home_for_five_settled_seconds(fixture_worker):
    worker, client, clock, _ = fixture_worker
    assert worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and len(client.moves) == 1)
    clock.advance(worker, 4.99)
    assert client.homes == []
    clock.advance(worker, .01)
    wait_for(lambda: worker.snapshot()["scan_phase"] == "home_dwell")
    assert client.homes == [5.0]
    assert not worker.submit_move(-10, 0)
    clock.advance(worker, 5.39)
    assert not worker.submit_move(-10, 0)
    clock.advance(worker, .02)
    assert worker.submit_move(-10, 0)
    wait_for(lambda: len(client.moves) == 2)


def test_deadline_replaces_queued_follow_after_blocked_motor_and_idempotent_enable(fixture_worker):
    worker, client, clock, _ = fixture_worker
    client.block = True
    worker.submit_move(10, 0)
    assert client.entered.wait(1)
    worker.submit_move(-10, 0)
    clock.advance(worker, 5)
    assert not worker.submit_move(0, 5)
    assert worker.snapshot()["pending"] == "home"
    worker.set_auto_tracking(True)
    assert worker.snapshot()["pending"] == "home"
    client.release.set()
    wait_for(lambda: not worker._active)
    clock.advance(worker, .5)
    wait_for(lambda: worker.at_home_position)
    assert client.moves == [(10, 0)] and len(client.homes) == 1


def test_failed_home_is_retried_and_never_allows_following_until_confirmed(fixture_worker):
    worker, client, clock, _ = fixture_worker
    attempts = []

    def home(_position):
        attempts.append(clock())
        if len(attempts) == 1:
            raise PTZControlError("home_unconfirmed")
        client.gotoHome()

    client.gotoPosition = home
    worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and len(client.moves) == 1)
    clock.advance(worker, 5)
    wait_for(lambda: worker.snapshot()["error"] is not None)
    assert worker.snapshot()["scan_phase"] == "returning_home"
    assert not worker.at_home_position and not worker.submit_move(-10, 0)
    clock.advance(worker, .99)
    assert len(attempts) == 1
    clock.advance(worker, .01)
    wait_for(lambda: worker.snapshot()["scan_phase"] == "home_dwell")
    assert attempts == [5., 6.] and len(client.moves) == 1


def test_auto_off_cancels_watchdog_and_manual_move_cancels_forced_return(fixture_worker):
    worker, client, clock, _ = fixture_worker
    worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and len(client.moves) == 1)
    worker.set_auto_tracking(False)
    clock.advance(worker, 10)
    time.sleep(.02)
    assert not client.homes and worker.snapshot()["scan_phase"] == "disabled"
    worker.set_auto_tracking(True)
    worker.submit_home()
    assert worker.submit_move(-10, 0, manual=True)
    wait_for(lambda: len(client.moves) == 2)
    assert not client.homes and worker.snapshot()["scan_phase"] == "manual"


def test_restored_worker_preserves_original_deadline_and_home_anchor(fixture_worker):
    worker, client, clock, _ = fixture_worker
    worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and len(client.moves) == 1)
    clock.advance(worker, 3)
    snapshot = worker.snapshot()
    worker.close()
    replacement_client = Client(clock)
    replacement = TapoPTZWorker(
        worker.config, clock=clock, client_factory=lambda: replacement_client,
        initial_at_home=False, initial_home_position=snapshot["home_position"],
        initial_scan_state=snapshot["scan_state"],
    )
    try:
        replacement.set_auto_tracking(True)
        assert replacement.snapshot()["scan_remaining_seconds"] == 2
        clock.advance(replacement, 2)
        wait_for(lambda: replacement.snapshot()["scan_phase"] == "home_dwell")
        assert replacement_client.homes == [5.] and not replacement_client.moves
    finally:
        replacement.close()


def test_pending_manual_move_remains_in_control_when_cooldown_outlasts_override():
    clock = Clock()
    client = Client(clock)
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True, cooldown_seconds=10),
        clock=clock, client_factory=lambda: client,
    )
    try:
        worker.submit_move(10, 0)
        wait_for(lambda: not worker._active and len(client.moves) == 1)
        worker.submit_move(-10, 0, manual=True)
        clock.advance(worker, 9)
        assert worker.snapshot()["scan_phase"] == "manual"
        assert not worker.submit_move(0, 5)
        assert worker.snapshot()["pending"] == "move"
        clock.advance(worker, 1)
        wait_for(lambda: len(client.moves) == 2)
        assert client.moves == [(10, 0), (-10, 0)] and not client.homes
    finally:
        worker.close()


def test_forced_home_does_not_wait_for_a_long_follow_cooldown():
    clock = Clock()
    client = Client(clock)
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True, cooldown_seconds=10),
        clock=clock, client_factory=lambda: client,
    )
    try:
        worker.submit_move(10, 0)
        wait_for(lambda: not worker._active and len(client.moves) == 1)
        clock.advance(worker, 5)
        wait_for(lambda: worker.snapshot()["scan_phase"] == "home_dwell")
        assert client.homes == [5.]
    finally:
        worker.close()


@pytest.mark.parametrize("model", [PTZConfig, PTZSettingsUpdate])
@pytest.mark.parametrize("field,value", [
    ("max_follow_seconds", .9), ("max_follow_seconds", 30.1),
    ("home_dwell_seconds", .9), ("home_dwell_seconds", 60.1),
])
def test_bounded_scan_settings_validate_in_config_and_api(model, field, value):
    with pytest.raises(ValueError):
        model(**{field: value})


def test_latest_command_replaces_old_pending_command_and_respects_cooldown(fixture_worker):
    worker, client, clock, _connections = fixture_worker
    client.block = True
    assert worker.submit_move(10, 0)
    assert client.entered.wait(1)
    assert worker.is_camera_moving()
    assert worker.submit_move(-10, 0)
    assert worker.submit_move(0, 5)
    client.block = False
    client.release.set()
    wait_for(lambda: not worker._active and worker.at_home_position is False)
    assert client.moves == [(10, 0)]
    clock.advance(worker, 0.49)
    time.sleep(0.02)
    assert client.moves == [(10, 0)]
    clock.advance(worker, 0.02)
    wait_for(lambda: len(client.moves) == 2)
    assert client.moves == [(10, 0), (0, 5)]
    assert client.times[1] - client.times[0] >= 0.5


def test_manual_home_cancels_auto_queue_pauses_tracking_and_only_success_sets_home(fixture_worker):
    worker, client, clock, _connections = fixture_worker
    client.block = True
    worker.submit_move(10, 0)
    assert client.entered.wait(1)
    worker.submit_move(-10, 0)
    assert worker.submit_home(manual=True)
    assert not worker.submit_move(0, 5)
    client.block = False
    client.release.set()
    wait_for(lambda: not worker._active and worker.at_home_position is False)
    clock.advance(worker, 0.5)
    wait_for(lambda: len(client.homes) == 1)
    assert worker.at_home_position is True
    assert client.moves == [(10, 0)]
    assert worker.snapshot()["manual_override_remaining"] == 4.5
    clock.advance(worker, 4.6)
    assert worker.submit_move(-10, 0)
    wait_for(lambda: len(client.moves) == 2)


def test_failed_move_keeps_guard_for_settling_and_does_not_expose_sdk_secrets(fixture_worker):
    worker, client, clock, _connections = fixture_worker
    client.fail = True
    worker.submit_move(10, 0)
    wait_for(lambda: worker.snapshot()["error"] is not None)
    assert worker.at_home_position is False  # A timeout can happen after physical movement.
    assert worker.is_camera_moving()
    assert "secret-password" not in json.dumps(worker.snapshot())
    assert "camera.invalid" not in json.dumps(worker.snapshot())
    clock.advance(worker, 0.399)
    assert worker.is_camera_moving()
    clock.advance(worker, 0.002)
    assert not worker.is_camera_moving()


def test_disable_auto_cancels_pending_but_manual_control_still_works(fixture_worker):
    worker, client, clock, _connections = fixture_worker
    worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and worker.at_home_position is False)
    worker.submit_move(-10, 0)
    worker.set_auto_tracking(False)
    clock.advance(worker, 1)
    time.sleep(0.02)
    assert client.moves == [(10, 0)]
    assert not worker.submit_move(-10, 0)
    assert worker.submit_move(-10, 0, manual=True)
    wait_for(lambda: len(client.moves) == 2)


def test_close_interrupts_cooldown_clears_queue_and_never_goes_home(fixture_worker):
    worker, client, _clock, _connections = fixture_worker
    worker.submit_move(10, 0)
    wait_for(lambda: not worker._active and worker.at_home_position is False)
    worker.submit_home()
    started = time.monotonic()
    assert worker.close(timeout=0.2)
    assert time.monotonic() - started < 0.3
    assert client.homes == []
    assert client.closed
    assert worker.snapshot()["pending"] is None
    assert not worker.submit_move(10, 0, manual=True)


def test_close_is_bounded_even_when_sdk_call_is_blocked(fixture_worker):
    worker, client, _clock, _connections = fixture_worker
    client.block = True
    worker.submit_move(10, 0)
    assert client.entered.wait(1)
    worker.submit_home(manual=True)
    started = time.monotonic()
    assert not worker.close(timeout=0.02)
    assert time.monotonic() - started < 0.15
    client.release.set()
    wait_for(lambda: worker.snapshot()["status"] == "closed")
    assert client.homes == []


def test_disabled_config_rejects_movement_and_inversion_is_applied_only_when_enabled():
    clock = Clock()
    client = Client(clock)
    disabled = TapoPTZWorker(PTZConfig(), client_factory=lambda: client, clock=clock)
    try:
        assert not disabled.submit_move(10, 0, manual=True)
        assert not disabled.submit_home(manual=True)
        assert not disabled.set_auto_tracking(True)
    finally:
        disabled.close()
    enabled = TapoPTZWorker(
        PTZConfig(enabled=True, invert_pan=True, invert_tilt=True),
        client_factory=lambda: client, clock=clock,
    )
    try:
        enabled.submit_move(10, -5, manual=True)
        wait_for(lambda: bool(client.moves))
        assert client.moves == [(-10, 5)]
    finally:
        enabled.close()


def fake_services(relative=True, *, model=None, ranges=(-1, 1, -1, 1)):
    calls = []
    space = {"URI": "normalized-space", "XRange": {"Min": -1, "Max": 1},
             "YRange": {"Min": -1, "Max": 1}}
    xmin, xmax, ymin, ymax = ranges
    relative_space = {"URI": "relative-space", "XRange": {"Min": xmin, "Max": xmax},
                      "YRange": {"Min": ymin, "Max": ymax}}
    options = {"Spaces": {
        "AbsolutePanTiltPositionSpace": [dict(relative_space, URI="absolute-space")],
        "RelativePanTiltTranslationSpace": [relative_space] if relative else [],
        "ContinuousPanTiltVelocitySpace": [space],
    }}

    class PTZ:
        position = {"x": 0., "y": 0., "space": "absolute-space"}

        def GetConfigurationOptions(self, **kwargs):
            calls.append(("GetConfigurationOptions", kwargs))
            return options

        def GetPresets(self, **kwargs):
            calls.append(("GetPresets", kwargs))
            return [{"token": "1", "Name": "Home"}]

        def RelativeMove(self, **kwargs):
            calls.append(("RelativeMove", kwargs))

        def ContinuousMove(self, **kwargs):
            calls.append(("ContinuousMove", kwargs))

        def Stop(self, **kwargs):
            calls.append(("Stop", kwargs))

        def GotoPreset(self, **kwargs):
            calls.append(("GotoPreset", kwargs))

        def AbsoluteMove(self, **kwargs):
            calls.append(("AbsoluteMove", kwargs))
            self.position = dict(kwargs["Position"]["PanTilt"])

        def GetStatus(self, **kwargs):
            calls.append(("GetStatus", kwargs))
            return {"MoveStatus": {"PanTilt": "IDLE"}, "Position": {"PanTilt": self.position}}

    media = SimpleNamespace(GetProfiles=lambda: [
        {"token": "profile", "PTZConfiguration": {"token": "configuration"}}
    ])
    device = SimpleNamespace(GetDeviceInformation=lambda: {"Model": model}) if model else None
    return (PTZ(), media, device), calls


def test_onvif_relative_move_converts_calibrated_units_and_home_only_uses_existing_preset():
    services, calls = fake_services()
    adapter = ONVIFPTZClient(PTZConfig(), host="", username="", password="", services=services)
    adapter.moveMotor(10, -5)
    request = next(value for name, value in calls if name == "RelativeMove")
    assert request["ProfileToken"] == "profile"
    assert request["Translation"]["PanTilt"]["x"] == pytest.approx(10 / 180)
    assert request["Translation"]["PanTilt"]["y"] == pytest.approx(-5 / 90)
    adapter.gotoHome()
    assert ("GotoPreset", {"ProfileToken": "profile", "PresetToken": "1"}) in calls
    assert [name for name, _ in calls].count("GetStatus") == 2
    assert not any(name.startswith("Set") for name, _ in calls)


def test_onvif_continuous_fallback_always_stops_and_has_device_timeout():
    services, calls = fake_services(relative=False)
    stop = threading.Event()
    stop.set()
    adapter = ONVIFPTZClient(
        PTZConfig(), host="", username="", password="", services=services, stop_event=stop
    )
    adapter.moveMotor(10, 5)
    assert calls[-2][0] == "ContinuousMove"
    assert calls[-2][1]["Timeout"].total_seconds() == 1
    assert calls[-1] == ("Stop", {"ProfileToken": "profile", "PanTilt": True, "Zoom": False})


def test_missing_home_preset_never_moves_or_creates_it():
    services, calls = fake_services()
    adapter = ONVIFPTZClient(
        PTZConfig(home_preset_id="missing"), host="", username="", password="", services=services
    )
    with pytest.raises(PTZControlError, match="preset"):
        adapter.gotoHome()
    assert not any(name in {"GotoPreset", "RelativeMove", "ContinuousMove"} for name, _ in calls)


@pytest.mark.parametrize(
    "model,ranges,expected,units",
    [
        ("Tapo C200", (-170, 170, -32, 35), (10, -5), ("degrees", "degrees")),
        ("Tapo C200", (-1, 1, -1, 1), (10 / 180, -5 / 90),
         ("normalized", "normalized")),
        ("Tapo C200", (-170, 170, -1, 1), (10, -5 / 90), ("degrees", "normalized")),
        ("Other camera", (-170, 170, -32, 35), (10 / 180, -5 / 90),
         ("normalized", "normalized")),
    ],
)
def test_auto_relative_units_follow_c200_advertised_axis_ranges(model, ranges, expected, units):
    services, calls = fake_services(model=model, ranges=ranges)
    # Old saved camera records have calibration ratios but no unit-mode field.
    config = PTZConfig.model_validate({"pan_units_per_degree": 1 / 180,
                                       "tilt_units_per_degree": 1 / 90})
    adapter = ONVIFPTZClient(config, host="", username="", password="", services=services)
    adapter.moveMotor(10, -5)
    request = next(value for name, value in calls if name == "RelativeMove")
    vector = request["Translation"]["PanTilt"]
    assert (vector["x"], vector["y"]) == pytest.approx(expected)
    assert vector["space"] == "relative-space"
    assert adapter.probe()["relative_move_units"] == {"pan": units[0], "tilt": units[1]}


def test_explicit_relative_units_override_auto_and_keep_axis_clamping():
    services, calls = fake_services(model="Other camera", ranges=(-170, 170, -32, 35))
    adapter = ONVIFPTZClient(
        PTZConfig(relative_move_units="degrees"), host="", username="", password="",
        services=services,
    )
    adapter.moveMotor(0, -40)
    request = next(value for name, value in calls if name == "RelativeMove")
    vector = request["Translation"]["PanTilt"]
    assert (vector["x"], vector["y"]) == (0, -32)
    adapter.moveMotor(0, 40)
    assert calls[-1][1]["Translation"]["PanTilt"]["y"] == 35


def test_explicit_normalized_units_keep_custom_calibration_on_c200():
    services, calls = fake_services(model="Tapo C200", ranges=(-170, 170, -32, 35))
    adapter = ONVIFPTZClient(
        PTZConfig(relative_move_units="normalized", pan_units_per_degree=.02,
                  tilt_units_per_degree=.03),
        host="", username="", password="", services=services,
    )
    adapter.moveMotor(10, -5)
    request = next(value for name, value in calls if name == "RelativeMove")
    vector = request["Translation"]["PanTilt"]
    assert (vector["x"], vector["y"]) == pytest.approx((.2, -.15))
    assert adapter.probe()["relative_move_units"] == {"pan": "normalized", "tilt": "normalized"}


def test_continuous_velocity_is_normalized_even_when_relative_mode_is_degrees():
    services, calls = fake_services(relative=False, model="Tapo C200")
    stop = threading.Event()
    stop.set()
    adapter = ONVIFPTZClient(
        PTZConfig(relative_move_units="degrees"), host="", username="", password="",
        services=services, stop_event=stop,
    )
    adapter.moveMotor(10, -5)
    vector = next(value for name, value in calls if name == "ContinuousMove")["Velocity"]["PanTilt"]
    assert (vector["x"], vector["y"]) == pytest.approx((10 / 180, -5 / 90))
    assert calls[-1][0] == "Stop"


def test_worker_probe_exposes_only_allowlisted_relative_unit_labels(fixture_worker):
    worker, client, _clock, _connections = fixture_worker
    client.probe = lambda: {"model": "C200", "relative_move_units": {
        "pan": "degrees", "tilt": "rtsp://secret-password@camera.invalid",
        "password": "secret-password",
    }}
    worker.submit_probe()
    wait_for(lambda: worker.snapshot().get("model") == "C200")
    units = worker.snapshot()["relative_move_units"]
    assert units.get("pan") == "degrees"
    assert units.get("tilt") in {None, "unknown"}
    assert "secret-password" not in json.dumps(worker.snapshot())


def test_home_guard_lasts_until_arrival_confirmation_and_settle(fixture_worker):
    worker, client, clock, _ = fixture_worker
    entered, release = threading.Event(), threading.Event()

    def home():
        entered.set()
        release.wait(2)

    client.gotoHome = home
    try:
        assert worker.submit_home()
        assert entered.wait(1)
        assert worker.is_camera_moving()
        assert worker.at_home_position is False
        release.set()
        wait_for(lambda: worker.at_home_position)
        assert worker.is_camera_moving()
        clock.advance(worker, .401)
        assert not worker.is_camera_moving()
    finally:
        release.set()


def test_new_worker_preserves_known_away_position_without_implicit_movement():
    connections = []
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True), initial_at_home=False,
        client_factory=lambda: connections.append(True),
    )
    try:
        assert worker.at_home_position is False
        assert not connections
    finally:
        worker.close()


def test_rejected_home_preset_is_actionable_and_never_claimed_as_home(fixture_worker):
    worker, client, _clock, _ = fixture_worker

    def fail():
        raise PTZControlError("preset_rejected")

    client.gotoHome = fail
    worker.submit_home()
    wait_for(lambda: worker.snapshot()["error"] is not None)
    assert worker.at_home_position is False
    assert "doorway preset" in worker.snapshot()["error"]


def test_onvif_home_waits_for_idle_at_preset_instead_of_early_ack():
    services, _ = fake_services(model="Tapo C200", ranges=(-170, 170, -32, 35))
    adapter = ONVIFPTZClient(PTZConfig(), host="", username="", password="", services=services)
    adapter._preset_positions["1"] = (10., 5.)
    readings = iter([
        {"MoveStatus": {"PanTilt": "IDLE"}, "Position": {"PanTilt": {"x": 0, "y": 0}}},
        {"MoveStatus": {"PanTilt": "MOVING"}, "Position": {"PanTilt": {"x": 5, "y": 3}}},
        {"MoveStatus": {"PanTilt": "IDLE"}, "Position": {"PanTilt": {"x": 10, "y": 5}}},
        {"MoveStatus": {"PanTilt": "IDLE"}, "Position": {"PanTilt": {"x": 10, "y": 5}}},
    ])
    services[0].GetStatus = lambda **_: next(readings)
    adapter._wait_for_home()
    with pytest.raises(StopIteration):
        next(readings)


@pytest.mark.parametrize("status", [None, {}, {"MoveStatus": {"PanTilt": "MOVING"}}])
def test_home_timeout_or_unsupported_status_cannot_report_arrival(status):
    services, _ = fake_services()
    adapter = ONVIFPTZClient(PTZConfig(), host="", username="", password="", services=services)
    services[0].GetStatus = lambda **_: status
    with pytest.raises(PTZControlError, match="did not confirm"):
        adapter._wait_for_home(timeout=.25)


def test_home_confirmation_wait_is_interruptible():
    services, _ = fake_services()
    stop = threading.Event()
    adapter = ONVIFPTZClient(
        PTZConfig(), host="", username="", password="", services=services, stop_event=stop,
    )
    stop.set()
    started = time.monotonic()
    with pytest.raises(PTZControlError, match="did not confirm"):
        adapter._wait_for_home()
    assert time.monotonic() - started < .1


def test_capture_and_return_starting_position_never_reads_or_overwrites_a_preset():
    services, calls = fake_services(model="Tapo C200", ranges=(-170, 170, -32, 35))
    adapter = ONVIFPTZClient(PTZConfig(), host="", username="", password="", services=services)
    services[0].position = {"x": 19., "y": -12., "space": "absolute-space"}
    calls.clear()
    home = adapter.captureHome()
    assert home == {"x": 19., "y": -12., "space": "absolute-space"}
    assert [name for name, _ in calls] == ["GetStatus"]
    services[0].position = {"x": -20., "y": 7., "space": "absolute-space"}
    adapter.gotoPosition(home)
    assert ("AbsoluteMove", {
        "ProfileToken": "profile", "Position": {"PanTilt": home},
    }) in calls
    assert not any("Preset" in name for name, _ in calls)
    assert services[0].position == home


@pytest.mark.parametrize("bad", [
    {"x": 0, "y": 0, "space": "different-space"},
    {"x": float("nan"), "y": 0, "space": "absolute-space"},
    {"x": 171, "y": 0, "space": "absolute-space"},
])
def test_starting_home_rejects_invalid_coordinates_before_any_movement(bad):
    services, calls = fake_services(model="Tapo C200", ranges=(-170, 170, -32, 35))
    adapter = ONVIFPTZClient(PTZConfig(), host="", username="", password="", services=services)
    calls.clear()
    with pytest.raises(PTZControlError, match="starting position"):
        adapter.gotoPosition(bad)
    assert not calls


def test_starting_anchor_is_captured_before_replaced_movement_queue_can_execute():
    clock = Clock()
    client = Client(clock)
    capture_started, release = threading.Event(), threading.Event()

    def capture():
        capture_started.set()
        release.wait(2)
        return {"x": 12., "y": 3., "space": "absolute-space"}

    client.captureHome = capture
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True), client_factory=lambda: client, clock=clock,
    )
    try:
        worker.submit_capture_home()
        assert capture_started.wait(1)
        worker.submit_move(10, 0)
        worker.submit_move(-10, 0)
        assert client.moves == []
        release.set()
        wait_for(lambda: bool(client.moves))
        assert client.moves == [(-10, 0)]
        assert worker.snapshot()["home_position"] == {
            "x": 12., "y": 3., "space": "absolute-space",
        }
        assert worker.snapshot()["home_source"] == "startup"
    finally:
        release.set()
        worker.close()


def test_replacement_worker_retains_original_home_instead_of_recapturing_current_position():
    clock = Clock()
    client = Client(clock)
    client.captureHome = lambda: pytest.fail("Retained home must not be overwritten")
    positions = []
    client.gotoPosition = lambda position: positions.append(position)
    original = {"x": 19., "y": -12., "space": "absolute-space"}
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True), initial_at_home=False,
        initial_home_position=original, client_factory=lambda: client, clock=clock,
    )
    try:
        assert worker.submit_home()
        wait_for(lambda: worker.at_home_position)
        assert positions == [original]
    finally:
        worker.close()


def test_failed_starting_position_capture_blocks_tracking_without_preset_fallback():
    clock = Clock()
    client = Client(clock)

    def fail():
        raise PTZControlError("home_unavailable")

    client.captureHome = fail
    worker = TapoPTZWorker(
        PTZConfig(enabled=True, auto_tracking=True), client_factory=lambda: client, clock=clock,
    )
    try:
        worker.submit_move(10, 0)
        wait_for(lambda: worker.snapshot()["error"] is not None)
        assert client.moves == client.homes == []
        assert worker.snapshot()["home_ready"] is False
        assert "starting position" in worker.snapshot()["error"]
    finally:
        worker.close()
