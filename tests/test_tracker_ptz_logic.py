from types import SimpleNamespace

import pytest

from chokepoint.tracker_ptz_logic import PTZTracker


class Worker:
    def __init__(self):
        self.state = {
            "auto_tracking": True, "at_home_position": False, "manual_override_remaining": 0,
        }
        self.commands = []

    def snapshot(self):
        return dict(self.state)

    def submit_move(self, pan, tilt, manual=False):
        self.commands.append(("move", pan, tilt, manual))
        return True

    def submit_home(self, manual=False):
        self.commands.append(("home", manual))
        return True


def face(track_id, x, y, status="PENDING", **extra):
    return {
        "track_id": track_id, "bbox": [x - 10, y - 10, x + 10, y + 10], "status": status, **extra,
    }


def tracker(**options):
    worker = Worker()
    return worker, PTZTracker(
        worker, SimpleNamespace(auto_tracking=True, **options), clock=lambda: 0,
    )


@pytest.mark.parametrize("x,y,pan,tilt", [(10, 50, -8, 0), (90, 50, 8, 0),
                                                   (50, 10, 0, 4), (50, 90, 0, -4),
                                                   (10, 10, -8, 4)])
def test_directional_steps_and_central_deadzone(x, y, pan, tilt):
    worker, logic = tracker()
    logic.update([face(1, x, y)], (100, 100, 3), timestamp=0)
    assert worker.commands == [("move", pan, tilt, False)]
    logic.update([face(1, 50, 50)], (100, 100, 3), timestamp=1)
    assert len(worker.commands) == 1


def test_unknown_priority_sticky_track_and_deterministic_selection():
    worker, logic = tracker()
    first = [face(1, 15, 50), face(2, 50, 50, "UNAUTHORIZED"), face(3, 50, 50, "AUTHORIZED")]
    assert logic.update(first, (100, 100), timestamp=0)["target_track_id"] == 2
    second = [face(4, 50, 50, "DENIED"), face(2, 15, 50, "UNAUTHORIZED")]
    assert logic.update(second, (100, 100), timestamp=1)["target_track_id"] == 2
    assert worker.commands == [("move", -7, 0, False)]


def test_body_target_survives_face_loss_and_prefers_a_visible_face():
    worker, logic = tracker()
    body = face(1, 90, 50, tracking_kind="body", face_visible=False, face_bbox=None)
    logic.update([body], (100, 100), timestamp=0)
    assert worker.commands == [("move", 8, 0, False)]
    body.update(bbox=[0, 40, 20, 100], face_visible=True, face_bbox=[0, 40, 20, 50])
    logic.update([body], (100, 100), timestamp=1)
    assert worker.commands == [("move", 8, 0, False), ("move", -8, 0, False)]


def test_auto_toggle_and_manual_override_suppress_commands_and_auto_home():
    worker, logic = tracker()
    worker.state["auto_tracking"] = False
    logic.update([face(1, 90, 50)], (100, 100), timestamp=0)
    logic.update([], (100, 100), timestamp=20)
    assert not worker.commands
    worker.state.update(auto_tracking=True, manual_override_remaining=30)
    logic.update([face(1, 90, 50)], (100, 100), timestamp=21)
    logic.update([], (100, 100), timestamp=40)
    assert not worker.commands
    worker.state["manual_override_remaining"] = 0
    logic.update([], (100, 100), timestamp=41)
    assert worker.commands == [("home", False)]


def test_idle_home_happens_once_and_centered_target_refreshes_last_seen():
    worker, logic = tracker(max_follow_seconds=30)
    logic.update([face(1, 50, 50)], (100, 100), timestamp=0)
    logic.update([face(1, 50, 50)], (100, 100), timestamp=7)
    logic.update([], (100, 100), timestamp=14)
    assert not worker.commands
    logic.update([], (100, 100), timestamp=15)
    worker.state["pending"] = "home"
    logic.update([], (100, 100), timestamp=16)
    assert worker.commands == [("home", False)]
    worker.state["at_home_position"] = True
    worker.state["pending"] = None
    logic.update([], (100, 100), timestamp=31)
    assert len(worker.commands) == 1
    worker.state["at_home_position"] = False
    logic.update([face(2, 50, 50)], (100, 100), timestamp=32)
    logic.update([], (100, 100), timestamp=40)
    assert worker.commands == [("home", False), ("home", False)]


def test_home_retries_after_a_bounded_delay_if_camera_did_not_return():
    worker, logic = tracker()
    logic.update([], (100, 100), timestamp=0)
    logic.update([], (100, 100), timestamp=8)
    logic.update([], (100, 100), timestamp=8.5)
    assert worker.commands == [("home", False)]
    logic.update([], (100, 100), timestamp=9)
    assert worker.commands == [("home", False), ("home", False)]


def test_configurable_steps_and_idle_delay_are_used_without_applying_inversion():
    worker, logic = tracker(pan_step_degrees=7, tilt_step_degrees=3, idle_home_seconds=12,
                            max_follow_seconds=30, invert_pan=True, invert_tilt=True)
    logic.update([face(1, 10, 10)], (100, 100), timestamp=0)
    logic.update([], (100, 100), timestamp=8)
    assert worker.commands == [("move", pytest.approx(-5.6), pytest.approx(2.4), False)]
    logic.update([], (100, 100), timestamp=12)
    assert worker.commands[-1] == ("home", False)


def test_invalid_boxes_and_authorized_faces_never_become_targets():
    worker, logic = tracker()
    invalid = [face(1, 90, 50, "AUTHORIZED"), face(2, float("nan"), 20),
               {"track_id": 3, "bbox": [20, 20, 10, 10], "status": "UNAUTHORIZED"}]
    assert logic.update(invalid, (100, 100), timestamp=0)["target_track_id"] is None
    assert not worker.commands


def outward_target(logic, worker, axis="right"):
    """Two still frames establish outward movement before a centering step."""
    previous = {"right": (65, 50), "left": (35, 50), "top": (50, 35), "bottom": (50, 65)}
    current = {"right": (90, 50), "left": (10, 50), "top": (50, 10), "bottom": (50, 90)}
    logic.update([face(1, *previous[axis])], (100, 100), timestamp=0)
    logic.update([face(1, *current[axis])], (100, 100), timestamp=.1)
    worker.commands.clear()


@pytest.mark.parametrize("axis,pan,tilt", [
    ("right", 10, 0), ("left", -10, 0), ("top", 0, 5), ("bottom", 0, -5),
])
def test_lost_target_search_follows_observed_outward_direction(axis, pan, tilt):
    worker, logic = tracker()
    outward_target(logic, worker, axis)
    result = logic.update([], (100, 100), timestamp=.6)
    assert result["mode"] == "searching" and result["search_steps"] == 1
    assert result["target_track_id"] == 1
    assert worker.commands == [("move", pan, tilt, False)]


def test_search_is_rate_limited_bounded_and_then_returns_home():
    worker, logic = tracker()
    outward_target(logic, worker)
    for timestamp in (.2, .6, .7, 1.1, 1.2, 1.6, 2.1, 3.2):
        logic.update([], (100, 100), timestamp=timestamp)
    assert worker.commands == [("move", 10, 0, False)] * 3
    result = logic.update([], (100, 100), timestamp=8.1)
    assert result["mode"] == "returning_home"
    assert worker.commands[-1] == ("home", False)


def test_search_time_limit_applies_even_when_step_budget_is_not_used():
    worker, logic = tracker(lost_target_search_seconds=1, lost_target_max_steps=3)
    outward_target(logic, worker)
    worker.state["moving"] = True
    logic.update([], (100, 100), timestamp=.6)
    worker.state["moving"] = False
    result = logic.update([], (100, 100), timestamp=1.2)
    assert result["mode"] == "waiting" and not worker.commands


@pytest.mark.parametrize("samples", [[], [(50, 50)], [(90, 50)], [(90, 50), (85, 50)]])
def test_never_searches_without_observed_outward_edge_motion(samples):
    worker, logic = tracker()
    for index, point in enumerate(samples):
        logic.update([face(1, *point)], (100, 100), timestamp=index)
    worker.commands.clear()
    result = logic.update([], (100, 100), timestamp=2)
    assert result["mode"] == "waiting" and not worker.commands


@pytest.mark.parametrize("change", ["manual", "disabled", "authorized", "reset", "generation"])
def test_manual_authorization_disable_reset_and_id_reuse_clear_search(change):
    worker, logic = tracker()
    outward_target(logic, worker)
    if change == "manual":
        worker.state["manual_override_remaining"] = 5
        assert logic.update([], (100, 100), timestamp=.2)["mode"] == "manual"
        worker.state["manual_override_remaining"] = 0
    elif change == "disabled":
        worker.state["auto_tracking"] = False
        assert logic.update([], (100, 100), timestamp=.2)["mode"] == "disabled"
        worker.state["auto_tracking"] = True
    elif change == "authorized":
        logic.update([face(1, 90, 50, "AUTHORIZED")], (100, 100), timestamp=.2)
    elif change == "reset":
        logic.reset()
    else:
        logic.update([face(1, 50, 50, track_generation=2)], (100, 100), timestamp=.2)
    assert logic.update([], (100, 100), timestamp=.8)["mode"] == "waiting"
    assert not worker.commands


def test_reacquired_target_stops_search_and_centers_the_new_observation():
    worker, logic = tracker()
    outward_target(logic, worker)
    logic.update([], (100, 100), timestamp=.6)
    result = logic.update([face(1, 50, 50)], (100, 100), timestamp=1.2)
    assert result["mode"] == "follow_face" and result["command"] is None
    assert logic.update([], (100, 100), timestamp=1.8)["mode"] == "waiting"
    assert len(worker.commands) == 1


@pytest.mark.parametrize("busy", ["moving", "pending"])
def test_busy_worker_prevents_stale_follow_and_search_commands(busy):
    worker, logic = tracker()
    outward_target(logic, worker)
    worker.state[busy] = True
    assert logic.update([], (100, 100), timestamp=.6)["command"] is None
    assert logic.update([face(1, 90, 50)], (100, 100), timestamp=.7)["command"] is None
    worker.state[busy] = False
    result = logic.update([face(1, 50, 50)], (100, 100), timestamp=1.2)
    assert result["command"] is None
    assert not worker.commands


def test_camera_motion_cannot_create_search_direction():
    worker, logic = tracker()
    logic.update([face(1, 50, 50)], (100, 100), timestamp=0)
    worker.state["moving"] = True
    logic.update([face(1, 70, 50)], (100, 100), timestamp=.1)
    logic.update([face(1, 90, 50)], (100, 100), timestamp=.2)
    worker.state["moving"] = False
    assert logic.update([], (100, 100), timestamp=.8)["mode"] == "waiting"
    assert not worker.commands


def test_pre_move_outward_trend_is_retained_across_camera_movement():
    worker, logic = tracker()
    logic.update([face(1, 60, 50)], (100, 100), timestamp=0)
    logic.update([face(1, 69, 50)], (100, 100), timestamp=.1)
    logic.update([face(1, 75, 50)], (100, 100), timestamp=.2)
    worker.state["moving"] = True
    logic.update([face(1, 86, 50)], (100, 100), timestamp=.3)
    worker.state["moving"] = False
    worker.commands.clear()
    result = logic.update([], (100, 100), timestamp=.8)
    assert result["mode"] == "searching"
    assert worker.commands == [("move", 10, 0, False)]


def test_old_stationary_edge_target_does_not_search_from_stale_motion_evidence():
    worker, logic = tracker()
    outward_target(logic, worker)
    worker.state["moving"] = True
    logic.update([face(1, 90, 50)], (100, 100), timestamp=4)
    worker.state["moving"] = False
    assert logic.update([], (100, 100), timestamp=4.1)["mode"] == "waiting"
    assert not worker.commands


def test_delayed_frame_from_motor_motion_cannot_trigger_new_follow_command():
    worker, logic = tracker()
    result = logic.update(
        [face(1, 90, 50, recognition_paused=True)], (100, 100), timestamp=0,
    )
    assert result["mode"] == "follow_face" and result["command"] is None
    assert not worker.commands


def test_body_head_estimate_uses_last_face_position_for_same_track():
    worker, logic = tracker()
    body = {"track_id": 7, "tracking_kind": "body", "bbox": [20, 20, 100, 100],
            "face_bbox": [60, 25, 80, 35], "face_visible": True, "status": "PENDING"}
    result = logic.update([body], (100, 100), timestamp=0)
    assert result["target_source"] == "face" and result["target_center"] == [70, 30]
    body.update(bbox=[0, 40, 80, 120], face_bbox=None, face_visible=False)
    result = logic.update([body], (100, 100), timestamp=1)
    assert result["mode"] == "follow_body" and result["target_center"] == [50, 50]
    assert result["command"] is None


def test_partly_clipped_body_aims_at_estimated_head_and_invalid_boxes_are_ignored():
    worker, logic = tracker()
    observations = [
        {"track_id": 1, "tracking_kind": "body", "bbox": ["bad", 0, 20, 100]},
        {"track_id": 2, "tracking_kind": "body", "bbox": [110, 0, 130, 100]},
        {"track_id": 3, "tracking_kind": "body", "bbox": [-60, 40, 20, 100]},
    ]
    result = logic.update(observations, (100, 100), timestamp=0)
    assert result["target_track_id"] == 3
    assert result["target_center"] == [0, 52]
    assert worker.commands == [("move", -10, 0, False)]


def test_recognized_access_denied_body_is_not_an_unknown_target():
    worker, logic = tracker()
    result = logic.update(
        [face(1, 90, 50, "UNAUTHORIZED", face_locked=True, recognition_status="RECOGNIZED")],
        (100, 100), timestamp=0,
    )
    assert result["mode"] == "waiting" and not worker.commands


def test_automatic_proportional_steps_reduce_overshoot_and_use_full_step_at_edge():
    worker, logic = tracker(pan_step_degrees=15, tilt_step_degrees=8, deadzone_fraction=.3)
    near = logic.update([face(1, 66, 50)], (100, 100), timestamp=0)
    assert near["pan"] == pytest.approx(4.8)
    far = logic.update([face(1, 90, 50)], (100, 100), timestamp=.5)
    assert far["pan"] == pytest.approx(12)
    edge = logic.update([face(1, 100, 0)], (100, 100), timestamp=1)
    assert edge["pan"] == 15 and edge["tilt"] == 8
    centered = logic.update([face(1, 50, 50)], (100, 100), timestamp=1.5)
    assert centered["command"] is None
    assert len(worker.commands) == 3


def test_proportional_tracking_still_waits_for_cooldown_and_settled_frames():
    worker, logic = tracker(pan_step_degrees=15)
    logic.update([face(1, 90, 50)], (100, 100), timestamp=0)
    assert logic.update([face(1, 99, 50)], (100, 100), timestamp=.49)["command"] is None
    assert logic.update([face(1, 99, 50)], (100, 100), timestamp=.6,
                        frame_moving=True)["command"] is None
    assert len(worker.commands) == 1


def test_persistent_target_forces_return_at_deadline_without_an_extra_follow_step():
    worker, logic = tracker()
    for timestamp in (0, 1, 2, 3, 4):
        assert logic.update([face(1, 90, 50)], (100, 100), timestamp=timestamp)["command"] == "move"
    result = logic.update([face(1, 90, 50)], (100, 100), timestamp=5)
    assert result["mode"] == "returning_home" and result["command"] == "home"
    assert worker.commands[-1] == ("home", False)
    worker.state["pending"] = "home"
    assert logic.update([face(2, 10, 50)], (100, 100), timestamp=6)["command"] is None
    assert len(worker.commands) == 6


def test_id_churn_switching_and_brief_target_loss_cannot_extend_the_scan():
    worker, logic = tracker()
    logic.update([face(1, 90, 50)], (100, 100), timestamp=0)
    logic.update([], (100, 100), timestamp=1)
    logic.update([face(2, 10, 50, track_generation=2)], (100, 100), timestamp=2)
    logic.update([face(3, 90, 50, "UNAUTHORIZED")], (100, 100), timestamp=4.9)
    result = logic.update([face(4, 10, 50)], (100, 100), timestamp=5)
    assert result["mode"] == "returning_home" and worker.commands[-1] == ("home", False)


def test_unconfirmed_home_retries_without_follow_and_holds_confirmed_home():
    worker, logic = tracker()
    logic.update([face(1, 90, 50)], (100, 100), timestamp=0)
    logic.update([face(1, 90, 50)], (100, 100), timestamp=5)
    worker.state["error"] = "Home failed"
    assert logic.update([face(1, 90, 50)], (100, 100), timestamp=6)["command"] == "home"
    assert worker.commands == [("move", 8, 0, False), ("home", False), ("home", False)]
    worker.state.update(at_home_position=True, error=None)
    assert logic.update([face(1, 90, 50)], (100, 100), timestamp=7)["mode"] == "home_dwell"
    assert logic.update([face(2, 10, 50)], (100, 100), timestamp=11.99)["command"] is None
    assert logic.update([face(2, 10, 50)], (100, 100), timestamp=12)["command"] == "move"


def test_home_view_does_not_start_scan_until_a_move_is_needed():
    worker, logic = tracker()
    worker.state["at_home_position"] = True
    for timestamp in (0, 10, 20):
        assert logic.update([face(1, 50, 50)], (100, 100), timestamp=timestamp)["command"] is None
    logic.update([face(1, 90, 50)], (100, 100), timestamp=21)
    worker.state["at_home_position"] = False
    assert logic.update([face(1, 50, 50)], (100, 100), timestamp=25.99)["command"] is None
    assert logic.update([face(1, 50, 50)], (100, 100), timestamp=26)["command"] == "home"


@pytest.mark.parametrize("phase", ["returning_home", "home_dwell"])
def test_worker_policy_remains_authoritative_after_tracker_reset(phase):
    worker, logic = tracker()
    worker.state.update(scan_phase=phase, home_dwell_remaining_seconds=3)
    logic.reset()
    result = logic.update([face(1, 90, 50)], (100, 100), timestamp=100)
    assert result["mode"] == phase and not worker.commands
