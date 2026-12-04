"""Actual camera-worker/session-writer integration using only synthetic frames/models."""

import base64
import copy
import json
import queue
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import chokepoint.dashboard_runtime as runtime
from chokepoint.capture import FramePacket
from chokepoint.config import AppConfig
from chokepoint.dashboard import create_app
from chokepoint.dashboard_schema import CameraInput, DashboardSettings
from chokepoint.models import FACE_TEMPLATE
from chokepoint.pipeline import Pipeline
from chokepoint.registry import PersonUpdate
from chokepoint.types import Detection

STAMP = datetime(2026, 11, 2, tzinfo=UTC)


class Detector:
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def __init__(self):
        self.calls = 0
        self.missing = set()

    def detect(self, image):
        self.calls += 1
        if self.calls in self.missing:
            return []
        return [Detection(np.array([32, 24, 128, 136], np.float32), 0.99, FACE_TEMPLATE + 16)]


class Recognizer:
    fingerprint = "synthetic:session-runtime"

    def __init__(self):
        self.calls = 0

    def embed(self, image, points):
        self.calls += 1
        return np.array([1.0, 0.0], np.float32)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    config = AppConfig(device="cpu")
    config.detector.path = tmp_path / "detector.onnx"
    config.recognition.path = tmp_path / "recognizer.onnx"
    config.detector.path.write_bytes(b"synthetic detector")
    config.recognition.path.write_bytes(b"synthetic recognizer")
    config.recognition.gallery = tmp_path / "gallery.npz"
    config.quality.edge_margin_px = 0
    config.quality.min_blur_variance = 0
    config.quality.min_face_size = 32
    config.recognition.every_n_frames = 1
    config.sessions.record_mode = "expiry_only"
    config.supervision.delivery_mode = "dashboard"
    detector, recognizer, clock = Detector(), Recognizer(), [100.0]
    monkeypatch.setattr(runtime, "_models", lambda *_: (detector, recognizer))

    class Frames:
        live = True
        is_alive = False

        def __init__(self, _config):
            self.sequence = 0

        def __enter__(self):
            return self

        def read(self, stop):
            if self.sequence >= 10 or stop.is_set():
                return None
            self.sequence += 1
            return FramePacket(
                np.full((160, 160, 3), 127, np.uint8),
                self.sequence,
                0,
                (STAMP + timedelta(seconds=clock[0])).isoformat(),
                time.perf_counter(),
            )

        def close(self, timeout=1):
            pass

    monkeypatch.setattr(runtime, "FrameSource", Frames)
    manager = runtime.CameraManager(config, tmp_path / "dashboard.json")
    manager._session_stop.set()
    manager._session_thread.join(2)
    manager._sessions._clock = lambda: clock[0]
    settings = DashboardSettings.model_validate(manager.get_settings())
    settings.runtime.target_fps = settings.runtime.preview_fps = 30
    manager.save_settings(settings)
    result = manager.enroll("Student A", [np.full((160, 160, 3), 127, np.uint8)])
    assert result["accepted"] == 1
    recognizer.calls = detector.calls = 0
    context = SimpleNamespace(
        manager=manager,
        config=config,
        detector=detector,
        recognizer=recognizer,
        clock=clock,
        directory=tmp_path,
    )
    yield context
    manager.close()


def camera(lab, name="Lab A"):
    return lab.manager.add_camera(CameraInput(name=name, source_type="webcam", source="0"))


def run(lab, camera_id):
    lab.manager.start_camera(camera_id)
    lab.manager._cameras[camera_id].thread.join(4)
    state = lab.manager.snapshot()
    result = next(item for item in state["cameras"] if item["id"] == camera_id)
    assert result["status"] == "ended", result.get("error")
    assert result["frames"] == 10
    assert lab.manager._decisions.flush(2, include_delivery=False)
    return result


def drain(lab):
    lab.manager._drain_session_expiries()
    assert lab.manager._decisions.flush(2, include_delivery=False)
    lab.manager._drain_session_expiries()


def test_fifty_body_track_reentries_keep_one_audit_entry_and_one_expiry_summary(lab):
    sources = [camera(lab, "First camera"), camera(lab, "Second camera")]
    session_id = None
    for entry in range(50):
        cam = lab.manager._cameras[sources[entry % 2]["id"]]
        lab.clock[0] = 100 + entry * 5
        stamp = (STAMP + timedelta(seconds=lab.clock[0])).isoformat()
        face = {"track_id": entry + 1, "track_generation": entry + 1,
                "identity": "Student A", "status": "AUTHORIZED", "face_locked": True,
                "access_allowed": True, "recognition_source": "gallery", "samples": 1}
        lab.manager._observe_sessions(cam, [face], {entry + 1: np.array([1., 0.])}, stamp)
        cam.faces = [face]
        lab.manager._record_events(cam, entry, stamp)
        # The next frame of the same track must not count as another return.
        lab.manager._record_events(cam, entry, stamp)
        active = lab.manager.sessions()["active"]
        session_id = session_id or active["people"][0]["session_id"]
        assert active["count"] == 1
        assert active["people"][0]["session_id"] == session_id
    entries = [event for event in lab.manager._events if event["type"] == "authorized"]
    assert len(entries) == 1
    assert entries[0]["presence_session_id"] == session_id
    assert active["stats"]["duplicate_entries_suppressed"] == 49
    assert lab.manager.sessions()["sessions"] == lab.manager.attendance() == []
    lab.clock[0] += 900
    drain(lab)
    assert len(lab.manager.sessions()["sessions"]) == 1
    assert lab.manager.sessions()["sessions"][0]["session_id"] == session_id


def test_session_dedup_keeps_access_denied_events(lab):
    source = camera(lab)
    cam = lab.manager._cameras[source["id"]]
    lab.manager._sessions.confirm("Student A", np.array([1., 0.]), "test")
    lab.manager._sessions.claim_entry("Student A")
    cam.faces = [{"track_id": 9, "identity": "Student A", "status": "UNAUTHORIZED",
                  "event_type": "access_denied", "face_locked": True, "access_allowed": False}]
    events = lab.manager._record_events(cam, 0, STAMP.isoformat())
    assert len(events) == 1 and events[0]["event_type"] == "access_denied"


def test_same_ttl_session_still_writes_each_local_days_attendance(lab):
    settings = DashboardSettings.model_validate(lab.manager.get_settings())
    settings.app.sessions.record_mode = "daily_and_sessions"
    lab.manager.save_settings(settings)
    source = camera(lab)
    cam = lab.manager._cameras[source["id"]]
    before_midnight = STAMP.replace(hour=15, minute=59, second=58)
    for index in range(2):
        lab.clock[0] = 100 + index * 5
        stamp = (before_midnight + timedelta(seconds=index * 5)).isoformat()
        face = {"track_id": index + 1, "identity": "Student A", "status": "AUTHORIZED",
                "face_locked": True, "access_allowed": True, "samples": 1}
        lab.manager._observe_sessions(cam, [face], {index + 1: np.array([1., 0.])}, stamp)
        cam.faces = [face]
        decisions = lab.manager._record_events(cam, 0, stamp)
        lab.manager._submit_decisions(cam, [(item, None, None, None) for item in decisions])
    assert lab.manager._decisions.flush(2, include_delivery=False)
    assert len(lab.manager.attendance()) == 2
    assert len([item for item in lab.manager._events if item["type"] == "authorized"]) == 1


def test_verified_session_has_immediate_entry_then_completed_summary_at_ttl(lab):
    source = camera(lab)
    result = run(lab, source["id"])
    assert result["faces"][0]["status"] == "AUTHORIZED"
    assert lab.recognizer.calls == 3
    assert lab.manager.attendance() == lab.manager.sessions()["sessions"] == []
    active = lab.manager.sessions()["active"]
    assert active["count"] == 1 and active["people"][0]["identity"] == "Student A"
    entered = lab.manager.sessions()["entered"]
    assert len(entered) == 1 and entered[0]["event"] == "ENTERED"
    assert entered[0]["session_id"] == active["people"][0]["session_id"]
    assert lab.manager._decisions.status()["queued"] == 0
    lab.manager.stop_camera(source["id"])
    assert lab.manager.sessions()["active"]["count"] == 1
    lab.clock[0] = 999
    drain(lab)
    assert lab.manager.sessions()["sessions"] == []
    lab.clock[0] = 1000
    drain(lab)
    rows = lab.manager.sessions()["sessions"]
    assert len(rows) == 1
    assert rows[0]["identity"] == "Student A" and rows[0]["end_reason"] == "ttl_expired"
    assert not rows[0]["physical_exit_confirmed"]
    assert rows[0]["first_seen"] == rows[0]["last_seen"]
    assert lab.manager.sessions()["active"]["count"] == 0
    drain(lab)
    assert len(lab.manager.sessions()["sessions"]) == 1
    assert lab.manager._decisions.status()["written_sessions"] == 1
    assert lab.manager.attendance() == []


def test_new_camera_and_reconnect_relink_same_session_without_full_gallery_search(lab, monkeypatch):
    first = camera(lab)
    run(lab, first["id"])
    session_id = lab.manager.sessions()["active"]["people"][0]["session_id"]

    def no_university_search(*_args, **_kwargs):
        raise AssertionError("A strong verified-session hit must not search the full gallery")

    monkeypatch.setattr(lab.manager._gallery, "match", no_university_search)
    lab.recognizer.calls = 0
    lab.clock[0] = 200
    result = run(lab, first["id"])
    assert lab.recognizer.calls == 1
    assert result["faces"][0]["session_relinked"]
    lab.clock[0] = 300
    second = camera(lab, "Lab B")
    run(lab, second["id"])
    assert lab.recognizer.calls == 2
    active = lab.manager.sessions()["active"]
    assert active["count"] == 1 and active["people"][0]["session_id"] == session_id
    assert len(active["people"][0]["cameras"]) == 2
    assert lab.manager.sessions()["sessions"] == lab.manager.attendance() == []
    # The original last_seen+TTL boundary no longer closes a recently relinked session.
    lab.clock[0] = 1000
    drain(lab)
    assert lab.manager.sessions()["active"]["count"] == 1
    assert lab.manager.sessions()["sessions"] == []


def test_a_missed_face_observation_reuses_session_without_reverification_warmup(lab):
    lab.detector.missing = {4}
    result = run(lab, camera(lab)["id"])
    assert lab.recognizer.calls == 4  # Three initial evidence samples, one session re-link.
    assert result["faces"][0]["session_relinked"]
    assert result["faces"][0]["track_generation"] > 1
    assert lab.manager.sessions()["active"]["count"] == 1
    assert lab.manager.sessions()["sessions"] == []


def test_permission_revocation_blocks_session_fast_path_and_new_attendance(lab):
    source = camera(lab)
    run(lab, source["id"])
    lab.manager.update_person("Student A", PersonUpdate(access_enabled=False))
    match = lab.manager._sessions.match(
        np.array([1.0, 0.0]),
        lab.manager._session_namespace(),
        eligible=lab.manager._session_eligible,
    )
    assert match.identity is None
    lab.recognizer.calls = 0
    lab.clock[0] = 200
    result = run(lab, source["id"])
    assert lab.recognizer.calls == 3
    assert result["faces"][0]["status"] == "UNAUTHORIZED"
    assert result["faces"][0]["access_allowed"] is False
    assert not result["faces"][0]["session_relinked"]
    assert lab.manager.attendance() == lab.manager.sessions()["sessions"] == []


def test_session_expiry_queue_pressure_preserves_event_until_successful_commit(lab, monkeypatch):
    run(lab, camera(lab)["id"])
    lab.clock[0] = 1000
    submit = lab.manager._decisions._queue.put_nowait
    monkeypatch.setattr(
        lab.manager._decisions._queue, "put_nowait", lambda *_: (_ for _ in ()).throw(queue.Full)
    )
    lab.manager._drain_session_expiries()
    assert lab.manager.sessions()["active"]["pending_expired"] == 1
    event = lab.manager._sessions.pending_expired()[0]
    assert lab.manager._decisions.submission_state(event["session_id"]) == "queue_full"
    assert len(lab.manager.sessions()["sessions"]) == 1  # Durable before legacy queue retry.
    monkeypatch.setattr(lab.manager._decisions._queue, "put_nowait", submit)
    drain(lab)
    assert lab.manager.sessions()["active"]["pending_expired"] == 0
    assert len(lab.manager.sessions()["sessions"]) == 1


def test_shutdown_and_restart_preserve_completed_summary_and_entry(lab):
    run(lab, camera(lab)["id"])
    assert lab.manager.sessions()["active"]["count"] == 1
    lab.manager.close()
    with sqlite3.connect(lab.directory / "supervision.sqlite3") as connection:
        assert connection.execute("SELECT COUNT(*) FROM presence_sessions").fetchone()[0] == 1
    restarted = runtime.CameraManager(lab.config, lab.directory / "dashboard.json")
    try:
        assert restarted.sessions()["active"]["count"] == 0
        rows = restarted.sessions()["sessions"]
        assert len(rows) == 1 and rows[0]["end_reason"] == "shutdown"
        assert rows[0]["exit_time"] == rows[0]["last_seen"]
        assert not rows[0]["physical_exit_confirmed"]
        assert len(restarted.sessions()["entered"]) == 1
        assert restarted.attendance() == []
    finally:
        restarted.close()


def test_dashboard_preview_uses_raw_pixels_and_atomic_overlay_metadata(lab, monkeypatch):
    monkeypatch.setattr(
        Pipeline,
        "annotate",
        lambda *_: (_ for _ in ()).throw(AssertionError("No server-side overlay")),
    )
    source = camera(lab)
    result = run(lab, source["id"])
    frame, metadata = lab.manager.preview_frame(source["id"])
    assert frame and metadata and metadata["faces"]
    decoded = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (160, 160, 3)
    assert np.all(decoded == 127)  # No colored face rectangle or model text in the pixels.
    assert metadata["token"].endswith(f":{metadata['epoch']}:{metadata['sequence']}")
    assert metadata["width"] == metadata["height"] == 160
    assert metadata["faces"][0]["bbox"] == result["faces"][0]["bbox"]
    metadata["faces"].clear()
    assert lab.manager.preview_frame(source["id"])[1]["faces"]  # Detached metadata.
    public = json.dumps(lab.manager.snapshot())
    assert "_authorized_embeddings" not in public and "_decision_embeddings" not in public
    assert '"embedding"' not in public
    with TestClient(
        create_app(lab.config, manager=lab.manager), base_url="http://127.0.0.1:8765"
    ) as client:
        response = client.get(f"/api/cameras/{source['id']}/frame.jpg")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        overlay = json.loads(base64.b64decode(response.headers["x-frame-metadata"]))
        assert overlay["token"] == response.headers["x-frame-token"]
        assert overlay["faces"][0]["status"] == "AUTHORIZED"
        assert '"embedding"' not in json.dumps(overlay)


def test_full_session_cache_retries_retained_verified_ema_without_recognition(lab):
    # Both profiles/gallery identities are genuine synthetic enrollments; the
    # occupied cache slot belongs to a different verified identity.
    gallery = copy.deepcopy(lab.manager._gallery)
    gallery.add("Other Student", np.array([0.0, 1.0], np.float32))
    lab.manager._replace_gallery(gallery)
    lab.manager._sessions.configure({"max_sessions": 1})
    lab.manager._sessions.confirm(
        "Other Student",
        np.array([0.0, 1.0]),
        lab.manager._session_namespace(),
        profile={"name": "Other Student"},
        timestamp=(STAMP + timedelta(seconds=100)).isoformat(),
    )
    source = camera(lab)
    result = run(lab, source["id"])
    assert result["faces"][0]["status"] == "AUTHORIZED"
    assert result["faces"][0]["recognition_source"] == "gallery"
    assert result["faces"][0]["recognition_locked"]
    assert lab.recognizer.calls == 3
    assert lab.manager.sessions()["active"]["people"][0]["identity"] == "Other Student"
    assert lab.manager._sessions.snapshot()["stats"]["capacity_rejections"] > 0
    # The expired previous visitor is persisted and acknowledged before the
    # already verified visible track gets another RAM admission opportunity.
    lab.clock[0] = 1000
    drain(lab)
    assert lab.manager.sessions()["active"]["count"] == 0
    live_camera = lab.manager._cameras[source["id"]]
    lab.manager._observe_sessions(
        live_camera,
        result["faces"],
        {},
        (STAMP + timedelta(seconds=1000)).isoformat(),
    )
    active = lab.manager.sessions()["active"]
    assert active["count"] == 1
    assert active["people"][0]["identity"] == "Student A"
    assert active["people"][0]["rejoin_eligible"]
    assert lab.recognizer.calls == 3
    assert [row["identity"] for row in lab.manager.sessions()["sessions"]] == ["Other Student"]
    assert lab.manager.attendance() == []


def test_graceful_close_retries_expired_summary_and_finalizes_active_session(
    lab, monkeypatch
):
    run(lab, camera(lab)["id"])
    lab.clock[0] = 1000
    # confirm() expires Student A at its real inactivity boundary, then opens
    # a separate still-active session, finalized explicitly as shutdown on close.
    lab.manager._sessions.confirm(
        "Still Visible",
        np.array([0.0, 1.0]),
        lab.manager._session_namespace(),
        timestamp=(STAMP + timedelta(seconds=1000)).isoformat(),
    )
    assert lab.manager._sessions.pending_expired()[0]["identity"] == "Student A"
    assert lab.manager._sessions.snapshot()["people"][0]["identity"] == "Still Visible"
    original = lab.manager._decisions._queue.put_nowait
    submissions = []

    def full_once(job):
        if job.kind == "session_expired":
            submissions.append(job.event["identity"])
            if len(submissions) == 1:
                raise queue.Full
        return original(job)

    monkeypatch.setattr(lab.manager._decisions._queue, "put_nowait", full_once)
    lab.manager.close()
    assert submissions.count("Student A") == 2
    assert submissions.count("Still Visible") == 1
    assert lab.manager._sessions.pending_expired() == []
    rows = lab.manager._decisions.sessions()
    assert len(rows) == 2
    reasons = {row["identity"]: row["end_reason"] for row in rows}
    assert reasons == {"Student A": "ttl_expired", "Still Visible": "shutdown"}
    assert all(not row["physical_exit_confirmed"] for row in rows)
    assert lab.manager._sessions.snapshot()["count"] == 0
    assert lab.manager._decisions.attendance() == []
