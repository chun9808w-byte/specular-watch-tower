"""Expired in-memory sessions are persisted only through the local writer queue."""

import json
import queue
import sqlite3
import threading
from datetime import UTC, datetime

import numpy as np
import pytest

import chokepoint.decisions as decisions


def expired(key="a" * 32, **changes):
    return {
        "session_id": key,
        "identity": "Student A",
        "first_seen": "2026-11-02T02:00:00+00:00",
        "last_seen": "2026-11-02T02:15:00+00:00",
        "expired_at": "2026-11-02T02:30:00+00:00",
        "end_reason": "ttl_expired",
        "profile": {"student_id": "STU-1", "name": "Alice", "role": "Student", "lab_session": "A"},
        **changes,
    }


@pytest.fixture
def service(tmp_path, monkeypatch):
    for name in (
        "CHOKEPOINT_ALERT_WEBHOOK_URL",
        "CHOKEPOINT_ALERT_WEBHOOK_TOKEN",
        "CHOKEPOINT_TELEGRAM_BOT_TOKEN",
        "CHOKEPOINT_TELEGRAM_CHAT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    result = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    result.configure({"delivery_mode": "dashboard"})
    yield result
    assert result.close(timeout=3)


def test_only_expired_summary_queues_sql_work_and_never_media_or_network(service, monkeypatch):
    calls = []
    original = service._connect

    def tracked_connect():
        calls.append(threading.current_thread().name)
        return original()

    monkeypatch.setattr(service, "_connect", tracked_connect)
    monkeypatch.setattr(service, "_encode", lambda *_: pytest.fail("No session image work"))
    monkeypatch.setattr(service, "_post", lambda *_: pytest.fail("Session must not notify"))
    assert service.sessions() == []
    calls.clear()
    assert service.submit_session_expired(
        expired(
            embedding=np.array([99.0, 88.0]),
            frame="private",
            profile={"name": "Alice", "embedding": [99.0, 88.0]},
        )
    )
    assert service.flush(2, include_delivery=False)
    assert "local-decisions" in calls
    assert threading.current_thread().name not in calls
    result = service.sessions()[0]
    assert result["first_seen"] == "2026-11-02T02:00:00+00:00"
    assert result["last_seen"] == "2026-11-02T02:15:00+00:00"
    assert result["expired_at"] == "2026-11-02T02:30:00+00:00"
    assert result["end_reason"] == "ttl_expired" and not result["physical_exit_confirmed"]
    assert "embedding" not in json.dumps(result) and "private" not in json.dumps(result)
    assert service.status()["written_sessions"] == 1
    assert service.status()["session_pending"] == 0
    assert service.status()["delivery_pending"] == 0
    assert service.submission_state("a" * 32) == "saved"
    assert service.attendance() == service.alerts() == []


def test_duplicate_summary_is_one_row_across_camera_events_and_restart(service, tmp_path):
    assert service.submit_session_expired(expired())
    assert not service.submit_session_expired(expired(camera_id="second-camera"))
    assert service.flush(2, include_delivery=False)
    assert not service.submit_session_expired(expired(camera_id="third-camera"))
    assert service.submission_state("a" * 32) == "saved"
    assert service.close()
    restored = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    try:
        restored.configure({"delivery_mode": "dashboard"})
        assert restored.submit_session_expired(expired())
        assert restored.flush(2, include_delivery=False)
        assert len(restored.sessions()) == 1
        assert restored.status()["written_sessions"] == 0
        assert restored.status()["duplicates"] == 1
        assert restored.submission_state("a" * 32) == "duplicate"
    finally:
        assert restored.close()


def test_queue_full_releases_session_reservation_for_retry(service, monkeypatch):
    original = service._queue.put_nowait
    monkeypatch.setattr(service._queue, "put_nowait", lambda *_: (_ for _ in ()).throw(queue.Full))
    assert not service.submit_session_expired(expired())
    assert service.submission_state("a" * 32) == "queue_full"
    assert service.status()["session_pending"] == 0
    assert service.sessions() == []
    monkeypatch.setattr(service._queue, "put_nowait", original)
    assert service.submit_session_expired(expired())
    assert service.flush(2, include_delivery=False)
    assert len(service.sessions()) == 1


def test_failed_session_write_can_retry_without_poisoning_dedup(service, monkeypatch):
    original = service._save
    monkeypatch.setattr(
        service,
        "_save",
        lambda *_: (_ for _ in ()).throw(sqlite3.OperationalError("sensitive database path")),
    )
    assert service.submit_session_expired(expired())
    assert service.flush(2, include_delivery=False)
    assert service.submission_state("a" * 32) == "failed"
    assert service.status()["session_pending"] == 0
    assert service.status()["session_cache_size"] == 0
    assert "sensitive" not in json.dumps(service.status())
    monkeypatch.setattr(service, "_save", original)
    assert service.submit_session_expired(expired())
    assert service.flush(2, include_delivery=False)
    assert len(service.sessions()) == 1


def test_blocked_notification_does_not_block_expired_session_commit(service, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/receiver")
    service.configure({"delivery_mode": "webhook"})

    def blocked(*_):
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(service, "_post", blocked)
    alert = {
        "id": "unknown",
        "time": datetime.now(UTC).isoformat(),
        "identity": None,
        "model_fingerprint": "synthetic",
        "camera_id": "one",
    }
    try:
        assert service.submit_unknown(
            alert, np.array([1.0, 0.0]), np.zeros((32, 32, 3), np.uint8), [0, 0, 32, 32]
        )
        assert entered.wait(1)
        assert service.submit_session_expired(expired())
        assert service.flush(1, include_delivery=False)
        assert len(service.sessions()) == 1
        assert service.status()["delivery_active"]
    finally:
        release.set()
    assert service.flush(2)


def test_session_search_filters_persisted_history_before_limit_and_use_kl_day(service):
    assert service.submit_session_expired(
        expired("first", identity="Literal %_", profile={"name": "Earlier Person"})
    )
    assert service.submit_session_expired(
        expired(
            "second",
            identity="Other",
            first_seen="2026-11-02T15:00:00+00:00",
            last_seen="2026-11-02T15:30:00+00:00",
            expired_at="2026-11-02T16:00:00+00:00",
        )
    )
    assert service.flush(2, include_delivery=False)
    assert service.sessions(limit=1)[0]["session_id"] == "second"
    assert service.sessions(limit=1, query="%_")[0]["session_id"] == "first"
    assert service.sessions(query="earlier person")[0]["session_id"] == "first"
    assert service.sessions(day="2026-11-03")[0]["session_id"] == "second"
    assert len(service.sessions(day="2026-11-02")) == 1
    assert service.sessions(query="%_ OR 1=1") == []
    for kwargs in ({"limit": 0}, {"query": "x" * 201}, {"day": "2026-02-30"}, {"day": "2 Nov"}):
        with pytest.raises(ValueError):
            service.sessions(**kwargs)


@pytest.mark.parametrize(
    "changes",
    [
        {"session_id": ""},
        {"identity": ""},
        {"end_reason": "left_room"},
        {"first_seen": "2026-11-02T02:00:00"},
        {"last_seen": "bad"},
        {"last_seen": "2026-11-02T03:00:00+00:00"},
        {"expired_at": None},
        {"session_id": "bad\nID"},
        {"identity": 42},
    ],
)
def test_invalid_session_claims_never_reach_storage(service, changes):
    with pytest.raises(ValueError):
        service.submit_session_expired(expired(**changes))
    assert service.sessions() == []
    assert service.status()["written_sessions"] == 0


def test_stop_and_restart_do_not_synthesize_expiry_or_exit_records(service, tmp_path):
    # The session lifecycle remains owned by SessionCache in RAM. Starting,
    # stopping, and reading this writer cannot create an expiry event.
    assert service.sessions() == []
    assert service.close()
    restored = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    try:
        assert restored.sessions() == []
        assert restored.attendance() == []
    finally:
        assert restored.close()


def test_old_attendance_database_is_migrated_additively(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE attendance(id TEXT NOT NULL,day TEXT NOT NULL,"
            "identity TEXT NOT NULL,metadata TEXT NOT NULL,"
            "PRIMARY KEY(id,day),UNIQUE(day,identity))"
        )
        connection.execute("INSERT INTO attendance VALUES('old','2026-11-01','Alice','{}')")
        connection.execute("PRAGMA user_version=1")
    service = decisions.DecisionService(path, tmp_path / "crops")
    try:
        assert service.attendance() == [{"day": "2026-11-01"}]
        assert service.sessions() == []
        assert service.submit_session_expired(expired())
        assert service.flush(2, include_delivery=False)
        assert len(service.sessions()) == 1
        assert len(service.attendance()) == 1
    finally:
        assert service.close()


def test_unicode_and_quoted_profile_search_uses_decoded_text(service):
    assert service.submit_session_expired(
        expired(profile={"name": '李明 "Research"', "lab_session": "实验室 A"})
    )
    assert service.flush(2, include_delivery=False)
    assert len(service.sessions(query='李明 "Research"')) == 1
    assert len(service.sessions(query="实验室")) == 1


def test_completed_session_dedup_is_bounded_and_sql_still_guards_evicted_keys(service, monkeypatch):
    monkeypatch.setattr(decisions, "MAX_SESSION_CACHE", 2)
    for index in range(3):
        assert service.submit_session_expired(expired(f"session-{index}"))
    assert service.flush(2, include_delivery=False)
    assert service.status()["session_cache_size"] == 2
    assert service.submit_session_expired(expired("session-0"))
    assert service.flush(2, include_delivery=False)
    assert len(service.sessions()) == 3
    assert service.submission_state("session-0") == "duplicate"
