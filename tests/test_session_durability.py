"""Crash recovery and atomic metadata-only entry/completion persistence."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from chokepoint.sessions import SessionCache

BASE = datetime(2026, 11, 12, tzinfo=UTC)


def cache_at(path, clock, ttl=900):
    return SessionCache(
        db_path=path,
        ttl_seconds=ttl,
        clock=lambda: clock[0],
        wall_clock=lambda: BASE + timedelta(seconds=clock[0]),
    )


def confirm(cache, clock, identity="Alice", camera="one"):
    return cache.confirm(
        identity,
        np.array([1.0, 0.0]),
        "private-model-namespace",
        timestamp=(BASE + timedelta(seconds=clock[0])).isoformat(),
        camera_id=camera,
        camera_name=camera,
        profile={"name": identity},
    )


def test_first_entry_is_immediate_atomic_and_concurrent_cameras_share_it(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    cache = cache_at(path, clock)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda index: confirm(cache, clock, camera=str(index)), range(40)))
    assert len({row["session_id"] for row in rows}) == 1
    entries = cache.records("entered")
    assert len(entries) == 1 and entries[0]["event"] == "ENTERED"
    assert entries[0]["id"] == rows[0]["session_id"]
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM active_sessions").fetchone()[0] == 1
        serialized = connection.execute("SELECT metadata FROM active_sessions").fetchone()[0]
    assert "embedding" not in serialized and "private-model" not in serialized
    cache.finalize()


def test_crash_restores_identity_ttl_and_dedup_but_requires_fresh_face_verification(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    original = cache_at(path, clock)
    first = confirm(original, clock)
    original._storage.close()  # Simulate process loss without a clean finalization.
    clock[0] = 500
    restored = cache_at(path, clock)
    assert restored.snapshot()["people"][0]["expires_in_seconds"] == 400
    assert restored.match(np.array([1.0, 0.0]), "private-model-namespace").identity is None
    assert not restored.claim_entry("Alice")["first_entry"]
    second = confirm(restored, clock, camera="two")
    assert second["session_id"] == first["session_id"]
    assert restored.match(np.array([1.0, 0.0]), "private-model-namespace").identity == "Alice"
    assert len(restored.records("entered")) == 1
    clock[0] = 1399
    assert restored.snapshot()["count"] == 1
    clock[0] = 1400
    assert restored.snapshot()["count"] == 0
    row = restored.records()[0]
    assert row["duration_seconds"] == 500
    assert row["exit_time"] == second["last_seen"]
    assert row["end_reason"] == "ttl_expired"


def test_expired_on_restart_finalizes_once_and_outbox_survives_retry(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    first = cache_at(path, clock)
    entry = confirm(first, clock)
    first._storage.close()
    clock[0] = 901
    second = cache_at(path, clock)
    assert second.snapshot()["count"] == 0
    assert len(second.records()) == len(second.pending_expired()) == 1
    second._storage.close()
    third = cache_at(path, clock)
    assert len(third.records()) == len(third.pending_expired()) == 1
    third.ack_expired(entry["session_id"])
    third._storage.close()
    fourth = cache_at(path, clock)
    assert fourth.pending_expired() == []
    assert len(fourth.records()) == 1
    assert confirm(fourth, clock)["session_id"] != entry["session_id"]
    assert len(fourth.records("entered")) == 2


def test_clean_shutdown_durably_completes_active_sessions_idempotently(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    cache = cache_at(path, clock)
    confirm(cache, clock)
    clock[0] = 42
    confirm(cache, clock)
    cache.finalize()
    cache.finalize()
    assert cache.snapshot()["count"] == 0
    assert len(cache.records()) == 1
    row = cache.records()[0]
    assert row["end_reason"] == "shutdown" and row["duration_seconds"] == 42
    assert not row["physical_exit_confirmed"]
    restored = cache_at(path, clock)
    assert restored.snapshot()["count"] == 0
    assert restored.pending_expired() == cache.pending_expired()


def test_observations_batch_heartbeats_and_never_read_database_per_frame(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    cache = cache_at(path, clock)
    confirm(cache, clock)
    statements = []
    cache._storage._connection.set_trace_callback(statements.append)
    for frame in range(1, 301):
        clock[0] = frame / 100
        cache.observe("Alice", timestamp=(BASE + timedelta(seconds=clock[0])).isoformat())
    commits = [statement for statement in statements if statement == "COMMIT"]
    assert len(commits) == 3
    assert not any(statement.startswith("SELECT") for statement in statements)
    cache._storage.close()
    restored = cache_at(path, clock)
    last = datetime.fromisoformat(restored.snapshot()["people"][0]["last_seen"])
    assert 0 <= (BASE + timedelta(seconds=3) - last).total_seconds() <= 1


def test_entry_storage_failure_rolls_back_both_tables_and_ram(tmp_path):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    cache = cache_at(path, clock)
    cache._storage._connection.execute("""CREATE TRIGGER fail_entry BEFORE INSERT ON session_entries
        BEGIN SELECT RAISE(ABORT, 'simulated full disk'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        confirm(cache, clock)
    assert cache.snapshot()["count"] == 0
    assert cache.records("entered") == []
    assert cache._storage.recover() == ([], [])
    cache._storage._connection.execute("DROP TRIGGER fail_entry")
    assert confirm(cache, clock)
    assert len(cache.records("entered")) == 1


def test_completion_storage_failure_preserves_active_visit_for_retry(tmp_path, monkeypatch):
    path, clock = tmp_path / "sessions.sqlite3", [0.0]
    cache = cache_at(path, clock)
    confirm(cache, clock)
    original = cache._storage.complete
    monkeypatch.setattr(
        cache._storage,
        "complete",
        lambda _: (_ for _ in ()).throw(sqlite3.OperationalError("simulated storage outage")),
    )
    clock[0] = 900
    with pytest.raises(sqlite3.OperationalError):
        cache.expire()
    assert "Alice" in cache.active_sessions
    assert cache.pending_expired() == []
    monkeypatch.setattr(cache._storage, "complete", original)
    assert len(cache.expire()) == len(cache.records()) == 1
