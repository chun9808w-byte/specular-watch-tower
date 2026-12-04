"""Process-local session semantics and cache-first matching without I/O."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from chokepoint.identity import Gallery, Match, TrackletStore
from chokepoint.sessions import SessionCache


def test_one_entry_claim_across_concurrent_cameras_and_new_claim_after_ttl():
    from concurrent.futures import ThreadPoolExecutor

    clock = [100.0]
    cache = SessionCache(clock=lambda: clock[0])
    first = cache.confirm("Teammate A", np.array([1.0, 0.0]), "test")
    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(pool.map(lambda _: cache.claim_entry("Teammate A"), range(50)))
    assert sum(item["first_entry"] for item in claims) == 1
    assert {item["session_id"] for item in claims} == {first["session_id"]}
    assert cache.snapshot()["stats"]["duplicate_entries_suppressed"] == 49
    clock[0] += 5
    assert cache.observe("Teammate A")
    assert cache.snapshot()["people"][0]["session_id"] == first["session_id"]
    clock[0] += 900
    second = cache.confirm("Teammate A", np.array([1.0, 0.0]), "test")
    assert second["session_id"] != first["session_id"]
    assert cache.claim_entry("Teammate A")["first_entry"]
    assert cache.snapshot()["stats"]["sessions_started"] == 2


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


BASE = datetime(2026, 11, 2, tzinfo=UTC)


def stamp(seconds=0):
    return (BASE + timedelta(seconds=seconds)).isoformat()


def confirmed(cache, identity="Alice", vector=(1, 0), **options):
    return cache.confirm(
        identity, np.asarray(vector, np.float32), "model:gallery-v1", timestamp=stamp(), **options
    )


def test_ttl_uses_last_observation_and_reverification_keeps_same_session():
    clock = Clock()
    cache = SessionCache(ttl_seconds=900, clock=clock)
    first = confirmed(
        cache,
        profile={"student_id": "A", "name": "Alice", "role": "Student"},
        camera_id="one",
        camera_name="Entrance",
    )
    clock.value = 600
    assert cache.observe("Alice", camera_id="two", camera_name="Lab", timestamp=stamp(600))
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity == "Alice"
    clock.value = 1499
    row = cache.snapshot()["people"][0]
    assert row["session_id"] == first["session_id"]
    assert row["first_seen"] == stamp()
    assert row["last_seen"] == stamp(600)
    assert row["expires_in_seconds"] == 1
    assert len(row["cameras"]) == 2
    assert cache.expire() == []
    clock.value = 1500
    assert cache.snapshot()["count"] == 0
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity is None
    summary = cache.expire()[0]
    assert summary["first_seen"] == stamp()
    assert summary["last_seen"] == stamp(600)
    assert summary["expired_at"] == stamp(1500)
    assert summary["end_reason"] == "ttl_expired"
    assert summary["duration_seconds"] == 600


def test_expired_summaries_stay_until_ack_and_return_defensive_copies():
    clock = Clock()
    cache = SessionCache(ttl_seconds=10, clock=clock)
    first = confirmed(cache, profile={"name": "Alice"})
    clock.value = 10
    pending = cache.expire()
    pending[0]["profile"]["name"] = "Changed"
    assert cache.expire()[0]["profile"]["name"] == "Alice"
    assert cache.pending_expired()[0]["session_id"] == first["session_id"]
    assert cache.ack_expired(first["session_id"])
    assert not cache.ack_expired(first["session_id"])
    assert cache.pending_expired() == []
    second = confirmed(cache)
    assert second["session_id"] != first["session_id"]


def test_observe_does_not_create_unverified_sessions_or_mutate_face_template():
    clock = Clock()
    cache = SessionCache(clock=clock)
    assert not cache.observe("Unverified", timestamp=stamp())
    supplied = np.array([3.0, 0.0], np.float32)
    first = cache.confirm("Alice", supplied, "model", timestamp=stamp())
    supplied[:] = [0, 1]
    clock.value = 2
    assert cache.observe("Alice", timestamp=stamp(2))
    assert cache.match(np.array([1, 0]), "model").identity == "Alice"
    assert cache.match(np.array([0, 1]), "model").identity is None
    assert cache.snapshot()["people"][0]["session_id"] == first["session_id"]


def test_namespace_dimensions_permissions_and_invalidation_prevent_fast_rejoin():
    cache = SessionCache()
    confirmed(cache)
    assert cache.match(np.array([1, 0]), "other-model").identity is None
    assert cache.match(np.array([1, 0, 0]), "model:gallery-v1").identity is None
    assert (
        cache.match(np.array([1, 0]), "model:gallery-v1", eligible=lambda _: False).identity is None
    )
    assert (
        cache.match(
            np.array([1, 0]), "model:gallery-v1", eligible=lambda _: {"allowed": True}
        ).identity
        == "Alice"
    )
    cache.invalidate(identity="Alice")
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity is None
    assert cache.snapshot()["count"] == 1
    assert cache.snapshot()["people"][0]["rejoin_eligible"] is False
    confirmed(cache)
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity == "Alice"


def test_ambiguity_is_not_resolved_by_sorted_identity_order():
    cache = SessionCache()
    confirmed(cache, "Alice", (1, 0))
    confirmed(cache, "Bob", (1, 0.01))
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity is None
    assert cache.match(np.array([0, 1]), "model:gallery-v1").identity is None


def test_current_policy_callback_failure_falls_back_instead_of_authorizing():
    cache = SessionCache()
    confirmed(cache)

    def unavailable(_):
        raise RuntimeError("Policy unavailable")

    assert cache.match(np.array([1, 0]), "model:gallery-v1", eligible=unavailable).identity is None


def test_capacity_never_evicts_an_active_visit_or_loses_pending_expiry():
    clock = Clock()
    cache = SessionCache(ttl_seconds=10, max_sessions=1, clock=clock)
    cache.MAX_PENDING = 1
    original = confirmed(cache)
    assert confirmed(cache, "Bob", (0, 1)) is None
    assert cache.snapshot()["people"][0]["identity"] == "Alice"
    clock.value = 10
    cache.expire()
    assert confirmed(cache, "Bob", (0, 1)) is not None
    clock.value = 20
    assert len(cache.expire()) == 1
    assert cache.snapshot()["count"] == 0
    assert confirmed(cache, "Carol", (-1, 0)) is None
    cache.ack_expired(original["session_id"])
    assert cache.expire()[0]["identity"] == "Bob"
    assert confirmed(cache, "Carol", (-1, 0)) is not None


def test_private_vectors_and_untrusted_profile_fields_never_leave_cache():
    cache = SessionCache()
    first = confirmed(
        cache,
        profile={"name": "Alice", "embedding": [1, 0], "password": "secret", "role": "Student"},
    )
    first["profile"]["name"] = "External mutation"
    public = json.dumps(cache.snapshot(), allow_nan=False)
    assert '"embedding"' not in public and '"namespace"' not in public
    assert "password" not in public and "secret" not in public
    assert cache.snapshot()["people"][0]["name"] == "Alice"


@pytest.mark.parametrize(
    "vector", [np.zeros(2), np.array([np.nan, 0]), np.ones((1, 2)), np.ones(4097)]
)
def test_invalid_templates_are_rejected(vector):
    with pytest.raises(ValueError):
        SessionCache().confirm("Alice", vector, "model")


@pytest.mark.parametrize(
    "options",
    [
        {"ttl_seconds": 0},
        {"ttl_seconds": float("inf")},
        {"max_sessions": 0},
        {"max_sessions": True},
        {"rejoin_threshold": 0.4},
        {"rejoin_margin": 0},
        {"not_a_setting": 1},
    ],
)
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        SessionCache().configure(options)


def test_monotonic_clock_rollback_does_not_extend_session():
    clock = Clock()
    clock.value = 10
    cache = SessionCache(clock=clock)
    confirmed(cache)
    clock.value = 9
    with pytest.raises(ValueError, match="backwards"):
        cache.observe("Alice", timestamp=stamp(1))
    clock.value = 10
    assert cache.snapshot()["people"][0]["last_seen"] == stamp()


def test_full_verification_can_replace_template_in_new_namespace_without_new_visit():
    cache = SessionCache()
    first = confirmed(cache)
    second = cache.confirm("Alice", np.array([0, 1, 0]), "new-model", timestamp=stamp(1))
    assert first["session_id"] == second["session_id"]
    assert cache.match(np.array([0, 1, 0]), "new-model").identity == "Alice"
    assert cache.match(np.array([1, 0]), "model:gallery-v1").identity is None


def test_relinked_track_records_one_actual_crop_and_lock_is_reset_on_loss():
    store = TrackletStore(lock_authorized=True)
    result = store.relink(7, np.array([1, 0]), 0, Match("Alice", 0.9, 0.3))
    assert result.source == "session" and result.samples == 1 and result.locked
    gallery = Gallery("model")
    gallery.add("Alice", np.array([1, 0]))
    same = store.update(7, np.array([0, 1]), 1, gallery)
    assert same is result and same.samples == 1
    store.retain_visible(set())
    assert store.get(7) is None


def test_full_gallery_match_matrix_is_reused_and_invalidated_after_enrollment_change():
    gallery = Gallery("model")
    gallery.add("Alice", np.array([1, 0]))
    gallery.match(np.array([1, 0]))
    matrix = gallery._match_matrix
    gallery.match(np.array([0, 1]))
    assert gallery._match_matrix is matrix
    gallery.add("Bob", np.array([0, 1]))
    assert gallery._match_matrix is None
    assert gallery.match(np.array([0, 1])).identity == "Bob"
    gallery.remove("Bob")
    assert gallery._match_matrix is None
    assert gallery.match(np.array([1, 0])).identity == "Alice"
