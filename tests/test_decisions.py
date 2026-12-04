import json
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import chokepoint.decisions as decisions


def event(key="decision-1", **changes):
    return {
        "id": key,
        "camera_id": "camera-1",
        "camera_name": "Gate",
        "session_id": "stream-1",
        "epoch": 0,
        "track_id": 1,
        "time": datetime.now(UTC).isoformat(),
        "samples": 5,
        "similarity": 0.2,
        "model_fingerprint": "recognizer-v1",
        "recognition_threshold": 0.5,
        "unknown_threshold": 0.25,
        **changes,
    }


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.delenv("CHOKEPOINT_ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("CHOKEPOINT_ALERT_WEBHOOK_TOKEN", raising=False)
    result = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    result.configure({})
    yield result
    assert result.close(timeout=3)


def submit(service, key="decision-1", vector=None, **metadata):
    vector = np.array([1, 0, 0], np.float32) if vector is None else vector
    return service.submit_unknown(
        event(key, **metadata), vector, np.full((600, 800, 3), 127, np.uint8), [100, 50, 700, 550]
    )


def test_cross_camera_cooldown_expiry_and_namespace_dimension_isolation(service):
    clock = [100.0]
    service._clock = lambda: clock[0]
    assert submit(service)
    assert service.flush(2)
    assert not submit(service, "different-camera", camera_id="camera-2", track_id=20)
    assert submit(service, "different-model", model_fingerprint="recognizer-v2")
    assert submit(service, "different-dimension", vector=np.array([1, 0], np.float32))
    assert service.flush(2)
    clock[0] += 601
    assert submit(service, "later-track", track_id=30)
    assert service.flush(2)
    assert len(service.alerts()) == 4
    assert service.status()["suppressed"] == 1


def test_crop_is_bounded_private_and_missing_webhook_does_not_send(service, monkeypatch):
    monkeypatch.setattr(service, "_post", lambda *args: pytest.fail("No endpoint must not send"))
    data = event(embedding=np.array([99.123, 87.456]), frame="must-not-persist")
    assert service.submit_unknown(
        data, np.array([1, 0, 0]), np.full((600, 800, 3), 90, np.uint8), [-10, -20, 70, 50]
    )
    assert service.flush(2)
    row = service.alerts()[0]
    assert row["type"] == "unknown_review" and row["delivery_state"] == "not_configured"
    assert "image" not in row and "embedding" not in row and "frame" not in row
    image = service.image(row["id"])
    assert len(image) <= decisions.MAX_IMAGE_BYTES
    decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= 960
    assert decoded.shape[:2] == (600, 338)
    assert row["image_kind"] == "person_context"
    assert service.acknowledge(row["id"])
    assert service.acknowledge(row["id"])
    assert service.alerts()[0]["status"] == "acknowledged"
    assert not service.acknowledge("missing")


def test_daily_attendance_is_unique_across_cameras_restart_and_kl_midnight(service, tmp_path):
    first = event("a", identity="Student A", time="2026-10-31T15:59:00+00:00")
    assert service.submit_authorized(first)
    assert not service.submit_authorized({**first, "id": "b", "camera_id": "camera-2"})
    assert service.submit_authorized({**first, "time": "2026-10-31T16:01:00+00:00"})
    assert service.flush(2)
    assert {row["day"] for row in service.attendance(10000)} == {"2026-10-31", "2026-11-01"}
    assert service.close()
    restored = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    try:
        assert restored.submit_authorized(first)
        assert restored.flush(2)
        assert len(restored.attendance()) == 2
        assert restored.status()["duplicates"] == 1
    finally:
        assert restored.close()


def test_alert_id_is_persistent_even_after_cooldown_cache_restart(service, tmp_path):
    assert submit(service)
    assert service.flush(2)
    assert service.close()
    restored = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    try:
        assert submit(restored)
        assert restored.flush(2)
        assert len(restored.alerts()) == 1
        assert restored.status()["duplicates"] == 1
    finally:
        assert restored.close()


def test_write_failure_releases_pending_cooldown_and_is_sanitized(service, monkeypatch):
    original = service._save
    monkeypatch.setattr(
        service,
        "_save",
        lambda *args: (_ for _ in ()).throw(sqlite3.OperationalError("secret token")),
    )
    assert submit(service)
    assert service.flush(2)
    assert service.status()["local_errors"] == 1
    assert service.submission_state("decision-1") == "failed"
    assert service.status()["local_retries"] == 2
    assert service.status()["unknown_cache_size"] == 0
    assert "secret" not in json.dumps(service.status())
    monkeypatch.setattr(service, "_save", original)
    assert submit(service)
    assert service.flush(2)
    assert len(service.alerts()) == 1


def test_queue_is_bounded_and_rejected_submission_does_not_claim_cooldown(service, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = service._encode

    def blocked(crop):
        entered.set()
        assert release.wait(3)
        return original(crop)

    monkeypatch.setattr(service, "_encode", blocked)
    assert submit(service, "working", namespace="working")
    assert entered.wait(1)
    small = np.zeros((16, 16, 3), np.uint8)
    try:
        for index in range(64):
            assert service.submit_unknown(
                event(f"queued-{index}", namespace=f"n-{index}"),
                np.array([1, 0]),
                small,
                [0, 0, 16, 16],
            )
        assert not service.submit_unknown(
            event("full", namespace="retry-me"), np.array([1, 0]), small, [0, 0, 16, 16]
        )
        assert service.status()["queue_full"] == 1
        assert service.submission_state("full") == "queue_full"
        assert service.status()["queue_pending"] == 64
    finally:
        release.set()
    assert service.flush(3)
    assert service.submit_unknown(
        event("retry", namespace="retry-me"), np.array([1, 0]), small, [0, 0, 16, 16]
    )
    assert service.flush(2)


def test_queued_delivery_resumes_after_restart_with_total_three_attempt_budget(
    service, tmp_path, monkeypatch
):
    assert submit(service)
    assert service.flush(2)
    assert service.close()
    path = tmp_path / "decisions.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE alerts SET delivery_state='queued',delivery_attempts=2")
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    attempts = []
    monkeypatch.setattr(
        decisions.DecisionService, "_post", staticmethod(lambda *args: attempts.append(True))
    )
    restored = decisions.DecisionService(path, tmp_path / "crops")
    try:
        restored.configure({})
        assert restored.flush(2)
        assert len(attempts) == 1
        assert restored.alerts()[0]["delivery_attempts"] == 3
        assert restored.alerts()[0]["delivery_state"] == "sent"
    finally:
        assert restored.close()


def test_webhook_payload_uses_fake_http_and_never_exposes_embedding_or_token(service, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/private-token")
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_TOKEN", "bearer-secret")
    requests = []

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return b""

    def open_request(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr(decisions, "build_opener", lambda *args: SimpleNamespace(open=open_request))
    assert submit(service)
    assert service.flush(2)
    request, timeout = requests[0]
    payload = json.loads(request.data)
    assert timeout == 3 and request.get_header("Authorization") == "Bearer bearer-secret"
    assert payload["type"] == "unknown_review" and not payload["identity_verified"]
    assert payload["unknown_threshold"] == 0.25 and payload["image_content_type"] == "image/jpeg"
    assert "image_base64" in payload and "embedding" not in payload
    assert service.alerts()[0]["delivery_state"] == "sent"
    assert "bearer-secret" not in json.dumps(service.status())
    assert "private-token" not in json.dumps(service.status())


def test_delivery_retries_are_bounded_and_local_alert_survives(service, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    attempts = []

    def fail(*args):
        attempts.append(True)
        raise RuntimeError("URL token must not escape")

    monkeypatch.setattr(service, "_post", fail)
    assert submit(service)
    assert service.flush(3)
    row = service.alerts()[0]
    assert len(attempts) == row["delivery_attempts"] == 3
    assert row["delivery_state"] == "failed" and service.image(row["id"])
    assert "token" not in row["delivery_error"]
    assert not submit(service, "new-track")


def test_retention_bounds_image_count_but_preserves_alert_metadata(service):
    service.configure({"delivery_mode": "dashboard", "max_alert_images": 2})
    for index in range(3):
        assert submit(service, f"alert-{index}", namespace=f"namespace-{index}")
    assert submit(
        service,
        "old-alert",
        namespace="old",
        time=(datetime.now(UTC) - timedelta(days=8)).isoformat(),
    )
    assert service.flush(2)
    rows = service.alerts()
    assert len(rows) == 4
    assert sum(row["has_image"] for row in rows) == 2
    assert service.image("old-alert") is None
    assert all(row["delivery_state"] == "dashboard_only" for row in rows)


def test_corrupt_database_is_not_replaced(tmp_path):
    path = tmp_path / "decisions.sqlite3"
    original = b"not a SQLite database"
    path.write_bytes(original)
    with pytest.raises(RuntimeError, match="existing data was preserved"):
        decisions.DecisionService(path, tmp_path / "crops")
    assert path.read_bytes() == original


def test_close_is_bounded_and_later_submissions_are_rejected(service, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def blocked(crop):
        entered.set()
        release.wait(2)
        return b"bounded-test-crop"

    monkeypatch.setattr(service, "_encode", blocked)
    assert submit(service)
    assert entered.wait(1)
    start = time.monotonic()
    assert not service.close(timeout=0.01)
    assert time.monotonic() - start < 0.2
    assert not submit(service, "after-close")
    release.set()
    assert service.close(timeout=2)


def test_blocked_http_does_not_delay_local_attendance(service, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    entered, release = threading.Event(), threading.Event()

    def blocked_post(*args):
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(service, "_post", blocked_post)
    assert submit(service)
    assert entered.wait(1)
    try:
        assert service.submit_authorized(event("attendance", identity="Student A"))
        assert service.flush(timeout=0.5, include_delivery=False)
        assert service.attendance()[0]["identity"] == "Student A"
        assert service.status()["delivery_active"]
    finally:
        release.set()
    assert service.flush(2)


def test_constructor_never_sends_before_persisted_mode_is_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    requests = []
    monkeypatch.setattr(
        decisions.DecisionService, "_post", staticmethod(lambda *args: requests.append(True))
    )
    store = decisions.DecisionService(tmp_path / "guard.sqlite3", tmp_path / "crops")
    try:
        assert submit(store)
        assert store.flush(1, include_delivery=False)
        time.sleep(0.15)
        assert requests == []
        assert store.alerts()[0]["delivery_state"] == "queued"
        store.configure({"delivery_mode": "dashboard"})
        assert store.flush(2)
        assert store.alerts()[0]["delivery_state"] == "dashboard_only"
        assert requests == []
    finally:
        assert store.close()


def test_master_disable_pauses_durable_delivery_and_rejects_new_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    requests = []
    monkeypatch.setattr(
        decisions.DecisionService, "_post", staticmethod(lambda *args: requests.append(True))
    )
    store = decisions.DecisionService(tmp_path / "pause.sqlite3", tmp_path / "crops")
    try:
        assert submit(store)
        assert store.flush(1, include_delivery=False)
        store.configure({"enabled": False})
        time.sleep(0.15)
        assert requests == [] and store.alerts()[0]["delivery_state"] == "queued"
        assert not submit(store, "disabled")
        assert store.submission_state("disabled") == "disabled"
        store.configure({"enabled": True})
        assert store.flush(2)
        assert requests == [True]
        assert store.alerts()[0]["delivery_state"] == "sent"
    finally:
        assert store.close()


def test_shutdown_during_failed_post_preserves_queued_retry_for_restart(service, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    entered, release = threading.Event(), threading.Event()

    def blocked_failure(*args):
        entered.set()
        release.wait(2)
        raise RuntimeError("simulated unavailable destination")

    monkeypatch.setattr(service, "_post", blocked_failure)
    assert submit(service)
    assert entered.wait(1)
    assert not service.close(timeout=0.01)
    release.set()
    assert service.close(timeout=2)
    row = service.alerts()[0]
    assert row["delivery_state"] == "queued"
    assert row["delivery_attempts"] == 1


def test_cache_capacity_and_retention_reads_remain_bounded(service):
    service.configure({"max_unknown_cache": 2})
    for index in range(3):
        assert submit(service, f"new-{index}", namespace=f"space-{index}")
    assert service.flush(2)
    assert service.status()["unknown_cache_size"] == 2
    assert service.status()["cache_evictions"] == 1
    # Expired image data is never returned, even before a periodic sweep runs.
    with sqlite3.connect(service._path) as connection:
        connection.execute(
            "UPDATE alerts SET occurred_at=?",
            ((datetime.now(UTC) - timedelta(days=8)).isoformat(),),
        )
    assert not any(row["has_image"] for row in service.alerts())
    assert service.image("new-2") is None


def test_transient_save_failure_is_retried_without_caller_resubmission(service, monkeypatch):
    original = service._save
    attempts = []

    def fail_once(*args):
        attempts.append(True)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("temporarily unavailable")
        return original(*args)

    monkeypatch.setattr(service, "_save", fail_once)
    assert submit(service)
    assert service.flush(2)
    assert len(attempts) == 2 and len(service.alerts()) == 1
    assert service.status()["local_errors"] == 0
    assert service.status()["local_retries"] == 1


def test_switch_to_dashboard_during_failed_post_prevents_additional_posts(service, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_ALERT_WEBHOOK_URL", "https://example.invalid/alerts")
    entered, release = threading.Event(), threading.Event()
    attempts = []

    def blocked_failure(*args):
        attempts.append(True)
        entered.set()
        assert release.wait(2)
        raise RuntimeError("simulated delivery failure")

    monkeypatch.setattr(service, "_post", blocked_failure)
    assert submit(service)
    assert entered.wait(1)
    service.configure({"delivery_mode": "dashboard"})
    release.set()
    assert service.flush(2)
    assert attempts == [True]
    row = service.alerts()[0]
    assert row["delivery_state"] == "dashboard_only" and row["delivery_attempts"] == 1


def test_small_completed_cache_never_evicts_pending_reservations(service, monkeypatch):
    service.configure({"max_unknown_cache": 1})
    entered, release = threading.Event(), threading.Event()
    original = service._save

    def blocked_save(job, image):
        if job.event["id"] == "person-a":
            entered.set()
            assert release.wait(2)
        return original(job, image)

    monkeypatch.setattr(service, "_save", blocked_save)
    assert submit(service, "person-a", vector=np.array([1, 0, 0]))
    assert entered.wait(1)
    try:
        assert submit(service, "person-b", vector=np.array([0, 1, 0]))
        service.configure({"max_unknown_cache": 1})
        assert not submit(service, "person-a-second-track", vector=np.array([1, 0, 0]))
        assert service.submission_state("person-a-second-track") == "suppressed"
        assert service.status()["pending_unknown_reservations"] == 2
        assert service.status()["unknown_cache_size"] == 0
    finally:
        release.set()
    assert service.flush(2)
    assert len(service.alerts()) == 2
    assert service.status()["pending_unknown_reservations"] == 0
    assert service.status()["unknown_cache_size"] <= 1


def test_hundred_attendance_events_write_once_and_restart_duplicates_only_read(
    service, tmp_path, monkeypatch
):
    saved = []
    original = service._save

    def record_save(job, image):
        saved.append(job.kind)
        return original(job, image)

    monkeypatch.setattr(service, "_save", record_save)
    first = event("repeat-0", identity="Student A", time="2026-10-31T10:00:00+00:00")
    assert service.submit_authorized(first)
    for index in range(1, 100):
        assert not service.submit_authorized(
            {**first, "id": f"repeat-{index}", "camera_id": f"camera-{index % 6}"}
        )
    assert service.flush(2)
    assert saved == ["authorized"]
    assert service.status()["written_attendance"] == 1
    assert service.status()["attendance_db_checks"] == 1
    assert service.status()["attendance_suppressed"] == 99
    assert service.close()
    restored = decisions.DecisionService(tmp_path / "decisions.sqlite3", tmp_path / "crops")
    restored.configure({})
    restart_saves = []
    real_save = restored._save

    def save_after_restart(job, image):
        restart_saves.append(job.kind)
        return real_save(job, image)

    monkeypatch.setattr(restored, "_save", save_after_restart)
    try:
        assert restored.submit_authorized({**first, "id": "restart-track"})
        assert restored.flush(2)
        assert restart_saves == []
        assert not restored.submit_authorized({**first, "id": "another-restart-track"})
        assert len(restored.attendance()) == 1
        assert restored.submit_authorized(
            {**first, "id": "next-day", "time": "2026-10-31T16:01:00+00:00"}
        )
        assert restored.flush(2)
        assert restart_saves == ["authorized"]
        assert len(restored.attendance()) == 2
    finally:
        assert restored.close()


def test_attendance_reservation_survives_small_cache_and_releases_after_failure(
    service, monkeypatch
):
    monkeypatch.setattr(decisions, "MAX_ATTENDANCE_CACHE", 1)
    entered, release = threading.Event(), threading.Event()
    real_save = service._save

    def blocked(job, image):
        entered.set()
        assert release.wait(2)
        return real_save(job, image)

    monkeypatch.setattr(service, "_save", blocked)
    first = event("a", identity="Student A")
    assert service.submit_authorized(first)
    assert entered.wait(1)
    try:
        assert service.submit_authorized(event("b", identity="Student B"))
        assert not service.submit_authorized({**first, "id": "a-again"})
        assert service.status()["pending_attendance_reservations"] == 2
    finally:
        release.set()
    assert service.flush(2)
    assert service.status()["attendance_cache_size"] == 1
    assert service.status()["pending_attendance_reservations"] == 0
    monkeypatch.setattr(
        service, "_save", lambda *args: (_ for _ in ()).throw(sqlite3.OperationalError("temporary"))
    )
    failed = event("failed", identity="Student C")
    assert service.submit_authorized(failed)
    assert service.flush(2)
    assert service.submission_state("failed") == "failed"
    assert service.status()["pending_attendance_reservations"] == 0
    monkeypatch.setattr(service, "_save", real_save)
    assert service.submit_authorized({**failed, "id": "retried"})
    assert service.flush(2)
    assert len(service.attendance()) == 3


def test_list_polling_and_unchanged_configuration_issue_no_database_writes(service, monkeypatch):
    service.configure({"delivery_mode": "dashboard"})
    assert submit(service, "expired", time=(datetime.now(UTC) - timedelta(days=8)).isoformat())
    assert service.flush(2)
    statements = []
    connect = service._connect

    def tracked_connect():
        connection = connect()
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(service, "_connect", tracked_connect)
    watcher = sqlite3.connect(service._path)
    try:
        before = watcher.execute("PRAGMA data_version").fetchone()[0]
        for _ in range(100):
            assert service.alerts()[0]["has_image"] == 0
            assert service.image("expired") is None
        service.configure({"delivery_mode": "dashboard"})
        # Cleanup also avoids updates to old rows whose image is already NULL.
        service._prune_images()
        service._prune_images()
        after = watcher.execute("PRAGMA data_version").fetchone()[0]
    finally:
        watcher.close()
    assert before == after
    assert not any(
        sql.lstrip().upper().startswith(("UPDATE", "INSERT", "DELETE")) for sql in statements
    )


@pytest.mark.parametrize("bbox", [[0, 40, 100, 180], [1820, 40, 1920, 180], [900, 40, 1000, 180]])
def test_person_context_uses_full_visible_height_and_stays_inside_landscape_frame(bbox):
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[:100] = [10, 20, 30]
    image[900:] = [100, 150, 200]
    crop = decisions.DecisionService._person_crop(image, bbox)
    assert crop.shape == (960, 540, 3)
    np.testing.assert_array_equal(crop[0, 0], [10, 20, 30])
    np.testing.assert_array_equal(crop[-1, -1], [100, 150, 200])
    assert crop.max() <= image.max()
    assert not np.shares_memory(image, crop)


def test_person_context_shifts_strip_to_include_face_at_either_edge():
    image = np.zeros((400, 1000, 3), np.uint8)
    image[:, :10] = [255, 0, 0]
    image[:, -10:] = [0, 255, 0]
    left = decisions.DecisionService._person_crop(image, [-5, 20, 20, 70])
    right = decisions.DecisionService._person_crop(image, [980, 20, 1005, 70])
    assert left.shape == right.shape == (400, 225, 3)
    np.testing.assert_array_equal(left[0, 0], [255, 0, 0])
    np.testing.assert_array_equal(right[-1, -1], [0, 255, 0])
    assert not left[:, :, 1].any() and not right[:, :, 0].any()


def test_legacy_face_images_stay_servable_and_are_labeled_face(service):
    assert submit(service)
    assert service.flush(2)
    original_image = service.image("decision-1")
    with sqlite3.connect(service._path) as connection:
        metadata = json.loads(connection.execute("SELECT metadata FROM alerts").fetchone()[0])
        metadata.pop("image_kind")
        connection.execute("UPDATE alerts SET metadata=?", (json.dumps(metadata),))
    assert service.alerts()[0]["image_kind"] == "face"
    assert service.image("decision-1") == original_image


def test_encoder_keeps_body_context_bounded_for_high_detail_input():
    image = np.random.default_rng(42).integers(0, 256, (960, 960, 3), dtype=np.uint8)
    encoded = decisions.DecisionService._encode(image)
    decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    assert len(encoded) <= decisions.MAX_IMAGE_BYTES
    assert max(decoded.shape[:2]) <= 960
    assert max(decoded.shape[:2]) > 320
