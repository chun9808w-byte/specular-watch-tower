"""Telegram transport and durable multi-image security incidents use fake HTTP only."""

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from chokepoint.config import SupervisionConfig
from chokepoint.decisions import MAX_IMAGE_BYTES, DecisionService, _NoRedirect

TOKEN = "123456789:" + "a" * 35
CHAT = "-1001234567890"


def event(key="incident", **changes):
    return dict(
        id=key,
        camera_id="cam",
        camera_name="Lab entrance",
        camera_location="Block A",
        session_id="stream",
        epoch=0,
        track_id=1,
        samples=5,
        time=datetime.now(UTC).isoformat(),
        model_fingerprint="arcface",
        similarity=0.1,
        **changes,
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    for name in (
        "CHOKEPOINT_TELEGRAM_BOT_TOKEN",
        "CHOKEPOINT_TELEGRAM_CHAT_ID",
        "CHOKEPOINT_ALERT_WEBHOOK_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    service = DecisionService(tmp_path / "records.sqlite3", tmp_path / "crops")
    service.configure({"delivery_mode": "telegram"})
    yield service
    assert service.close(timeout=4)


def unknown(store, key="unknown"):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[100:300, 200:400] = (255, 100, 0)
    return store.submit_unknown(event(key), np.array([1.0, 0.0, 0.0]), frame, [200, 100, 400, 300])


def decode(blob):
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)


def test_unknown_stores_distinct_bounded_face_person_and_full_frame(store):
    assert unknown(store)
    assert store.flush()
    row = store.alerts()[0]
    assert row["available_image_kinds"] == ["person_context", "face", "frame"]
    assert row["delivery_state"] == "not_configured"
    assert "image" not in row and "face_image" not in row and "frame_image" not in row
    context, face, frame = [store.image(row["id"], kind) for kind in row["available_image_kinds"]]
    assert all(len(blob) <= MAX_IMAGE_BYTES for blob in (context, face, frame))
    assert decode(face).shape[:2] == (200, 200)
    assert decode(frame).shape[:2] == (540, 960)
    assert decode(context).shape[0] > decode(context).shape[1]
    assert max(decode(context).shape[:2]) <= 960
    assert store.image(row["id"]) == context
    with pytest.raises(ValueError):
        store.image(row["id"], "raw_secret")


def test_telegram_album_transport_uses_face_and_full_frame_without_token_payload(
    store, monkeypatch
):
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_CHAT_ID", CHAT)
    requests = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            return b'{"ok":true,"result":[{"message_id":1},{"message_id":2}]}'

    def opener(handler):
        assert handler is _NoRedirect

        def send(request, timeout):
            requests.append(request)
            assert timeout == 3
            return Response()

        return SimpleNamespace(open=send)

    monkeypatch.setattr("chokepoint.decisions.build_opener", opener)
    assert unknown(store)
    assert store.flush()
    assert len(requests) == 1
    request = requests[0]
    assert request.full_url == f"https://api.telegram.org/bot{TOKEN}/sendMediaGroup"
    assert "multipart/form-data" in request.headers["Content-type"]
    body = request.data
    assert b"attach://face" in body and b"attach://frame" in body
    assert b'filename="face.jpg"' in body and b'filename="frame.jpg"' in body
    assert b"Block A" in body and b"Lab entrance" in body and b"Alert ID: unknown" in body
    assert TOKEN.encode() not in body
    assert store.alerts()[0]["delivery_state"] == "sent"
    status = store.status()
    assert status["telegram_configured"] and status["delivery_configured"]
    assert TOKEN not in json.dumps(status)
    assert CHAT not in json.dumps(status)


def test_telegram_http_200_ok_false_is_failed_and_uses_three_attempts(store, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_CHAT_ID", CHAT)
    attempts = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            return json.dumps({"ok": False, "description": TOKEN}).encode()

    monkeypatch.setattr(
        "chokepoint.decisions.build_opener",
        lambda _: SimpleNamespace(open=lambda *args, **kwargs: (attempts.append(1), Response())[1]),
    )
    assert unknown(store)
    assert store.flush()
    row = store.alerts()[0]
    assert len(attempts) == 3 and row["delivery_attempts"] == 3
    assert row["delivery_state"] == "failed"
    assert TOKEN not in json.dumps(row) and TOKEN not in json.dumps(store.status())


def test_telegram_reconfiguration_prevents_retry_and_does_not_block_attendance(store, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_CHAT_ID", CHAT)
    entered, release = threading.Event(), threading.Event()
    attempts = []

    def blocked(*args):
        attempts.append(1)
        entered.set()
        assert release.wait(3)
        raise RuntimeError(TOKEN)

    monkeypatch.setattr(store, "_send_telegram", blocked)
    assert unknown(store)
    assert entered.wait(2)
    try:
        assert store.submit_authorized(event("attendance", identity="STU-01"))
        assert store.flush(1, include_delivery=False)
        assert len(store.attendance()) == 1
        store.configure({"delivery_mode": "dashboard"})
    finally:
        release.set()
    assert store.flush()
    assert len(attempts) == 1
    assert store.alerts()[0]["delivery_state"] == "dashboard_only"


def test_security_incidents_have_separate_cooldown_and_no_false_face_identity(store):
    clock = [100.0]
    store._clock = lambda: clock[0]
    frame = np.zeros((400, 600, 3), np.uint8)
    data = event("armed", event_type="after_hours_intrusion", status="UNIDENTIFIED")
    assert store.submit_security(data, frame, [50, 50, 150, 390])
    assert not store.submit_security({**data, "id": "repeat"}, frame)
    assert store.flush()
    assert not store.submit_security({**data, "id": "new-track", "track_id": 90}, frame)
    row = store.alerts()[0]
    assert row["type"] == "after_hours_intrusion" and row["identity"] is None
    assert row["decision_status"] == "UNIDENTIFIED" and "face" not in row["available_image_kinds"]
    assert store.submit_security(
        event("zone", event_type="restricted_zone", zone_id="rack", status="UNAUTHORIZED"),
        frame,
        face_bbox=[100, 40, 170, 110],
    )
    assert store.flush()
    clock[0] += 601
    assert store.submit_security({**data, "id": "expired"}, frame)
    assert store.flush()
    assert len(store.alerts()) == 3


def test_security_failed_write_releases_reservation(store, monkeypatch):
    frame = np.zeros((100, 100, 3), np.uint8)
    data = event(event_type="access_denied", status="UNAUTHORIZED", identity="STU-01")
    original = store._save
    monkeypatch.setattr(
        store, "_save", lambda *args: (_ for _ in ()).throw(OSError("private storage"))
    )
    assert store.submit_security(data, frame)
    assert store.flush()
    assert store.status()["pending_security_reservations"] == 0
    assert store.status()["security_cooldown_size"] == 0
    monkeypatch.setattr(store, "_save", original)
    assert store.submit_security(data, frame)
    assert store.flush()
    assert len(store.alerts()) == 1


def test_retention_clears_all_three_images_and_preserves_metadata(store):
    store.configure({"max_alert_images": 1})
    frame = np.zeros((100, 100, 3), np.uint8)
    for index in range(2):
        assert store.submit_security(
            event(str(index), event_type="restricted_zone", zone_id=str(index)),
            frame,
            face_bbox=[0, 0, 50, 50],
        )
    assert store.flush()
    rows = store.alerts()
    assert rows[0]["available_image_kinds"] == ["person_context", "face", "frame"]
    assert rows[1]["available_image_kinds"] == []
    assert all(store.image("0", kind) is None for kind in (None, "face", "frame", "person_context"))
    with sqlite3.connect(store._path) as connection:
        connection.execute(
            "UPDATE alerts SET occurred_at=?",
            ((datetime.now(UTC) - timedelta(days=8)).isoformat(),),
        )
    assert store.alerts()[0]["available_image_kinds"] == []
    store._prune_images()
    with sqlite3.connect(store._path) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM alerts WHERE image IS NOT NULL "
                "OR face_image IS NOT NULL OR frame_image IS NOT NULL"
            ).fetchone()[0]
            == 0
        )
    assert len(store.alerts()) == 2


def test_old_database_additive_migration_and_legacy_face_image(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE attendance (id TEXT NOT NULL, day TEXT NOT NULL, "
            "identity TEXT NOT NULL, metadata TEXT NOT NULL, "
            "PRIMARY KEY(id,day), UNIQUE(day,identity))"
        )
        connection.execute(
            "CREATE TABLE alerts (id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, "
            "metadata TEXT NOT NULL, image BLOB, status TEXT NOT NULL DEFAULT 'open', "
            "acknowledged_at TEXT, delivery_state TEXT NOT NULL, "
            "delivery_attempts INTEGER NOT NULL DEFAULT 0, delivery_error TEXT)"
        )
        connection.execute("PRAGMA user_version=1")
        connection.execute(
            "INSERT INTO alerts(id,occurred_at,metadata,image,delivery_state) VALUES (?,?,?,?,?)",
            (
                "old",
                now,
                json.dumps({"id": "old", "status": "UNAUTHORIZED"}),
                b"old-face",
                "dashboard_only",
            ),
        )
    service = DecisionService(path, tmp_path / "crops")
    try:
        assert service.image("old") == b"old-face" and service.image("old", "face") == b"old-face"
        assert (
            service.image("old", "frame") is None and service.image("old", "person_context") is None
        )
        assert service.alerts()[0]["available_image_kinds"] == ["face"]
    finally:
        assert service.close()


def test_profile_metadata_allowlist_does_not_leak_embeddings(store):
    profile = dict(
        student_id="S1",
        name="A",
        role="Student",
        lab_session="CS1",
        embedding=[1, 2, 3],
        password="secret",
    )
    assert store.submit_authorized(event("attendance", identity="S1", profile=profile))
    assert store.flush()
    assert store.attendance()[0]["profile"] == {
        k: profile[k] for k in ("student_id", "name", "role", "lab_session")
    }
    assert "secret" not in json.dumps(store.attendance())


@pytest.mark.parametrize(
    "changes",
    [
        dict(telegram_bot_token_env="token:secret"),
        dict(telegram_chat_id_env="1bad"),
        dict(delivery_mode="whatsapp"),
    ],
)
def test_notification_config_rejects_secret_values_and_unknown_modes(changes):
    with pytest.raises(ValueError):
        SupervisionConfig(**changes)


def test_incident_search_filters_full_history_before_limit_and_uses_kl_day(store):
    frame = np.zeros((20, 20, 3), np.uint8)
    early = {
        **event("old"),
        "time": "2026-10-31T15:59:00+00:00",
        "event_type": "access_denied",
        "reason": "Special_100% record",
    }
    assert store.submit_security(early, frame)
    later = {**event("later"), "time": "2026-10-31T16:01:00+00:00", "event_type": "restricted_zone"}
    assert store.submit_security(later, frame)
    for index in range(5):
        assert store.submit_security(
            event(str(index), event_type="restricted_zone", zone_id=str(index)), frame
        )
    assert store.flush()
    assert [
        row["id"]
        for row in store.alerts(
            1, query="Special_100%", day="2026-10-31", event_type="access_denied"
        )
    ] == ["old"]
    assert [row["id"] for row in store.alerts(10, day="2026-11-01")] == ["later"]
    assert store.alerts(10, query="%' OR 1=1 --") == []
    assert store.alerts(10, query="special_100%")
    assert store.alerts(10, query="specialX100Y") == []
    with pytest.raises(ValueError):
        store.alerts(day="2026-02-31")
    with pytest.raises(ValueError):
        store.alerts(event_type="bad")
    with pytest.raises(ValueError):
        store.alerts(query="x" * 201)


def test_expired_incident_images_are_not_uploaded_even_before_hourly_prune(store, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("CHOKEPOINT_TELEGRAM_CHAT_ID", CHAT)
    sent = []
    monkeypatch.setattr(
        store, "_send_telegram", lambda token, chat, data, images: sent.append(images)
    )
    old = (datetime.now(UTC) - timedelta(days=8)).isoformat()
    data = {
        **event("expired"),
        "time": old,
        "_image_blobs": {"face": b"private-face", "frame": b"private-frame"},
    }
    store._deliver(data, b"private-person-context")
    assert sent == [{}]


def test_security_cooldown_setting_is_independent_of_unknown_face_ttl(store):
    now = [100.0]
    store._clock = lambda: now[0]
    store.configure({"unknown_cooldown_seconds": 600, "security_cooldown_seconds": 3})
    frame = np.zeros((100, 100, 3), np.uint8)
    assert unknown(store, "unknown-first")
    security = event("security-first", event_type="after_hours_intrusion")
    assert store.submit_security(security, frame)
    assert store.flush()
    now[0] += 2
    assert not store.submit_security({**security, "id": "still-cooling"}, frame)
    now[0] += 2
    assert store.submit_security({**security, "id": "security-after-expiry"}, frame)
    assert not unknown(store, "unknown-still-cooling")
    assert store.flush()
    assert len(store.alerts()) == 3
    assert store.status()["security_cooldown_seconds"] == 3
    for invalid in (0, -1, float("nan"), float("inf"), "3"):
        with pytest.raises(ValueError):
            store.configure({"security_cooldown_seconds": invalid})
