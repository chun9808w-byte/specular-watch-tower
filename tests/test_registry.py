import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pydantic import ValidationError

from chokepoint.identity import Gallery, TrackletStore
from chokepoint.registry import PersonInput, PersonUpdate, Registry


def person(**changes):
    return {"student_id": "STU-01", "name": "Alex Tan", "lab_session": "Monday A", **changes}


def test_profiles_persist_edit_and_delete_without_changing_internal_identity(tmp_path):
    path = tmp_path / "registry.sqlite3"
    registry = Registry(path)
    created = registry.upsert("legacy-key", person())
    assert created["identity"] == "legacy-key"
    assert created["samples"] == 0
    registry.update("legacy-key", {"name": "Alex Lee", "role": "TA", "student_id": "TA-01"})
    saved = Registry(path).get("legacy-key")
    assert (saved["student_id"], saved["name"], saved["role"]) == ("TA-01", "Alex Lee", "TA")
    assert saved["created_at"] == created["created_at"]
    assert len(registry.list_people()) == 1
    assert [row["action"] for row in registry.audit()] == ["person_updated", "person_created"]
    registry.delete("legacy-key")
    assert Registry(path).get("legacy-key") is None
    assert registry.access("legacy-key")["reason"] == "not_registered"
    assert registry.audit()[0]["action"] == "person_deleted"
    with pytest.raises(KeyError):
        registry.update("missing", {"name": "X"})


@pytest.mark.parametrize(
    "bad",
    [
        {"student_id": "  "},
        {"name": ""},
        {"role": "admin"},
        {"lab_session": "A\nB"},
        {"unrecognized": True},
    ],
)
def test_registration_validates_metadata(bad):
    with pytest.raises(ValidationError):
        PersonInput.model_validate(person(**bad))


def test_unique_student_id_and_failed_update_leave_profile_unchanged(tmp_path):
    registry = Registry(tmp_path / "registry.db")
    registry.upsert("first", person())
    registry.upsert("second", person(student_id="STU-02", name="Bob"))
    with pytest.raises(ValueError, match="already registered"):
        registry.update("second", {"student_id": "STU-01", "access_enabled": False})
    assert registry.get("second")["student_id"] == "STU-02"
    assert registry.get("second")["access_enabled"]
    assert len(registry.audit()) == 2
    assert PersonUpdate(name="   Good name  ").name == "Good name"


def test_individual_and_class_permissions_are_immediate_cached_and_persistent(
    tmp_path, monkeypatch
):
    path = tmp_path / "registry.db"
    registry = Registry(path)
    registry.upsert("a", person())
    registry.upsert("b", person(student_id="STU-02", name="Bob"))
    registry.upsert("c", person(student_id="STU-03", lab_session="Tuesday B", name="Chun"))
    assert registry.access("a")["allowed"]
    assert registry.access("a", "Monday A")["allowed"]
    assert registry.access("a", "Tuesday B")["reason"] == "session_mismatch"
    registry.set_class_access("Monday A", False)
    assert registry.access("a")["reason"] == registry.access("b")["reason"] == "class_revoked"
    assert registry.access("c")["allowed"]
    assert Registry(path).access("a")["reason"] == "class_revoked"
    registry.set_class_access("Monday A", True)
    registry.update("b", {"access_enabled": False})
    assert registry.access("a")["allowed"]
    assert registry.access("b")["reason"] == "access_revoked"
    classes = registry.classes()
    assert classes[0]["lab_session"] == "Monday A" and classes[0]["people_count"] == 2
    # Frame-time policy checks and roster reads must never touch SQLite.
    monkeypatch.setattr(registry, "_connect", lambda: pytest.fail("policy query touched SQLite"))
    assert registry.access("a")["allowed"]
    result = registry.access("a")
    result["person"]["access_enabled"] = False
    assert registry.get("a")["access_enabled"]
    assert len(registry.list_people()) == 3


def test_gallery_master_is_normalized_equal_weighted_and_defensively_copied():
    gallery = Gallery("model")
    gallery.add("student", np.array([1, 0], np.float32))
    gallery.add("student", np.array([0, 1], np.float32))
    gallery.add("student", np.array([1, 0], np.float32))
    total = gallery.embedding_sum("student")
    assert np.allclose(total, [2, 1])
    assert np.allclose(gallery.master_embedding("student"), np.array([2, 1]) / np.sqrt(5))
    total[:] = 0
    master = gallery.master_embedding("student")
    master[:] = 0
    assert np.linalg.norm(gallery.master_embedding("student")) == pytest.approx(1)
    with pytest.raises(KeyError):
        gallery.master_embedding("missing")


def test_private_master_embedding_saved_to_sql_without_public_leak(tmp_path):
    path = tmp_path / "registry.db"
    registry = Registry(path)
    gallery = Gallery("sha256:actual:arcface")
    left, right = np.zeros(512, np.float32), np.zeros(512, np.float32)
    left[0], right[1] = 1, 1
    for embedding in [left, right, left]:
        gallery.add("STU-01", embedding)
    result = registry.record_enrollment("STU-01", person(), gallery)
    assert result["samples"] == 3 and result["embedding_dimension"] == 512
    with sqlite3.connect(path) as connection:
        saved_master, saved_sum = connection.execute(
            "SELECT master_embedding,embedding_sum FROM registry_people"
        ).fetchone()
    assert len(saved_master) == 512 * 4
    assert np.allclose(np.frombuffer(saved_master, dtype="<f4"), gallery.master_embedding("STU-01"))
    assert np.allclose(np.frombuffer(saved_sum, dtype="<f4"), gallery.embedding_sum("STU-01"))
    public = json.dumps([registry.get("STU-01"), registry.list_people(), registry.audit()])
    assert "master_embedding" not in public and "embedding_sum" not in public
    assert result["name"] == "Alex Tan"
    # Repeating the identical sync must not generate writes or duplicate audit records.
    before = registry.audit()
    registry.sync_gallery(gallery)
    assert registry.audit() == before


def test_legacy_gallery_seed_preserves_revocations_and_accepts_its_own_dimension(tmp_path):
    registry = Registry(tmp_path / "registry.db")
    gallery = Gallery("test:two-dim")
    gallery.add("Legacy", np.array([1, 0], np.float32))
    registry.sync_gallery(gallery)
    assert registry.get("Legacy")["name"] == registry.get("Legacy")["student_id"] == "Legacy"
    assert registry.get("Legacy")["role"] == "Student"
    assert registry.get("Legacy")["embedding_dimension"] == 2
    registry.update("Legacy", {"access_enabled": False, "name": "Legacy Person"})
    gallery.add("Legacy", np.array([0, 1], np.float32))
    registry.sync_gallery(gallery)
    assert registry.get("Legacy")["samples"] == 2
    assert registry.get("Legacy")["name"] == "Legacy Person"
    assert registry.access("Legacy")["reason"] == "access_revoked"
    registry.sync_gallery(Gallery("another:empty"))
    assert registry.get("Legacy") is not None
    with pytest.raises(ValueError, match="dimension 512"):
        registry.set_embedding("Legacy", np.array([1, 0]), "model", 3)
    with pytest.raises(ValueError, match="dimension 512"):
        registry.sync_gallery(gallery, expected_dimension=512)


def test_enrollment_validation_or_id_conflict_rolls_back_metadata_and_embedding(tmp_path):
    registry = Registry(tmp_path / "registry.db")
    registry.upsert("first", person())
    gallery = Gallery("model")
    gallery.add("second", np.ones(2))
    with pytest.raises(ValueError, match="dimension"):
        registry.record_enrollment("second", person(student_id="STU-02"), gallery)
    assert registry.get("second") is None
    with pytest.raises(ValueError, match="already registered"):
        registry.record_enrollment("second", person(), gallery, expected_dimension=2)
    assert registry.get("second") is None
    assert len(registry.audit()) == 1


def test_concurrent_mutations_do_not_lose_profiles_or_access_changes(tmp_path):
    registry = Registry(tmp_path / "registry.db")

    def save(index):
        registry.upsert(str(index), person(student_id=str(index), name=f"Person {index}"))
        registry.update(str(index), {"access_enabled": False})

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(save, range(12)))
    assert len(registry.list_people()) == 12
    assert all(not registry.access(str(index))["allowed"] for index in range(12))
    assert len(registry.audit()) == 24


def test_unknown_requires_a_consecutive_clean_failure_streak_after_gray_or_match():
    gallery = Gallery("model")
    gallery.add("Alice", np.array([1, 0], np.float32))
    store = TrackletStore(alpha=1, unknown_min_samples=5, confirm_matches=2)
    frame = 0

    def sample(cosine):
        nonlocal frame
        result = store.update(1, np.array([cosine, np.sqrt(1 - cosine**2)]), frame, gallery)
        frame += 1
        return result

    for _ in range(4):
        assert sample(0).status == "PENDING"
    assert sample(0.4).status == "PENDING"  # Gray band resets previous failures.
    for _ in range(4):
        assert sample(0).status == "PENDING"
    assert sample(1).status == "PENDING"  # One qualifying match also resets failures.
    for _ in range(4):
        assert sample(0).status == "PENDING"
    assert sample(0).status == "UNAUTHORIZED"
    assert sample(1).status == "PENDING"
    assert sample(1).status == "AUTHORIZED"
