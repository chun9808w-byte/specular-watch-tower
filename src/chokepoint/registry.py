"""Local student/staff profiles, lab permissions and private enrollment centroids.

Public methods return explicit metadata fields only. Face vectors remain little-
endian float32 BLOBs in SQLite and never enter profile JSON or access audit rows.
The gallery still owns the model contract used by the recognition pipeline.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, field_validator

from .config import StrictConfig
from .identity import Gallery, _unit


def _text(value: str) -> str:
    value = value.strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Profile text cannot contain control characters.")
    return value


class PersonInput(StrictConfig):
    student_id: str = Field(min_length=1, max_length=160)
    name: str = Field(min_length=1, max_length=160)
    role: Literal["Student", "TA", "Lecturer"] = "Student"
    lab_session: str = Field(default="", max_length=160)
    access_enabled: bool = True

    @field_validator("student_id", "name", "lab_session")
    @classmethod
    def clean_text(cls, value, info):
        value = _text(value)
        if info.field_name != "lab_session" and not value:
            raise ValueError("Student ID and name cannot be blank.")
        return value


class PersonUpdate(StrictConfig):
    student_id: str | None = Field(default=None, min_length=1, max_length=160)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    role: Literal["Student", "TA", "Lecturer"] | None = None
    lab_session: str | None = Field(default=None, max_length=160)
    access_enabled: bool | None = None

    @field_validator("student_id", "name", "lab_session")
    @classmethod
    def clean_text(cls, value, info):
        if value is None:
            return value
        return PersonInput.clean_text(value, info)


class Registry:
    """Thread-safe SQLite roster with per-person and per-session permissions."""

    PUBLIC_FIELDS = (
        "identity, student_id, name, role, lab_session, access_enabled, samples, "
        "embedding_dimension, model_fingerprint, created_at, updated_at"
    )

    def __init__(self, db_path: Path):
        self._path = Path(db_path).resolve()
        self._lock = threading.RLock()
        self._people_cache: dict[str, dict] | None = None
        self._classes_cache: dict[str, bool] = {}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""CREATE TABLE IF NOT EXISTS registry_meta (
                key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
            version = connection.execute(
                "SELECT value FROM registry_meta WHERE key='version'"
            ).fetchone()
            if version is not None and version[0] != "1":
                raise ValueError("Unsupported registry database version; data was preserved.")
            connection.execute("""CREATE TABLE IF NOT EXISTS registry_people (
                identity TEXT PRIMARY KEY, student_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL, role TEXT NOT NULL,
                lab_session TEXT NOT NULL DEFAULT '', access_enabled INTEGER NOT NULL DEFAULT 1,
                samples INTEGER NOT NULL DEFAULT 0, embedding_dimension INTEGER,
                model_fingerprint TEXT, master_embedding BLOB, embedding_sum BLOB,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            connection.execute("""CREATE INDEX IF NOT EXISTS registry_session
                ON registry_people(lab_session)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS registry_classes (
                lab_session TEXT PRIMARY KEY, access_enabled INTEGER NOT NULL,
                updated_at TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS registry_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT NOT NULL,
                action TEXT NOT NULL, identity TEXT, details TEXT NOT NULL)""")
            connection.execute(
                "INSERT OR IGNORE INTO registry_meta(key,value) VALUES ('version','1')"
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self._path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
            if connection.total_changes or self._people_cache is None:
                self._reload_cache(connection)
        finally:
            connection.close()

    def _reload_cache(self, connection):
        # Policy reads run inside the frame loop. Reload once after a successful
        # admin/enrollment transaction, never open SQLite for a face observation.
        people = {
            row["identity"]: self._public(row)
            for row in connection.execute(f"SELECT {self.PUBLIC_FIELDS} FROM registry_people")
        }
        classes = {
            row["lab_session"]: bool(row["access_enabled"])
            for row in connection.execute("SELECT lab_session,access_enabled FROM registry_classes")
        }
        self._people_cache, self._classes_cache = people, classes

    @staticmethod
    def _now():
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _identity(identity):
        if not isinstance(identity, str) or not 1 <= len(identity.strip()) <= 160:
            raise ValueError("Identity must be a nonempty string of at most 160 characters.")
        return _text(identity)

    @staticmethod
    def _public(row):
        if row is None:
            return None
        result = dict(row)
        result["access_enabled"] = bool(result["access_enabled"])
        return result

    @classmethod
    def _get(cls, connection, identity):
        return cls._public(
            connection.execute(
                f"SELECT {cls.PUBLIC_FIELDS} FROM registry_people WHERE identity=?", (identity,)
            ).fetchone()
        )

    def get(self, identity: str) -> dict | None:
        identity = self._identity(identity)
        with self._lock:
            return copy.deepcopy((self._people_cache or {}).get(identity))

    def list_people(self) -> list[dict]:
        with self._lock:
            return copy.deepcopy(
                sorted(
                    (self._people_cache or {}).values(), key=lambda p: (p["name"], p["identity"])
                )
            )

    @staticmethod
    def _audit(connection, action, identity, details):
        connection.execute(
            "INSERT INTO registry_audit(time,action,identity,details) VALUES (?,?,?,?)",
            (Registry._now(), action, identity, json.dumps(details, ensure_ascii=False)),
        )

    @classmethod
    def _upsert(cls, connection, identity, person):
        current = cls._get(connection, identity)
        fields = person.model_dump()
        if current and all(current[key] == value for key, value in fields.items()):
            return current
        now = cls._now()
        try:
            connection.execute(
                """INSERT INTO registry_people
                (identity,student_id,name,role,lab_session,access_enabled,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(identity) DO UPDATE SET
                student_id=excluded.student_id,name=excluded.name,role=excluded.role,
                lab_session=excluded.lab_session,access_enabled=excluded.access_enabled,
                updated_at=excluded.updated_at""",
                (
                    identity,
                    person.student_id,
                    person.name,
                    person.role,
                    person.lab_session,
                    int(person.access_enabled),
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError:
            raise ValueError("This student/staff ID is already registered.") from None
        cls._audit(connection, "person_updated" if current else "person_created", identity, fields)
        return cls._get(connection, identity)

    def upsert(self, identity: str, person: PersonInput | dict) -> dict:
        identity = self._identity(identity)
        person = PersonInput.model_validate(person)
        with self._lock, self._connect() as connection:
            return self._upsert(connection, identity, person)

    def update(self, identity: str, changes: PersonUpdate | dict) -> dict:
        identity = self._identity(identity)
        changes = PersonUpdate.model_validate(changes).model_dump(exclude_none=True)
        with self._lock, self._connect() as connection:
            current = self._get(connection, identity)
            if current is None:
                raise KeyError(identity)
            updated = PersonInput.model_validate(
                {key: changes.get(key, current[key]) for key in PersonInput.model_fields}
            )
            return self._upsert(connection, identity, updated)

    def delete(self, identity: str) -> None:
        identity = self._identity(identity)
        with self._lock, self._connect() as connection:
            person = self._get(connection, identity)
            if person is None:
                raise KeyError(identity)
            connection.execute("DELETE FROM registry_people WHERE identity=?", (identity,))
            self._audit(
                connection, "person_deleted", identity, {"student_id": person["student_id"]}
            )

    @staticmethod
    def _embedding(master, fingerprint, samples, sum_embedding, expected_dimension):
        master = _unit(master)
        if not 1 <= master.size <= 4096 or (
            expected_dimension is not None and master.size != expected_dimension
        ):
            raise ValueError(f"Enrollment embedding must have dimension {expected_dimension}.")
        if not isinstance(fingerprint, str) or not fingerprint.strip() or len(fingerprint) > 1024:
            raise ValueError("Enrollment model fingerprint is required.")
        if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples < 1:
            raise ValueError("Enrollment sample count must be a positive integer.")
        total = (
            master * int(samples)
            if sum_embedding is None
            else np.asarray(sum_embedding, dtype=np.float32)
        )
        if total.shape != master.shape or not np.allclose(_unit(total), master, atol=1e-5):
            raise ValueError("Enrollment sum must agree with its normalized master embedding.")
        return (
            master.astype("<f4").tobytes(),
            total.astype("<f4").tobytes(),
            master.size,
            int(samples),
            fingerprint.strip(),
        )

    @classmethod
    def _set_embedding(cls, connection, identity, values):
        if cls._get(connection, identity) is None:
            raise KeyError(identity)
        master, total, dimension, samples, fingerprint = values
        old = connection.execute(
            """SELECT master_embedding,embedding_sum,embedding_dimension,samples,
            model_fingerprint FROM registry_people WHERE identity=?""",
            (identity,),
        ).fetchone()
        if tuple(old) == values:
            return
        connection.execute(
            """UPDATE registry_people SET master_embedding=?,embedding_sum=?,
            embedding_dimension=?,samples=?,model_fingerprint=?,updated_at=? WHERE identity=?""",
            (*values, cls._now(), identity),
        )
        cls._audit(
            connection,
            "embedding_saved",
            identity,
            {"samples": samples, "dimension": dimension, "model_fingerprint": fingerprint},
        )

    def set_embedding(
        self,
        identity: str,
        master: np.ndarray,
        fingerprint: str,
        samples: int,
        sum_embedding: np.ndarray | None = None,
        expected_dimension: int | None = 512,
    ) -> None:
        identity = self._identity(identity)
        values = self._embedding(master, fingerprint, samples, sum_embedding, expected_dimension)
        with self._lock, self._connect() as connection:
            self._set_embedding(connection, identity, values)

    def sync_gallery(self, gallery: Gallery, expected_dimension: int | None = None) -> None:
        """Idempotently migrate old enrollment metadata without changing permissions.

        Existing model galleries may have other dimensions. New ArcFace enrollment
        can require 512 explicitly; legacy files retain their own model contract.
        Profiles absent from this gallery are retained for audit and later use.
        """
        counts = gallery.counts()
        pending = [
            (
                identity,
                self._embedding(
                    gallery.master_embedding(identity),
                    gallery.model_fingerprint,
                    count,
                    gallery.embedding_sum(identity),
                    expected_dimension,
                ),
            )
            for identity, count in counts.items()
        ]
        with self._lock, self._connect() as connection:
            for identity, values in pending:
                identity = self._identity(identity)
                if self._get(connection, identity) is None:
                    self._upsert(
                        connection, identity, PersonInput(student_id=identity, name=identity)
                    )
                self._set_embedding(connection, identity, values)

    def record_enrollment(
        self,
        identity: str,
        person: PersonInput | dict,
        gallery: Gallery,
        expected_dimension: int | None = 512,
    ) -> dict:
        """Commit a profile and its master embedding in one SQLite transaction."""
        identity = self._identity(identity)
        person = PersonInput.model_validate(person)
        values = self._embedding(
            gallery.master_embedding(identity),
            gallery.model_fingerprint,
            gallery.counts()[identity],
            gallery.embedding_sum(identity),
            expected_dimension,
        )
        with self._lock, self._connect() as connection:
            self._upsert(connection, identity, person)
            self._set_embedding(connection, identity, values)
            return self._get(connection, identity)

    @staticmethod
    def _session(value):
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= 160:
            raise ValueError("Lab session must be a nonempty string of at most 160 characters.")
        return _text(value)

    def classes(self) -> list[dict]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("""SELECT sessions.lab_session,
                COALESCE(classes.access_enabled,1) AS access_enabled,
                (SELECT COUNT(*) FROM registry_people p
                 WHERE p.lab_session=sessions.lab_session) AS people_count,
                classes.updated_at FROM (
                    SELECT lab_session FROM registry_classes UNION
                    SELECT lab_session FROM registry_people WHERE lab_session<>''
                ) sessions LEFT JOIN registry_classes classes
                ON sessions.lab_session=classes.lab_session ORDER BY sessions.lab_session""")
            return [self._public(row) for row in rows]

    def set_class_access(self, lab_session: str, enabled: bool) -> dict:
        lab_session = self._session(lab_session)
        if not isinstance(enabled, bool):
            raise ValueError("Class access must be a boolean.")
        with self._lock, self._connect() as connection:
            old = connection.execute(
                "SELECT access_enabled FROM registry_classes WHERE lab_session=?", (lab_session,)
            ).fetchone()
            if old is None or bool(old[0]) != enabled:
                connection.execute(
                    """INSERT INTO registry_classes(lab_session,access_enabled,updated_at)
                    VALUES (?,?,?) ON CONFLICT(lab_session) DO UPDATE SET
                    access_enabled=excluded.access_enabled,updated_at=excluded.updated_at""",
                    (lab_session, int(enabled), self._now()),
                )
                self._audit(
                    connection,
                    "class_access_changed",
                    None,
                    {"lab_session": lab_session, "access_enabled": enabled},
                )
        return next(item for item in self.classes() if item["lab_session"] == lab_session)

    def access(self, identity: str, current_session: str = "") -> dict:
        identity = self._identity(identity)
        if not isinstance(current_session, str) or len(current_session) > 160:
            raise ValueError("Current session must be a string of at most 160 characters.")
        current_session = _text(current_session)
        with self._lock:
            person = (self._people_cache or {}).get(identity)
            reason = "allowed"
            if person is None:
                reason = "not_registered"
            elif not person["access_enabled"]:
                reason = "access_revoked"
            else:
                session = person["lab_session"]
                if not self._classes_cache.get(session, True):
                    reason = "class_revoked"
                elif current_session and session != current_session:
                    reason = "session_mismatch"
            return {
                "allowed": reason == "allowed",
                "reason": reason,
                "person": copy.deepcopy(person),
            }

    def audit(self, limit: int = 200) -> list[dict]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("Audit limit must be between 1 and 10000.")
        with self._lock, self._connect() as connection:
            return [
                {**dict(row), "details": json.loads(row["details"])}
                for row in connection.execute(
                    "SELECT id,time,action,identity,details FROM registry_audit "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
            ]

    def close(self) -> None:
        """Connections are scoped to each method, so there is no persistent handle."""
