"""Durable session metadata, entry ledger and completion outbox; never templates."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path


class SessionStorage:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._closed = False
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, timeout=2, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        with self._connection:
            self._connection.execute("""CREATE TABLE IF NOT EXISTS active_sessions (
                identity TEXT PRIMARY KEY, session_id TEXT UNIQUE NOT NULL,
                metadata TEXT NOT NULL)""")
            self._connection.execute("""CREATE TABLE IF NOT EXISTS session_entries (
                session_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, metadata TEXT NOT NULL)""")
            self._connection.execute("""CREATE TABLE IF NOT EXISTS session_completions (
                session_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, metadata TEXT NOT NULL)""")
            self._connection.execute("""CREATE TABLE IF NOT EXISTS session_outbox (
                session_id TEXT PRIMARY KEY, metadata TEXT NOT NULL)""")

    @staticmethod
    def _json(data):
        return json.dumps(data, ensure_ascii=False, allow_nan=False)

    def recover(self):
        with self._lock:
            active = [
                json.loads(row[0])
                for row in self._connection.execute("SELECT metadata FROM active_sessions")
            ]
            pending = [
                json.loads(row[0])
                for row in self._connection.execute(
                    "SELECT metadata FROM session_outbox ORDER BY rowid"
                )
            ]
            return active, pending

    def begin(self, data):
        """Commit active identity and its single ENTERED record in one transaction."""
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO active_sessions VALUES (?,?,?) ON CONFLICT(identity) DO NOTHING",
                (data["identity"], data["session_id"], self._json(data)),
            )
            if not cursor.rowcount:
                return json.loads(
                    self._connection.execute(
                        "SELECT metadata FROM active_sessions WHERE identity=?", (data["identity"],)
                    ).fetchone()[0]
                )
            entry = {
                **data,
                "id": data["session_id"],
                "time": data["first_seen"],
                "event_type": "session_entered",
                "event": "ENTERED",
                "type": "authorized",
                "status": "AUTHORIZED",
                "presence_session_id": data["session_id"],
                "message": "Entered",
                "physical_exit_confirmed": False,
            }
            cameras = data.get("cameras", [])
            if cameras:
                entry.update({key: cameras[0][key] for key in ("camera_id", "camera_name")})
            self._connection.execute(
                "INSERT INTO session_entries VALUES (?,?,?)",
                (data["session_id"], data["first_seen"], self._json(entry)),
            )
            return data

    def heartbeat(self, records):
        with self._lock, self._connection:
            self._connection.executemany(
                "UPDATE active_sessions SET metadata=? WHERE identity=? AND session_id=?",
                [(self._json(data), data["identity"], data["session_id"]) for data in records],
            )

    def complete(self, data):
        with self._lock, self._connection:
            parameters = (data["session_id"], data["expired_at"], self._json(data))
            self._connection.execute(
                "INSERT INTO session_completions VALUES (?,?,?) ON CONFLICT DO NOTHING", parameters
            )
            self._connection.execute(
                "INSERT INTO session_outbox VALUES (?,?) ON CONFLICT DO NOTHING",
                (data["session_id"], parameters[2]),
            )
            self._connection.execute(
                "DELETE FROM active_sessions WHERE identity=? AND session_id=?",
                (data["identity"], data["session_id"]),
            )

    def acknowledge(self, session_id):
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM session_outbox WHERE session_id=?", (session_id,))

    def records(self, kind, limit=200, query="", day=""):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 10000:
            raise ValueError("Session limit must be between 1 and 10000.")
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("Session search must be at most 200 characters.")
        table = {"entered": "session_entries", "completed": "session_completions"}[kind]
        filters, parameters = [], []
        if query.strip():
            literal = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            fields = (
                "identity",
                "session_id",
                "end_reason",
                "profile.name",
                "profile.student_id",
                "profile.role",
                "profile.lab_session",
            )
            searchable = " || ' ' || ".join(
                f"COALESCE(json_extract(metadata,'$.{key}'),'')" for key in fields
            )
            filters.append(f"({searchable}) LIKE ? ESCAPE '\\'")
            parameters.append(f"%{literal}%")
        if day:
            try:
                if not isinstance(day, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                    raise ValueError
                start = datetime.fromisoformat(day).replace(tzinfo=timezone(timedelta(hours=8)))
                end = start + timedelta(days=1)
            except (ValueError, OverflowError):
                raise ValueError("Session day must be a valid YYYY-MM-DD date.") from None
            filters.append("occurred_at>=? AND occurred_at<?")
            parameters.extend((start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()))
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self._lock:
            connection = (
                sqlite3.connect(self._path, timeout=2) if self._closed else self._connection
            )
            try:
                return [
                    json.loads(row[0])
                    for row in connection.execute(
                        f"SELECT metadata FROM {table}{where} "
                        "ORDER BY occurred_at DESC,rowid DESC LIMIT ?",
                        (*parameters, limit),
                    )
                ]
            finally:
                if self._closed:
                    connection.close()

    def close(self):
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True
