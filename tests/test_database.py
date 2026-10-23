import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

import database


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = database.DB_PATH
        database.DB_PATH = Path(self.tmp.name) / "faces.db"
        database.init_db()
        self.emb = np.ones((1, 128), np.float32)

    def tearDown(self):
        database.DB_PATH = self.old
        self.tmp.cleanup()

    def test_multi_sample_registration_rename_replace_delete(self):
        samples = np.stack(
            [np.ones(128), np.arange(128) + 1, np.arange(128) + 2]
        ).astype(np.float32)
        self.assertTrue(database.add_person("A", b"photo", samples))
        self.assertFalse(database.add_person("A", b"photo", samples))
        self.assertEqual(len(database.get_all_embeddings()), 3)
        pid = database.list_people()[0][0]
        self.assertEqual(database.sample_counts()[pid], 3)
        self.assertTrue(database.update_name(pid, "B"))
        self.assertEqual({r[0] for r in database.get_all_embeddings()}, {"B"})
        self.assertTrue(database.update_photo(pid, b"new", self.emb))
        self.assertEqual(database.sample_counts()[pid], 1)
        self.assertTrue(database.delete_person(pid))
        self.assertEqual(database.get_all_embeddings(), [])

    def test_migration_is_idempotent_and_preserves_legacy(self):
        database.add_person("A", b"original", self.emb)
        database.log_event("A", "known", 0.8, 0.9, "s")
        database.init_db()
        database.init_db()
        self.assertEqual(len(database.list_people()), 1)
        self.assertEqual(len(database.get_events()), 1)

    def test_evidence_and_retention_keep_metadata(self):
        first = database.log_event(
            "Visitor-001",
            "unknown",
            0.2,
            0.95,
            "s",
            3,
            4,
            b"jpg",
            {"reason": "test"},
            1,
        )
        second = database.log_event(
            "Unverified", "spoof", 0, 0.01, "s", 4, 0, b"jpg2", {}, 1
        )
        self.assertIsNone(database.get_event_evidence(first)[0])
        self.assertEqual(database.get_event_evidence(second)[0], b"jpg2")
        rows = database.get_event_records(session_id="s")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][8:], (3, 4))

    def test_attendance_duplicate_session_is_not_inserted(self):
        database.mark_attendance("A", "s")
        database.mark_attendance("A", "s")
        database.mark_attendance("A", "other")
        self.assertEqual(len(database.get_attendance(session_id="s")), 1)
        self.assertEqual(len(database.get_attendance()), 2)

    def test_invalid_enrollment_rejected(self):
        for emb in (np.zeros((1, 128)), np.ones((1, 512)), np.full((1, 128), np.nan)):
            with self.assertRaises(ValueError):
                database.add_person("A", b"photo", emb)
        self.assertEqual(database.list_people(), [])

    def test_legacy_schema_backup_and_safe_migration(self):
        path = Path(self.tmp.name) / "legacy.db"
        database.DB_PATH = path
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE people(id INTEGER PRIMARY KEY,name TEXT UNIQUE NOT NULL,image BLOB NOT NULL,embedding BLOB NOT NULL,created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE event_log(id INTEGER PRIMARY KEY,name TEXT,status TEXT,date TEXT,time TEXT,session_id TEXT)"
        )
        conn.execute(
            "INSERT INTO people VALUES(1,?,?,?,?)",
            ("A", b"photo", self.emb.tobytes(), "2026-10-08"),
        )
        conn.execute(
            "INSERT INTO event_log VALUES(1,'A','known','2026-10-08','10:00:00','s')"
        )
        conn.commit()
        conn.close()
        database.init_db()
        database.init_db()
        self.assertTrue(path.with_name("faces.pre-v1.4.db").exists())
        self.assertEqual(len(database.list_people()), 1)
        self.assertEqual(database.get_events()[0][2:4], (0, 0))
