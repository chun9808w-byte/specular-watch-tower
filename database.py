"""
SQLite storage for registered faces.

Each person is stored with:
  - name
  - image   (the captured photo, as JPEG bytes)
  - embedding (the SFace feature vector, as float32 bytes)
  - created_at

Keeping the photo in the database (instead of a loose file in known/)
means everything about a person lives in one place, which makes it much
easier to view/edit/delete people later, and easier to plug a UI on top
of this without touching the file system at all.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

DB_PATH = Path(__file__).resolve().parent / "faces.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_connection()
    # One pre-upgrade snapshot; sqlite backup also handles a database with a WAL.
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    backup_path = Path(DB_PATH).with_name("faces.pre-v1.4.db")
    if "people" in tables and "face_samples" not in tables and not backup_path.exists():
        with closing(sqlite3.connect(backup_path)) as backup:
            conn.backup(backup)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            image BLOB NOT NULL,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    # ---------------------------------------------------------------- attandenceTable
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            session_id TEXT NOT NULL
        )
    """)
    # ---------------------------------------------------------------- logFileTable
    cur.execute("""
        CREATE TABLE IF NOT EXISTS event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            similarity REAL NOT NULL DEFAULT 0,
            liveness_score REAL NOT NULL DEFAULT 0,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            session_id TEXT NOT NULL
        )
    """)

    # Add the new columns if this is an older database from before
    # similarity/liveness tracking existed — safe to run every launch.
    for column, col_type in (("similarity", "REAL"), ("liveness_score", "REAL")):
        try:
            cur.execute(
                f"ALTER TABLE event_log ADD COLUMN {column} {col_type} NOT NULL DEFAULT 0"
            )
        except sqlite3.OperationalError:
            pass  # column already exists

    cur.execute("""CREATE TABLE IF NOT EXISTS face_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
        embedding BLOB NOT NULL, created_at TEXT NOT NULL)""")
    columns = {row[1] for row in cur.execute("PRAGMA table_info(event_log)")}
    for column, col_type in (
        ("track_id", "INTEGER"),
        ("duration", "REAL NOT NULL DEFAULT 0"),
        ("evidence", "BLOB"),
        ("details", "TEXT NOT NULL DEFAULT '{}'"),
    ):
        if column not in columns:
            cur.execute(f"ALTER TABLE event_log ADD COLUMN {column} {col_type}")
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_samples_person ON face_samples(person_id)"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_events_session ON event_log(session_id)"
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- CREATE


def _vectors(embedding):
    arr = np.asarray(embedding, dtype=np.float32)
    arr = arr.reshape(1, -1) if arr.ndim == 1 else arr.reshape(-1, arr.shape[-1])
    if (
        arr.shape[1] != 128
        or not np.isfinite(arr).all()
        or np.any(np.linalg.norm(arr, axis=1) <= 1e-8)
    ):
        raise ValueError(
            "SFace enrollment must contain nonzero finite 128-dimensional vectors"
        )
    return arr


def add_person(name, image_bytes, embedding):
    vectors = _vectors(embedding)
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO people (name,image,embedding,created_at) VALUES (?,?,?,?)",
                (
                    name.strip(),
                    image_bytes,
                    vectors[0].tobytes(),
                    datetime.now().isoformat(),
                ),
            )
            conn.executemany(
                "INSERT INTO face_samples (person_id,embedding,created_at) VALUES (?,?,?)",
                [
                    (cur.lastrowid, vec.tobytes(), datetime.now().isoformat())
                    for vec in vectors[1:]
                ],
            )
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------- READ


def list_people():
    """Lightweight list for menus/tables: [(id, name, created_at), ...]"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, created_at FROM people ORDER BY name")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_person_by_id(person_id):
    """Full record including photo bytes: (id, name, image, embedding, created_at)"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, name, image, embedding, created_at FROM people WHERE id = ?",
        (person_id,),
    )
    row = cur.fetchone()
    conn.close()
    return row


def get_all_embeddings():
    """What main.py needs for recognition: [(name, embedding as (1,N) float32), ...]"""
    conn = get_connection()
    cur = conn.cursor()
    query = "SELECT name, embedding FROM people"
    if cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_samples'"
    ).fetchone():
        query += " UNION ALL SELECT p.name, s.embedding FROM face_samples s JOIN people p ON p.id=s.person_id"
    cur.execute(query)
    rows = cur.fetchall()
    conn.close()
    return [
        (name, np.frombuffer(blob, dtype=np.float32).reshape(1, -1))
        for name, blob in rows
    ]


# ---------------------------------------------------------------- UPDATE


def update_name(person_id, new_name):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("UPDATE people SET name = ? WHERE id = ?", (new_name, person_id))
        conn.commit()
        return cur.rowcount > 0
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def update_photo(person_id, image_bytes, embedding):
    vectors = _vectors(embedding)
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "UPDATE people SET image=?, embedding=? WHERE id=?",
                (image_bytes, vectors[0].tobytes(), person_id),
            )
            if not cur.rowcount:
                return False
            conn.execute("DELETE FROM face_samples WHERE person_id=?", (person_id,))
            conn.executemany(
                "INSERT INTO face_samples (person_id,embedding,created_at) VALUES (?,?,?)",
                [
                    (person_id, vec.tobytes(), datetime.now().isoformat())
                    for vec in vectors[1:]
                ],
            )
        return True
    finally:
        conn.close()


def sample_counts():
    with closing(get_connection()) as conn:
        return dict(
            conn.execute(
                "SELECT p.id, 1+COUNT(s.id) FROM people p LEFT JOIN face_samples s "
                "ON s.person_id=p.id GROUP BY p.id"
            )
        )


# ---------------------------------------------------------------- DELETE


def delete_person(person_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM people WHERE id = ?", (person_id,))
    conn.commit()
    changed = cur.rowcount > 0
    conn.close()
    return changed


# ---------------------------------------------------------------- MARK ATTANDENCE


def mark_attendance(name, session_id):
    now = datetime.now()
    conn = get_connection()
    cur = conn.cursor()
    if cur.execute(
        "SELECT 1 FROM attendance WHERE name=? AND session_id=?", (name, session_id)
    ).fetchone():
        conn.close()
        return
    cur.execute(
        "INSERT INTO attendance (name, date, time, session_id) VALUES (?, ?, ?, ?)",
        (name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), session_id),
    )
    conn.commit()
    conn.close()


def get_attendance(session_id=None, date=None):
    conn = get_connection()
    cur = conn.cursor()
    query = "SELECT name, date, time, session_id FROM attendance WHERE 1=1"
    params = []
    if session_id:
        query += " AND session_id = ?"
        params.append(session_id)
    if date:
        query += " AND date = ?"
        params.append(date)
    query += " ORDER BY date, time"
    cur.execute(query, params)
    rows = cur.fetchall()
    conn.close()
    return rows


# ---------------------------------------------------------------- CREATE SESSION
def list_sessions():
    """[(session_id, count, first_date, first_time), ...] newest first."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT session_id, COUNT(*), MIN(date), MIN(time)
        FROM attendance GROUP BY session_id
        ORDER BY MIN(date) DESC, MIN(time) DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return rows


# ---------------------------------------------------------------- CREATE Log
def log_event(
    name,
    status,
    similarity,
    liveness_score,
    session_id,
    track_id=None,
    duration=0.0,
    evidence=None,
    details=None,
    evidence_limit=1000,
):
    now = datetime.now()
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO event_log (name,status,similarity,liveness_score,date,time,session_id,"
                "track_id,duration,evidence,details) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    name,
                    status,
                    float(similarity),
                    float(liveness_score),
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    session_id,
                    track_id,
                    float(duration),
                    evidence,
                    json.dumps(details or {}),
                ),
            )
            event_id = cur.lastrowid
            conn.execute(
                "UPDATE event_log SET evidence=NULL WHERE evidence IS NOT NULL AND id NOT IN "
                "(SELECT id FROM event_log WHERE evidence IS NOT NULL ORDER BY id DESC LIMIT ?)",
                (max(0, int(evidence_limit)),),
            )
        return event_id
    finally:
        conn.close()


def get_event_evidence(event_id):
    with closing(get_connection()) as conn:
        return conn.execute(
            "SELECT evidence, details FROM event_log WHERE id=?", (event_id,)
        ).fetchone()


def get_event_records(session_id=None, date=None, month=None):
    query = "SELECT id,name,status,similarity,liveness_score,date,time,session_id,track_id,duration FROM event_log WHERE 1=1"
    params = []
    for column, value in (("session_id", session_id), ("date", date)):
        if value:
            query += f" AND {column}=?"
            params.append(value)
    if month:
        query += " AND substr(date,1,7)=?"
        params.append(month)
    with closing(get_connection()) as conn:
        return conn.execute(query + " ORDER BY id DESC LIMIT 500", params).fetchall()


def get_events(session_id=None, date=None, month=None):
    """month format: 'YYYY-MM'."""
    conn = get_connection()
    cur = conn.cursor()
    query = "SELECT name, status, similarity, liveness_score, date, time, session_id FROM event_log WHERE 1=1"
    params = []
    if session_id:
        query += " AND session_id = ?"
        params.append(session_id)
    if date:
        query += " AND date = ?"
        params.append(date)
    if month:
        query += " AND strftime('%Y-%m', date) = ?"
        params.append(month)
    query += " ORDER BY date, time"
    cur.execute(query, params)
    rows = cur.fetchall()
    conn.close()
    return rows


def list_event_sessions():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT session_id, COUNT(*), MIN(date), MIN(time)
        FROM event_log GROUP BY session_id
        ORDER BY MIN(date) DESC, MIN(time) DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return rows


def list_event_dates():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT date FROM event_log ORDER BY date DESC")
    rows = [r[0] for r in cur.fetchall()]
    conn.close()
    return rows


def list_event_months():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT DISTINCT strftime('%Y-%m', date) FROM event_log ORDER BY 1 DESC"
    )
    rows = [r[0] for r in cur.fetchall()]
    conn.close()
    return rows
