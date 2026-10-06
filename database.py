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
import sqlite3
import numpy as np
from datetime import datetime

DB_PATH = "faces.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()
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
            cur.execute(f"ALTER TABLE event_log ADD COLUMN {column} {col_type} NOT NULL DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # column already exists


    conn.commit()
    conn.close()


# ---------------------------------------------------------------- CREATE

def add_person(name, image_bytes, embedding):
    """image_bytes: JPEG-encoded photo. embedding: SFace feature vector.
    Returns False if the name already exists."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO people (name, image, embedding, created_at) VALUES (?, ?, ?, ?)",
            (name, image_bytes, np.asarray(embedding, dtype=np.float32).tobytes(), datetime.now().isoformat()),
        )
        conn.commit()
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
    cur.execute("SELECT id, name, image, embedding, created_at FROM people WHERE id = ?", (person_id,))
    row = cur.fetchone()
    conn.close()
    return row


def get_all_embeddings():
    """What main.py needs for recognition: [(name, embedding as (1,N) float32), ...]"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name, embedding FROM people")
    rows = cur.fetchall()
    conn.close()
    return [(name, np.frombuffer(blob, dtype=np.float32).reshape(1, -1)) for name, blob in rows]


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
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE people SET image = ?, embedding = ? WHERE id = ?",
        (image_bytes, np.asarray(embedding, dtype=np.float32).tobytes(), person_id),
    )
    conn.commit()
    changed = cur.rowcount > 0
    conn.close()
    return changed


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
def log_event(name, status, similarity, liveness_score, session_id):
    """status: 'known', 'unknown', or 'spoof'."""
    now = datetime.now()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO event_log (name, status, similarity, liveness_score, date, time, session_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (name, status, float(similarity), float(liveness_score),
         now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), session_id),
    )
    conn.commit()
    conn.close()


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
    cur.execute("SELECT DISTINCT strftime('%Y-%m', date) FROM event_log ORDER BY 1 DESC")
    rows = [r[0] for r in cur.fetchall()]
    conn.close()
    return rows