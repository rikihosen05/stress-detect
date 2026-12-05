
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_DIR = PROJECT_ROOT / "data" / "processed"
DATABASE_PATH = DATABASE_DIR / "stress_sessions.db"


def current_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                duration_seconds REAL,
                status TEXT NOT NULL,
                stress_label TEXT,
                stress_score REAL,
                facial_summary TEXT,
                voice_summary TEXT
            )
        """)

        connection.commit()


def start_session():
    initialize_database()

    with get_connection() as connection:
        active = connection.execute("""
            SELECT id
            FROM sessions
            WHERE status = 'active'
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()

        if active:
            return {
                "success": False,
                "message": "A monitoring session is already active.",
                "session_id": active["id"]
            }

        started_at = current_timestamp()

        cursor = connection.execute("""
            INSERT INTO sessions (
                started_at,
                status
            )
            VALUES (?, 'active')
        """, (started_at,))

        connection.commit()

        return {
            "success": True,
            "session_id": cursor.lastrowid,
            "started_at": started_at,
            "status": "active"
        }


def stop_session():
    initialize_database()

    with get_connection() as connection:
        session = connection.execute("""
            SELECT *
            FROM sessions
            WHERE status = 'active'
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()

        if not session:
            return {
                "success": False,
                "message": "No active monitoring session."
            }

        ended_at = current_timestamp()

        start_time = datetime.fromisoformat(session["started_at"])
        end_time = datetime.fromisoformat(ended_at)

        duration = max(
            0,
            (end_time - start_time).total_seconds()
        )

        connection.execute("""
            UPDATE sessions
            SET ended_at = ?,
                duration_seconds = ?,
                status = 'completed'
            WHERE id = ?
        """, (
            ended_at,
            duration,
            session["id"]
        ))

        connection.commit()

        return {
            "success": True,
            "session_id": session["id"],
            "ended_at": ended_at,
            "duration_seconds": round(duration, 2),
            "status": "completed"
        }


def get_session_history(limit=100):
    initialize_database()

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM sessions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        results = []

        for row in rows:
            item = dict(row)

            if item["facial_summary"]:
                item["facial_summary"] = json.loads(
                    item["facial_summary"]
                )

            if item["voice_summary"]:
                item["voice_summary"] = json.loads(
                    item["voice_summary"]
                )

            results.append(item)

        return results
