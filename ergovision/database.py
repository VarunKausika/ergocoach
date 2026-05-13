"""SQLite persistence — sessions, samples, breaks, calibration."""

from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path


def get_connection(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        start_time REAL NOT NULL,
        end_time REAL,
        avg_score REAL,
        min_score REAL,
        max_score REAL,
        time_good_sec REAL,
        time_fair_sec REAL,
        time_poor_sec REAL,
        fatigue_slope REAL,
        worst_hour INTEGER
    );

    CREATE TABLE IF NOT EXISTS samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        timestamp REAL NOT NULL,
        composite_score REAL,
        neck_angle REAL,
        shoulder_symmetry REAL,
        head_tilt REAL,
        screen_distance_proxy REAL,
        shoulder_hunch REAL,
        wrist_position REAL,
        person_detected INTEGER,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE TABLE IF NOT EXISTS breaks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        start_time REAL NOT NULL,
        end_time REAL,
        duration_sec REAL,
        pre_break_score REAL,
        post_break_score REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE TABLE IF NOT EXISTS calibration (
        id INTEGER PRIMARY KEY,
        timestamp REAL NOT NULL,
        baseline_neck_angle REAL,
        baseline_distance_ratio REAL,
        baseline_hunch_distance REAL,
        baseline_shoulder_width REAL
    );
    """)
    conn.commit()


def create_session(conn: sqlite3.Connection) -> str:
    session_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO sessions (id, start_time) VALUES (?, ?)",
        (session_id, time.time()),
    )
    conn.commit()
    return session_id


def close_session(conn: sqlite3.Connection, session_id: str, summary: dict) -> None:
    conn.execute(
        """UPDATE sessions SET end_time=?, avg_score=?, min_score=?, max_score=?,
           time_good_sec=?, time_fair_sec=?, time_poor_sec=?, fatigue_slope=?, worst_hour=?
           WHERE id=?""",
        (
            time.time(),
            summary.get("avg_score"), summary.get("min_score"), summary.get("max_score"),
            summary.get("time_good_sec"), summary.get("time_fair_sec"), summary.get("time_poor_sec"),
            summary.get("fatigue_slope"), summary.get("worst_hour"),
            session_id,
        ),
    )
    conn.commit()


def insert_sample(
    conn: sqlite3.Connection,
    session_id: str,
    metrics: dict,
    composite_score: float,
    person_detected: bool,
) -> None:
    conn.execute(
        """INSERT INTO samples
           (session_id, timestamp, composite_score,
            neck_angle, shoulder_symmetry, head_tilt,
            screen_distance_proxy, shoulder_hunch, wrist_position, person_detected)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            session_id, time.time(), composite_score,
            metrics.get("neck_angle"), metrics.get("shoulder_symmetry"),
            metrics.get("head_tilt"), metrics.get("screen_distance_proxy"),
            metrics.get("shoulder_hunch"), metrics.get("wrist_position"),
            int(person_detected),
        ),
    )
    conn.commit()


def insert_break(
    conn: sqlite3.Connection,
    session_id: str,
    start_time: float,
    end_time: float,
    pre_score: float,
    post_score: float,
) -> None:
    conn.execute(
        """INSERT INTO breaks
           (session_id, start_time, end_time, duration_sec, pre_break_score, post_break_score)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (session_id, start_time, end_time, end_time - start_time, pre_score, post_score),
    )
    conn.commit()


def get_session_samples(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM samples WHERE session_id=? ORDER BY timestamp", (session_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_session_breaks(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM breaks WHERE session_id=? ORDER BY start_time", (session_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_recent_sessions(conn: sqlite3.Connection, limit: int = 7) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM sessions WHERE end_time IS NOT NULL ORDER BY start_time DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def save_calibration(conn: sqlite3.Connection, baseline: dict) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO calibration
           (id, timestamp, baseline_neck_angle, baseline_distance_ratio,
            baseline_hunch_distance, baseline_shoulder_width)
           VALUES (1, ?, ?, ?, ?, ?)""",
        (
            time.time(),
            baseline.get("baseline_neck_angle"),
            baseline.get("baseline_distance_ratio"),
            baseline.get("baseline_hunch_distance"),
            baseline.get("baseline_shoulder_width"),
        ),
    )
    conn.commit()


def load_calibration(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT * FROM calibration WHERE id=1").fetchone()
    return dict(row) if row else None
