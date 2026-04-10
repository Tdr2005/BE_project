"""
db.py — CMS SQLite database layer
Tables:
  alerts   — detection event log
  suspects — known persons (name, role, lbph_id, photo_path)
  settings — key-value config store (thresholds, etc.)
"""

import sqlite3
import json
import os
from pathlib import Path
from datetime import datetime

# Database file lives next to app.py
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database.db"

# ──────────────────────────────────────────────────────────────
# Connection helper
# ──────────────────────────────────────────────────────────────

def _get_conn():
    """Open a thread-safe SQLite connection with row_factory."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # supports concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ──────────────────────────────────────────────────────────────
# Schema Initialisation
# ──────────────────────────────────────────────────────────────

def init_db():
    """Create all tables if they don't exist. Safe to call on every startup."""
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS alerts (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp         TEXT    NOT NULL,
                alert_level       TEXT    NOT NULL DEFAULT 'Observe',
                weapon_detected   INTEGER NOT NULL DEFAULT 0,
                weapon_confidence REAL    NOT NULL DEFAULT 0.0,
                violence_detected INTEGER NOT NULL DEFAULT 0,
                violence_confidence REAL  NOT NULL DEFAULT 0.0,
                ipeto             INTEGER NOT NULL DEFAULT 0,
                fps               REAL    NOT NULL DEFAULT 0.0,
                frame_count       INTEGER NOT NULL DEFAULT 0,
                face_results      TEXT    DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS suspects (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT    NOT NULL,
                role       INTEGER NOT NULL DEFAULT 1,
                lbph_id    INTEGER,
                photo_path TEXT,
                notes      TEXT,
                created_at TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        # Seed default settings if first run
        defaults = {
            "thresh_weapon":   "0.5",
            "thresh_violence": "0.5",
            "thresh_face":     "80",
            "max_alerts":      "200",
            "ws_interval":     "1",
            "camera_source":   "0",
        }
        for k, v in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v)
            )
        conn.commit()
    print(f"[DB] Initialised: {DB_PATH}")


# ──────────────────────────────────────────────────────────────
# Alerts
# ──────────────────────────────────────────────────────────────

def insert_alert(data: dict):
    """Persist one alert event from a Socket.IO broadcast payload."""
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO alerts
              (timestamp, alert_level, weapon_detected, weapon_confidence,
               violence_detected, violence_confidence, ipeto, fps, frame_count, face_results)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data.get("timestamp", datetime.utcnow().isoformat() + "Z"),
                data.get("alert_level", "Observe"),
                int(data.get("weapon_detected", False)),
                float(data.get("weapon_confidence", 0.0)),
                int(data.get("violence_detected", False)),
                float(data.get("violence_confidence", 0.0)),
                int(data.get("ipeto", 0)),
                float(data.get("fps", 0.0)),
                int(data.get("frame_count", 0)),
                json.dumps(data.get("face_results", [])),
            ),
        )
        conn.commit()


def get_alerts(n: int = 50, page: int = 1, level_filter: str = None) -> list[dict]:
    """Return last N alerts with optional level filter, newest first."""
    offset = (page - 1) * n
    with _get_conn() as conn:
        if level_filter and level_filter != "All":
            rows = conn.execute(
                """
                SELECT * FROM alerts
                WHERE alert_level = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (level_filter, n, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ? OFFSET ?",
                (n, offset),
            ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["face_results"] = json.loads(d.get("face_results") or "[]")
        d["weapon_detected"] = bool(d["weapon_detected"])
        d["violence_detected"] = bool(d["violence_detected"])
        result.append(d)
    return result


def count_alerts(level_filter: str = None) -> int:
    with _get_conn() as conn:
        if level_filter and level_filter != "All":
            return conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE alert_level = ?", (level_filter,)
            ).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]


def clear_alerts():
    with _get_conn() as conn:
        conn.execute("DELETE FROM alerts")
        conn.commit()


# ──────────────────────────────────────────────────────────────
# Suspects
# ──────────────────────────────────────────────────────────────

def get_suspects() -> list[dict]:
    """Return all suspects/known persons from DB."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM suspects ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def add_suspect(name: str, role: int = 1, lbph_id: int = None,
                photo_path: str = None, notes: str = None) -> dict:
    """Insert a new suspect. Returns the created record."""
    created_at = datetime.utcnow().isoformat() + "Z"
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO suspects (name, role, lbph_id, photo_path, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, role, lbph_id, photo_path, notes, created_at),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM suspects WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
    return dict(row)


def delete_suspect(suspect_id: int) -> bool:
    """Delete a suspect by ID. Returns True if a row was deleted."""
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM suspects WHERE id = ?", (suspect_id,))
        conn.commit()
    return cur.rowcount > 0


def get_suspect(suspect_id: int) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM suspects WHERE id = ?", (suspect_id,)
        ).fetchone()
    return dict(row) if row else None


# ──────────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────────

def get_all_settings() -> dict:
    """Return all settings as a {key: value} dict."""
    with _get_conn() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {r["key"]: r["value"] for r in rows}


def get_setting(key: str, default=None):
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = ?", (key,)
        ).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value):
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        conn.commit()


def set_settings(data: dict):
    """Bulk-upsert multiple settings."""
    with _get_conn() as conn:
        for k, v in data.items():
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, str(v)),
            )
        conn.commit()


# ──────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────

def db_stats() -> dict:
    """Return basic stats for System Status page."""
    with _get_conn() as conn:
        alert_count   = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        suspect_count = conn.execute("SELECT COUNT(*) FROM suspects").fetchone()[0]
        law_count     = conn.execute(
            "SELECT COUNT(*) FROM suspects WHERE role = 0"
        ).fetchone()[0]
    return {
        "total_alerts":   alert_count,
        "total_suspects": suspect_count,
        "total_law":      law_count,
        "db_size_kb":     round(os.path.getsize(DB_PATH) / 1024, 1) if DB_PATH.exists() else 0,
    }
