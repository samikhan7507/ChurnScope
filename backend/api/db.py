"""SQLite persistence: users, single predictions, batch runs. One connection per request."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL DEFAULT '',
  role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user','admin')),
  password_hash TEXT,
  provider TEXT NOT NULL DEFAULT 'password',
  picture TEXT,
  is_active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  last_login TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  created_at TEXT NOT NULL,
  run_id TEXT NOT NULL,
  probability REAL NOT NULL,
  predicted_churn INTEGER NOT NULL,
  risk_tier TEXT NOT NULL,
  input_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  created_at TEXT NOT NULL,
  run_id TEXT NOT NULL,
  filename TEXT NOT NULL,
  n_rows INTEGER NOT NULL,
  n_scored INTEGER NOT NULL,
  n_flagged INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id, id DESC);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(path: str) -> None:
    conn = connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = connect(current_app.config["DATABASE_PATH"])
    return g.db


def close_db(_exc=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


# ---- users ---------------------------------------------------------------------------------
def user_by_email(email: str):
    return get_db().execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()


def user_by_id(uid: int):
    return get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()


def upsert_user(email: str, name: str = "", role: str = "user", password_hash: str | None = None,
                provider: str = "password", picture: str | None = None):
    db = get_db()
    existing = user_by_email(email)
    if existing is None:
        db.execute(
            "INSERT INTO users (email, name, role, password_hash, provider, picture, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (email.lower(), name, role, password_hash, provider, picture, now()),
        )
    else:
        db.execute(
            "UPDATE users SET name = COALESCE(NULLIF(?, ''), name), role = ?, "
            "password_hash = COALESCE(?, password_hash), picture = COALESCE(?, picture) WHERE id = ?",
            (name, role, password_hash, picture, existing["id"]),
        )
    db.commit()
    return user_by_email(email)


def touch_login(uid: int) -> None:
    get_db().execute("UPDATE users SET last_login = ? WHERE id = ?", (now(), uid))
    get_db().commit()


def list_users():
    return get_db().execute(
        "SELECT id, email, name, role, provider, is_active, created_at, last_login "
        "FROM users ORDER BY id"
    ).fetchall()


def set_active(uid: int, active: bool) -> None:
    get_db().execute("UPDATE users SET is_active = ? WHERE id = ?", (int(active), uid))
    get_db().commit()


# ---- predictions ---------------------------------------------------------------------------
def add_prediction(uid: int, run_id: str, result: dict, record: dict) -> None:
    get_db().execute(
        "INSERT INTO predictions (user_id, created_at, run_id, probability, predicted_churn, "
        "risk_tier, input_json) VALUES (?,?,?,?,?,?,?)",
        (uid, now(), run_id, result["churn_probability"], int(result["predicted_churn"]),
         result["risk_tier"], json.dumps(record)),
    )
    get_db().commit()


def add_batch(uid: int, run_id: str, filename: str, n_rows: int, n_scored: int, n_flagged: int) -> None:
    get_db().execute(
        "INSERT INTO batch_runs (user_id, created_at, run_id, filename, n_rows, n_scored, n_flagged) "
        "VALUES (?,?,?,?,?,?,?)",
        (uid, now(), run_id, filename[:200], n_rows, n_scored, n_flagged),
    )
    get_db().commit()


def recent_predictions(uid: int | None, limit: int):
    sql = ("SELECT p.id, p.created_at, p.run_id, p.probability, p.predicted_churn, p.risk_tier, "
           "p.input_json, u.email FROM predictions p JOIN users u ON u.id = p.user_id ")
    args: tuple = ()
    if uid is not None:
        sql += "WHERE p.user_id = ? "
        args = (uid,)
    return get_db().execute(sql + "ORDER BY p.id DESC LIMIT ?", (*args, limit)).fetchall()


def recent_batches(uid: int | None, limit: int):
    sql = ("SELECT b.id, b.created_at, b.run_id, b.filename, b.n_rows, b.n_scored, b.n_flagged, u.email "
           "FROM batch_runs b JOIN users u ON u.id = b.user_id ")
    args: tuple = ()
    if uid is not None:
        sql += "WHERE b.user_id = ? "
        args = (uid,)
    return get_db().execute(sql + "ORDER BY b.id DESC LIMIT ?", (*args, limit)).fetchall()


def stats() -> dict:
    db = get_db()
    one = lambda q: db.execute(q).fetchone()[0]  # noqa: E731
    return {
        "users": one("SELECT COUNT(*) FROM users"),
        "predictions": one("SELECT COUNT(*) FROM predictions"),
        "batch_runs": one("SELECT COUNT(*) FROM batch_runs"),
        "batch_rows_scored": one("SELECT COALESCE(SUM(n_scored),0) FROM batch_runs"),
    }
