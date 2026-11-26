"""Small SQLite persistence layer for predictions, alerts, cases, and evidence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_loader import PROJECT_ROOT

DEFAULT_DB = PROJECT_ROOT / "data" / "processed" / "fraud.db"


def connect(database_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(database_path: Path = DEFAULT_DB) -> None:
    with connect(database_path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                probability REAL NOT NULL,
                prediction INTEGER NOT NULL,
                threshold REAL NOT NULL,
                model_version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                fuzzy_score REAL,
                fuzzy_decision INTEGER,
                source TEXT NOT NULL DEFAULT 'manual'
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL REFERENCES transactions(id),
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
            );
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER NOT NULL UNIQUE REFERENCES alerts(id),
                status TEXT NOT NULL DEFAULT 'open',
                resolution TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS case_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL REFERENCES cases(id),
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id INTEGER,
                details_json TEXT NOT NULL
            );
            """
        )
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(transactions)")
        }
        migrations = {
            "fuzzy_score": "ALTER TABLE transactions ADD COLUMN fuzzy_score REAL",
            "fuzzy_decision": "ALTER TABLE transactions ADD COLUMN fuzzy_decision INTEGER",
            "source": (
                "ALTER TABLE transactions ADD COLUMN source TEXT NOT NULL DEFAULT 'manual'"
            ),
        }
        for column, statement in migrations.items():
            if column not in columns:
                db.execute(statement)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def save_prediction(
    database_path: Path,
    *,
    probability: float,
    prediction: bool,
    threshold: float,
    model_version: str,
    payload: dict[str, Any],
    fuzzy_score: float | None = None,
    fuzzy_decision: bool = False,
    source: str = "manual",
) -> tuple[int, int | None]:
    now = utc_now()
    with connect(database_path) as db:
        cursor = db.execute(
            """INSERT INTO transactions
            (created_at, probability, prediction, threshold, model_version, payload_json,
            fuzzy_score, fuzzy_decision, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now,
                probability,
                int(prediction),
                threshold,
                model_version,
                json.dumps(payload),
                fuzzy_score,
                int(fuzzy_decision),
                source,
            ),
        )
        transaction_id = int(cursor.lastrowid)
        alert_id = None
        if prediction:
            cursor = db.execute(
                "INSERT INTO alerts (transaction_id, created_at) VALUES (?, ?)",
                (transaction_id, now),
            )
            alert_id = int(cursor.lastrowid)
        db.execute(
            """INSERT INTO audit_events
            (created_at, action, entity_type, entity_id, details_json)
            VALUES (?, 'transaction_scored', 'transaction', ?, ?)""",
            (
                now,
                transaction_id,
                json.dumps(
                    {
                        "model_version": model_version,
                        "prediction": bool(prediction),
                        "fuzzy_decision": bool(fuzzy_decision),
                        "source": source,
                        "alert_created": alert_id is not None,
                    }
                ),
            ),
        )
        return transaction_id, alert_id
