from __future__ import annotations

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = ROOT / "transmobil.db"


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                trip_id TEXT NOT NULL,
                origin_stop TEXT NOT NULL,
                dest_stop TEXT NOT NULL,
                departure_ts TEXT NOT NULL,
                q50 REAL NOT NULL,
                lower REAL NOT NULL,
                upper REAL NOT NULL,
                method TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                trip_id TEXT NOT NULL,
                duration_real REAL NOT NULL,
                received_at TEXT NOT NULL,
                covered INTEGER,
                alpha REAL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS aci_state (
                state_id INTEGER PRIMARY KEY CHECK (state_id = 1),
                alpha REAL NOT NULL,
                gamma REAL NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT OR IGNORE INTO aci_state (state_id, alpha, gamma) VALUES (1, 0.10, 0.01)"
        )

        feedback_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(feedback)").fetchall()
        }
        if "covered" not in feedback_columns:
            connection.execute("ALTER TABLE feedback ADD COLUMN covered INTEGER")
        if "alpha" not in feedback_columns:
            connection.execute("ALTER TABLE feedback ADD COLUMN alpha REAL")
