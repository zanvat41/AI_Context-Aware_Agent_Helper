from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from app.schemas import ChatMessage


CURRENT_SCHEMA_VERSION = 1


class SQLiteSessionStore:
    def __init__(self, db_path: str | Path = "data/demo_runtime.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._ensure_schema_version(connection)
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                )
                """
            )

    def _ensure_schema_version(self, connection: sqlite3.Connection) -> None:
        row = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()

        if row is None:
            connection.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(CURRENT_SCHEMA_VERSION),),
            )
            return

        existing_version = int(row["value"])
        if existing_version > CURRENT_SCHEMA_VERSION:
            raise RuntimeError(
                f"unsupported schema version: {existing_version} > {CURRENT_SCHEMA_VERSION}"
            )

        if existing_version < CURRENT_SCHEMA_VERSION:
            self._migrate_schema(connection, existing_version, CURRENT_SCHEMA_VERSION)
            connection.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(CURRENT_SCHEMA_VERSION),),
            )

    def _migrate_schema(self, connection: sqlite3.Connection, from_version: int, to_version: int) -> None:
        # Migration scaffolding: future schema upgrades should be handled incrementally here.
        _ = connection
        if from_version >= to_version:
            return

    def create_session(self, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO sessions (session_id, created_at) VALUES (?, CURRENT_TIMESTAMP)",
                (session_id,),
            )

    def add_message(self, session_id: str, message: ChatMessage) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages (session_id, role, content, metadata) VALUES (?, ?, ?, ?)",
                (session_id, message.role, message.content, json.dumps(message.metadata)),
            )

    def add_event(self, session_id: str, event: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO events (session_id, event_type, payload) VALUES (?, ?, ?)",
                (session_id, str(event.get("type", "unknown")), json.dumps(event)),
            )

    def list_messages(self, session_id: str) -> list[ChatMessage]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT role, content, metadata FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [
            ChatMessage(role=row["role"], content=row["content"], metadata=json.loads(row["metadata"]))
            for row in rows
        ]

    def list_events(self, session_id: str) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM events WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]
