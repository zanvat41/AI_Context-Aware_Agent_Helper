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

    def count_messages(self, session_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["total"])

    def count_events(self, session_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["total"])

    def count_all_messages(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM messages").fetchone()
        return int(row["total"])

    def count_all_events(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM events").fetchone()
        return int(row["total"])

    def count_sessions_with_errors(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(DISTINCT session_id) AS total
                FROM events
                WHERE event_type IN ('error', 'RuntimeEventType.error')
                """
            ).fetchone()
        return int(row["total"])

    def list_messages_paginated(self, session_id: str, limit: int, offset: int) -> list[ChatMessage]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, metadata
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ? OFFSET ?
                """,
                (session_id, limit, offset),
            ).fetchall()
        return [
            ChatMessage(role=row["role"], content=row["content"], metadata=json.loads(row["metadata"]))
            for row in rows
        ]

    def list_events_paginated(self, session_id: str, limit: int, offset: int) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT payload
                FROM events
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ? OFFSET ?
                """,
                (session_id, limit, offset),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def count_sessions(
        self,
        *,
        created_after: str | None = None,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> int:
        where_sql, params = self._build_session_filter_where(
            created_after=created_after,
            created_before=created_before,
            has_errors=has_errors,
        )
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS total FROM sessions s {where_sql}",
                params,
            ).fetchone()
        return int(row["total"])

    def list_sessions(
        self,
        limit: int,
        offset: int,
        *,
        created_after: str | None = None,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> list[dict[str, object]]:
        where_sql, params = self._build_session_filter_where(
            created_after=created_after,
            created_before=created_before,
            has_errors=has_errors,
        )
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    s.session_id AS session_id,
                    s.created_at AS created_at,
                    COALESCE(m.message_count, 0) AS message_count,
                    COALESCE(e.event_count, 0) AS event_count
                FROM sessions s
                LEFT JOIN (
                    SELECT session_id, COUNT(*) AS message_count
                    FROM messages
                    GROUP BY session_id
                ) m ON m.session_id = s.session_id
                LEFT JOIN (
                    SELECT session_id, COUNT(*) AS event_count
                    FROM events
                    GROUP BY session_id
                ) e ON e.session_id = s.session_id
                {where_sql}
                ORDER BY s.created_at DESC, s.session_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        return [
            {
                "session_id": row["session_id"],
                "created_at": row["created_at"],
                "message_count": int(row["message_count"]),
                "event_count": int(row["event_count"]),
            }
            for row in rows
        ]

    def _build_session_filter_where(
        self,
        *,
        created_after: str | None = None,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []

        if created_after:
            clauses.append("s.created_at >= ?")
            params.append(created_after)
        if created_before:
            clauses.append("s.created_at <= ?")
            params.append(created_before)
        if has_errors is True:
            clauses.append(
                "EXISTS (SELECT 1 FROM events e2 WHERE e2.session_id = s.session_id "
                "AND e2.event_type IN ('error', 'RuntimeEventType.error'))"
            )
        elif has_errors is False:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM events e2 WHERE e2.session_id = s.session_id "
                "AND e2.event_type IN ('error', 'RuntimeEventType.error'))"
            )

        if not clauses:
            return "", params
        return f"WHERE {' AND '.join(clauses)}", params

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return False

            connection.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM events WHERE session_id = ?",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )

        return True

    def list_session_ids_for_cleanup(
        self,
        *,
        limit: int,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> list[str]:
        where_sql, params = self._build_session_filter_where(
            created_before=created_before,
            has_errors=has_errors,
        )
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT s.session_id AS session_id
                FROM sessions s
                {where_sql}
                ORDER BY s.created_at ASC, s.session_id ASC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
        return [str(row["session_id"]) for row in rows]

    def delete_sessions(self, session_ids: list[str]) -> int:
        if not session_ids:
            return 0

        with self._connect() as connection:
            placeholders = ",".join("?" for _ in session_ids)
            connection.execute(
                f"DELETE FROM messages WHERE session_id IN ({placeholders})",
                session_ids,
            )
            connection.execute(
                f"DELETE FROM events WHERE session_id IN ({placeholders})",
                session_ids,
            )
            result = connection.execute(
                f"DELETE FROM sessions WHERE session_id IN ({placeholders})",
                session_ids,
            )
        return int(result.rowcount)
