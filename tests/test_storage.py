from __future__ import annotations

import sqlite3

import pytest

from app.schemas import ChatMessage
from app.storage import CURRENT_SCHEMA_VERSION, SQLiteSessionStore


def test_initialize_sets_schema_version(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    SQLiteSessionStore(db_path)

    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert row is not None
        assert int(row[0]) == CURRENT_SCHEMA_VERSION


def test_reopen_store_is_idempotent(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    session_id = "session-1"

    first = SQLiteSessionStore(db_path)
    first.create_session(session_id)
    first.add_message(session_id, ChatMessage(role="user", content="hello"))
    first.add_event(session_id, {"type": "user_message", "content": "hello"})

    second = SQLiteSessionStore(db_path)
    messages = second.list_messages(session_id)
    events = second.list_events(session_id)

    assert len(messages) == 1
    assert messages[0].content == "hello"
    assert len(events) == 1
    assert events[0]["content"] == "hello"


def test_future_schema_version_raises(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    SQLiteSessionStore(db_path)

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
            (str(CURRENT_SCHEMA_VERSION + 10),),
        )
        connection.commit()

    with pytest.raises(RuntimeError, match="unsupported schema version"):
        SQLiteSessionStore(db_path)
