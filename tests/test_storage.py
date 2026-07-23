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


def test_delete_session_removes_associated_rows(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    session_id = "session-delete"

    store = SQLiteSessionStore(db_path)
    store.create_session(session_id)
    store.add_message(session_id, ChatMessage(role="user", content="hello"))
    store.add_event(session_id, {"type": "user_message", "content": "hello"})

    assert store.delete_session(session_id) is True
    assert store.delete_session(session_id) is False
    assert store.list_messages(session_id) == []
    assert store.list_events(session_id) == []


def test_list_sessions_filters_by_error_flag(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    store = SQLiteSessionStore(db_path)

    store.create_session("s1")
    store.create_session("s2")
    store.add_event("s1", {"type": "error", "message": "x"})

    errored = store.list_sessions(10, 0, has_errors=True)
    clean = store.list_sessions(10, 0, has_errors=False)

    assert any(item["session_id"] == "s1" for item in errored)
    assert all(item["session_id"] != "s1" for item in clean)
    assert store.count_sessions(has_errors=True) == len(errored)
    assert store.count_sessions(has_errors=False) == len(clean)


def test_paginated_message_and_event_listing(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    store = SQLiteSessionStore(db_path)
    session_id = "session-page"

    store.create_session(session_id)
    for i in range(5):
        store.add_message(session_id, ChatMessage(role="user", content=f"m-{i}"))
        store.add_event(session_id, {"type": "user_message", "content": f"e-{i}"})

    messages_page = store.list_messages_paginated(session_id, limit=2, offset=1)
    events_page = store.list_events_paginated(session_id, limit=3, offset=2)

    assert store.count_messages(session_id) == 5
    assert store.count_events(session_id) == 5
    assert [msg.content for msg in messages_page] == ["m-1", "m-2"]
    assert [event["content"] for event in events_page] == ["e-2", "e-3", "e-4"]


def test_workspace_aggregate_counts(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    store = SQLiteSessionStore(db_path)

    store.create_session("s1")
    store.create_session("s2")
    store.add_message("s1", ChatMessage(role="user", content="a"))
    store.add_message("s2", ChatMessage(role="assistant", content="b"))
    store.add_event("s1", {"type": "error", "message": "x"})
    store.add_event("s2", {"type": "user_message", "content": "y"})

    assert store.count_sessions() == 2
    assert store.count_all_messages() == 2
    assert store.count_all_events() == 2
    assert store.count_sessions_with_errors() == 1


def test_cleanup_candidate_listing_and_bulk_delete(tmp_path) -> None:
    db_path = tmp_path / "store.db"
    store = SQLiteSessionStore(db_path)

    store.create_session("s1")
    store.create_session("s2")
    store.create_session("s3")
    store.add_event("s2", {"type": "error", "message": "x"})

    errored_candidates = store.list_session_ids_for_cleanup(limit=10, has_errors=True)
    assert "s2" in errored_candidates

    deleted_count = store.delete_sessions(["s1", "s3"])
    assert deleted_count == 2
    remaining_ids = {item["session_id"] for item in store.list_sessions(10, 0)}
    assert "s1" not in remaining_ids
    assert "s3" not in remaining_ids
    assert "s2" in remaining_ids
