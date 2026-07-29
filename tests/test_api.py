from __future__ import annotations

import json

from fastapi.testclient import TestClient
import pytest

from app.schemas import RuntimeEventType


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_diagnostics_endpoint_returns_runtime_database_and_knowledge_health(client: TestClient) -> None:
    response = client.get("/diagnostics")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert {"active_sessions", "max_transcript_messages", "model_mode"} <= set(payload["runtime"])
    assert {"db_path", "file_exists", "total_sessions", "total_messages", "total_events"} <= set(
        payload["database"]
    )
    assert {"base_path", "chunk_count", "source_count"} <= set(payload["knowledge"])
    assert {
        "storage_backend",
        "backend",
        "enabled",
        "active",
        "lexical_weight",
        "semantic_weight",
        "embedded_chunks",
        "embedding_model",
        "base_url",
        "chroma_path",
        "chroma_collection",
    } <= set(payload["retrieval"])


def test_diagnostics_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_get_diagnostics() -> dict[str, object]:
        raise RuntimeError("diagnostics failed")

    monkeypatch.setattr(main_app_module.runtime, "get_diagnostics", broken_get_diagnostics)
    response = client.get("/diagnostics")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "diagnostics"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "diagnostics failed"
    assert "session_id" not in detail


def test_config_endpoint(client: TestClient) -> None:
    response = client.get("/config")
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"]
    assert payload["model"]
    assert payload["base_url"]
    assert payload["mode"]


def test_knowledge_endpoint_returns_loaded_corpus(client: TestClient) -> None:
    response = client.get("/knowledge")
    assert response.status_code == 200

    payload = response.json()
    assert payload["base_path"]
    assert payload["chunk_count"] >= 1
    assert payload["source_count"] >= 1
    assert payload["sources"]
    assert payload["titles"]
    assert payload["source_details"]
    assert payload["chunks"]
    assert {"source", "chunk_count", "modified_at"} <= set(payload["source_details"][0])
    assert {"chunk_id", "source", "title", "content"} <= set(payload["chunks"][0])


def test_refresh_knowledge_endpoint_reloads_corpus(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refreshed = {"called": False}
    original_refresh = main_app_module.runtime.knowledge_base.refresh

    def tracking_refresh() -> None:
        refreshed["called"] = True
        original_refresh()

    monkeypatch.setattr(main_app_module.runtime.knowledge_base, "refresh", tracking_refresh)
    response = client.post("/knowledge/refresh")

    assert response.status_code == 200
    assert refreshed["called"] is True
    assert response.json()["chunk_count"] >= 1


def test_knowledge_search_endpoint_returns_ranked_results(client: TestClient) -> None:
    response = client.get("/knowledge/search", params={"q": "replay safety", "limit": 2})
    assert response.status_code == 200

    payload = response.json()
    assert payload["query"] == "replay safety"
    assert payload["limit"] == 2
    assert payload["count"] <= 2
    assert isinstance(payload["results"], list)
    if payload["results"]:
        assert {"chunk_id", "source", "title", "content"} <= set(payload["results"][0])


def test_knowledge_search_endpoint_clamps_limit(client: TestClient) -> None:
    response = client.get("/knowledge/search", params={"q": "memory", "limit": 999})
    assert response.status_code == 200
    payload = response.json()
    assert payload["limit"] == 20


def test_chat_creates_session_and_returns_reply(client: TestClient) -> None:
    response = client.post("/chat", json={"message": "remember this demo"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"]
    assert "Demo reply" in payload["reply"] or "memory context" in payload["reply"].lower()
    assert payload["events"]


def test_memory_is_reused_on_second_turn(client: TestClient) -> None:
    first = client.post("/chat", json={"message": "My favorite color is blue"})
    assert first.status_code == 200
    session_id = first.json()["session_id"]

    second = client.post(
        "/chat",
        json={"session_id": session_id, "message": "What do you remember about me?"},
    )
    assert second.status_code == 200
    payload = second.json()
    assert "blue" in payload["reply"].lower() or "memory context" in payload["reply"].lower()
    assert any(event["type"] == "tool_start" for event in payload["events"])


def test_replay_endpoint_returns_transcript(client: TestClient) -> None:
    created = client.post("/chat", json={"message": "save this turn"})
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    response = client.get(f"/sessions/{session_id}/replay")
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert isinstance(payload["messages"], list)
    assert payload["messages"]
    assert payload["summary"]["message_count"] == len(payload["messages"])
    assert payload["summary"]["event_count"] == len(payload["events"])
    assert len(payload["summary"]["checksum"]) == 64
    assert payload["summary"]["rehydrated"] is False
    assert payload["summary"]["has_errors"] is False


def test_chat_stream_emits_events(client: TestClient) -> None:
    with client.stream("POST", "/chat/stream", json={"message": "stream this response"}) as response:
        assert response.status_code == 200
        raw = "".join(list(response.iter_text()))

    lines = [line.removeprefix("data: ") for line in raw.splitlines() if line.startswith("data: ")]
    events = [json.loads(line) for line in lines]

    assert any(event.get("type") == "session" for event in events)
    assert any(event.get("type") == "assistant_final" for event in events)
    assert any(event.get("type") == "assistant_delta" for event in events)


def test_chat_stream_deltas_reconstruct_final(client: TestClient) -> None:
    with client.stream("POST", "/chat/stream", json={"message": "stream this response"}) as response:
        assert response.status_code == 200
        raw = "".join(list(response.iter_text()))

    lines = [line.removeprefix("data: ") for line in raw.splitlines() if line.startswith("data: ")]
    events = [json.loads(line) for line in lines]

    deltas = [event["content"] for event in events if event.get("type") == "assistant_delta"]
    finals = [event["content"] for event in events if event.get("type") == "assistant_final"]

    assert deltas
    assert finals
    assert "".join(deltas) == finals[-1]


def test_knowledge_hit_event_present(client: TestClient) -> None:
    response = client.post("/chat", json={"message": "How should replay safety work after compaction?"})
    assert response.status_code == 200
    payload = response.json()
    assert any(event["type"] == "knowledge_hit" for event in payload["events"])


def test_chat_unknown_session_returns_hint(client: TestClient) -> None:
    response = client.post("/chat", json={"session_id": "123123", "message": "hello"})
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["type"] == "not_found"
    assert detail["stage"] == "chat"
    assert detail["session_id"] == "123123"
    assert "hint" in detail
    assert "omit session_id" in detail["hint"].lower()


def test_replay_unknown_session_returns_structured_404(client: TestClient) -> None:
    response = client.get("/sessions/missing-session/replay")
    assert response.status_code == 404

    detail = response.json()["detail"]
    assert detail["type"] == "not_found"
    assert detail["stage"] == "replay"
    assert detail["session_id"] == "missing-session"
    assert "existing session_id" in detail["hint"].lower()


def test_chat_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenInvokeChain:
        def invoke(self, _: dict) -> str:
            raise RuntimeError("invoke failed")

    monkeypatch.setattr(main_app_module.runtime, "chain", BrokenInvokeChain())
    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "chat"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "invoke failed"
    assert detail["session_id"]


def test_config_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_get_runtime_config() -> dict[str, str]:
        raise RuntimeError("config failed")

    monkeypatch.setattr(main_app_module.runtime, "get_runtime_config", broken_get_runtime_config)
    response = client.get("/config")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "config"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "config failed"
    assert "session_id" not in detail


def test_knowledge_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_get_knowledge_status() -> dict[str, object]:
        raise RuntimeError("knowledge failed")

    monkeypatch.setattr(main_app_module.runtime, "get_knowledge_status", broken_get_knowledge_status)
    response = client.get("/knowledge")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "knowledge"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "knowledge failed"
    assert "session_id" not in detail


def test_refresh_knowledge_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_refresh_knowledge() -> dict[str, object]:
        raise RuntimeError("knowledge refresh failed")

    monkeypatch.setattr(main_app_module.runtime, "refresh_knowledge", broken_refresh_knowledge)
    response = client.post("/knowledge/refresh")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "knowledge_refresh"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "knowledge refresh failed"
    assert "session_id" not in detail


def test_knowledge_search_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_search_knowledge(_: str, limit: int = 3) -> dict[str, object]:
        raise RuntimeError(f"knowledge search failed at limit={limit}")

    monkeypatch.setattr(main_app_module.runtime, "search_knowledge", broken_search_knowledge)
    response = client.get("/knowledge/search", params={"q": "runtime", "limit": 4})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "knowledge_search"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "knowledge search failed at limit=4"
    assert "session_id" not in detail


def test_create_session_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_create_session():
        raise RuntimeError("create session failed")

    monkeypatch.setattr(main_app_module.runtime, "create_session", broken_create_session)
    response = client.post("/sessions")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "create_session"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "create session failed"
    assert "session_id" not in detail


def test_list_sessions_endpoint_returns_paginated_summaries(client: TestClient) -> None:
    first = client.post("/sessions")
    second = client.post("/sessions")
    assert first.status_code == 200
    assert second.status_code == 200

    response = client.get("/sessions", params={"limit": 1, "offset": 0})
    assert response.status_code == 200

    payload = response.json()
    assert payload["limit"] == 1
    assert payload["offset"] == 0
    assert payload["count"] <= 1
    assert payload["total"] >= 2
    assert isinstance(payload["sessions"], list)
    assert payload["sessions"]
    assert {"session_id", "created_at", "message_count", "event_count"} <= set(payload["sessions"][0])


def test_list_sessions_endpoint_clamps_inputs(client: TestClient) -> None:
    client.post("/sessions")
    response = client.get("/sessions", params={"limit": 9999, "offset": -42})
    assert response.status_code == 200

    payload = response.json()
    assert payload["limit"] == 100
    assert payload["offset"] == 0


def test_list_sessions_endpoint_filters_by_has_errors(client: TestClient, main_app_module) -> None:
    first = client.post("/sessions")
    second = client.post("/sessions")
    assert first.status_code == 200
    assert second.status_code == 200

    session_with_error = first.json()["session_id"]
    main_app_module.runtime.session_store.add_event(
        session_with_error,
        {"type": "error", "stage": "test", "message": "boom"},
    )

    with_errors = client.get("/sessions", params={"has_errors": "true"})
    assert with_errors.status_code == 200
    with_payload = with_errors.json()
    assert with_payload["has_errors"] is True
    assert any(item["session_id"] == session_with_error for item in with_payload["sessions"])

    without_errors = client.get("/sessions", params={"has_errors": "false"})
    assert without_errors.status_code == 200
    without_payload = without_errors.json()
    assert without_payload["has_errors"] is False
    assert all(item["session_id"] != session_with_error for item in without_payload["sessions"])


def test_list_sessions_endpoint_filters_by_date_bounds(client: TestClient) -> None:
    client.post("/sessions")

    response = client.get(
        "/sessions",
        params={
            "created_after": "2999-01-01 00:00:00",
            "created_before": "2999-12-31 23:59:59",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["created_after"] == "2999-01-01 00:00:00"
    assert payload["created_before"] == "2999-12-31 23:59:59"
    assert payload["count"] == 0


def test_list_sessions_invalid_datetime_filter_returns_structured_400(client: TestClient) -> None:
    response = client.get("/sessions", params={"created_before": "not-a-date"})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "bad_request"
    assert detail["stage"] == "list_sessions"
    assert detail["field"] == "created_before"


def test_delete_session_endpoint_removes_session(client: TestClient) -> None:
    created = client.post("/sessions")
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    deleted = client.delete(f"/sessions/{session_id}")
    assert deleted.status_code == 200
    payload = deleted.json()
    assert payload["session_id"] == session_id
    assert payload["deleted"] is True

    replay = client.get(f"/sessions/{session_id}/replay")
    assert replay.status_code == 404


def test_delete_session_unknown_returns_structured_404(client: TestClient) -> None:
    response = client.delete("/sessions/not-real")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["type"] == "not_found"
    assert detail["stage"] == "delete_session"
    assert detail["session_id"] == "not-real"
    assert "existing session_id" in detail["hint"].lower()


def test_replay_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = client.post("/sessions").json()["session_id"]

    def broken_replay_session(_: str):
        raise RuntimeError("replay failed")

    monkeypatch.setattr(main_app_module.runtime, "replay_session", broken_replay_session)
    response = client.get(f"/sessions/{session_id}/replay")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "replay"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "replay failed"
    assert detail["session_id"] == session_id


def test_session_messages_and_events_endpoints_paginate(client: TestClient) -> None:
    created = client.post("/sessions")
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    for i in range(3):
        turn = client.post("/chat", json={"session_id": session_id, "message": f"hello {i}"})
        assert turn.status_code == 200

    messages = client.get(f"/sessions/{session_id}/messages", params={"limit": 2, "offset": 1})
    assert messages.status_code == 200
    messages_payload = messages.json()
    assert messages_payload["session_id"] == session_id
    assert messages_payload["limit"] == 2
    assert messages_payload["offset"] == 1
    assert messages_payload["count"] <= 2
    assert messages_payload["total"] >= 7
    assert isinstance(messages_payload["messages"], list)
    if messages_payload["messages"]:
        assert {"role", "content", "metadata"} <= set(messages_payload["messages"][0])

    events = client.get(f"/sessions/{session_id}/events", params={"limit": 3, "offset": 0})
    assert events.status_code == 200
    events_payload = events.json()
    assert events_payload["session_id"] == session_id
    assert events_payload["limit"] == 3
    assert events_payload["offset"] == 0
    assert events_payload["count"] <= 3
    assert events_payload["total"] >= 1
    assert isinstance(events_payload["events"], list)
    if events_payload["events"]:
        assert "type" in events_payload["events"][0]


def test_session_messages_and_events_unknown_session_returns_404(client: TestClient) -> None:
    unknown_messages = client.get("/sessions/nope/messages")
    assert unknown_messages.status_code == 404
    unknown_messages_detail = unknown_messages.json()["detail"]
    assert unknown_messages_detail["type"] == "not_found"
    assert unknown_messages_detail["stage"] == "session_messages"

    unknown_events = client.get("/sessions/nope/events")
    assert unknown_events.status_code == 404
    unknown_events_detail = unknown_events.json()["detail"]
    assert unknown_events_detail["type"] == "not_found"
    assert unknown_events_detail["stage"] == "session_events"


def test_session_export_endpoint_returns_replay_bundle(client: TestClient) -> None:
    created = client.post("/sessions")
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    turn = client.post("/chat", json={"session_id": session_id, "message": "export this"})
    assert turn.status_code == 200

    exported = client.get(f"/sessions/{session_id}/export")
    assert exported.status_code == 200
    payload = exported.json()
    assert payload["session_id"] == session_id
    assert isinstance(payload["valid"], bool)
    assert isinstance(payload["issues"], list)
    assert {"message_count", "event_count", "checksum", "has_compaction", "has_errors", "rehydrated"} <= set(
        payload["summary"]
    )
    assert payload["summary"]["message_count"] == len(payload["messages"])
    assert payload["summary"]["event_count"] == len(payload["events"])


def test_session_export_unknown_session_returns_404(client: TestClient) -> None:
    response = client.get("/sessions/nope/export")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["type"] == "not_found"
    assert detail["stage"] == "session_export"


def test_session_export_download_returns_attachment(client: TestClient) -> None:
    created = client.post("/sessions")
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    turn = client.post("/chat", json={"session_id": session_id, "message": "download this"})
    assert turn.status_code == 200

    export_response = client.get(f"/sessions/{session_id}/export/download")
    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("application/json")
    content_disposition = export_response.headers.get("content-disposition", "")
    assert "attachment" in content_disposition
    assert f"session-{session_id}-export.json" in content_disposition

    payload = export_response.json()
    assert payload["session_id"] == session_id
    assert "summary" in payload
    assert isinstance(payload["messages"], list)
    assert isinstance(payload["events"], list)


def test_session_export_download_unknown_session_returns_404(client: TestClient) -> None:
    response = client.get("/sessions/nope/export/download")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["type"] == "not_found"
    assert detail["stage"] == "session_export_download"


def test_session_stats_endpoint_returns_workspace_aggregates(client: TestClient, main_app_module) -> None:
    first = client.post("/sessions")
    second = client.post("/sessions")
    assert first.status_code == 200
    assert second.status_code == 200

    session_with_error = first.json()["session_id"]
    main_app_module.runtime.session_store.add_event(
        session_with_error,
        {"type": "error", "stage": "test", "message": "boom"},
    )

    stats = client.get("/sessions/stats")
    assert stats.status_code == 200
    payload = stats.json()
    assert payload["total_sessions"] >= 2
    assert payload["sessions_with_errors"] >= 1
    assert payload["sessions_without_errors"] >= 0
    assert payload["total_messages"] >= 2
    assert payload["total_events"] >= 3


def test_session_stats_runtime_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_get_session_stats() -> dict[str, int]:
        raise RuntimeError("session stats failed")

    monkeypatch.setattr(main_app_module.runtime, "get_session_stats", broken_get_session_stats)
    response = client.get("/sessions/stats")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "session_stats"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "session stats failed"
    assert "session_id" not in detail


def test_cleanup_sessions_dry_run_preview_does_not_delete(client: TestClient) -> None:
    first = client.post("/sessions")
    second = client.post("/sessions")
    assert first.status_code == 200
    assert second.status_code == 200

    preview = client.post("/sessions/cleanup", params={"dry_run": "true", "max_delete": 1})
    assert preview.status_code == 200
    payload = preview.json()
    assert payload["dry_run"] is True
    assert payload["max_delete"] == 1
    assert payload["matched_count"] <= 1
    assert payload["deleted_count"] == 0

    stats_after_preview = client.get("/sessions/stats")
    assert stats_after_preview.status_code == 200
    assert stats_after_preview.json()["total_sessions"] >= 2


def test_cleanup_sessions_execute_deletes_candidates(client: TestClient) -> None:
    first = client.post("/sessions")
    second = client.post("/sessions")
    assert first.status_code == 200
    assert second.status_code == 200

    cleanup = client.post("/sessions/cleanup", params={"dry_run": "false", "max_delete": 2})
    assert cleanup.status_code == 200
    payload = cleanup.json()
    assert payload["dry_run"] is False
    assert payload["matched_count"] <= 2
    assert payload["deleted_count"] == payload["matched_count"]

    for session_id in payload["deleted_session_ids"]:
        replay = client.get(f"/sessions/{session_id}/replay")
        assert replay.status_code == 404


def test_cleanup_sessions_clamps_max_delete(client: TestClient) -> None:
    client.post("/sessions")
    response = client.post("/sessions/cleanup", params={"max_delete": 9999})
    assert response.status_code == 200
    payload = response.json()
    assert payload["max_delete"] == 500


def test_cleanup_sessions_invalid_datetime_filter_returns_structured_400(client: TestClient) -> None:
    response = client.post("/sessions/cleanup", params={"created_before": "bad-date"})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "bad_request"
    assert detail["stage"] == "cleanup_sessions"
    assert detail["field"] == "created_before"


def test_chat_stream_setup_failure_returns_structured_http_error(
    client: TestClient,
    main_app_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_create_session():
        raise RuntimeError("stream setup failed")

    monkeypatch.setattr(main_app_module.runtime, "create_session", broken_create_session)
    response = client.post("/chat/stream", json={"message": "hello"})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == RuntimeEventType.error.value
    assert detail["stage"] == "chat_stream"
    assert detail["error_type"] == "RuntimeError"
    assert detail["message"] == "stream setup failed"
    assert "session_id" not in detail
