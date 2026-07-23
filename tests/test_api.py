from __future__ import annotations

import json

from fastapi.testclient import TestClient
import pytest

from app.schemas import RuntimeEventType


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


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
