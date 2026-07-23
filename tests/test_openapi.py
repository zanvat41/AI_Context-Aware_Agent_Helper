from __future__ import annotations

from fastapi.testclient import TestClient


def test_openapi_documents_api_error_detail_for_chat_500(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    chat_500 = schema["paths"]["/chat"]["post"]["responses"]["500"]

    assert chat_500["description"] == "Structured internal runtime error."
    assert (
        chat_500["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_api_error_detail_for_knowledge_500(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    knowledge_500 = schema["paths"]["/knowledge"]["get"]["responses"]["500"]

    assert knowledge_500["description"] == "Structured internal runtime error."
    assert (
        knowledge_500["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_api_error_detail_for_knowledge_refresh_500(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    knowledge_refresh_500 = schema["paths"]["/knowledge/refresh"]["post"]["responses"]["500"]

    assert knowledge_refresh_500["description"] == "Structured internal runtime error."
    assert (
        knowledge_refresh_500["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_knowledge_search_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    search_get = schema["paths"]["/knowledge/search"]["get"]["responses"]

    assert (
        search_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/KnowledgeSearchResponse"
    )
    assert search_get["500"]["description"] == "Structured internal runtime error."
    assert (
        search_get["500"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_not_found_detail_for_replay_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    replay_404 = schema["paths"]["/sessions/{session_id}/replay"]["get"]["responses"]["404"]

    assert replay_404["description"] == "Structured session-not-found response."
    assert (
        replay_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_chat_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    chat_404 = schema["paths"]["/chat"]["post"]["responses"]["404"]

    assert chat_404["description"] == "Structured session-not-found response."
    assert (
        chat_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_chat_stream_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    chat_stream_404 = schema["paths"]["/chat/stream"]["post"]["responses"]["404"]

    assert chat_stream_404["description"] == "Structured session-not-found response."
    assert (
        chat_stream_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_session_routes_error_schema_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    routes = [
        ("/chat", "post"),
        ("/chat/stream", "post"),
        ("/sessions/{session_id}/replay", "get"),
    ]

    for path, method in routes:
        responses = schema["paths"][path][method]["responses"]
        assert (
            responses["404"]["content"]["application/json"]["schema"]["$ref"]
            == "#/components/schemas/ApiNotFoundDetail"
        )
        assert (
            responses["500"]["content"]["application/json"]["schema"]["$ref"]
            == "#/components/schemas/ApiErrorDetail"
        )
