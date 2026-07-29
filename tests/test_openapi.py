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


def test_openapi_documents_diagnostics_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    diagnostics_get = schema["paths"]["/diagnostics"]["get"]["responses"]

    assert (
        diagnostics_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/DiagnosticsResponse"
    )
    assert diagnostics_get["500"]["description"] == "Structured internal runtime error."
    assert (
        diagnostics_get["500"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_diagnostics_includes_retrieval_schema(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    diagnostics_schema = schema["components"]["schemas"]["DiagnosticsResponse"]
    retrieval_schema_ref = diagnostics_schema["properties"]["retrieval"]["$ref"]

    assert retrieval_schema_ref == "#/components/schemas/RetrievalDiagnosticsResponse"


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


def test_openapi_documents_not_found_detail_for_delete_session_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    delete_404 = schema["paths"]["/sessions/{session_id}"]["delete"]["responses"]["404"]

    assert delete_404["description"] == "Structured session-not-found response."
    assert (
        delete_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_session_messages_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    messages_404 = schema["paths"]["/sessions/{session_id}/messages"]["get"]["responses"]["404"]

    assert messages_404["description"] == "Structured session-not-found response."
    assert (
        messages_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_session_events_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    events_404 = schema["paths"]["/sessions/{session_id}/events"]["get"]["responses"]["404"]

    assert events_404["description"] == "Structured session-not-found response."
    assert (
        events_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_session_export_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    export_404 = schema["paths"]["/sessions/{session_id}/export"]["get"]["responses"]["404"]

    assert export_404["description"] == "Structured session-not-found response."
    assert (
        export_404["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiNotFoundDetail"
    )


def test_openapi_documents_not_found_detail_for_session_export_download_404(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    download_404 = schema["paths"]["/sessions/{session_id}/export/download"]["get"]["responses"]["404"]

    assert download_404["description"] == "Structured session-not-found response."
    assert (
        download_404["content"]["application/json"]["schema"]["$ref"]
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
        ("/sessions/{session_id}", "delete"),
        ("/sessions/{session_id}/messages", "get"),
        ("/sessions/{session_id}/events", "get"),
        ("/sessions/{session_id}/export", "get"),
        ("/sessions/{session_id}/export/download", "get"),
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


def test_openapi_documents_session_messages_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    messages_get = schema["paths"]["/sessions/{session_id}/messages"]["get"]["responses"]

    assert (
        messages_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionMessagesResponse"
    )


def test_openapi_documents_session_events_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    events_get = schema["paths"]["/sessions/{session_id}/events"]["get"]["responses"]

    assert (
        events_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionEventsResponse"
    )


def test_openapi_documents_session_export_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    export_get = schema["paths"]["/sessions/{session_id}/export"]["get"]["responses"]

    assert (
        export_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionExportResponse"
    )


def test_openapi_documents_session_export_download_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    download_get = schema["paths"]["/sessions/{session_id}/export/download"]["get"]["responses"]

    assert download_get["200"]["description"] == "Session export file download."
    assert (
        download_get["200"]["content"]["application/json"]["schema"]
        == {"type": "string", "format": "binary"}
    )


def test_openapi_documents_session_stats_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    stats_get = schema["paths"]["/sessions/stats"]["get"]["responses"]

    assert (
        stats_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionStatsResponse"
    )
    assert stats_get["500"]["description"] == "Structured internal runtime error."
    assert (
        stats_get["500"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )


def test_openapi_documents_session_cleanup_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    cleanup_post = schema["paths"]["/sessions/cleanup"]["post"]
    responses = cleanup_post["responses"]

    assert (
        responses["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionCleanupResponse"
    )
    assert responses["500"]["description"] == "Structured internal runtime error."
    assert (
        responses["500"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )
    assert responses["400"]["description"] == "Structured bad-request validation error."
    assert (
        responses["400"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiBadRequestDetail"
    )

    parameter_names = {item["name"] for item in cleanup_post["parameters"]}
    assert {"dry_run", "max_delete", "created_before", "has_errors"} <= parameter_names


def test_openapi_documents_delete_session_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    delete_session = schema["paths"]["/sessions/{session_id}"]["delete"]["responses"]

    assert (
        delete_session["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionDeleteResponse"
    )


def test_openapi_documents_sessions_list_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200

    schema = response.json()
    sessions_get = schema["paths"]["/sessions"]["get"]["responses"]

    assert (
        sessions_get["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/SessionListResponse"
    )
    assert sessions_get["500"]["description"] == "Structured internal runtime error."
    assert (
        sessions_get["500"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiErrorDetail"
    )
    assert sessions_get["400"]["description"] == "Structured bad-request validation error."
    assert (
        sessions_get["400"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ApiBadRequestDetail"
    )

    parameter_names = {item["name"] for item in schema["paths"]["/sessions"]["get"]["parameters"]}
    assert {"limit", "offset", "created_after", "created_before", "has_errors"} <= parameter_names
