from __future__ import annotations

from datetime import datetime, timezone
import json
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from app.runtime import DemoAgentRuntime
from app.replay import build_replay_summary, validate_transcript
from app.schemas import (
    ApiBadRequestDetail,
    ApiErrorDetail,
    ApiNotFoundDetail,
    ChatRequest,
    ChatResponse,
    SessionCleanupResponse,
    DiagnosticsResponse,
    KnowledgeSearchResponse,
    KnowledgeStatusResponse,
    ReplayResponse,
    SessionDeleteResponse,
    SessionExportResponse,
    SessionEventsResponse,
    SessionListResponse,
    SessionMessagesResponse,
    SessionStatsResponse,
)

app = FastAPI(title="AI Context-Aware Agent Helper")
load_dotenv()
runtime = DemoAgentRuntime()

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).resolve().parent / "static"
if static_dir.exists():
    app.mount("/ui", StaticFiles(directory=static_dir, html=True), name="ui")

INTERNAL_ERROR_RESPONSE = {
    500: {
        "model": ApiErrorDetail,
        "description": "Structured internal runtime error.",
    }
}

BAD_REQUEST_RESPONSE = {
    400: {
        "model": ApiBadRequestDetail,
        "description": "Structured bad-request validation error.",
    }
}

SESSION_NOT_FOUND_RESPONSE = {
    404: {
        "model": ApiNotFoundDetail,
        "description": "Structured session-not-found response.",
    }
}

SESSION_ROUTE_RESPONSES = {
    **SESSION_NOT_FOUND_RESPONSE,
    **INTERNAL_ERROR_RESPONSE,
}

SESSION_FILTER_ROUTE_RESPONSES = {
    **BAD_REQUEST_RESPONSE,
    **INTERNAL_ERROR_RESPONSE,
}

SESSION_EXPORT_DOWNLOAD_RESPONSES = {
    200: {
        "description": "Session export file download.",
        "content": {
            "application/json": {
                "schema": {"type": "string", "format": "binary"},
            }
        },
    },
    **SESSION_ROUTE_RESPONSES,
}


def _internal_error(stage: str, exc: Exception, session_id: str | None = None) -> HTTPException:
    detail = ApiErrorDetail(
        stage=stage,
        error_type=type(exc).__name__,
        message=str(exc),
        session_id=session_id,
    )
    return HTTPException(status_code=500, detail=detail.model_dump(exclude_none=True))


def _session_not_found_error(stage: str, session_id: str, hint: str) -> HTTPException:
    detail = ApiNotFoundDetail(
        stage=stage,
        message=f"unknown session_id: {session_id}",
        hint=hint,
        session_id=session_id,
    )
    return HTTPException(status_code=404, detail=detail.model_dump(exclude_none=True))


def _bad_request_error(stage: str, message: str, field: str, value: str) -> HTTPException:
    detail = ApiBadRequestDetail(
        stage=stage,
        message=message,
        field=field,
        value=value,
    )
    return HTTPException(status_code=400, detail=detail.model_dump(exclude_none=True))


def _normalize_datetime_filter(value: str, field: str, stage: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise _bad_request_error(stage, "datetime filter cannot be empty", field, value)

    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError:
        raise _bad_request_error(
            stage,
            "invalid datetime format; use ISO-8601 or YYYY-MM-DD HH:MM:SS",
            field,
            value,
        )

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/diagnostics", response_model=DiagnosticsResponse, responses=INTERNAL_ERROR_RESPONSE)
def diagnostics() -> DiagnosticsResponse:
    try:
        payload = runtime.get_diagnostics()
    except Exception as exc:
        raise _internal_error("diagnostics", exc) from exc

    return DiagnosticsResponse(**payload)


@app.get("/config", responses=INTERNAL_ERROR_RESPONSE)
def config() -> dict[str, str]:
    try:
        return runtime.get_runtime_config()
    except Exception as exc:
        raise _internal_error("config", exc) from exc


@app.get("/knowledge", response_model=KnowledgeStatusResponse, responses=INTERNAL_ERROR_RESPONSE)
def knowledge() -> KnowledgeStatusResponse:
    try:
        payload = runtime.get_knowledge_status()
    except Exception as exc:
        raise _internal_error("knowledge", exc) from exc
    return KnowledgeStatusResponse(**payload)


@app.post("/knowledge/refresh", response_model=KnowledgeStatusResponse, responses=INTERNAL_ERROR_RESPONSE)
def refresh_knowledge() -> KnowledgeStatusResponse:
    try:
        payload = runtime.refresh_knowledge()
    except Exception as exc:
        raise _internal_error("knowledge_refresh", exc) from exc
    return KnowledgeStatusResponse(**payload)


@app.get("/knowledge/search", response_model=KnowledgeSearchResponse, responses=INTERNAL_ERROR_RESPONSE)
def search_knowledge(q: str, limit: int = 3) -> KnowledgeSearchResponse:
    try:
        payload = runtime.search_knowledge(q, limit=limit)
    except Exception as exc:
        raise _internal_error("knowledge_search", exc) from exc
    return KnowledgeSearchResponse(**payload)


@app.post("/sessions", responses=INTERNAL_ERROR_RESPONSE)
def create_session() -> dict[str, str]:
    try:
        state = runtime.create_session()
        return {"session_id": state.session_id}
    except Exception as exc:
        raise _internal_error("create_session", exc) from exc


@app.get("/sessions", response_model=SessionListResponse, responses=SESSION_FILTER_ROUTE_RESPONSES)
def list_sessions(
    limit: int = 20,
    offset: int = 0,
    created_after: str | None = None,
    created_before: str | None = None,
    has_errors: bool | None = None,
) -> SessionListResponse:
    if created_after is not None:
        created_after = _normalize_datetime_filter(created_after, "created_after", "list_sessions")
    if created_before is not None:
        created_before = _normalize_datetime_filter(created_before, "created_before", "list_sessions")

    try:
        payload = runtime.list_sessions(
            limit=limit,
            offset=offset,
            created_after=created_after,
            created_before=created_before,
            has_errors=has_errors,
        )
    except Exception as exc:
        raise _internal_error("list_sessions", exc) from exc
    return SessionListResponse(**payload)


@app.get("/sessions/stats", response_model=SessionStatsResponse, responses=INTERNAL_ERROR_RESPONSE)
def session_stats() -> SessionStatsResponse:
    try:
        payload = runtime.get_session_stats()
    except Exception as exc:
        raise _internal_error("session_stats", exc) from exc

    return SessionStatsResponse(**payload)


@app.delete("/sessions/{session_id}", response_model=SessionDeleteResponse, responses=SESSION_ROUTE_RESPONSES)
def delete_session(session_id: str) -> SessionDeleteResponse:
    try:
        deleted = runtime.delete_session(session_id)
    except Exception as exc:
        raise _internal_error("delete_session", exc, session_id=session_id) from exc

    if not deleted:
        raise _session_not_found_error(
            "delete_session",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )

    return SessionDeleteResponse(session_id=session_id, deleted=True)


@app.post("/sessions/cleanup", response_model=SessionCleanupResponse, responses=SESSION_FILTER_ROUTE_RESPONSES)
def cleanup_sessions(
    dry_run: bool = True,
    max_delete: int = 100,
    created_before: str | None = None,
    has_errors: bool | None = None,
) -> SessionCleanupResponse:
    if created_before is not None:
        created_before = _normalize_datetime_filter(created_before, "created_before", "cleanup_sessions")

    try:
        payload = runtime.cleanup_sessions(
            dry_run=dry_run,
            max_delete=max_delete,
            created_before=created_before,
            has_errors=has_errors,
        )
    except Exception as exc:
        raise _internal_error("cleanup_sessions", exc) from exc

    return SessionCleanupResponse(**payload)


@app.post("/chat", response_model=ChatResponse, responses=SESSION_ROUTE_RESPONSES)
def chat(request: ChatRequest) -> ChatResponse:
    if request.session_id is None:
        state = runtime.create_session()
    else:
        try:
            state = runtime.get_session(request.session_id)
        except KeyError:
            raise _session_not_found_error(
                "chat",
                request.session_id,
                "Use POST /sessions first, or omit session_id in POST /chat to auto-create a session.",
            )

    try:
        reply, events = runtime.run_turn(state.session_id, request.message)
    except Exception as exc:
        raise _internal_error("chat", exc, session_id=state.session_id) from exc

    return ChatResponse(session_id=state.session_id, reply=reply, events=events)


@app.post("/chat/stream", responses=SESSION_ROUTE_RESPONSES)
def chat_stream(request: ChatRequest) -> StreamingResponse:
    if request.session_id is None:
        try:
            state = runtime.create_session()
        except Exception as exc:
            raise _internal_error("chat_stream", exc) from exc
    else:
        try:
            state = runtime.get_session(request.session_id)
        except KeyError:
            raise _session_not_found_error(
                "chat_stream",
                request.session_id,
                "Use POST /sessions first, or omit session_id in POST /chat/stream to auto-create a session.",
            )
        except Exception as exc:
            raise _internal_error("chat_stream", exc, session_id=request.session_id) from exc

    def event_generator():
        yield f"data: {json.dumps({'type': 'session', 'session_id': state.session_id})}\n\n"
        for event in runtime.run_turn_stream(state.session_id, request.message):
            serializable = dict(event)
            if hasattr(serializable.get("type"), "value"):
                serializable["type"] = serializable["type"].value
            yield f"data: {json.dumps(serializable)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/sessions/{session_id}/replay", response_model=ReplayResponse, responses=SESSION_ROUTE_RESPONSES)
def replay(session_id: str) -> ReplayResponse:
    try:
        state = runtime.get_session(session_id)
        messages = runtime.replay_session(session_id)
        events = runtime.replay_events(session_id)
    except KeyError:
        raise _session_not_found_error(
            "replay",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )
    except Exception as exc:
        raise _internal_error("replay", exc, session_id=session_id) from exc

    replay_check = validate_transcript(messages)
    summary = build_replay_summary(messages, events, rehydrated=state.rehydrated)
    return ReplayResponse(
        session_id=session_id,
        valid=replay_check.valid,
        issues=replay_check.issues,
        summary=summary,
        messages=[message.model_dump() for message in messages],
        events=events,
    )


@app.get("/sessions/{session_id}/messages", response_model=SessionMessagesResponse, responses=SESSION_ROUTE_RESPONSES)
def session_messages(session_id: str, limit: int = 50, offset: int = 0) -> SessionMessagesResponse:
    try:
        runtime.get_session(session_id)
        payload = runtime.list_session_messages(session_id, limit=limit, offset=offset)
    except KeyError:
        raise _session_not_found_error(
            "session_messages",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )
    except Exception as exc:
        raise _internal_error("session_messages", exc, session_id=session_id) from exc

    return SessionMessagesResponse(**payload)


@app.get("/sessions/{session_id}/events", response_model=SessionEventsResponse, responses=SESSION_ROUTE_RESPONSES)
def session_events(session_id: str, limit: int = 50, offset: int = 0) -> SessionEventsResponse:
    try:
        runtime.get_session(session_id)
        payload = runtime.list_session_events(session_id, limit=limit, offset=offset)
    except KeyError:
        raise _session_not_found_error(
            "session_events",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )
    except Exception as exc:
        raise _internal_error("session_events", exc, session_id=session_id) from exc

    return SessionEventsResponse(**payload)


@app.get("/sessions/{session_id}/export", response_model=SessionExportResponse, responses=SESSION_ROUTE_RESPONSES)
def session_export(session_id: str) -> SessionExportResponse:
    try:
        payload = runtime.export_session(session_id)
    except KeyError:
        raise _session_not_found_error(
            "session_export",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )
    except Exception as exc:
        raise _internal_error("session_export", exc, session_id=session_id) from exc

    return SessionExportResponse(**payload)


@app.get("/sessions/{session_id}/export/download", responses=SESSION_EXPORT_DOWNLOAD_RESPONSES)
def session_export_download(session_id: str, pretty: bool = False) -> StreamingResponse:
    try:
        payload = runtime.export_session(session_id)
    except KeyError:
        raise _session_not_found_error(
            "session_export_download",
            session_id,
            "Use POST /sessions first and pass an existing session_id.",
        )
    except Exception as exc:
        raise _internal_error("session_export_download", exc, session_id=session_id) from exc

    filename = f"session-{session_id}-export.json"
    export_json = json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None)
    export_bytes = BytesIO(export_json.encode("utf-8"))
    return StreamingResponse(
        export_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=\"{filename}\""},
    )
