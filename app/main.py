from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv

from app.runtime import DemoAgentRuntime
from app.replay import build_replay_summary, validate_transcript
from app.schemas import (
    ApiErrorDetail,
    ApiNotFoundDetail,
    ChatRequest,
    ChatResponse,
    KnowledgeSearchResponse,
    KnowledgeStatusResponse,
    ReplayResponse,
)

app = FastAPI(title="AI Context-Aware Agent Helper")
load_dotenv()
runtime = DemoAgentRuntime()

INTERNAL_ERROR_RESPONSE = {
    500: {
        "model": ApiErrorDetail,
        "description": "Structured internal runtime error.",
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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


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

    return StreamingResponse(event_generator(), media_type="text/event-stream")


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
