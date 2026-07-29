from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent import build_demo_chain
from app.llm import get_model_config
from app.knowledge import KnowledgeBase
from app.memory import InMemoryStore
from app.replay import build_replay_summary, validate_transcript
from app.schemas import ChatMessage, MemoryRecord, RuntimeEventType
from app.storage import SQLiteSessionStore
from app.tools import build_lookup_knowledge_tool, build_lookup_memory_tool

logger = logging.getLogger(__name__)


@dataclass
class SessionState:
    session_id: str
    transcript: list[ChatMessage] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    rehydrated: bool = False


class DemoAgentRuntime:
    def __init__(self) -> None:
        self.sessions: dict[str, SessionState] = {}
        self.max_transcript_messages = 16
        self.memory_store = InMemoryStore()
        self.knowledge_base = KnowledgeBase()
        self.session_store = SQLiteSessionStore()
        self.model_mode, self.chain = build_demo_chain()
        self.lookup_memory_tool = build_lookup_memory_tool(self.memory_store)
        self.lookup_knowledge_tool = build_lookup_knowledge_tool(self.knowledge_base)
        self.langsmith_enabled = os.getenv("LANGSMITH_TRACING", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.langsmith_project = os.getenv("LANGSMITH_PROJECT", "ai-context-aware-agent-helper").strip()
        self._log_retrieval_status()

    def _log_retrieval_status(self) -> None:
        status = self.knowledge_base.embedding_status()
        logger.info(
            "retrieval startup status backend=%s enabled=%s active=%s embedded_chunks=%s lexical_weight=%.3f semantic_weight=%.3f model=%s",
            status["backend"],
            status["enabled"],
            status["active"],
            status["embedded_chunks"],
            status["lexical_weight"],
            status["semantic_weight"],
            status["embedding_model"] or "n/a",
        )

    def create_session(self) -> SessionState:
        session_id = str(uuid4())
        state = SessionState(session_id=session_id)
        state.transcript.append(
            ChatMessage(role="system", content="You are a context-aware demo agent.")
        )
        state.events.append({"type": RuntimeEventType.session_created, "session_id": session_id})
        self.session_store.create_session(session_id)
        self.session_store.add_message(session_id, state.transcript[0])
        self.session_store.add_event(session_id, state.events[0])
        self.sessions[session_id] = state
        return state

    def get_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            return self._rehydrate_session(session_id)
        return self.sessions[session_id]

    def _rehydrate_session(self, session_id: str) -> SessionState:
        transcript = self.session_store.list_messages(session_id)
        if not transcript:
            raise KeyError(f"unknown session_id: {session_id}")

        events = self.session_store.list_events(session_id)
        state = SessionState(
            session_id=session_id,
            transcript=transcript,
            events=events,
            rehydrated=True,
        )

        # Rebuild minimal searchable memory from persisted user turns.
        for message in transcript:
            if message.role == "user":
                self.memory_store.add(
                    session_id,
                    MemoryRecord(key="last_user_message", value=message.content, score=1.0),
                )

        self.sessions[session_id] = state
        return state

    def run_turn(self, session_id: str, message: str) -> tuple[str, list[dict]]:
        state = self.get_session(session_id)
        turn_events: list[dict] = []
        try:
            turn_events, memory_context = self._prepare_turn(state, session_id, message)
            reply = self._invoke_reply(state, message, memory_context)
            all_events = self._finalize_turn(state, session_id, message, reply, turn_events)
            return reply, all_events
        except Exception as exc:
            self._record_error_event(state, session_id, turn_events, exc, stage="run_turn")
            raise

    def _compact_session_if_needed(self, state: SessionState) -> dict | None:
        if len(state.transcript) <= self.max_transcript_messages:
            return None

        system_message = state.transcript[0]
        tail_count = max(self.max_transcript_messages - 1, 0)
        kept_tail = state.transcript[-tail_count:] if tail_count else []
        removed_messages = len(state.transcript) - 1 - len(kept_tail)
        state.transcript = [system_message, *kept_tail]

        return {
            "type": RuntimeEventType.session_compacted,
            "removed_messages": removed_messages,
            "kept_messages": len(state.transcript),
        }

    def run_turn_stream(self, session_id: str, message: str):
        state = self.get_session(session_id)
        turn_events: list[dict] = []
        try:
            turn_events, memory_context = self._prepare_turn(state, session_id, message)

            for event in turn_events:
                yield event

            reply_parts: list[str] = []
            for chunk in self._chain_stream(
                self._build_chain_input(state, message, memory_context),
                self._build_chain_config(
                    session_id=session_id,
                    stage="chat_stream",
                    message=message,
                ),
            ):
                text_chunk = self._extract_chunk_text(chunk)
                if not text_chunk:
                    continue
                reply_parts.append(text_chunk)
                yield {"type": RuntimeEventType.assistant_delta, "content": text_chunk}

            reply = "".join(reply_parts)
            if not reply:
                reply = self._invoke_reply(state, message, memory_context)
                for chunk in self._chunk_text(reply, chunk_size=32):
                    yield {"type": RuntimeEventType.assistant_delta, "content": chunk}

            pre_len = len(turn_events)
            all_events = self._finalize_turn(state, session_id, message, reply, turn_events)
            for event in all_events[pre_len:]:
                yield event
        except Exception as exc:
            yield self._record_error_event(
                state,
                session_id,
                turn_events,
                exc,
                stage="run_turn_stream",
            )

    def _prepare_turn(self, state: SessionState, session_id: str, message: str) -> tuple[list[dict], str]:
        turn_events: list[dict] = []
        user_message = ChatMessage(role="user", content=message)
        state.transcript.append(user_message)
        turn_events.append({"type": RuntimeEventType.user_message, "content": message})
        self.session_store.add_message(session_id, user_message)

        memory_hits = self.memory_store.search(session_id, message)
        for hit in memory_hits:
            turn_events.append(
                {
                    "type": RuntimeEventType.memory_hit,
                    "key": hit.key,
                    "value": hit.value,
                    "score": hit.score,
                }
            )

        memory_context = "\n".join(f"- {hit.key}: {hit.value}" for hit in memory_hits) if memory_hits else "none"

        knowledge_hits = self.knowledge_base.search(message, limit=2)
        for hit in knowledge_hits:
            turn_events.append(
                {
                    "type": RuntimeEventType.knowledge_hit,
                    "chunk_id": hit.chunk_id,
                    "source": hit.source,
                    "title": hit.title,
                }
            )

        knowledge_context = "\n".join(
            f"[source: {hit.source} | title: {hit.title}] {hit.content}" for hit in knowledge_hits
        )
        if knowledge_context:
            if memory_context != "none":
                memory_context = f"{memory_context}\n{knowledge_context}"
            else:
                memory_context = knowledge_context

        if self._should_use_tool(message):
            turn_events.append(
                {
                    "type": RuntimeEventType.tool_start,
                    "tool": "lookup_memory",
                    "query": message,
                }
            )
            tool_result = self.lookup_memory_tool.invoke(
                {"session_id": session_id, "query": message, "limit": 3}
            )
            turn_events.append(
                {
                    "type": RuntimeEventType.tool_result,
                    "tool": "lookup_memory",
                    "result": tool_result,
                }
            )

            turn_events.append(
                {
                    "type": RuntimeEventType.tool_start,
                    "tool": "lookup_knowledge",
                    "query": message,
                }
            )
            knowledge_result = self.lookup_knowledge_tool.invoke({"query": message, "limit": 3})
            turn_events.append(
                {
                    "type": RuntimeEventType.tool_result,
                    "tool": "lookup_knowledge",
                    "result": knowledge_result,
                }
            )
            memory_context = (
                f"session_memory={tool_result}\nknowledge={knowledge_result}"
                if knowledge_result
                else tool_result
            )

        return turn_events, memory_context

    def _build_chain_input(self, state: SessionState, message: str, memory_context: str) -> dict:
        return {
            "system_prompt": "You are a context-aware demo agent.",
            "memory_context": memory_context,
            "history": self._history_messages(state.transcript),
            "input": message,
        }

    def _invoke_reply(self, state: SessionState, message: str, memory_context: str) -> str:
        output = self._chain_invoke(
            self._build_chain_input(state, message, memory_context),
            self._build_chain_config(session_id=state.session_id, stage="chat_invoke", message=message),
        )
        return self._extract_chunk_text(output)

    def _build_chain_config(self, session_id: str, stage: str, message: str) -> dict:
        return {
            "run_name": "chat_turn",
            "tags": ["api", "chat", self.model_mode],
            "metadata": {
                "session_id": session_id,
                "stage": stage,
                "provider_mode": self.model_mode,
                "message_chars": len(message),
                "langsmith_project": self.langsmith_project,
            },
        }

    def _chain_invoke(self, chain_input: dict, chain_config: dict) -> object:
        try:
            return self.chain.invoke(chain_input, config=chain_config)
        except TypeError as exc:
            # Keep compatibility with simple test doubles that only accept positional input.
            if "unexpected keyword argument 'config'" not in str(exc):
                raise
            return self.chain.invoke(chain_input)

    def _chain_stream(self, chain_input: dict, chain_config: dict):
        try:
            return self.chain.stream(chain_input, config=chain_config)
        except TypeError as exc:
            # Keep compatibility with simple test doubles that only accept positional input.
            if "unexpected keyword argument 'config'" not in str(exc):
                raise
            return self.chain.stream(chain_input)

    def _finalize_turn(
        self,
        state: SessionState,
        session_id: str,
        message: str,
        reply: str,
        turn_events: list[dict],
    ) -> list[dict]:
        turn_events.append({"type": "model_mode", "mode": self.model_mode})
        assistant_message = ChatMessage(role="assistant", content=reply)
        state.transcript.append(assistant_message)
        turn_events.append({"type": RuntimeEventType.assistant_final, "content": reply})
        self.session_store.add_message(session_id, assistant_message)

        compacted_event = self._compact_session_if_needed(state)
        if compacted_event:
            turn_events.append(compacted_event)

        self.memory_store.add(
            session_id,
            MemoryRecord(key="last_user_message", value=message, score=1.0),
        )
        for event in turn_events:
            self.session_store.add_event(session_id, event)
        state.events.extend(turn_events)
        return turn_events

    def _extract_chunk_text(self, chunk: object) -> str:
        if isinstance(chunk, str):
            return chunk

        if isinstance(chunk, dict):
            content = chunk.get("content")
            return content if isinstance(content, str) else ""

        content = getattr(chunk, "content", None)
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            pieces: list[str] = []
            for item in content:
                if isinstance(item, str):
                    pieces.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        pieces.append(text)
            return "".join(pieces)

        return ""

    def _record_error_event(
        self,
        state: SessionState,
        session_id: str,
        turn_events: list[dict],
        exc: Exception,
        stage: str,
    ) -> dict:
        event = {
            "type": RuntimeEventType.error,
            "stage": stage,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        turn_events.append(event)
        self.session_store.add_event(session_id, event)
        state.events.append(event)
        return event

    def _history_messages(self, transcript: list[ChatMessage]) -> list[BaseMessage]:
        history = transcript[1:-1]
        messages: list[BaseMessage] = []
        for message in history:
            if message.role == "user":
                messages.append(HumanMessage(content=message.content))
            elif message.role == "assistant":
                messages.append(AIMessage(content=message.content))
            elif message.role == "system":
                messages.append(SystemMessage(content=message.content))
        return messages

    def _should_use_tool(self, message: str) -> bool:
        lowered = message.lower()
        return any(trigger in lowered for trigger in ("remember", "recall", "memory", "what do you know"))

    def replay_session(self, session_id: str) -> list[ChatMessage]:
        messages = self.session_store.list_messages(session_id)
        if not messages:
            raise KeyError(f"unknown session_id: {session_id}")
        return messages

    def replay_events(self, session_id: str) -> list[dict]:
        return self.session_store.list_events(session_id)

    def _chunk_text(self, text: str, chunk_size: int = 32) -> list[str]:
        if not text:
            return []
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    def get_runtime_config(self) -> dict[str, str]:
        config = get_model_config()
        config["mode"] = self.model_mode
        return config

    def get_knowledge_status(self, limit: int = 5) -> dict[str, object]:
        summary = self.knowledge_base.summary()
        summary["chunks"] = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "title": chunk.title,
                "content": chunk.content,
            }
            for chunk in self.knowledge_base.chunks[:limit]
        ]
        return summary

    def refresh_knowledge(self, limit: int = 5) -> dict[str, object]:
        self.knowledge_base.refresh()
        self.knowledge_base.prepare_vector_index()
        return self.get_knowledge_status(limit=limit)

    def search_knowledge(self, query: str, limit: int = 3) -> dict[str, object]:
        normalized_limit = max(1, min(limit, 20))
        hits = self.knowledge_base.search(query, limit=normalized_limit)
        return {
            "query": query,
            "limit": normalized_limit,
            "count": len(hits),
            "results": [
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "content": chunk.content,
                }
                for chunk in hits
            ],
        }

    def list_sessions(
        self,
        limit: int = 20,
        offset: int = 0,
        *,
        created_after: str | None = None,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> dict[str, object]:
        normalized_limit = max(1, min(limit, 100))
        normalized_offset = max(0, offset)
        sessions = self.session_store.list_sessions(
            normalized_limit,
            normalized_offset,
            created_after=created_after,
            created_before=created_before,
            has_errors=has_errors,
        )
        total = self.session_store.count_sessions(
            created_after=created_after,
            created_before=created_before,
            has_errors=has_errors,
        )
        return {
            "limit": normalized_limit,
            "offset": normalized_offset,
            "count": len(sessions),
            "total": total,
            "created_after": created_after,
            "created_before": created_before,
            "has_errors": has_errors,
            "sessions": sessions,
        }

    def delete_session(self, session_id: str) -> bool:
        deleted = self.session_store.delete_session(session_id)
        if not deleted:
            return False

        self.sessions.pop(session_id, None)
        self.memory_store.records.pop(session_id, None)
        return True

    def list_session_messages(self, session_id: str, limit: int = 50, offset: int = 0) -> dict[str, object]:
        normalized_limit = max(1, min(limit, 200))
        normalized_offset = max(0, offset)
        messages = self.session_store.list_messages_paginated(session_id, normalized_limit, normalized_offset)
        total = self.session_store.count_messages(session_id)
        return {
            "session_id": session_id,
            "limit": normalized_limit,
            "offset": normalized_offset,
            "count": len(messages),
            "total": total,
            "messages": [message.model_dump() for message in messages],
        }

    def list_session_events(self, session_id: str, limit: int = 50, offset: int = 0) -> dict[str, object]:
        normalized_limit = max(1, min(limit, 200))
        normalized_offset = max(0, offset)
        events = self.session_store.list_events_paginated(session_id, normalized_limit, normalized_offset)
        total = self.session_store.count_events(session_id)
        return {
            "session_id": session_id,
            "limit": normalized_limit,
            "offset": normalized_offset,
            "count": len(events),
            "total": total,
            "events": events,
        }

    def export_session(self, session_id: str) -> dict[str, object]:
        state = self.get_session(session_id)
        messages = self.replay_session(session_id)
        events = self.replay_events(session_id)
        replay_check = validate_transcript(messages)
        summary = build_replay_summary(messages, events, rehydrated=state.rehydrated)
        return {
            "session_id": session_id,
            "valid": replay_check.valid,
            "issues": replay_check.issues,
            "summary": summary.model_dump(),
            "messages": [message.model_dump() for message in messages],
            "events": events,
        }

    def get_session_stats(self) -> dict[str, int]:
        total_sessions = self.session_store.count_sessions()
        sessions_with_errors = self.session_store.count_sessions_with_errors()
        total_messages = self.session_store.count_all_messages()
        total_events = self.session_store.count_all_events()
        sessions_without_errors = max(total_sessions - sessions_with_errors, 0)
        return {
            "total_sessions": total_sessions,
            "sessions_with_errors": sessions_with_errors,
            "sessions_without_errors": sessions_without_errors,
            "total_messages": total_messages,
            "total_events": total_events,
        }

    def get_diagnostics(self) -> dict[str, object]:
        total_sessions = self.session_store.count_sessions()
        total_messages = self.session_store.count_all_messages()
        total_events = self.session_store.count_all_events()
        knowledge_summary = self.knowledge_base.summary()
        retrieval_status = self.knowledge_base.embedding_status()

        return {
            "status": "ok",
            "runtime": {
                "active_sessions": len(self.sessions),
                "max_transcript_messages": self.max_transcript_messages,
                "model_mode": self.model_mode,
            },
            "database": {
                "db_path": str(self.session_store.db_path),
                "file_exists": self.session_store.db_path.exists(),
                "total_sessions": total_sessions,
                "total_messages": total_messages,
                "total_events": total_events,
            },
            "knowledge": {
                "base_path": str(knowledge_summary["base_path"]),
                "chunk_count": int(knowledge_summary["chunk_count"]),
                "source_count": int(knowledge_summary["source_count"]),
            },
            "retrieval": {
                "storage_backend": str(retrieval_status["storage_backend"]),
                "backend": str(retrieval_status["backend"]),
                "enabled": bool(retrieval_status["enabled"]),
                "active": bool(retrieval_status["active"]),
                "lexical_weight": float(retrieval_status["lexical_weight"]),
                "semantic_weight": float(retrieval_status["semantic_weight"]),
                "embedded_chunks": int(retrieval_status["embedded_chunks"]),
                "embedding_model": retrieval_status["embedding_model"],
                "base_url": retrieval_status["base_url"],
                "chroma_path": retrieval_status["chroma_path"],
                "chroma_collection": retrieval_status["chroma_collection"],
            },
            "langsmith": {
                "enabled": self.langsmith_enabled,
                "project": self.langsmith_project,
            },
        }

    def cleanup_sessions(
        self,
        *,
        dry_run: bool = True,
        max_delete: int = 100,
        created_before: str | None = None,
        has_errors: bool | None = None,
    ) -> dict[str, object]:
        normalized_max_delete = max(1, min(max_delete, 500))
        candidate_ids = self.session_store.list_session_ids_for_cleanup(
            limit=normalized_max_delete,
            created_before=created_before,
            has_errors=has_errors,
        )

        deleted_count = 0
        if not dry_run and candidate_ids:
            deleted_count = self.session_store.delete_sessions(candidate_ids)
            for session_id in candidate_ids:
                self.sessions.pop(session_id, None)
                self.memory_store.records.pop(session_id, None)

        return {
            "dry_run": dry_run,
            "max_delete": normalized_max_delete,
            "created_before": created_before,
            "has_errors": has_errors,
            "matched_count": len(candidate_ids),
            "deleted_count": deleted_count,
            "deleted_session_ids": candidate_ids,
        }
