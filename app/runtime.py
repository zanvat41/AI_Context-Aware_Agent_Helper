from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent import build_demo_chain
from app.llm import get_model_config
from app.knowledge import KnowledgeBase
from app.memory import InMemoryStore
from app.schemas import ChatMessage, MemoryRecord, RuntimeEventType
from app.storage import SQLiteSessionStore
from app.tools import build_lookup_knowledge_tool, build_lookup_memory_tool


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
            for chunk in self.chain.stream(self._build_chain_input(state, message, memory_context)):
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
        output = self.chain.invoke(self._build_chain_input(state, message, memory_context))
        return self._extract_chunk_text(output)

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
