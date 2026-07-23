from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RuntimeEventType(str, Enum):
    session_created = "session_created"
    user_message = "user_message"
    memory_hit = "memory_hit"
    knowledge_hit = "knowledge_hit"
    tool_start = "tool_start"
    tool_result = "tool_result"
    assistant_delta = "assistant_delta"
    assistant_final = "assistant_final"
    session_compacted = "session_compacted"
    error = "error"


class ChatMessage(BaseModel):
    role: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    events: list[dict[str, Any]]


class ApiErrorDetail(BaseModel):
    type: RuntimeEventType = RuntimeEventType.error
    stage: str
    error_type: str
    message: str
    session_id: str | None = None


class ApiNotFoundDetail(BaseModel):
    type: str = "not_found"
    stage: str
    message: str
    hint: str | None = None
    session_id: str | None = None


class MemoryRecord(BaseModel):
    key: str
    value: str
    score: float = 1.0
    source: str = "session"


class ReplayCheck(BaseModel):
    valid: bool
    issues: list[str] = Field(default_factory=list)


class ReplaySummary(BaseModel):
    message_count: int
    event_count: int
    checksum: str
    has_compaction: bool = False
    has_errors: bool = False
    rehydrated: bool = False


class ReplayResponse(BaseModel):
    session_id: str
    valid: bool
    issues: list[str]
    summary: ReplaySummary
    messages: list[dict[str, Any]]
    events: list[dict[str, Any]]


class KnowledgeChunkResponse(BaseModel):
    chunk_id: str
    source: str
    title: str
    content: str


class KnowledgeSourceDetailResponse(BaseModel):
    source: str
    chunk_count: int
    modified_at: str | None = None


class KnowledgeStatusResponse(BaseModel):
    base_path: str
    chunk_count: int
    source_count: int
    sources: list[str] = Field(default_factory=list)
    titles: list[str] = Field(default_factory=list)
    source_details: list[KnowledgeSourceDetailResponse] = Field(default_factory=list)
    chunks: list[KnowledgeChunkResponse] = Field(default_factory=list)


class KnowledgeSearchResponse(BaseModel):
    query: str
    limit: int
    count: int
    results: list[KnowledgeChunkResponse] = Field(default_factory=list)
