from __future__ import annotations

import hashlib
import json

from app.schemas import ChatMessage, ReplayCheck, ReplaySummary, RuntimeEventType


def validate_transcript(messages: list[ChatMessage]) -> ReplayCheck:
    issues: list[str] = []

    if not messages:
        issues.append("transcript is empty")
        return ReplayCheck(valid=False, issues=issues)

    if messages[0].role != "system":
        issues.append("transcript should start with a system message")

    last_role = None
    for message in messages:
        if message.role not in {"system", "user", "assistant", "tool"}:
            issues.append(f"unknown role: {message.role}")
        if last_role == "assistant" and message.role == "assistant":
            issues.append("duplicate assistant messages in sequence")
        last_role = message.role

    return ReplayCheck(valid=not issues, issues=issues)


def compute_replay_checksum(messages: list[ChatMessage], events: list[dict]) -> str:
    payload = {
        "messages": [message.model_dump() for message in messages],
        "events": events,
    }
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_replay_summary(
    messages: list[ChatMessage],
    events: list[dict],
    *,
    rehydrated: bool,
) -> ReplaySummary:
    event_types = {str(event.get("type")) for event in events}
    return ReplaySummary(
        message_count=len(messages),
        event_count=len(events),
        checksum=compute_replay_checksum(messages, events),
        has_compaction=(
            RuntimeEventType.session_compacted.value in event_types
            or str(RuntimeEventType.session_compacted) in event_types
        ),
        has_errors=(
            RuntimeEventType.error.value in event_types
            or str(RuntimeEventType.error) in event_types
        ),
        rehydrated=rehydrated,
    )
