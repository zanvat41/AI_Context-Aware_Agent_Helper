from __future__ import annotations

import pytest

from app.replay import validate_transcript
from app.runtime import DemoAgentRuntime
from app.schemas import RuntimeEventType


def test_session_can_resume_after_runtime_restart() -> None:
    first_runtime = DemoAgentRuntime()
    state = first_runtime.create_session()
    first_runtime.run_turn(state.session_id, "My favorite color is blue")

    second_runtime = DemoAgentRuntime()
    rehydrated_state = second_runtime.get_session(state.session_id)
    assert rehydrated_state.rehydrated is True

    reply, events = second_runtime.run_turn(
        state.session_id,
        "What do you remember about me?",
    )

    assert "blue" in reply.lower() or "memory context" in reply.lower()
    assert any(event["type"] == "tool_start" for event in events)


def test_session_compaction_emits_event_and_keeps_replay_safe() -> None:
    runtime = DemoAgentRuntime()
    state = runtime.create_session()
    compacted_seen = False

    for idx in range(14):
        _, events = runtime.run_turn(state.session_id, f"remember this demo turn {idx}")
        if any(event["type"] == RuntimeEventType.session_compacted for event in events):
            compacted_seen = True

    assert compacted_seen

    session_state = runtime.get_session(state.session_id)
    assert len(session_state.transcript) <= runtime.max_transcript_messages

    replay_check = validate_transcript(session_state.transcript)
    assert replay_check.valid, replay_check.issues
    assert len(runtime.replay_session(state.session_id)) > len(session_state.transcript)


def test_run_turn_records_error_event_on_model_failure() -> None:
    runtime = DemoAgentRuntime()
    state = runtime.create_session()

    class BrokenInvokeChain:
        def invoke(self, _: dict) -> str:
            raise RuntimeError("invoke failed")

    runtime.chain = BrokenInvokeChain()  # type: ignore[assignment]

    with pytest.raises(RuntimeError):
        runtime.run_turn(state.session_id, "hello")

    events = runtime.replay_events(state.session_id)
    assert any(event.get("type") == RuntimeEventType.error for event in events)
    assert any(event.get("message") == "invoke failed" for event in events)


def test_run_turn_stream_emits_error_event_on_stream_failure() -> None:
    runtime = DemoAgentRuntime()
    state = runtime.create_session()

    class BrokenStreamChain:
        def stream(self, _: dict):
            raise RuntimeError("stream failed")

        def invoke(self, _: dict) -> str:
            raise RuntimeError("invoke fallback failed")

    runtime.chain = BrokenStreamChain()  # type: ignore[assignment]

    stream_events = list(runtime.run_turn_stream(state.session_id, "hello"))
    assert any(event.get("type") == RuntimeEventType.error for event in stream_events)
    assert any(event.get("message") == "stream failed" for event in stream_events)

    persisted = runtime.replay_events(state.session_id)
    assert any(event.get("type") == RuntimeEventType.error for event in persisted)
