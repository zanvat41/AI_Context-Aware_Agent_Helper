# Agent Runtime Notes

The runtime loop should preserve tool-call and tool-result pairing.
Replay safety requires transcripts to remain valid after compaction.
Streaming events should include user_message, tool_start, tool_result, assistant_delta, and assistant_final.
