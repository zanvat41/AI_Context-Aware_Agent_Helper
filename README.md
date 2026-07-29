# AI Context-Aware Agent Helper

A FastAPI-based context-aware chat agent demo with:
- Session memory and transcript replay
- Knowledge retrieval (lexical + optional hybrid semantic)
- Streaming chat responses over SSE
- Optional LangSmith tracing for observability
- Built-in web UI served at `/ui`

## Features

- Chat endpoints with session lifecycle support
- Replay/export endpoints for debugging and auditing
- Knowledge corpus loading, refresh, and search APIs
- Retrieval diagnostics (backend, embedding, and index status)
- LangSmith metadata-enriched traces for chat turns

## Technical Capabilities

This project is built to showcase production-style agent runtime capabilities.

- Runtime loop and orchestration:
  - Turn lifecycle from user input to model output, tool invocation, transcript persistence, and replayability.
  - Stream and non-stream paths share a common runtime flow to keep behavior consistent.

- Streaming and event model:
  - SSE endpoint emits session, delta, final, tool, and error events.
  - Anti-buffering headers and robust SSE parsing improve long-response behavior.

- Context and memory management:
  - Prompt assembly merges system prompt, history, memory hits, and knowledge hits.
  - Transcript compaction preserves system instruction and recent tail to control context size.
  - Session rehydration rebuilds minimal searchable memory from persisted user turns.

- RAG and retrieval:
  - Markdown/text corpus is chunked, scored lexically, and optionally enhanced semantically.
  - Chroma-backed vector retrieval is supported with fallback to in-memory retrieval when unavailable.
  - Retrieval diagnostics expose backend mode, embedding status, and effective weighting.

- Provider abstraction and reliability:
  - Provider selection supports demo, DeepSeek, and Ollama through a unified chain interface.
  - Retry and fallback behavior exists in embedding and retrieval paths.
  - Structured API errors and typed responses simplify frontend and integration handling.

- Observability and quality gates:
  - LangSmith trace metadata includes stage/session/model tags for debugging and comparison.
  - Test suite covers API contracts, retrieval behavior, replay semantics, and runtime failure modes.

## End-to-End Turn Flow

1. Receive user turn via `POST /chat` or `POST /chat/stream`.
2. Resolve or create session state.
3. Retrieve memory hits and knowledge hits.
4. Optionally invoke runtime tools (`lookup_memory`, `lookup_knowledge`) based on trigger intent.
5. Build model input from system prompt + memory/knowledge context + history + user input.
6. Generate response (streaming deltas or full response).
7. Persist assistant turn and runtime events.
8. Expose replay/export artifacts for validation and debugging.

## Project Structure

- `app/main.py`: FastAPI app and routes
- `app/runtime.py`: Core runtime loop, context assembly, streaming
- `app/agent.py`: Prompt + model chain composition
- `app/llm.py`: Provider/model selection (demo, DeepSeek, Ollama)
- `app/knowledge.py`: Knowledge loading, ranking, optional Chroma retrieval
- `app/static/`: Built-in frontend (HTML/CSS/JS)
- `tests/`: API/runtime/retrieval/OpenAPI tests

## Requirements

- Python 3.10+
- Recommended: virtual environment (`.venv`)

## Quick Start

1. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

2. Configure environment:

```powershell
Copy-Item .env.example .env
```

3. Start the API server:

```powershell
python -m uvicorn app.main:app --reload
```

4. Open:
- API docs: `http://127.0.0.1:8000/docs`
- Built-in UI: `http://127.0.0.1:8000/ui`

## Environment Variables

Key settings in `.env.example`:

- Model provider:
  - `MODEL_PROVIDER=demo|deepseek|ollama`
  - `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `DEEPSEEK_BASE_URL`
  - `OLLAMA_MODEL`, `OLLAMA_BASE_URL`

- Retrieval:
  - `KNOWLEDGE_STORE_BACKEND=memory|chroma`
  - `KNOWLEDGE_EMBEDDINGS_BACKEND=` (or `ollama` / `ollama_http`)
  - `KNOWLEDGE_LEXICAL_WEIGHT`, `KNOWLEDGE_EMBEDDING_WEIGHT`
  - `KNOWLEDGE_CHROMA_PATH`, `KNOWLEDGE_CHROMA_COLLECTION`

- Frontend CORS:
  - `CORS_ALLOW_ORIGINS=...`

- LangSmith:
  - `LANGSMITH_TRACING=true|false`
  - `LANGSMITH_PROJECT=...`
  - `LANGSMITH_API_KEY=...`
  - Optional: `LANGSMITH_ENDPOINT=...`

## API Endpoints

- Health and diagnostics:
  - `GET /health`
  - `GET /diagnostics`
  - `GET /config`

- Knowledge:
  - `GET /knowledge`
  - `POST /knowledge/refresh`
  - `GET /knowledge/search?q=...&limit=...`

- Sessions:
  - `POST /sessions`
  - `GET /sessions`
  - `GET /sessions/stats`
  - `DELETE /sessions/{session_id}`
  - `POST /sessions/cleanup`

- Chat:
  - `POST /chat`
  - `POST /chat/stream` (SSE)

- Replay/export:
  - `GET /sessions/{session_id}/replay`
  - `GET /sessions/{session_id}/messages`
  - `GET /sessions/{session_id}/events`
  - `GET /sessions/{session_id}/export`
  - `GET /sessions/{session_id}/export/download`

## Running Tests

```powershell
python -m pytest -q
```

## Notes

- `.chroma/` is ignored because it contains local runtime index artifacts.
- Keep `.env` private and never commit real API keys.
