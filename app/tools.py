from __future__ import annotations

import json

from langchain_core.tools import tool


def build_lookup_memory_tool(memory_store):
    @tool("lookup_memory")
    def lookup_memory(session_id: str, query: str, limit: int = 3) -> str:
        """Look up relevant session memory for a query."""

        records = memory_store.search(session_id, query, limit=limit)
        return json.dumps([record.model_dump() for record in records], ensure_ascii=False)

    return lookup_memory


def build_lookup_knowledge_tool(knowledge_base):
    @tool("lookup_knowledge")
    def lookup_knowledge(query: str, limit: int = 3) -> str:
        """Look up project knowledge chunks for retrieval-augmented context."""

        chunks = knowledge_base.search(query, limit=limit)
        payload = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "title": chunk.title,
                "content": chunk.content,
            }
            for chunk in chunks
        ]
        return json.dumps(payload, ensure_ascii=False)

    return lookup_knowledge
