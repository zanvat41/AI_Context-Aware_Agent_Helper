from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
import pytest

from app.knowledge import KnowledgeBase


@pytest.fixture(autouse=True)
def _force_memory_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KNOWLEDGE_STORE_BACKEND", "memory")


def test_search_prefers_section_title_and_phrase_match(tmp_path: Path) -> None:
    (tmp_path / "agent_runtime.md").write_text(
        """# Replay Safety

Replay safety after compaction requires preserving a valid transcript order.

# Other Topic

This section talks about unrelated runtime details.
""",
        encoding="utf-8",
    )
    (tmp_path / "memory_context.md").write_text(
        """# Memory Notes

Memory systems should track recency and relevance.
""",
        encoding="utf-8",
    )

    knowledge_base = KnowledgeBase(base_path=tmp_path)

    results = knowledge_base.search("replay safety after compaction", limit=2)

    assert results
    assert results[0].source == "agent_runtime.md"
    assert results[0].title == "Replay Safety"
    assert "replay safety after compaction" in results[0].content.lower()


def test_search_uses_filename_terms_for_text_sources(tmp_path: Path) -> None:
    (tmp_path / "deployment_notes.txt").write_text(
        "Ports and credentials are intentionally omitted from these notes.",
        encoding="utf-8",
    )

    knowledge_base = KnowledgeBase(base_path=tmp_path)

    results = knowledge_base.search("deployment notes", limit=1)

    assert results
    assert results[0].source == "deployment_notes.txt"
    assert results[0].title == "deployment notes"


def test_blank_queries_return_no_results(tmp_path: Path) -> None:
    (tmp_path / "agent_runtime.md").write_text("# Runtime\n\nReplay safety matters.", encoding="utf-8")

    knowledge_base = KnowledgeBase(base_path=tmp_path)

    assert knowledge_base.search("   ") == []


def test_search_can_use_ollama_embeddings_for_semantic_match(tmp_path: Path, monkeypatch) -> None:
    class FakeEmbeddings:
        def embed_documents(self, texts):
            vectors = []
            for text in texts:
                lowered = text.lower()
                if "car" in lowered:
                    vectors.append([1.0, 0.0])
                elif "database" in lowered:
                    vectors.append([0.0, 1.0])
                else:
                    vectors.append([0.2, 0.2])
            return vectors

        def embed_query(self, text):
            lowered = text.lower()
            if "automobile" in lowered:
                return [1.0, 0.0]
            return [0.0, 1.0]

    monkeypatch.setenv("KNOWLEDGE_EMBEDDINGS_BACKEND", "ollama")
    monkeypatch.setenv("KNOWLEDGE_EMBEDDING_WEIGHT", "5.0")
    monkeypatch.setattr(KnowledgeBase, "_get_embeddings_client", lambda self: FakeEmbeddings())

    (tmp_path / "transport.md").write_text(
        """# Vehicle Handling

Car steering geometry improves high-speed stability.
""",
        encoding="utf-8",
    )
    (tmp_path / "infra.md").write_text(
        """# Data Systems

Database indexing can speed up analytical queries.
""",
        encoding="utf-8",
    )

    knowledge_base = KnowledgeBase(base_path=tmp_path)

    results = knowledge_base.search("automobile cornering", limit=1)

    assert results
    assert results[0].source == "transport.md"


def test_embedding_status_reports_runtime_configuration(tmp_path: Path, monkeypatch) -> None:
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    monkeypatch.setenv("KNOWLEDGE_EMBEDDINGS_BACKEND", "ollama")
    monkeypatch.setenv("KNOWLEDGE_LEXICAL_WEIGHT", "1.25")
    monkeypatch.setenv("KNOWLEDGE_EMBEDDING_WEIGHT", "4.5")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr(KnowledgeBase, "_get_embeddings_client", lambda self: FakeEmbeddings())

    (tmp_path / "doc.md").write_text("# Intro\n\nSimple corpus.", encoding="utf-8")
    knowledge_base = KnowledgeBase(base_path=tmp_path)
    knowledge_base.prepare_vector_index()

    status = knowledge_base.embedding_status()

    assert status["backend"] == "ollama"
    assert status["enabled"] is True
    assert status["active"] is True
    assert status["lexical_weight"] == 1.25
    assert status["semantic_weight"] == 4.5
    assert status["embedded_chunks"] >= 1
    assert status["embedding_model"] == "nomic-embed-text"


def test_chroma_backend_stays_configured_when_unavailable(tmp_path: Path, monkeypatch) -> None:
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    monkeypatch.setenv("KNOWLEDGE_STORE_BACKEND", "chroma")
    monkeypatch.setenv("KNOWLEDGE_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("KNOWLEDGE_CHROMA_COLLECTION", "test_knowledge_chunks")
    monkeypatch.setenv("KNOWLEDGE_EMBEDDINGS_BACKEND", "ollama")
    monkeypatch.setattr(KnowledgeBase, "_get_embeddings_client", lambda self: FakeEmbeddings())
    monkeypatch.setattr(KnowledgeBase, "_get_chroma_vectorstore", lambda self: None)

    (tmp_path / "doc.md").write_text("# Intro\n\nSimple corpus.", encoding="utf-8")
    knowledge_base = KnowledgeBase(base_path=tmp_path)

    status = knowledge_base.embedding_status()

    assert status["storage_backend"] == "chroma"
    assert status["active"] is False
    assert status["chroma_path"] == str(tmp_path / ".chroma")
    assert status["chroma_collection"] == "test_knowledge_chunks"


def test_chroma_backend_can_return_vector_results(tmp_path: Path, monkeypatch) -> None:
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    class FakeVectorStore:
        def get(self, include=None):
            return {"ids": []}

        def delete(self, ids=None):
            return None

        def add_texts(self, texts, metadatas, ids):
            return None

        def similarity_search_by_vector(self, embedding, k):
            return [
                Document(
                    page_content="Car steering geometry improves high-speed stability.",
                    metadata={"chunk_id": "transport.md:1", "source": "transport.md", "title": "Vehicle Handling"},
                )
            ]

    monkeypatch.setenv("KNOWLEDGE_STORE_BACKEND", "chroma")
    monkeypatch.setenv("KNOWLEDGE_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("KNOWLEDGE_CHROMA_COLLECTION", "test_knowledge_chunks")
    monkeypatch.setenv("KNOWLEDGE_EMBEDDINGS_BACKEND", "ollama")
    monkeypatch.setattr(KnowledgeBase, "_get_embeddings_client", lambda self: FakeEmbeddings())
    monkeypatch.setattr(KnowledgeBase, "_get_chroma_vectorstore", lambda self: FakeVectorStore())

    (tmp_path / "transport.md").write_text(
        """# Vehicle Handling

Car steering geometry improves high-speed stability.
""",
        encoding="utf-8",
    )
    knowledge_base = KnowledgeBase(base_path=tmp_path)

    results = knowledge_base.search("automobile cornering", limit=1)

    assert results
    assert results[0].chunk_id == "transport.md:1"
    assert results[0].source == "transport.md"