from __future__ import annotations

from pathlib import Path

from app.knowledge import KnowledgeBase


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