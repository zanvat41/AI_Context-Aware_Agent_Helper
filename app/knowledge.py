from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source: str
    title: str
    content: str
    tokens: frozenset[str] = field(default_factory=frozenset)


class KnowledgeBase:
    def __init__(self, base_path: str | Path = "data/knowledge") -> None:
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.chunks: list[KnowledgeChunk] = []
        self.refresh()

    def refresh(self) -> None:
        self.chunks = []
        files = sorted(self.base_path.glob("*.md")) + sorted(self.base_path.glob("*.txt"))
        for file_path in files:
            raw = file_path.read_text(encoding="utf-8")
            for idx, piece in enumerate(self._chunk_document(file_path, raw)):
                self.chunks.append(
                    KnowledgeChunk(
                        chunk_id=f"{file_path.name}:{idx + 1}",
                        source=file_path.name,
                        title=piece["title"],
                        content=piece["content"],
                        tokens=frozenset(self._tokenize(f"{piece['title']} {piece['content']}")),
                    )
                )

    def search(self, query: str, limit: int = 3) -> list[KnowledgeChunk]:
        if not self.chunks:
            return []

        normalized_query = self._normalize_text(query)
        ordered_terms = self._tokenize_in_order(normalized_query)
        terms = set(ordered_terms)
        if not terms:
            return []

        phrases = self._build_query_phrases(ordered_terms)

        scored: list[tuple[float, KnowledgeChunk]] = []
        for chunk in self.chunks:
            title_text = self._normalize_text(chunk.title)
            content_text = self._normalize_text(chunk.content)
            source_text = self._normalize_text(chunk.source)
            title_terms = self._tokenize(title_text)
            source_terms = self._tokenize(source_text)

            token_overlap = len(terms & chunk.tokens)
            title_overlap = len(terms & title_terms)
            source_overlap = len(terms & source_terms)
            phrase_overlap = sum(1 for phrase in phrases if phrase in content_text or phrase in title_text)
            exact_query_match = 1 if normalized_query and normalized_query in content_text else 0

            if token_overlap == 0 and title_overlap == 0 and source_overlap == 0 and phrase_overlap == 0:
                continue

            density = token_overlap / max(len(chunk.tokens), 1)
            score = (
                exact_query_match * 6.0
                + phrase_overlap * 4.0
                + title_overlap * 2.5
                + source_overlap * 1.5
                + token_overlap
                + density
            )
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:limit]]

    def summary(self) -> dict[str, object]:
        sources = sorted({chunk.source for chunk in self.chunks})
        titles = sorted({chunk.title for chunk in self.chunks})
        source_details: list[dict[str, object]] = []

        for source in sources:
            chunk_count = sum(1 for chunk in self.chunks if chunk.source == source)
            source_path = self.base_path / source
            modified_at = None
            if source_path.exists():
                modified_at = datetime.fromtimestamp(
                    source_path.stat().st_mtime,
                    tz=timezone.utc,
                ).isoformat()

            source_details.append(
                {
                    "source": source,
                    "chunk_count": chunk_count,
                    "modified_at": modified_at,
                }
            )

        return {
            "base_path": str(self.base_path),
            "chunk_count": len(self.chunks),
            "source_count": len(sources),
            "sources": sources,
            "titles": titles,
            "source_details": source_details,
        }

    def _chunk_document(self, file_path: Path, raw: str) -> list[dict[str, str]]:
        sections = self._split_sections(file_path, raw)
        chunks: list[dict[str, str]] = []
        for title, body in sections:
            for piece in self._split_text(body, chunk_size=420, overlap=80):
                chunks.append({"title": title, "content": piece})
        return chunks

    def _split_sections(self, file_path: Path, raw: str) -> list[tuple[str, str]]:
        default_title = file_path.stem.replace("_", " ").strip() or file_path.name
        lines = raw.splitlines()
        if file_path.suffix.lower() != ".md":
            return [(default_title, raw)]

        sections: list[tuple[str, str]] = []
        current_title = default_title
        current_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                if current_lines:
                    sections.append((current_title, "\n".join(current_lines)))
                    current_lines = []
                heading = stripped.lstrip("#").strip()
                current_title = heading or default_title
                continue
            current_lines.append(line)

        if current_lines:
            sections.append((current_title, "\n".join(current_lines)))

        return sections or [(default_title, raw)]

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        collapsed = self._collapse_text(text)
        if not collapsed:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(collapsed):
            end = min(start + chunk_size, len(collapsed))
            chunks.append(collapsed[start:end])
            if end == len(collapsed):
                break
            start = max(end - overlap, start + 1)
        return chunks

    def _build_query_phrases(self, ordered_terms: list[str]) -> set[str]:
        phrases: set[str] = set()
        for size in (2, 3):
            for index in range(len(ordered_terms) - size + 1):
                phrases.add(" ".join(ordered_terms[index : index + size]))
        return phrases

    def _collapse_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_text(self, text: str) -> str:
        return self._collapse_text(text).lower()

    def _tokenize_in_order(self, text: str) -> list[str]:
        return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 2]

    def _tokenize(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 2}
