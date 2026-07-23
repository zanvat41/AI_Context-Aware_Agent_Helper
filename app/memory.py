from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas import MemoryRecord


@dataclass
class InMemoryStore:
    records: dict[str, list[MemoryRecord]] = field(default_factory=dict)

    def add(self, session_id: str, record: MemoryRecord) -> None:
        self.records.setdefault(session_id, []).append(record)

    def search(self, session_id: str, query: str, limit: int = 3) -> list[MemoryRecord]:
        candidates = self.records.get(session_id, [])
        terms = {token.lower() for token in query.split() if token}
        scored: list[tuple[float, MemoryRecord]] = []

        for record in candidates:
            text = f"{record.key} {record.value}".lower()
            overlap = sum(1 for term in terms if term in text)
            if overlap:
                scored.append((overlap + record.score, record))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:limit]]
