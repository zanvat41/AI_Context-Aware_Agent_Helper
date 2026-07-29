from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("CHROMA_TELEMETRY", "false")

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source: str
    title: str
    content: str
    tokens: frozenset[str] = field(default_factory=frozenset)
    embedding: tuple[float, ...] = field(default_factory=tuple)


class OllamaHttpEmbeddings:
    def __init__(self, model: str, base_url: str, timeout_seconds: int = 30) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Use per-item calls to avoid intermittent failures observed with batched inputs.
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        response = self._post_embed(payload)
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise RuntimeError("missing query embedding")
        first = embeddings[0]
        if not isinstance(first, list):
            raise RuntimeError("invalid query embedding")
        return [float(value) for value in first if isinstance(value, (int, float))]

    def _post_embed(self, payload: dict[str, object]) -> dict[str, object]:
        data = json.dumps(payload).encode("utf-8")
        request = Request(
            url=f"{self.base_url}/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    body = response.read().decode("utf-8")
                break
            except HTTPError as exc:
                last_error = exc
                if exc.code in {429, 503} and attempt < 4:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise
            except URLError as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise
            except TimeoutError as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise
        else:
            if last_error is not None:
                raise last_error
            raise RuntimeError("embedding request failed without response")

        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise RuntimeError("invalid embed payload")
        return parsed


class KnowledgeBase:
    def __init__(self, base_path: str | Path = "data/knowledge") -> None:
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.chunks: list[KnowledgeChunk] = []
        self.store_backend = os.getenv("KNOWLEDGE_STORE_BACKEND", "memory").strip().lower() or "memory"
        self.chroma_path = os.getenv("KNOWLEDGE_CHROMA_PATH", ".chroma")
        self.chroma_collection = os.getenv("KNOWLEDGE_CHROMA_COLLECTION", "knowledge_chunks")
        self.embedding_backend = os.getenv("KNOWLEDGE_EMBEDDINGS_BACKEND", "").strip().lower()
        self.lexical_weight = self._read_float_env("KNOWLEDGE_LEXICAL_WEIGHT", default=1.0)
        self.embedding_weight = self._read_float_env("KNOWLEDGE_EMBEDDING_WEIGHT", default=3.0)
        self.ollama_embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self._embeddings_client = None
        self._embeddings_enabled = self.embedding_backend in {"ollama", "ollama_http"}
        self._chroma_vectorstore = None
        self._vector_index_ready = False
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

        self._vector_index_ready = False

    def search(self, query: str, limit: int = 3) -> list[KnowledgeChunk]:
        if not self.chunks:
            return []

        self._ensure_vector_index_ready()

        normalized_query = self._normalize_text(query)
        ordered_terms = self._tokenize_in_order(normalized_query)
        terms = set(ordered_terms)
        if not terms:
            return []

        if self.store_backend == "chroma" and self._vector_index_ready:
            chroma_results = self._search_chroma(normalized_query, limit=limit)
            if chroma_results:
                return chroma_results

        phrases = self._build_query_phrases(ordered_terms)

        semantic_scores = self._semantic_scores_for_query(normalized_query)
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
                lexical_score = 0.0
            else:
                density = token_overlap / max(len(chunk.tokens), 1)
                lexical_score = (
                    exact_query_match * 6.0
                    + phrase_overlap * 4.0
                    + title_overlap * 2.5
                    + source_overlap * 1.5
                    + token_overlap
                    + density
                )

            score = (lexical_score * self.lexical_weight) + (
                semantic_scores.get(chunk.chunk_id, 0.0) * self.embedding_weight
            )
            if score <= 0:
                continue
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

    def embedding_status(self) -> dict[str, object]:
        embedded_chunks = sum(1 for chunk in self.chunks if chunk.embedding)
        return {
            "storage_backend": self.store_backend,
            "backend": self.embedding_backend or "disabled",
            "enabled": self._embeddings_enabled,
            "active": self._vector_index_ready or (self._embeddings_enabled and embedded_chunks > 0),
            "lexical_weight": self.lexical_weight,
            "semantic_weight": self.embedding_weight,
            "embedded_chunks": embedded_chunks,
            "embedding_model": self.ollama_embedding_model if self.embedding_backend in {"ollama", "ollama_http"} else None,
            "base_url": self.ollama_base_url if self.embedding_backend in {"ollama", "ollama_http"} else None,
            "chroma_path": self.chroma_path if self.store_backend == "chroma" else None,
            "chroma_collection": self.chroma_collection if self.store_backend == "chroma" else None,
        }

    def prepare_vector_index(self) -> None:
        self._ensure_vector_index_ready(force=True)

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

    def _populate_chunk_embeddings(self) -> None:
        embeddings_client = self._get_embeddings_client()
        if embeddings_client is None:
            return

        texts = [f"{chunk.title}\n{chunk.content}" for chunk in self.chunks]
        vectors = self._embed_texts_resilient(embeddings_client, texts)
        if vectors is None:
            logger.warning("failed to generate embeddings for knowledge chunks")
            return

        if len(vectors) != len(self.chunks):
            logger.warning("embedding vector count mismatch for knowledge chunks")
            return

        for chunk, vector in zip(self.chunks, vectors):
            chunk.embedding = tuple(self._to_float_vector(vector))

    def _semantic_scores_for_query(self, query: str) -> dict[str, float]:
        if not self._embeddings_enabled:
            return {}

        embeddings_client = self._get_embeddings_client()
        if embeddings_client is None:
            return {}

        query_vector = self._embed_query_vector_resilient(embeddings_client, query)
        if not query_vector:
            return {}

        scores: dict[str, float] = {}
        for chunk in self.chunks:
            if not chunk.embedding:
                continue
            similarity = self._cosine_similarity(query_vector, chunk.embedding)
            if similarity > 0:
                scores[chunk.chunk_id] = similarity
        return scores

    def _get_embeddings_client(self):
        if not self._embeddings_enabled:
            return None

        if self._embeddings_client is not None:
            return self._embeddings_client

        if self.embedding_backend not in {"ollama", "ollama_http"}:
            return None

        if self.embedding_backend == "ollama_http":
            self._embeddings_client = OllamaHttpEmbeddings(
                model=self.ollama_embedding_model,
                base_url=self.ollama_base_url,
            )
            return self._embeddings_client

        try:
            from langchain_ollama import OllamaEmbeddings

            self._embeddings_client = OllamaEmbeddings(
                model=self.ollama_embedding_model,
                base_url=self.ollama_base_url,
            )
            return self._embeddings_client
        except Exception:
            self._embeddings_enabled = False
            return None

    def _sync_chroma_collection(self) -> bool:
        if not self._embeddings_enabled:
            logger.warning(
                "chroma backend requested but embeddings are disabled"
            )
            return False

        vectorstore = self._get_chroma_vectorstore()
        if vectorstore is None:
            return False

        ids = [chunk.chunk_id for chunk in self.chunks]
        documents = [chunk.content for chunk in self.chunks]
        metadatas = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "title": chunk.title,
            }
            for chunk in self.chunks
        ]
        embeddings = [list(chunk.embedding) for chunk in self.chunks if chunk.embedding]

        if len(embeddings) != len(self.chunks):
            logger.warning(
                "chroma backend requested but chunk embeddings are incomplete"
            )
            return False

        try:
            existing = vectorstore.get(include=[])
            existing_ids = existing.get("ids") if isinstance(existing, dict) else None
            if isinstance(existing_ids, list) and existing_ids:
                vectorstore.delete(ids=existing_ids)

            vectorstore.add_texts(
                texts=documents,
                metadatas=metadatas,
                ids=ids,
            )
            return True
        except Exception as exc:
            logger.exception("failed to sync knowledge chunks to chroma")
            if self._is_chroma_dimension_mismatch_error(exc):
                self._reset_chroma_collection()
                vectorstore = self._get_chroma_vectorstore()
                if vectorstore is not None:
                    try:
                        vectorstore.add_texts(
                            texts=documents,
                            metadatas=metadatas,
                            ids=ids,
                        )
                        return True
                    except Exception:
                        logger.exception("failed to sync knowledge chunks to reset chroma collection")
            return False

    def _search_chroma(self, query: str, limit: int) -> list[KnowledgeChunk]:
        if not self._embeddings_enabled:
            return []

        vectorstore = self._get_chroma_vectorstore()
        embeddings_client = self._get_embeddings_client()
        if vectorstore is None or embeddings_client is None:
            return []

        try:
            query_embedding = self._to_float_vector(embeddings_client.embed_query(query))
            if not query_embedding:
                return []

            documents = vectorstore.similarity_search_by_vector(
                embedding=query_embedding,
                k=max(1, limit),
            )
        except Exception:
            logger.exception("chroma query failed; using in-memory retrieval path")
            return []

        chunks: list[KnowledgeChunk] = []
        for document in documents:
            doc_text = getattr(document, "page_content", None)
            meta = getattr(document, "metadata", None)
            if not isinstance(doc_text, str) or not isinstance(meta, dict):
                continue

            chunk_id = meta.get("chunk_id")
            source = meta.get("source")
            title = meta.get("title")
            if not isinstance(chunk_id, str) or not isinstance(source, str) or not isinstance(title, str):
                continue

            chunks.append(
                KnowledgeChunk(
                    chunk_id=chunk_id,
                    source=source,
                    title=title,
                    content=doc_text,
                    tokens=frozenset(self._tokenize(f"{title} {doc_text}")),
                )
            )

        return chunks

    def _get_chroma_vectorstore(self):
        if self.store_backend != "chroma":
            return None

        if self._chroma_vectorstore is not None:
            return self._chroma_vectorstore

        embeddings_client = self._get_embeddings_client()
        if embeddings_client is None:
            return None

        try:
            from langchain_chroma import Chroma
            from chromadb.config import Settings

            self._chroma_vectorstore = Chroma(
                collection_name=self.chroma_collection,
                persist_directory=self.chroma_path,
                embedding_function=embeddings_client,
                collection_metadata={"hnsw:space": "cosine"},
                client_settings=Settings(anonymized_telemetry=False),
            )
            return self._chroma_vectorstore
        except Exception:
            logger.exception("failed to initialize chroma backend")
            return None

    def _cosine_similarity(self, left: tuple[float, ...], right: tuple[float, ...]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0

        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        denominator = left_norm * right_norm
        if denominator == 0:
            return 0.0
        return dot / denominator

    def _to_float_vector(self, vector: object) -> list[float]:
        if not isinstance(vector, (list, tuple)):
            return []
        values: list[float] = []
        for value in vector:
            if isinstance(value, (int, float)):
                values.append(float(value))
        return values

    def _read_float_env(self, key: str, default: float) -> float:
        raw = os.getenv(key)
        if raw is None:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def _has_complete_chunk_embeddings(self) -> bool:
        return bool(self.chunks) and all(bool(chunk.embedding) for chunk in self.chunks)

    def _is_transient_embedding_error(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
        return status_code in {429, 503}

    def _ensure_vector_index_ready(self, *, force: bool = False) -> None:
        if not self._embeddings_enabled or not self.chunks:
            return
        if self._vector_index_ready and not force:
            return

        if not self._has_complete_chunk_embeddings() or force:
            self._populate_chunk_embeddings()

        if self.store_backend == "chroma":
            self._vector_index_ready = self._sync_chroma_collection()
            return

        self._vector_index_ready = self._has_complete_chunk_embeddings()

    def _reset_chroma_collection(self) -> None:
        self._chroma_vectorstore = None
        try:
            import chromadb

            client = chromadb.PersistentClient(path=self.chroma_path)
            client.delete_collection(name=self.chroma_collection)
        except Exception:
            pass

    def _is_chroma_dimension_mismatch_error(self, exc: Exception) -> bool:
        return "does not match collection dimensionality" in str(exc)

    def _embed_texts_resilient(self, embeddings_client, texts: list[str]) -> list[list[float]] | None:
        # Try bulk embedding first for throughput, then fall back to per-text embedding.
        for attempt in range(3):
            try:
                vectors = embeddings_client.embed_documents(texts)
                if len(vectors) == len(texts):
                    return [self._to_float_vector(vector) for vector in vectors]
            except Exception as exc:
                if not self._is_transient_embedding_error(exc) or attempt == 2:
                    logger.warning("bulk embedding failed on attempt %s: %s", attempt + 1, exc)
                    break
                time.sleep(0.4 * (attempt + 1))

        fallback_vectors: list[list[float]] = []
        for text in texts:
            vector = self._embed_single_text_with_retry(embeddings_client, text)
            if not vector:
                return None
            fallback_vectors.append(vector)
        return fallback_vectors

    def _embed_single_text_with_retry(self, embeddings_client, text: str) -> list[float] | None:
        for attempt in range(5):
            try:
                return self._to_float_vector(embeddings_client.embed_query(text))
            except Exception as exc:
                if self._is_transient_embedding_error(exc):
                    fallback_vector = self._embed_text_via_ollama_http(text)
                    if fallback_vector:
                        return fallback_vector
                if not self._is_transient_embedding_error(exc) or attempt == 4:
                    logger.warning("single embedding failed on attempt %s: %s", attempt + 1, exc)
                    return None
                time.sleep(0.4 * (attempt + 1))
        return None

    def _embed_query_vector_resilient(self, embeddings_client, text: str) -> tuple[float, ...]:
        for attempt in range(3):
            try:
                return tuple(self._to_float_vector(embeddings_client.embed_query(text)))
            except Exception as exc:
                if self._is_transient_embedding_error(exc):
                    fallback_vector = self._embed_text_via_ollama_http(text)
                    if fallback_vector:
                        return tuple(fallback_vector)
                if not self._is_transient_embedding_error(exc) or attempt == 2:
                    return tuple()
                time.sleep(0.4 * (attempt + 1))
        return tuple()

    def _embed_text_via_ollama_http(self, text: str) -> list[float] | None:
        payload = json.dumps({"model": self.ollama_embedding_model, "input": text}).encode("utf-8")
        request = Request(
            url=f"{self.ollama_base_url.rstrip('/')}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=20) as response:
                body = response.read().decode("utf-8")
        except HTTPError:
            return None
        except URLError:
            return None
        except TimeoutError:
            return None

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return None

        embeddings = parsed.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            return None

        first = embeddings[0]
        vector = self._to_float_vector(first)
        return vector or None
