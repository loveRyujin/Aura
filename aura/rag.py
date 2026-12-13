"""RAG service — orchestrates indexing and retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from aura.chunker import chunk_document
from aura.config import EmbeddingConfig
from aura.embedding import EmbeddingService
from aura.paths import get_index_dir, normalize_path
from aura.pdf_engine import PDFEngine
from aura.vector_store import SearchResult, VectorStore

_INDEX_DIR = get_index_dir()
_INITIAL_INDEX_DIR = _INDEX_DIR


def _effective_index_dir() -> Path:
    if _INDEX_DIR != _INITIAL_INDEX_DIR:
        return _INDEX_DIR
    return get_index_dir()

_EMBED_BATCH = 50


@dataclass
class RetrievedChunk:
    text: str
    page_num: int
    section: str
    distance: float


@dataclass
class IndexStatus:
    exists: bool
    ready: bool
    stale: bool
    chunk_count: int = 0


class RAGService:
    """Builds vector indexes for PDFs and retrieves relevant chunks."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._embedder = EmbeddingService(config)
        self._stores: dict[str, VectorStore] = {}
        self._stores_lock = threading.Lock()

    @staticmethod
    def _normalize_path(book_path: str) -> str:
        return normalize_path(book_path)

    def _expected_metadata(self) -> dict[str, str]:
        return {
            "embedding_model": self._config.resolved_model,
            "embedding_dimension": str(self._config.dimension),
            "chunk_size": str(self._config.chunk_size),
            "chunk_overlap": str(self._config.chunk_overlap),
        }

    def _db_path(self, book_path: str) -> Path:
        normalized = self._normalize_path(book_path)
        h = hashlib.sha256(normalized.encode()).hexdigest()[:16]
        return _effective_index_dir() / f"{h}.db"

    def _get_store(self, book_path: str) -> VectorStore:
        normalized = self._normalize_path(book_path)
        with self._stores_lock:
            if normalized not in self._stores:
                self._stores[normalized] = VectorStore(
                    self._db_path(normalized), self._config.dimension
                )
            return self._stores[normalized]

    @staticmethod
    def _file_mtime(book_path: str) -> str | None:
        try:
            return str(Path(book_path).stat().st_mtime_ns)
        except OSError:
            return None

    def get_index_status(self, book_path: str) -> IndexStatus:
        normalized = self._normalize_path(book_path)
        store = self._get_store(normalized)
        if not store.is_indexed():
            return IndexStatus(exists=False, ready=False, stale=False)

        stored_mtime = store.get_metadata("file_mtime")
        chunk_count = int(store.get_metadata("chunk_count") or "0")
        current_mtime = self._file_mtime(normalized)
        mtime_stale = (
            current_mtime is not None and stored_mtime != current_mtime
        )
        config_stale = any(
            store.get_metadata(key) != value
            for key, value in self._expected_metadata().items()
        )
        stale = mtime_stale or config_stale
        return IndexStatus(
            exists=True,
            ready=not stale,
            stale=stale,
            chunk_count=chunk_count,
        )

    def has_index(self, book_path: str) -> bool:
        return self.get_index_status(book_path).ready

    async def has_index_async(self, book_path: str) -> bool:
        """Thread-safe async version of has_index."""
        return await asyncio.to_thread(self.has_index, book_path)

    async def build_index(
        self,
        engine: PDFEngine,
        book_path: str,
        on_progress: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Chunk the document, embed all chunks, and store them.

        Returns the total number of chunks indexed.
        """
        normalized = self._normalize_path(book_path)
        store = self._get_store(normalized)
        try:
            if cancel_event is not None and cancel_event.is_set():
                return 0

            status = await asyncio.to_thread(self.get_index_status, normalized)
            if status.ready:
                return 0
            if status.stale or await asyncio.to_thread(store._db_path.exists):
                await asyncio.to_thread(store.clear)

            chunks = await asyncio.to_thread(
                chunk_document,
                engine,
                self._config.chunk_size,
                self._config.chunk_overlap,
                cancel_event,
            )
            if not chunks or (cancel_event is not None and cancel_event.is_set()):
                return 0

            total = len(chunks)
            all_embeddings: list[list[float]] = []

            for start in range(0, total, _EMBED_BATCH):
                if cancel_event is not None and cancel_event.is_set():
                    return 0
                batch = chunks[start : start + _EMBED_BATCH]
                texts = [c.text for c in batch]
                embs = await self._embedder.embed_texts(texts)
                if cancel_event is not None and cancel_event.is_set():
                    return 0
                all_embeddings.extend(embs)
                if on_progress:
                    on_progress(min(start + _EMBED_BATCH, total), total)

            if cancel_event is not None and cancel_event.is_set():
                return 0

            def _write_index() -> None:
                if cancel_event is not None and cancel_event.is_set():
                    return
                store.add_chunks(chunks, all_embeddings)
                mtime = self._file_mtime(normalized)
                if mtime is not None:
                    store.set_metadata("file_mtime", mtime)
                store.set_metadata("chunk_count", str(total))
                for key, value in self._expected_metadata().items():
                    store.set_metadata(key, value)

            await asyncio.to_thread(_write_index)
            if cancel_event is not None and cancel_event.is_set():
                return 0
            return total
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            raise

    async def retrieve(
        self,
        query: str,
        book_path: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the most relevant chunks."""
        normalized = self._normalize_path(book_path)
        store = self._get_store(normalized)
        is_indexed = await asyncio.to_thread(store.is_indexed)
        if not is_indexed:
            return []

        k = top_k or self._config.top_k
        results: list[SearchResult]
        try:
            query_emb = await self._embedder.embed_query(query)
        except Exception:
            results = await asyncio.to_thread(store.search_fts, query, k)
        else:
            results = await asyncio.to_thread(
                store.search_hybrid, query, query_emb, k
            )
        return [
            RetrievedChunk(
                text=r.text,
                page_num=r.page_num,
                section=r.section,
                distance=r.distance,
            )
            for r in results
        ]

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a context string for the LLM."""
        if not chunks:
            return ""
        parts: list[str] = []
        for c in chunks:
            header = f"--- p.{c.page_num + 1}"
            if c.section:
                header += f", {c.section}"
            header += " ---"
            parts.append(f"{header}\n{c.text}")
        return "\n\n".join(parts)

    def close(self) -> None:
        with self._stores_lock:
            for store in self._stores.values():
                store.close()
            self._stores.clear()
