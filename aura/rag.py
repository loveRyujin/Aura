"""RAG service — orchestrates indexing and retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aura.chunker import CHUNKER_VERSION, Chunk, chunk_document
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
_REMOTE_EMBED_CONCURRENCY = 3
_HTTP_429_RE = re.compile(r"\b429\b")


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a provider rate-limit / HTTP 429 error."""
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    if type(exc).__name__ == "RateLimitError":
        return True
    if isinstance(exc, ValueError):
        return False
    msg = str(exc).lower()
    return (
        "rate limit" in msg
        or "rate_limit" in msg
        or "too many requests" in msg
        or bool(_HTTP_429_RE.search(msg))
    )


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
            "chunker_version": CHUNKER_VERSION,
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

        metadata = store.get_all_metadata()
        stored_mtime = metadata.get("file_mtime")
        chunk_count = int(metadata.get("chunk_count") or "0")
        current_mtime = self._file_mtime(normalized)
        mtime_stale = current_mtime is not None and stored_mtime != current_mtime
        config_stale = any(
            metadata.get(key) != value for key, value in self._expected_metadata().items()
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
            batches = [
                chunks[start : start + _EMBED_BATCH] for start in range(0, total, _EMBED_BATCH)
            ]
            all_embeddings = await self._embed_batches(
                batches,
                total,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            if all_embeddings is None or (cancel_event is not None and cancel_event.is_set()):
                return 0

            def _write_index() -> None:
                if cancel_event is not None and cancel_event.is_set():
                    return
                metadata = self._expected_metadata()
                mtime = self._file_mtime(normalized)
                if mtime is not None:
                    metadata["file_mtime"] = mtime
                metadata["chunk_count"] = str(total)
                store.add_chunks(chunks, all_embeddings, metadata=metadata)

            await asyncio.to_thread(_write_index)
            if cancel_event is not None and cancel_event.is_set():
                return 0
            return total
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            raise

    async def _embed_batches(
        self,
        batches: list[list[Chunk]],
        total: int,
        *,
        on_progress: Callable[[int, int], None] | None,
        cancel_event: threading.Event | None,
    ) -> np.ndarray | None:
        all_embeddings: np.ndarray | None = None
        batch_done = [False] * len(batches)
        completed_chunks = 0

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        async def _embed_one(batch_idx: int) -> None:
            nonlocal all_embeddings, completed_chunks
            if _is_cancelled():
                return
            batch = batches[batch_idx]
            embs = await self._embedder.embed_texts([c.text for c in batch])
            if _is_cancelled():
                return
            arr = np.asarray(embs, dtype=np.float32)
            if arr.ndim != 2 or len(arr) != len(batch):
                raise ValueError(f"Expected ({len(batch)}, dim) embeddings, got shape {arr.shape}")
            if all_embeddings is None:
                all_embeddings = np.empty((total, arr.shape[1]), dtype=np.float32)
            start_idx = batch_idx * _EMBED_BATCH
            all_embeddings[start_idx : start_idx + len(batch)] = arr
            batch_done[batch_idx] = True
            completed_chunks += len(batch)
            if on_progress:
                on_progress(completed_chunks, total)

        concurrency = 1 if self._config.provider == "ollama" else _REMOTE_EMBED_CONCURRENCY
        fallback_sequential = False

        if concurrency > 1 and len(batches) > 1:
            sem = asyncio.Semaphore(concurrency)

            async def _worker(batch_idx: int) -> None:
                async with sem:
                    await _embed_one(batch_idx)

            pending: set[asyncio.Task[None]] = {
                asyncio.create_task(_worker(i)) for i in range(len(batches))
            }
            first_error: BaseException | None = None
            try:
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        if task.cancelled():
                            continue
                        exc = task.exception()
                        if exc is not None and (
                            first_error is None
                            or (_is_rate_limit_error(first_error) and not _is_rate_limit_error(exc))
                        ):
                            first_error = exc
                    if first_error is not None or _is_cancelled():
                        break
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            if _is_cancelled():
                return None
            if first_error is not None:
                if _is_rate_limit_error(first_error):
                    fallback_sequential = True
                else:
                    raise first_error
        else:
            fallback_sequential = True

        if fallback_sequential:
            for i in range(len(batches)):
                if batch_done[i]:
                    continue
                if _is_cancelled():
                    return None
                await _embed_one(i)
                if _is_cancelled():
                    return None

        return all_embeddings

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
            results = await asyncio.to_thread(store.search_hybrid, query, query_emb, k)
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
