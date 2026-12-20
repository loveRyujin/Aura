"""Tests for rag.py - index status and rebuild behavior."""

import asyncio
import inspect
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from litellm.types.utils import Embedding

import aura.embedding as embedding_mod
from aura.config import EmbeddingConfig
from aura.embedding import EmbeddingService
from aura.rag import RAGService, RetrievedChunk, _retry_backoff_delay
from aura.vector_store import VectorStore


class FakeEngine:
    """Minimal PDF engine stub for chunking tests."""

    def __init__(self, path: Path):
        self._path = path
        self.page_count = 1
        self.thread_ids: list[int] = []

    def get_page_markdown(self, page_num: int) -> str:
        self.thread_ids.append(threading.get_ident())
        return "Paragraph one.\n\nParagraph two."

    def get_section_for_page(self, page_num: int) -> str:
        return "Intro"


class FakeEmbedder:
    def __init__(self, dim: int = 3) -> None:
        self._dim = dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vec = [1.0] + [0.0] * (self._dim - 1)
        return [list(vec) for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self._dim - 1)


class TestRAGService:
    def test_get_index_status_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder()
            rag._db_path = lambda _: Path(tmpdir) / "index.db"

            status = rag.get_index_status("/tmp/book.pdf")

            assert status.exists is False
            assert status.ready is False
            assert status.stale is False

    def test_build_index_sets_metadata_and_is_reused(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder()
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            count = asyncio.run(rag.build_index(engine, str(book_path)))
            status = rag.get_index_status(str(book_path))
            second_count = asyncio.run(rag.build_index(engine, str(book_path)))

            assert count > 0
            assert status.exists is True
            assert status.ready is True
            assert status.stale is False
            assert status.chunk_count == count
            assert second_count == 0

    def test_stale_index_is_detected_and_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("version1")

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder()
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            initial_count = asyncio.run(rag.build_index(engine, str(book_path)))
            book_path.write_text("version2")

            stale_status = rag.get_index_status(str(book_path))
            rebuilt_count = asyncio.run(rag.build_index(engine, str(book_path)))
            ready_status = rag.get_index_status(str(book_path))

            assert initial_count > 0
            assert stale_status.exists is True
            assert stale_status.ready is False
            assert stale_status.stale is True
            assert rebuilt_count > 0
            assert ready_status.ready is True
            assert ready_status.stale is False

    def _assert_rebuilds_on_config_change(
        self, initial_cfg: EmbeddingConfig, updated_cfg: EmbeddingConfig
    ) -> list[RetrievedChunk]:
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            db_path = Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            rag1 = RAGService(initial_cfg)
            rag1._embedder = FakeEmbedder(initial_cfg.dimension)
            rag1._db_path = lambda _: db_path
            initial_count = asyncio.run(rag1.build_index(engine, str(book_path)))
            rag1.close()

            rag2 = RAGService(updated_cfg)
            rag2._embedder = FakeEmbedder(updated_cfg.dimension)
            rag2._db_path = lambda _: db_path

            stale_status = rag2.get_index_status(str(book_path))
            rebuilt_count = asyncio.run(rag2.build_index(engine, str(book_path)))
            ready_status = rag2.get_index_status(str(book_path))
            results = asyncio.run(rag2.retrieve("Paragraph", str(book_path)))
            rag2.close()

            assert initial_count > 0
            assert stale_status.exists is True
            assert stale_status.ready is False
            assert stale_status.stale is True
            assert rebuilt_count == initial_count
            assert ready_status.ready is True
            assert ready_status.stale is False
            return results

    def test_model_change_marks_stale_and_rebuilds(self):
        self._assert_rebuilds_on_config_change(
            EmbeddingConfig(dimension=3, model="model-a"),
            EmbeddingConfig(dimension=3, model="model-b"),
        )

    def test_dimension_change_marks_stale_and_rebuilds(self):
        results = self._assert_rebuilds_on_config_change(
            EmbeddingConfig(dimension=3),
            EmbeddingConfig(dimension=4),
        )
        assert len(results) > 0

    def test_chunk_config_change_marks_stale_and_rebuilds(self):
        self._assert_rebuilds_on_config_change(
            EmbeddingConfig(dimension=3, chunk_size=1024, chunk_overlap=128),
            EmbeddingConfig(dimension=3, chunk_size=512, chunk_overlap=128),
        )
        self._assert_rebuilds_on_config_change(
            EmbeddingConfig(dimension=3, chunk_size=1024, chunk_overlap=128),
            EmbeddingConfig(dimension=3, chunk_size=1024, chunk_overlap=64),
        )

    def test_relative_and_absolute_paths_share_index(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setattr("aura.rag._INDEX_DIR", Path(tmpdir) / "indexes")
            monkeypatch.setenv("HOME", tmpdir)
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rel_path = os.path.relpath(book_path)

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder(3)
            engine = FakeEngine(book_path)

            assert rag._db_path(rel_path) == rag._db_path(str(book_path))
            assert rag._db_path("~/book.pdf") == rag._db_path(str(book_path))

            count = asyncio.run(rag.build_index(engine, str(book_path)))
            rel_status = rag.get_index_status(rel_path)
            second_count = asyncio.run(rag.build_index(engine, rel_path))
            results = asyncio.run(rag.retrieve("Paragraph", rel_path))
            rag.close()

            assert count > 0
            assert rel_status.exists is True
            assert rel_status.ready is True
            assert rel_status.stale is False
            assert second_count == 0
            assert len(results) > 0

    def test_has_index_async_and_retrieve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder(3)
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            async def _exercise():
                loop_tid = threading.get_ident()
                assert await rag.has_index_async(str(book_path)) is False
                assert await rag.retrieve("Paragraph", str(book_path)) == []

                count = await rag.build_index(engine, str(book_path))
                assert count > 0
                assert any(tid != loop_tid for tid in engine.thread_ids)
                assert await rag.has_index_async(str(book_path)) is True

                chunks = await rag.retrieve("Paragraph", str(book_path))
                assert len(chunks) > 0
                assert isinstance(chunks[0], RetrievedChunk)
                assert chunks[0].page_num == 0
                assert chunks[0].section == "Intro"
                assert "Paragraph" in chunks[0].text

            asyncio.run(_exercise())
            rag.close()

    def test_get_index_status_missing_file_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder(3)
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            missing_status = rag.get_index_status(str(Path(tmpdir) / "missing.pdf"))
            assert missing_status.exists is False
            assert missing_status.ready is False
            assert missing_status.stale is False

            asyncio.run(rag.build_index(engine, str(book_path)))
            book_path.unlink()

            after_unlink_status = rag.get_index_status(str(book_path))
            rag.close()

            assert after_unlink_status.exists is True
            assert after_unlink_status.ready is True
            assert after_unlink_status.stale is False

    def test_retrieve_falls_back_to_fts_when_embedder_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")

            rag = RAGService(EmbeddingConfig(dimension=3))
            rag._embedder = FakeEmbedder(3)
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            engine = FakeEngine(book_path)

            asyncio.run(rag.build_index(engine, str(book_path)))

            class _FailingEmbedder(FakeEmbedder):
                async def embed_query(self, text: str) -> list[float]:
                    raise RuntimeError("embedding service offline")

            rag._embedder = _FailingEmbedder(3)
            hits = asyncio.run(rag.retrieve("Paragraph one", str(book_path)))
            rag.close()

            assert len(hits) >= 1
            assert "Paragraph one" in hits[0].text

    def test_build_index_heals_empty_db_with_mismatched_vec_dimension(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            db_path = Path(tmpdir) / "index.db"

            # Simulate an aborted earlier run that created vec_chunks(512) with 0 chunks
            broken_store = VectorStore(db_path, dimension=512)
            broken_store.clear()
            assert broken_store.is_indexed() is False
            broken_store.close()
            assert db_path.exists()

            raw = sqlite3.connect(str(db_path))
            pre_schema = raw.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'vec_chunks'"
            ).fetchone()[0]
            raw.close()
            assert "float[512]" in pre_schema

            rag = RAGService(
                EmbeddingConfig(
                    provider="ollama",
                    model="nomic-embed-text",
                    dimension=768,
                )
            )
            rag._embedder = FakeEmbedder(768)
            rag._db_path = lambda _: db_path
            engine = FakeEngine(book_path)

            pre_status = rag.get_index_status(str(book_path))
            assert pre_status.exists is False
            assert pre_status.ready is False
            assert pre_status.stale is False

            count = asyncio.run(rag.build_index(engine, str(book_path)))
            post_status = rag.get_index_status(str(book_path))
            hits = asyncio.run(rag.retrieve("Paragraph", str(book_path)))
            rag.close()

            assert count > 0
            assert post_status.ready is True
            assert post_status.stale is False
            assert len(hits) > 0

            raw = sqlite3.connect(str(db_path))
            post_schema = raw.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'vec_chunks'"
            ).fetchone()[0]
            raw.close()
            assert "float[768]" in post_schema

    def test_build_index_bounded_concurrency_monotonic_progress_and_order(self):
        class _MultiPageEngine:
            def __init__(self, pages: int):
                self.page_count = pages

            def get_page_markdown(self, page_num: int) -> str:
                return f"Unique chunk body {page_num}"

            def get_section_for_page(self, page_num: int) -> str:
                return f"Sec {page_num}"

        class _OutOfOrderEmbedder:
            def __init__(self) -> None:
                self.in_flight = 0
                self.max_in_flight = 0
                self.calls = 0

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                self.calls += 1
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)
                # Delay earlier batches longer so later batches finish first
                first_id = int(texts[0].split()[-1])
                await asyncio.sleep(0.03 if first_id < 50 else 0.005)
                self.in_flight -= 1
                return [[float(int(t.split()[-1])), 1.0, 0.0] for t in texts]

            async def embed_query(self, text: str) -> list[float]:
                return [0.0, 1.0, 0.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            engine = _MultiPageEngine(175)  # 4 batches (50, 50, 50, 25)

            # Remote provider runs up to 3 batches concurrently with monotonic progress
            remote_rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            remote_embedder = _OutOfOrderEmbedder()
            remote_rag._embedder = remote_embedder
            remote_rag._db_path = lambda _: Path(tmpdir) / "remote.db"
            progress: list[tuple[int, int]] = []

            count = asyncio.run(
                remote_rag.build_index(
                    engine,  # type: ignore[arg-type]
                    str(book_path),
                    on_progress=lambda done, total: progress.append((done, total)),
                )
            )
            assert count == 175
            assert 2 <= remote_embedder.max_in_flight <= 3
            assert [done for done, _ in progress] == sorted(done for done, _ in progress)
            assert progress[-1] == (175, 175)

            # Verify exact chunk-to-embedding alignment despite out-of-order completion
            store = remote_rag._get_store(str(book_path))
            hits = store.search([174.0, 1.0, 0.0], top_k=1)
            assert hits[0].text == "Unique chunk body 174"
            remote_rag.close()

            # Local Ollama stays strictly sequential (max_in_flight == 1)
            ollama_rag = RAGService(EmbeddingConfig(provider="ollama", dimension=3))
            ollama_embedder = _OutOfOrderEmbedder()
            ollama_rag._embedder = ollama_embedder
            ollama_rag._db_path = lambda _: Path(tmpdir) / "ollama.db"
            assert asyncio.run(ollama_rag.build_index(engine, str(book_path))) == 175  # type: ignore[arg-type]
            assert ollama_embedder.max_in_flight == 1
            ollama_rag.close()

    def test_build_index_429_falls_back_sequentially_without_reembedding_done(self):
        class _MultiPageEngine:
            page_count = 160  # 4 batches (50, 50, 50, 10)

            def get_page_markdown(self, page_num: int) -> str:
                return f"Doc chunk {page_num}"

            def get_section_for_page(self, page_num: int) -> str:
                return "Sec"

        class _RateLimit429(Exception):
            status_code = 429

        class _Flaky429Embedder:
            def __init__(self) -> None:
                self.in_flight = 0
                self.triggered_429 = False
                self.max_in_flight_after_429 = 0
                self.completed_first_ids: list[int] = []

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                first_id = int(texts[0].split()[-1])
                self.in_flight += 1
                try:
                    if self.triggered_429:
                        self.max_in_flight_after_429 = max(
                            self.max_in_flight_after_429, self.in_flight
                        )
                    if first_id == 0:
                        await asyncio.sleep(0.002)
                        self.completed_first_ids.append(first_id)
                        return [[float(int(t.split()[-1])), 0.0, 1.0] for t in texts]
                    if first_id == 50 and not self.triggered_429:
                        await asyncio.sleep(0.01)
                        self.triggered_429 = True
                        raise _RateLimit429("429 Too Many Requests")
                    await asyncio.sleep(0.03 if not self.triggered_429 else 0.002)
                    self.completed_first_ids.append(first_id)
                    return [[float(int(t.split()[-1])), 0.0, 1.0] for t in texts]
                finally:
                    self.in_flight -= 1

            async def embed_query(self, text: str) -> list[float]:
                return [0.0, 0.0, 1.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            embedder = _Flaky429Embedder()
            rag._embedder = embedder
            rag._db_path = lambda _: Path(tmpdir) / "index.db"
            progress: list[int] = []

            count = asyncio.run(
                rag.build_index(
                    _MultiPageEngine(),  # type: ignore[arg-type]
                    str(book_path),
                    on_progress=lambda done, _tot: progress.append(done),
                )
            )
            assert count == 160
            assert embedder.triggered_429 is True
            assert embedder.max_in_flight_after_429 == 1
            # Batch 0 completed before 429 and was not re-embedded
            assert embedder.completed_first_ids.count(0) == 1
            assert progress == sorted(progress)
            assert progress[-1] == 160
            rag.close()

    def test_build_index_non_429_error_cancels_sibling_tasks(self):
        class _MultiPageEngine:
            page_count = 150  # 3 batches

            def get_page_markdown(self, page_num: int) -> str:
                return f"Item {page_num}"

            def get_section_for_page(self, page_num: int) -> str:
                return "Sec"

        class _FailingEmbedder:
            def __init__(self) -> None:
                self.cancelled_count = 0

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                first_id = int(texts[0].split()[-1])
                if first_id == 0:
                    await asyncio.sleep(0.005)
                    raise RuntimeError("invalid api key")
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    self.cancelled_count += 1
                    raise
                return [[1.0, 0.0, 0.0] for _ in texts]

            async def embed_query(self, text: str) -> list[float]:
                return [1.0, 0.0, 0.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            embedder = _FailingEmbedder()
            rag._embedder = embedder
            rag._db_path = lambda _: Path(tmpdir) / "index.db"

            with pytest.raises(RuntimeError, match="invalid api key"):
                asyncio.run(rag.build_index(_MultiPageEngine(), str(book_path)))  # type: ignore[arg-type]
            assert embedder.cancelled_count == 2
            rag.close()

    def test_build_index_cancel_event_aborts_concurrent_batches(self):
        class _MultiPageEngine:
            page_count = 150  # 3 batches

            def get_page_markdown(self, page_num: int) -> str:
                return f"Cancel chunk {page_num}"

            def get_section_for_page(self, page_num: int) -> str:
                return "Sec"

        cancel_event = threading.Event()

        class _SlowEmbedder:
            def __init__(self) -> None:
                self.cancelled_count = 0

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                first_id = int(texts[0].split()[-1])
                if first_id == 0:
                    await asyncio.sleep(0.005)
                    cancel_event.set()
                    return [[1.0, 0.0, 0.0] for _ in texts]
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    self.cancelled_count += 1
                    raise
                return [[1.0, 0.0, 0.0] for _ in texts]

            async def embed_query(self, text: str) -> list[float]:
                return [1.0, 0.0, 0.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            embedder = _SlowEmbedder()
            rag._embedder = embedder
            rag._db_path = lambda _: Path(tmpdir) / "index.db"

            count = asyncio.run(
                rag.build_index(_MultiPageEngine(), str(book_path), cancel_event=cancel_event)  # type: ignore[arg-type]
            )
            assert count == 0
            assert embedder.cancelled_count == 2
            assert rag.has_index(str(book_path)) is False
            rag.close()

    def test_real_pdf_cjk_and_compound_retrieval_preserves_clean_chunk_text(self):
        import pymupdf

        from aura.pdf_engine import PDFEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "bilingual_paper.pdf"
            doc = pymupdf.open()

            p0 = doc.new_page()
            p0.insert_textbox(
                pymupdf.Rect(50, 50, 520, 220),
                "第一章介绍大语言模型与交叉熵损失函数在预训练阶段的作用。",
                fontname="china-s",
            )
            p1 = doc.new_page()
            p1.insert_textbox(
                pymupdf.Rect(50, 50, 520, 220),
                "Transformer架构的核心是自注意力机制，可结合 gpt-4o-mini 与 sqlite_vec.load 检索。",
                fontname="china-s",
            )
            p2 = doc.new_page()
            p2.insert_textbox(
                pymupdf.Rect(50, 50, 520, 220),
                "English appendix discusses self-atten-\ntion and back-\npropagation optimization.",
            )
            doc.set_toc([[1, "第一章", 1], [1, "第二章", 2], [1, "Appendix", 3]])
            doc.save(str(pdf_path))
            doc.close()

            cfg = EmbeddingConfig(dimension=3, chunk_size=512, chunk_overlap=64)
            rag = RAGService(cfg)
            rag._embedder = FakeEmbedder(3)
            rag._db_path = lambda _: Path(tmpdir) / "bilingual.db"

            engine = PDFEngine(pdf_path)
            try:
                indexed = asyncio.run(rag.build_index(engine, str(pdf_path)))
                assert indexed == 3
                assert rag.get_index_status(str(pdf_path)).ready is True

                # Hybrid retrieval with uniform vectors relies on FTS5 RRF ranking
                zh_hits = asyncio.run(rag.retrieve("什么是自注意力机制？", str(pdf_path), top_k=2))
                assert len(zh_hits) >= 1
                assert zh_hits[0].page_num == 1
                assert "自注意力机制" in zh_hits[0].text
                # Clean human-readable text without leaked bigram space tokens
                assert "自注 注意" not in zh_hits[0].text

                # Offline FTS fallback when embedder fails
                class _OfflineEmbedder(FakeEmbedder):
                    async def embed_query(self, text: str) -> list[float]:
                        raise RuntimeError("offline")

                rag._embedder = _OfflineEmbedder(3)
                hits_2char = asyncio.run(rag.retrieve("模型", str(pdf_path), top_k=2))
                assert len(hits_2char) == 1
                assert hits_2char[0].page_num == 0

                hits_code = asyncio.run(
                    rag.retrieve("How is sqlite_vec.load used with gpt-4o-mini?", str(pdf_path))
                )
                assert len(hits_code) >= 1
                assert hits_code[0].page_num == 1

                hits_dehyph = asyncio.run(rag.retrieve("backpropagation", str(pdf_path)))
                assert len(hits_dehyph) == 1
                assert hits_dehyph[0].page_num == 2
                assert "backpropagation" in hits_dehyph[0].text

                formatted = RAGService.format_context(zh_hits[:1])
                assert "--- p.2, 第二章 ---" in formatted
                assert "自注 注意" not in formatted
            finally:
                engine.close()
                rag.close()

    def test_legacy_v020_index_marks_stale_for_chunker_upgrade_and_fts_auto_heals(self):
        import numpy as np
        import sqlite_vec as _sqlite_vec

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("placeholder")
            db_path = Path(tmpdir) / "legacy_rag.db"
            mtime = str(book_path.stat().st_mtime_ns)

            # Simulate a v0.2.0 cached DB (has v0.2.0 metadata keys, no chunker_version, old FTS)
            raw = sqlite3.connect(str(db_path))
            raw.enable_load_extension(True)
            _sqlite_vec.load(raw)
            raw.enable_load_extension(False)
            raw.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            raw.execute(
                "CREATE TABLE chunks ("
                "  id INTEGER PRIMARY KEY, page INTEGER NOT NULL, section TEXT NOT NULL,"
                "  text TEXT NOT NULL, chunk_index INTEGER NOT NULL)"
            )
            raw.execute("CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[3])")
            raw.execute(
                "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, section, tokenize='unicode61')"
            )
            legacy_zh = "旧版缓存中的自注意力机制与大语言模型章节。"
            raw.execute(
                "INSERT INTO chunks VALUES (0, 0, 'Intro', ?, 0)",
                (legacy_zh,),
            )
            raw.execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (0, ?)",
                (np.array([1.0, 0.0, 0.0], dtype=np.float32),),
            )
            raw.execute("INSERT INTO chunks_fts VALUES (?, 'Intro')", (legacy_zh,))
            cfg = EmbeddingConfig(dimension=3)
            raw.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [
                    ("embedding_model", cfg.resolved_model),
                    ("embedding_dimension", "3"),
                    ("chunk_size", str(cfg.chunk_size)),
                    ("chunk_overlap", str(cfg.chunk_overlap)),
                    ("file_mtime", mtime),
                    ("chunk_count", "1"),
                ],
            )
            raw.commit()
            raw.close()

            rag = RAGService(cfg)
            rag._embedder = FakeEmbedder(3)
            rag._db_path = lambda _: db_path

            # Missing chunker_version marks legacy index stale so online runs rebuild cleanly
            status = rag.get_index_status(str(book_path))
            assert status.exists is True
            assert status.ready is False
            assert status.stale is True

            # Even before rebuild (e.g. offline), VectorStore auto-upgraded chunks_fts for CJK!
            pre_rebuild_hits = asyncio.run(rag.retrieve("什么是自注意力机制？", str(book_path)))
            assert len(pre_rebuild_hits) == 1
            assert pre_rebuild_hits[0].text == legacy_zh

            # Rebuilding updates chunker_version and marks index ready
            rebuilt = asyncio.run(rag.build_index(FakeEngine(book_path), str(book_path)))
            assert rebuilt > 0
            post_status = rag.get_index_status(str(book_path))
            assert post_status.ready is True
            assert post_status.stale is False
            rag.close()


class TestEmbeddingService:
    def test_ollama_omits_dimensions_kwarg_while_openai_includes_it(self, monkeypatch):
        recorded_calls: list[dict] = []

        async def _fake_aembedding(**kwargs):
            recorded_calls.append(kwargs)
            return SimpleNamespace(data=[{"index": 0, "embedding": [0.1, 0.2]}])

        monkeypatch.setattr("aura.embedding.aembedding", _fake_aembedding)

        ollama_svc = EmbeddingService(
            EmbeddingConfig(provider="ollama", model="nomic-embed-text", dimension=768)
        )
        openai_svc = EmbeddingService(
            EmbeddingConfig(
                provider="openai",
                model="text-embedding-3-small",
                api_key="sk-test",
                dimension=512,
            )
        )

        asyncio.run(ollama_svc.embed_query("hello"))
        asyncio.run(openai_svc.embed_query("hello"))

        assert "dimensions" not in recorded_calls[0]
        assert recorded_calls[0]["model"] == "ollama/nomic-embed-text"
        assert recorded_calls[1]["dimensions"] == 512

    def test_embed_texts_sorts_out_of_order_response_by_index(self, monkeypatch):
        async def _fake_aembedding(**kwargs):
            return SimpleNamespace(
                data=[
                    {"index": 2, "embedding": [3.0]},
                    {"index": 0, "embedding": [1.0]},
                    {"index": 1, "embedding": [2.0]},
                ]
            )

        monkeypatch.setattr("aura.embedding.aembedding", _fake_aembedding)
        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=1))

        vectors = asyncio.run(svc.embed_texts(["a", "b", "c"]))
        assert vectors == [[1.0], [2.0], [3.0]]

    def test_embed_texts_sorts_litellm_embedding_models_by_index(self, monkeypatch):
        async def _fake_aembedding(**kwargs):
            return SimpleNamespace(
                data=[
                    Embedding(embedding=[2.0], index=1, object="embedding"),
                    Embedding(embedding=[1.0], index=0, object="embedding"),
                ]
            )

        monkeypatch.setattr("aura.embedding.aembedding", _fake_aembedding)
        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=1))

        vectors = asyncio.run(svc.embed_texts(["first", "second"]))
        assert vectors == [[1.0], [2.0]]

    def test_embed_texts_preserves_order_when_index_missing(self, monkeypatch):
        async def _fake_aembedding(**kwargs):
            return SimpleNamespace(
                data=[
                    {"embedding": [9.0]},
                    {"embedding": [8.0]},
                ]
            )

        monkeypatch.setattr("aura.embedding.aembedding", _fake_aembedding)
        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=1))

        vectors = asyncio.run(svc.embed_texts(["first", "second"]))
        assert vectors == [[9.0], [8.0]]

    def test_embed_texts_raises_on_length_mismatch(self, monkeypatch):
        async def _short_aembedding(**kwargs):
            return SimpleNamespace(data=[{"index": 0, "embedding": [1.0]}])

        monkeypatch.setattr("aura.embedding.aembedding", _short_aembedding)
        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=1))

        with pytest.raises(ValueError, match="Expected 2 embeddings, got 1"):
            asyncio.run(svc.embed_texts(["a", "b"]))

    def test_embed_query_raises_on_empty_response(self, monkeypatch):
        async def _empty_aembedding(**kwargs):
            return SimpleNamespace(data=[])

        monkeypatch.setattr("aura.embedding.aembedding", _empty_aembedding)
        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=1))

        with pytest.raises(ValueError, match="no data"):
            asyncio.run(svc.embed_query("hello"))

    def test_embedding_module_defers_litellm_import_and_is_coroutine_fn(self, monkeypatch):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, inspect, aura.embedding as e; "
                "assert 'litellm' not in sys.modules; "
                "assert inspect.iscoroutinefunction(e.aembedding)",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert inspect.iscoroutinefunction(embedding_mod.aembedding)

        load_calls = 0

        async def _fake_real_aembedding(**kwargs):
            return SimpleNamespace(data=[{"index": 0, "embedding": [0.5, 0.25]}])

        def _fake_loader():
            nonlocal load_calls
            load_calls += 1
            embedding_mod._litellm_aembedding = _fake_real_aembedding
            return _fake_real_aembedding

        monkeypatch.setattr(embedding_mod, "_litellm_aembedding", None)
        monkeypatch.setattr(embedding_mod, "_load_litellm_aembedding", _fake_loader)

        svc = EmbeddingService(EmbeddingConfig(provider="ollama", dimension=2))
        assert asyncio.run(svc.embed_query("one")) == [0.5, 0.25]
        assert asyncio.run(svc.embed_query("two")) == [0.5, 0.25]
        assert load_calls == 1

    def test_dimensions_unsupported_fallback_latches_and_preserves_other_errors(self, monkeypatch):
        class UnsupportedParamsError(Exception):
            pass

        class BadRequestError(Exception):
            status_code = 400

        calls: list[dict] = []

        async def _reject_dimensions(**kwargs):
            calls.append(dict(kwargs))
            if "dimensions" in kwargs:
                raise BadRequestError("HTTP 400: Extra inputs are not permitted: dimensions")
            return SimpleNamespace(data=[{"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]}])

        monkeypatch.setattr("aura.embedding.aembedding", _reject_dimensions)
        svc = EmbeddingService(
            EmbeddingConfig(
                provider="openai",
                model="bge-m3",
                api_key="sk-compat",
                dimension=1536,
            )
        )
        assert svc.supports_dimensions is True

        vec1 = asyncio.run(svc.embed_query("first"))
        assert vec1 == [0.1, 0.2, 0.3, 0.4]
        assert svc.supports_dimensions is False
        assert len(calls) == 2
        assert calls[0]["dimensions"] == 1536
        assert "dimensions" not in calls[1]

        # Next call omits dimensions immediately without a failing request
        vec2 = asyncio.run(svc.embed_query("second"))
        assert vec2 == [0.1, 0.2, 0.3, 0.4]
        assert len(calls) == 3
        assert "dimensions" not in calls[2]

        # UnsupportedParamsError is also caught
        calls_u: list[dict] = []

        async def _raise_unsupported(**kwargs):
            calls_u.append(dict(kwargs))
            if "dimensions" in kwargs:
                raise UnsupportedParamsError("param not supported")
            return SimpleNamespace(data=[{"index": 0, "embedding": [1.0, 2.0]}])

        monkeypatch.setattr("aura.embedding.aembedding", _raise_unsupported)
        svc_u = EmbeddingService(
            EmbeddingConfig(provider="openai", model="custom-emb", api_key="sk-1", dimension=512)
        )
        assert asyncio.run(svc_u.embed_query("q")) == [1.0, 2.0]
        assert svc_u.supports_dimensions is False
        assert len(calls_u) == 2

        # Unrelated BadRequestError must NOT be swallowed
        async def _unrelated_400(**kwargs):
            raise BadRequestError("input array must not be empty")

        monkeypatch.setattr("aura.embedding.aembedding", _unrelated_400)
        svc_err = EmbeddingService(
            EmbeddingConfig(provider="openai", model="custom-emb", api_key="sk-1", dimension=512)
        )
        with pytest.raises(BadRequestError, match="input array"):
            asyncio.run(svc_err.embed_query("q"))
        assert svc_err.supports_dimensions is True

    def test_rag_adapts_vector_store_dimension_when_provider_returns_different_dim(
        self, monkeypatch
    ):
        class _Http400Error(Exception):
            status_code = 400

        async def _compat_aembedding(**kwargs):
            if "dimensions" in kwargs:
                raise _Http400Error("Unknown parameter: 'dimensions'")
            inputs = kwargs["input"]
            return SimpleNamespace(
                data=[
                    {"index": idx, "embedding": [1.0, 0.5, 0.25, float(idx + 1)]}
                    for idx in range(len(inputs))
                ]
            )

        monkeypatch.setattr("aura.embedding.aembedding", _compat_aembedding)

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("content")
            db_path = Path(tmpdir) / "compat.db"

            # Pre-populate db_path with default 1536-d vec_chunks schema
            stale_store = VectorStore(db_path, dimension=1536)
            stale_store.clear()
            stale_store.close()

            cfg = EmbeddingConfig(
                provider="openai",
                model="bge-m3",
                api_key="sk-compat",
                dimension=1536,
            )
            rag = RAGService(cfg)
            rag._db_path = lambda _: db_path
            engine = FakeEngine(book_path)

            count = asyncio.run(rag.build_index(engine, str(book_path)))
            status = rag.get_index_status(str(book_path))
            hits = asyncio.run(rag.retrieve("Paragraph", str(book_path)))
            rag.close()

            assert count > 0
            assert status.ready is True
            assert status.stale is False
            assert len(hits) > 0

            raw = sqlite3.connect(str(db_path))
            vec_sql = raw.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'vec_chunks'"
            ).fetchone()[0]
            actual_dim_meta = raw.execute(
                "SELECT value FROM metadata WHERE key = 'actual_embedding_dimension'"
            ).fetchone()[0]
            raw.close()
            assert "float[4]" in vec_sql
            assert actual_dim_meta == "4"


class TestEmbedBackoffAndCancellation:
    def test_exponential_backoff_delays_and_time_sleep_vs_cancel_event(self, monkeypatch):
        assert [_retry_backoff_delay(i) for i in range(6)] == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]

        recorded_sleeps: list[float] = []
        monkeypatch.setattr("aura.rag.time.sleep", lambda d: recorded_sleeps.append(d))

        class _RateLimit429(Exception):
            status_code = 429

        class _RetryThenSucceedEmbedder:
            def __init__(self) -> None:
                self.attempts = 0

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                self.attempts += 1
                if self.attempts <= 3:
                    raise _RateLimit429("429 Too Many Requests")
                if self.attempts == 4:
                    raise ConnectionError("connection reset by peer")
                return [[1.0, 0.0, 0.0] for _ in texts]

            async def embed_query(self, text: str) -> list[float]:
                return [1.0, 0.0, 0.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            embedder = _RetryThenSucceedEmbedder()
            rag._embedder = embedder
            rag._db_path = lambda _: Path(tmpdir) / "retry.db"

            # Without cancel_event -> uses time.sleep with exponential backoff 0.5, 1.0, 2.0, 4.0
            count = asyncio.run(rag.build_index(FakeEngine(book_path), str(book_path)))
            rag.close()

            assert count > 0
            assert embedder.attempts == 5
            assert recorded_sleeps == [0.5, 1.0, 2.0, 4.0]

    def test_backoff_sleep_via_cancel_event_wakes_immediately_on_cancel(self):
        class _Always429Embedder:
            def __init__(self) -> None:
                self.attempts = 0

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                self.attempts += 1
                raise RuntimeError("HTTP 429 rate limit exceeded")

            async def embed_query(self, text: str) -> list[float]:
                return [1.0, 0.0, 0.0]

        cancel_event = threading.Event()

        def _trigger_cancel_soon() -> None:
            time.sleep(0.05)
            cancel_event.set()

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = Path(tmpdir) / "book.pdf"
            book_path.write_text("test")
            rag = RAGService(EmbeddingConfig(provider="openai", dimension=3))
            rag._embedder = _Always429Embedder()
            rag._db_path = lambda _: Path(tmpdir) / "cancel_backoff.db"

            timer_thread = threading.Thread(target=_trigger_cancel_soon, daemon=True)
            start = time.monotonic()
            timer_thread.start()
            count = asyncio.run(
                rag.build_index(
                    FakeEngine(book_path),
                    str(book_path),
                    cancel_event=cancel_event,
                )
            )
            elapsed = time.monotonic() - start
            timer_thread.join(timeout=1.0)
            rag.close()

            assert count == 0
            # Backoff delay is 0.5s+, but cancel_event.set() at 50ms wakes immediately!
            assert elapsed < 0.35
