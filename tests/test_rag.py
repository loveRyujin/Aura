"""Tests for rag.py - index status and rebuild behavior."""

import asyncio
import os
import tempfile
import threading
from pathlib import Path

from aura.config import EmbeddingConfig
from aura.rag import RAGService, RetrievedChunk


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
