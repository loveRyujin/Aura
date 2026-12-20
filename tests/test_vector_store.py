"""Tests for vector_store.py - SQLite vector storage."""

import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from aura.chunker import Chunk
from aura.vector_store import SearchResult, VectorStore, _build_fts_query


class TestSearchResult:
    """Tests for the SearchResult dataclass."""

    def test_create(self):
        result = SearchResult(
            text="Sample text",
            page_num=5,
            section="Chapter 1",
            distance=0.1,
        )
        assert result.text == "Sample text"
        assert result.page_num == 5
        assert result.section == "Chapter 1"
        assert result.distance == 0.1


class TestVectorStore:
    """Tests for the VectorStore class."""

    def test_create_and_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=512)
            assert store._db_path == db_path
            assert store._dimension == 512
            store.close()

    def test_is_indexed_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=512)
            assert store.is_indexed() is False
            store.close()

    def test_add_chunks_and_is_indexed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [
                Chunk(text="First chunk", page_num=0, section="Intro", chunk_index=0),
                Chunk(text="Second chunk", page_num=1, section="Intro", chunk_index=1),
            ]
            embeddings = [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]

            store.add_chunks(chunks, embeddings)
            assert store.is_indexed() is True
            store.close()

    def test_search_returns_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [
                Chunk(text="Cat sitting", page_num=0, section="Animals", chunk_index=0),
                Chunk(text="Dog running", page_num=1, section="Animals", chunk_index=1),
            ]
            embeddings = [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
            store.add_chunks(chunks, embeddings)

            # Search for something similar to first chunk
            results = store.search([0.9, 0.1, 0.0], top_k=1)

            assert len(results) >= 1
            assert results[0].text == "Cat sitting"
            store.close()

    def test_search_top_k(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [
                Chunk(text=f"Chunk {i}", page_num=i, section="Section", chunk_index=i)
                for i in range(10)
            ]
            # Create embeddings that will rank chunk 0 highest for query [1, 0, 0]
            embeddings = [[1.0 - i * 0.05, 0.1, 0.1] for i in range(10)]
            store.add_chunks(chunks, embeddings)

            results = store.search([1.0, 0.0, 0.0], top_k=3)
            assert len(results) == 3
            store.close()

    def test_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [
                Chunk(text="Test chunk", page_num=0, section="Test", chunk_index=0),
            ]
            embeddings = [[1.0, 0.0, 0.0]]
            store.add_chunks(chunks, embeddings)

            assert store.is_indexed() is True
            store.clear()
            assert store.is_indexed() is False
            store.close()

    def test_close_multiple_times(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)
            store.close()
            # Should not raise
            store.close()

    def test_search_empty_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            results = store.search([1.0, 0.0, 0.0], top_k=5)
            assert results == []
            store.close()

    def test_search_result_attributes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [
                Chunk(text="Test text", page_num=5, section="Chapter 1", chunk_index=0),
            ]
            embeddings = [[1.0, 0.0, 0.0]]
            store.add_chunks(chunks, embeddings)

            results = store.search([1.0, 0.0, 0.0], top_k=1)
            assert len(results) == 1
            result = results[0]
            assert result.text == "Test text"
            assert result.page_num == 5
            assert result.section == "Chapter 1"
            store.close()

    def test_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "subdir" / "test.db"
            store = VectorStore(db_path, dimension=3)
            # Add some data to trigger connection and directory creation
            chunks = [Chunk(text="test", page_num=0, section="test", chunk_index=0)]
            embeddings = [[1.0, 0.0, 0.0]]
            store.add_chunks(chunks, embeddings)
            # Should create the directory
            assert db_path.parent.exists()
            store.close()

    def test_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            store.set_metadata("file_mtime", "123")
            store.set_metadata("chunk_count", "8")

            assert store.get_metadata("file_mtime") == "123"
            assert store.get_metadata("chunk_count") == "8"
            store.close()

    def test_clear_removes_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)

            chunks = [Chunk(text="test", page_num=0, section="test", chunk_index=0)]
            embeddings = [[1.0, 0.0, 0.0]]
            store.add_chunks(chunks, embeddings)
            store.set_metadata("file_mtime", "123")

            store.clear()

            assert store.get_metadata("file_mtime") is None
            store.close()

    def test_clear_recreates_vec_table_on_dimension_change(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"

            store_3d = VectorStore(db_path, dimension=3)
            store_3d.add_chunks(
                [Chunk(text="old", page_num=0, section="S1", chunk_index=0)],
                [[1.0, 0.0, 0.0]],
            )
            store_3d.close()

            store_4d = VectorStore(db_path, dimension=4)
            store_4d.clear()
            store_4d.add_chunks(
                [Chunk(text="new", page_num=0, section="S2", chunk_index=0)],
                [[0.0, 1.0, 0.0, 0.0]],
            )

            results = store_4d.search([0.0, 1.0, 0.0, 0.0], top_k=1)
            assert len(results) == 1
            assert results[0].text == "new"
            store_4d.close()

    def test_concurrent_operations_are_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)
            store.add_chunks(
                [Chunk(text="concurrent", page_num=0, section="S1", chunk_index=0)],
                [[1.0, 0.0, 0.0]],
            )

            def _worker(idx: int) -> tuple[bool, str | None, int]:
                store.set_metadata("worker", str(idx))
                indexed = store.is_indexed()
                val = store.get_metadata("worker")
                hits = store.search([1.0, 0.0, 0.0], top_k=1)
                return indexed, val, len(hits)

            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(_worker, range(12)))

            assert all(
                indexed and val is not None and count == 1 for indexed, val, count in outcomes
            )
            store.close()

    def test_fts_search_and_punctuation_safety(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = VectorStore(db_path, dimension=3)
            chunks = [
                Chunk(
                    text="Overview of neural networks in general.",
                    page_num=0,
                    section="Intro",
                    chunk_index=0,
                ),
                Chunk(
                    text="Use calculate_loss_v2(y_hat, y) for cross entropy.",
                    page_num=4,
                    section="Loss Functions",
                    chunk_index=1,
                ),
            ]
            embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            store.add_chunks(chunks, embeddings)

            hits = store.search_fts("calculate_loss_v2()", top_k=3)
            assert len(hits) == 1
            assert hits[0].page_num == 4
            assert "calculate_loss_v2" in hits[0].text

            # Operators, quotes, and unmatched punctuation never raise FTS syntax errors
            assert store.search_fts('"(foo OR AND NEAR * ^"', top_k=3) == []
            assert store.search_fts("!!! ??? ---", top_k=3) == []

            store.clear()
            assert store.search_fts("calculate_loss_v2", top_k=3) == []
            store.close()

    def test_fts_auto_backfills_legacy_database(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.db"
            store = VectorStore(db_path, dimension=3)
            store.add_chunks(
                [
                    Chunk(
                        text="Eigenvalue decomposition theorem",
                        page_num=2,
                        section="Linear Algebra",
                        chunk_index=0,
                    )
                ],
                [[1.0, 0.0, 0.0]],
            )
            store.close()

            # Simulate an older DB whose chunks_fts table was never populated
            raw = sqlite3.connect(str(db_path))
            raw.execute("DROP TABLE chunks_fts")
            raw.commit()
            raw.close()

            reopened = VectorStore(db_path, dimension=3)
            hits = reopened.search_fts("Eigenvalue", top_k=3)
            assert len(hits) == 1
            assert hits[0].page_num == 2
            reopened.close()

    def test_hybrid_search_rrf_boosts_keyword_matches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "hybrid.db"
            store = VectorStore(db_path, dimension=3)
            chunks = [
                Chunk(
                    text="General introduction without the specific identifier.",
                    page_num=0,
                    section="Intro",
                    chunk_index=0,
                ),
                Chunk(
                    text="Detailed formula using ALPHA_BETA_99 matrix scaling.",
                    page_num=7,
                    section="Appendix",
                    chunk_index=1,
                ),
            ]
            # Vector distances slightly favor chunk 0, while exact token ALPHA_BETA_99 hits chunk 1 strongly.
            # Notice chunk 0 ranks #1 in vec (score 1/61), chunk 1 ranks #2 in vec (1/62) + #1 in FTS (1/61).
            embeddings = [[1.0, 0.0, 0.0], [0.85, 0.2, 0.0]]
            store.add_chunks(chunks, embeddings)

            hits = store.search_hybrid(
                "ALPHA_BETA_99 scaling",
                [1.0, 0.0, 0.0],
                top_k=2,
            )
            assert len(hits) == 2
            assert hits[0].page_num == 7
            assert "ALPHA_BETA_99" in hits[0].text
            assert hits[0].distance > 0
            store.close()

    def test_add_chunks_ndarray_atomic_metadata_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "atomic.db"
            store = VectorStore(db_path, dimension=3)
            chunks = [
                Chunk(text="Alpha chunk", page_num=0, section="S1", chunk_index=0),
                Chunk(text="Beta chunk", page_num=1, section="S2", chunk_index=1),
            ]
            arr = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

            # Length mismatch raises before touching the database
            with pytest.raises(ValueError, match="length mismatch"):
                store.add_chunks(chunks, arr[:1], metadata={"chunk_count": "2"})
            assert store.is_indexed() is False
            assert store.get_all_metadata() == {}

            # Dimension mismatch inside vec_chunks rolls back chunks & metadata atomically
            bad_arr = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            with pytest.raises(sqlite3.OperationalError):
                store.add_chunks(chunks, bad_arr, metadata={"chunk_count": "2"})
            assert store.is_indexed() is False
            assert store.get_all_metadata() == {}

            # Valid float32 ndarray + metadata commits together in one transaction
            store.add_chunks(chunks, arr, metadata={"chunk_count": "2", "embedding_model": "m"})
            assert store.is_indexed() is True
            assert store.get_all_metadata() == {"chunk_count": "2", "embedding_model": "m"}
            assert store.search([1.0, 0.0, 0.0], top_k=1)[0].text == "Alpha chunk"
            # Non-contiguous strided float32 view also works cleanly for vector search
            strided_query = np.array([1.0, 99.0, 0.0, 99.0, 0.0, 99.0], dtype=np.float32)[::2]
            assert not strided_query.flags["C_CONTIGUOUS"]
            assert store.search(strided_query, top_k=1)[0].text == "Alpha chunk"  # type: ignore[arg-type]
            store.close()

    def test_search_hybrid_and_fts_skip_dangling_rowids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "dangling.db"
            store = VectorStore(db_path, dimension=3)
            chunks = [
                Chunk(text="Ghost keyword token", page_num=0, section="S1", chunk_index=0),
                Chunk(text="Surviving keyword token", page_num=1, section="S2", chunk_index=1),
            ]
            store.add_chunks(chunks, [[1.0, 0.0, 0.0], [0.8, 0.2, 0.0]])

            # Simulate a corrupted DB where rowid 0 was removed from chunks only
            conn = store._get_conn()
            conn.execute("DELETE FROM chunks WHERE id = 0")
            conn.commit()

            fts_hits = store.search_fts("keyword token", top_k=5)
            assert [h.text for h in fts_hits] == ["Surviving keyword token"]

            hybrid_hits = store.search_hybrid("keyword token", [1.0, 0.0, 0.0], top_k=5)
            assert [h.text for h in hybrid_hits] == ["Surviving keyword token"]
            store.close()

    def test_cjk_fts_1char_2char_multichar_conversational_and_clean_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cjk.db"
            store = VectorStore(db_path, dimension=3)
            raw_cjk_chunk = (
                "Transformer架构的核心是自注意力机制（Self-Attention），"
                "能够并行捕捉长距离上下文依赖。"
            )
            raw_loss_chunk = "训练目标采用交叉熵损失\n函数，结合反向传播更新大语言模型参数。"
            raw_noise_chunk = "今天没有什么特别需要注意的事项，只是普通说明。"
            chunks = [
                Chunk(text=raw_cjk_chunk, page_num=0, section="架构设计", chunk_index=0),
                Chunk(text=raw_loss_chunk, page_num=1, section="训练目标", chunk_index=1),
                Chunk(text=raw_noise_chunk, page_num=2, section="附录", chunk_index=2),
            ]
            embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            store.add_chunks(chunks, embeddings)

            # 1-char CJK query
            hits_1 = store.search_fts("熵", top_k=3)
            assert len(hits_1) == 1
            assert hits_1[0].page_num == 1
            assert hits_1[0].text == raw_loss_chunk

            # 2-char CJK queries (including bigram split across PDF single-\n line wrap "损失\n函数")
            hits_model = store.search_fts("模型", top_k=3)
            assert len(hits_model) == 1
            assert hits_model[0].page_num == 1
            assert hits_model[0].text == raw_loss_chunk

            hits_fn = store.search_fts("函数", top_k=3)
            assert len(hits_fn) == 1
            assert hits_fn[0].page_num == 1

            # 4-char CJK phrase ranks exact multi-bigram match #1 above incidental "注意"
            hits_attn = store.search_fts("注意力机制", top_k=3)
            assert len(hits_attn) >= 1
            assert hits_attn[0].page_num == 0
            assert hits_attn[0].text == raw_cjk_chunk

            # Full conversational Chinese questions strip filler (什么/是/的/如何/吗) and hit #1
            hits_q1 = store.search_fts("什么是自注意力机制？", top_k=3)
            assert len(hits_q1) >= 1
            assert hits_q1[0].page_num == 0
            # Original human-readable text in chunks is 100% untouched (no bigram spam)
            assert hits_q1[0].text == raw_cjk_chunk

            hits_q2 = store.search_fts("如何计算交叉熵损失函数吗？", top_k=3)
            assert len(hits_q2) >= 1
            assert hits_q2[0].page_num == 1
            assert hits_q2[0].text == raw_loss_chunk

            # Section CJK tokens are also searchable
            hits_sec = store.search_fts("架构设计", top_k=3)
            assert hits_sec[0].page_num == 0
            store.close()

    def test_compound_identifiers_and_stop_word_filtering(self):
        # Verify stop-words are stripped so high-signal identifiers fit within the query budget
        q_en = _build_fts_query(
            "What is the primary role of sqlite_vec.load when using the gpt-4o-mini model in v0.2.0?"
        )
        for stop in ('"what"', '"is"', '"the"', '"of"', '"when"', '"in"'):
            assert stop not in q_en
        assert '"sqlite_vec.load"' in q_en
        assert '"gpt-4o-mini"' in q_en
        assert '"v0.2.0"' in q_en

        q_zh = _build_fts_query("Transformer架构的核心是什么？为什么它的目的是加速推理吗？")
        assert '"什么"' not in q_zh
        assert '"为什么"' not in q_zh
        assert '"transformer"' in q_zh
        assert '"架构"' in q_zh
        assert '"核心"' in q_zh
        assert '"目的"' in q_zh

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ident.db"
            store = VectorStore(db_path, dimension=3)
            chunks = [
                Chunk(
                    text="Generic mini overview of gpt models and version 2 release notes.",
                    page_num=0,
                    section="General",
                    chunk_index=0,
                ),
                Chunk(
                    text="Configure default model gpt-4o-mini and press Ctrl+T to switch.",
                    page_num=1,
                    section="Config",
                    chunk_index=1,
                ),
                Chunk(
                    text="Call sqlite_vec.load(conn) inside aura/vector_store.py for v0.2.0.",
                    page_num=2,
                    section="Storage",
                    chunk_index=2,
                ),
            ]
            store.add_chunks(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

            hits_model = store.search_fts("What is gpt-4o-mini?", top_k=3)
            assert hits_model[0].page_num == 1
            assert "gpt-4o-mini" in hits_model[0].text

            hits_key = store.search_fts("Ctrl+T", top_k=3)
            assert len(hits_key) == 1
            assert hits_key[0].page_num == 1

            hits_code = store.search_fts("How does sqlite_vec.load work in v0.2.0?", top_k=3)
            assert hits_code[0].page_num == 2
            assert "sqlite_vec.load" in hits_code[0].text

            # Sub-part queries also hit compound identifiers
            hits_sub = store.search_fts("sqlite_vec", top_k=3)
            assert len(hits_sub) == 1
            assert hits_sub[0].page_num == 2
            store.close()

    def test_auto_upgrades_legacy_v020_unicode61_fts_index(self):
        import sqlite_vec as _sqlite_vec

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "v020_legacy.db"
            # Build an authentic v0.2.0 database manually with un-segmented unicode61 chunks_fts
            raw = sqlite3.connect(str(db_path))
            raw.enable_load_extension(True)
            _sqlite_vec.load(raw)
            raw.enable_load_extension(False)
            raw.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            raw.execute(
                "CREATE TABLE chunks ("
                "  id INTEGER PRIMARY KEY,"
                "  page INTEGER NOT NULL,"
                "  section TEXT NOT NULL,"
                "  text TEXT NOT NULL,"
                "  chunk_index INTEGER NOT NULL"
                ")"
            )
            raw.execute("CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[3])")
            raw.execute(
                "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, section, tokenize='unicode61')"
            )
            legacy_text = "Transformer架构的核心是自注意力机制，推荐搭配 gpt-4o-mini 模型。"
            raw.execute(
                "INSERT INTO chunks (id, page, section, text, chunk_index) VALUES (0, 3, '核心章节', ?, 0)",
                (legacy_text,),
            )
            raw.execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (0, ?)",
                (np.array([1.0, 0.0, 0.0], dtype=np.float32),),
            )
            raw.execute(
                "INSERT INTO chunks_fts (rowid, text, section) VALUES (0, ?, '核心章节')",
                (legacy_text,),
            )
            raw.executemany(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                [("chunk_count", "1"), ("embedding_model", "openai/text-embedding-3-small")],
            )
            raw.commit()

            # Confirm v0.2.0 FTS had 0 hits on 2-char/multi-char Chinese queries before upgrade
            pre_hits = raw.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"注意力机制\"'"
            ).fetchall()
            assert pre_hits == []
            raw.close()

            # Reopening with VectorStore transparently upgrades chunks_fts in-place
            upgraded = VectorStore(db_path, dimension=3)
            assert upgraded.get_all_metadata() == {
                "chunk_count": "1",
                "embedding_model": "openai/text-embedding-3-small",
            }
            hits_zh = upgraded.search_fts("什么是自注意力机制？", top_k=3)
            assert len(hits_zh) == 1
            assert hits_zh[0].page_num == 3
            assert hits_zh[0].text == legacy_text

            hits_2char = upgraded.search_fts("模型", top_k=3)
            assert len(hits_2char) == 1
            assert hits_2char[0].text == legacy_text

            hits_ident = upgraded.search_fts("gpt-4o-mini", top_k=3)
            assert len(hits_ident) == 1
            assert hits_ident[0].text == legacy_text
            upgraded.close()
