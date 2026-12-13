"""Vector store — sqlite-vec backed chunk storage and similarity search."""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sqlite_vec

from aura.chunker import Chunk


@dataclass
class SearchResult:
    text: str
    page_num: int
    section: str
    distance: float


def _build_fts_query(query: str) -> str:
    """Extract safe FTS5 OR terms from an arbitrary user query string."""
    raw_tokens = re.findall(r"[0-9A-Za-z_]+|[\u4e00-\u9fff]+|\w+", query)
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw_tokens:
        if not tok or tok in seen:
            continue
        seen.add(tok)
        escaped = tok.replace('"', '""')
        terms.append(f'"{escaped}"')
        if len(terms) >= 16:
            break
    return " OR ".join(terms)


class VectorStore:
    """Wraps a SQLite database with sqlite-vec for vector similarity search."""

    def __init__(self, db_path: Path, dimension: int) -> None:
        self._db_path = db_path
        self._dimension = dimension
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    def _get_conn(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                self._conn = conn
                self._ensure_schema()
            return self._conn

    def _create_vec_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
            f"  embedding float[{self._dimension}]"
            f")"
        )

    def _create_fts_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
            "  text,"
            "  section,"
            "  tokenize='unicode61'"
            ")"
        )

    def _ensure_schema(self) -> None:
        conn = self._conn
        assert conn is not None
        conn.execute(
            "CREATE TABLE IF NOT EXISTS metadata ("
            "  key TEXT PRIMARY KEY,"
            "  value TEXT NOT NULL"
            ")"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "  id INTEGER PRIMARY KEY,"
            "  page INTEGER NOT NULL,"
            "  section TEXT NOT NULL,"
            "  text TEXT NOT NULL,"
            "  chunk_index INTEGER NOT NULL"
            ")"
        )
        self._create_vec_table(conn)
        self._create_fts_table(conn)
        chunk_row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        if chunk_row and chunk_row[0] > 0:
            fts_row = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()
            if not fts_row or fts_row[0] == 0:
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, text, section) "
                    "SELECT id, text, section FROM chunks"
                )
        conn.commit()

    def is_indexed(self) -> bool:
        with self._lock:
            if not self._db_path.exists():
                return False
            conn = self._get_conn()
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return bool(row and row[0] > 0)

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        with self._lock:
            conn = self._get_conn()
            for chunk, emb in zip(chunks, embeddings, strict=True):
                rowid = chunk.chunk_index
                conn.execute(
                    "INSERT INTO chunks (id, page, section, text, chunk_index) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (rowid, chunk.page_num, chunk.section, chunk.text, rowid),
                )
                vec = np.array(emb, dtype=np.float32)
                conn.execute(
                    "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                    (rowid, vec),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, text, section) VALUES (?, ?, ?)",
                    (rowid, chunk.text, chunk.section),
                )
            conn.commit()

    def set_metadata(self, key: str, value: str) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            conn.commit()

    def get_metadata(self, key: str) -> str | None:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (key,),
            ).fetchone()
            return row[0] if row else None

    def _search_vec_rows(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[tuple[int, SearchResult]]:
        if top_k <= 0:
            return []
        conn = self._get_conn()
        query_vec = np.array(query_embedding, dtype=np.float32)
        rows = conn.execute(
            "SELECT v.rowid, v.distance, c.text, c.page, c.section "
            "FROM vec_chunks v "
            "JOIN chunks c ON c.id = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ?",
            (query_vec, top_k),
        ).fetchall()
        return [
            (
                int(row[0]),
                SearchResult(
                    text=row[2],
                    page_num=row[3],
                    section=row[4],
                    distance=float(row[1]),
                ),
            )
            for row in rows
        ]

    def _search_fts_rows(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[int, SearchResult]]:
        if top_k <= 0:
            return []
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT f.rowid, bm25(chunks_fts) AS rank, c.text, c.page, c.section "
                "FROM chunks_fts f "
                "JOIN chunks c ON c.id = f.rowid "
                "WHERE chunks_fts MATCH ? "
                "ORDER BY rank "
                "LIMIT ?",
                (fts_query, top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            (
                int(row[0]),
                SearchResult(
                    text=row[2],
                    page_num=row[3],
                    section=row[4],
                    distance=float(row[1]),
                ),
            )
            for row in rows
        ]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        with self._lock:
            return [res for _, res in self._search_vec_rows(query_embedding, top_k)]

    def search_fts(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Full-text keyword search over indexed chunks using SQLite FTS5."""
        with self._lock:
            return [res for _, res in self._search_fts_rows(query, top_k)]

    def search_hybrid(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """Combine vector similarity and FTS5 rankings using Reciprocal Rank Fusion."""
        with self._lock:
            if top_k <= 0:
                return []
            candidate_k = max(top_k * 3, 15)
            vec_hits = self._search_vec_rows(query_embedding, candidate_k)
            fts_hits = self._search_fts_rows(query, candidate_k)

            scores: dict[int, float] = {}
            results_by_id: dict[int, SearchResult] = {}
            vec_rank: dict[int, int] = {}

            for rank, (rowid, res) in enumerate(vec_hits, start=1):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (rrf_k + rank)
                results_by_id[rowid] = res
                vec_rank[rowid] = rank

            for rank, (rowid, res) in enumerate(fts_hits, start=1):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (rrf_k + rank)
                results_by_id.setdefault(rowid, res)

            ranked_ids = sorted(
                scores.keys(),
                key=lambda rid: (
                    -scores[rid],
                    vec_rank.get(rid, candidate_k + 1),
                    rid,
                ),
            )[:top_k]

            fused: list[SearchResult] = []
            for rid in ranked_ids:
                base = results_by_id[rid]
                fused.append(
                    SearchResult(
                        text=base.text,
                        page_num=base.page_num,
                        section=base.section,
                        distance=round(1.0 / (1.0 + scores[rid]), 6),
                    )
                )
            return fused

    def clear(self) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM chunks")
            conn.execute("DROP TABLE IF EXISTS vec_chunks")
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute("DELETE FROM metadata")
            self._create_vec_table(conn)
            self._create_fts_table(conn)
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
