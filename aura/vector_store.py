"""Vector store — sqlite-vec backed chunk storage and similarity search."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sqlite_vec

from aura.chunker import Chunk

FTS_VERSION = "2"
_FTS_TOKENIZER = "unicode61 tokenchars '_-+./'"
_MAX_FTS_QUERY_TERMS = 20

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_CJK_SINGLE_WRAP_RE = re.compile(
    r"(?<=[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])[ \t]*\r?\n[ \t]*"
    r"(?=[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])"
)
_TOKEN_SCAN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+"
    r"|[0-9A-Za-z_]+(?:\+\+|(?:[._+\-/]+[0-9A-Za-z_]+)+)?"
    r"|[^\W_]+"
)

_EN_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_CJK_QUESTION_SPLIT_RE = re.compile(
    r"请问|为什么|是什么|什么是|有哪些|有什么|指的是|讲的是|意思是|怎么|怎样|如何|哪些|哪个|哪里|什么|为何|是否"
)
_CJK_PARTICLE_SPLIT_RE = re.compile(
    r"(?<=[\u3400-\u4dbf\u4e00-\u9fff]{2})[的是](?=[\u3400-\u4dbf\u4e00-\u9fff]{2})"
)
_CJK_DEMO_PREFIX_RE = re.compile(
    r"^(?:这|那|它|本|该)(?:个|些|段|篇|章|节|书|文)?(?:的|是)"
)
_CJK_STOP_CHARS: frozenset[str] = frozenset(
    {"的", "了", "吗", "呢", "吧", "啊", "呀", "是", "么", "啦"}
)
_CJK_STOP_BIGRAMS: frozenset[str] = frozenset(
    {
        "什么",
        "怎么",
        "怎样",
        "如何",
        "哪些",
        "哪个",
        "哪里",
        "为何",
        "请问",
        "是否",
        "这个",
        "那个",
        "这些",
        "那些",
        "我们",
        "你们",
        "他们",
    }
)
_CJK_KEEP_DE_WORDS: frozenset[str] = frozenset({"目的", "标的", "有的", "的确"})


@dataclass
class SearchResult:
    text: str
    page_num: int
    section: str
    distance: float


def _expand_compound_parts(token_lower: str) -> list[str]:
    """Return unique sub-parts for dotted/hyphenated/underscored compound identifiers."""
    if not any(ch in token_lower for ch in "._-/+"):
        return []

    parts: list[str] = []
    seen = {token_lower}

    stripped = token_lower.strip("_")
    if len(stripped) >= 2 and stripped not in seen:
        seen.add(stripped)
        parts.append(stripped)

    for sub in re.split(r"[.\-/+]+", token_lower):
        sub_clean = sub.strip("_")
        if len(sub_clean) >= 2 and sub_clean not in seen:
            seen.add(sub_clean)
            parts.append(sub_clean)

    for sub in re.split(r"[._\-/+]+", token_lower):
        if len(sub) >= 2 and sub not in seen:
            seen.add(sub)
            parts.append(sub)

    return parts


def _normalize_fts_text(text: str) -> str:
    """Pre-tokenize text for FTS5 indexing while keeping original `chunks.text` untouched.

    - Contiguous CJK runs of length >= 2 emit overlapping character bigrams plus unigrams
      (and 1-char CJK runs emit the single character).
    - Compound code/model identifiers (e.g. `gpt-4o-mini`, `sqlite_vec.load`, `Ctrl+T`)
      emit both the exact compound token and its alphanumeric sub-parts.
    """
    if not text:
        return ""
    prepared = _CJK_SINGLE_WRAP_RE.sub("", text)
    tokens: list[str] = []
    for match in _TOKEN_SCAN_RE.finditer(prepared):
        tok = match.group(0)
        if _CJK_RUN_RE.fullmatch(tok):
            if len(tok) == 1:
                tokens.append(tok)
            else:
                for i in range(len(tok) - 1):
                    tokens.append(tok[i : i + 2])
                tokens.extend(tok)
        else:
            low = tok.lower()
            if not low.strip("_+-./"):
                continue
            tokens.append(low)
            tokens.extend(_expand_compound_parts(low))
    return " ".join(tokens)


def _extract_cjk_query_terms(run: str) -> tuple[list[str], list[str]]:
    """Extract content CJK bigrams (or 1-char unigram) and raw fallback terms from *run*."""
    fallback = [run] if len(run) == 1 else [run[i : i + 2] for i in range(len(run) - 1)]
    trimmed = re.sub(r"[吗呢吧啊呀啦]+$", "", run) if len(run) > 1 else run

    content: list[str] = []
    for clause in _CJK_QUESTION_SPLIT_RE.split(trimmed):
        if not clause:
            continue
        pref = _CJK_DEMO_PREFIX_RE.match(clause)
        if pref is not None and len(clause) - pref.end() >= 2:
            clause = clause[pref.end() :]
        for seg in _CJK_PARTICLE_SPLIT_RE.split(clause):
            if not seg:
                continue
            if seg not in _CJK_KEEP_DE_WORDS:
                seg = seg.lstrip("的了是吗呢吧啊呀")
                if seg not in _CJK_KEEP_DE_WORDS:
                    seg = seg.rstrip("的了是吗呢吧啊呀")
            if not seg:
                continue
            if len(seg) == 1:
                if seg not in _CJK_STOP_CHARS:
                    content.append(seg)
            else:
                for i in range(len(seg) - 1):
                    bigram = seg[i : i + 2]
                    if bigram not in _CJK_STOP_BIGRAMS:
                        content.append(bigram)
    return content, fallback


def _build_fts_query(query: str) -> str:
    """Extract safe, stop-word-filtered FTS5 OR terms from an arbitrary user query string."""
    primary: list[str] = []
    secondary: list[str] = []
    cjk_fallbacks: list[str] = []

    for match in _TOKEN_SCAN_RE.finditer(query):
        tok = match.group(0)
        if _CJK_RUN_RE.fullmatch(tok):
            c_terms, f_terms = _extract_cjk_query_terms(tok)
            primary.extend(c_terms)
            cjk_fallbacks.extend(f_terms)
        else:
            low = tok.lower()
            if not low.strip("_+-./"):
                continue
            if any(ch in low for ch in "._-/+"):
                primary.append(low)
                for part in _expand_compound_parts(low):
                    if part not in _EN_STOP_WORDS:
                        secondary.append(part)
            elif low not in _EN_STOP_WORDS:
                primary.append(low)

    candidates = primary + secondary if primary else cjk_fallbacks
    seen: set[str] = set()
    terms: list[str] = []
    for tok in candidates:
        if not tok or tok in seen:
            continue
        seen.add(tok)
        escaped = tok.replace('"', '""')
        terms.append(f'"{escaped}"')
        if len(terms) >= _MAX_FTS_QUERY_TERMS:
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
            f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
            f"  text,"
            f"  section,"
            f'  tokenize="{_FTS_TOKENIZER}"'
            f")"
        )

    def _rebuild_fts(self, conn: sqlite3.Connection) -> None:
        """(Re)create `chunks_fts` and backfill normalized tokens from `chunks`."""
        conn.execute("DROP TABLE IF EXISTS chunks_fts")
        self._create_fts_table(conn)
        rows = conn.execute("SELECT id, text, section FROM chunks").fetchall()
        if rows:
            conn.executemany(
                "INSERT INTO chunks_fts (rowid, text, section) VALUES (?, ?, ?)",
                (
                    (
                        int(row[0]),
                        _normalize_fts_text(str(row[1])),
                        _normalize_fts_text(str(row[2])),
                    )
                    for row in rows
                ),
            )
        conn.execute(
            "INSERT INTO index_meta (key, value) VALUES ('fts_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (FTS_VERSION,),
        )

    def _ensure_schema(self) -> None:
        conn = self._conn
        assert conn is not None
        conn.execute(
            "CREATE TABLE IF NOT EXISTS metadata (  key TEXT PRIMARY KEY,  value TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS index_meta (  key TEXT PRIMARY KEY,  value TEXT NOT NULL)"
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

        fts_sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
        ).fetchone()
        ver_row = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'fts_version'"
        ).fetchone()
        if ver_row is None:
            ver_row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'fts_version'"
            ).fetchone()
        stored_ver = str(ver_row[0]) if ver_row is not None else None
        fts_schema_ok = (
            fts_sql_row is not None and "tokenchars" in str(fts_sql_row[0] or "").lower()
        )

        if not fts_schema_ok or stored_ver != FTS_VERSION:
            self._rebuild_fts(conn)
        else:
            has_chunks = conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None
            if has_chunks:
                has_fts = conn.execute("SELECT 1 FROM chunks_fts LIMIT 1").fetchone() is not None
                if not has_fts:
                    self._rebuild_fts(conn)
        conn.commit()

    def is_indexed(self) -> bool:
        with self._lock:
            if not self._db_path.exists():
                return False
            conn = self._get_conn()
            return conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]] | np.ndarray,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks and embeddings length mismatch: {len(chunks)} != {len(embeddings)}"
            )
        emb_array = (
            np.ascontiguousarray(embeddings, dtype=np.float32)
            if len(chunks) > 0
            else np.empty((0, self._dimension), dtype=np.float32)
        )
        with self._lock:
            conn = self._get_conn()
            with conn:
                if chunks:
                    conn.executemany(
                        "INSERT INTO chunks (id, page, section, text, chunk_index) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            (
                                chunk.chunk_index,
                                chunk.page_num,
                                chunk.section,
                                chunk.text,
                                chunk.chunk_index,
                            )
                            for chunk in chunks
                        ),
                    )
                    conn.executemany(
                        "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                        ((chunk.chunk_index, emb_array[i]) for i, chunk in enumerate(chunks)),
                    )
                    conn.executemany(
                        "INSERT INTO chunks_fts (rowid, text, section) VALUES (?, ?, ?)",
                        (
                            (
                                chunk.chunk_index,
                                _normalize_fts_text(chunk.text),
                                _normalize_fts_text(chunk.section),
                            )
                            for chunk in chunks
                        ),
                    )
                if metadata:
                    conn.executemany(
                        "INSERT INTO metadata (key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        metadata.items(),
                    )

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

    def get_all_metadata(self) -> dict[str, str]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("SELECT key, value FROM metadata").fetchall()
            return {str(row[0]): str(row[1]) for row in rows}

    def _search_vec_ids(
        self,
        query_embedding: Sequence[float] | np.ndarray,
        top_k: int,
    ) -> list[tuple[int, float]]:
        if top_k <= 0:
            return []
        conn = self._get_conn()
        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        rows = conn.execute(
            "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
            (query_vec, top_k),
        ).fetchall()
        return [(int(row[0]), float(row[1])) for row in rows]

    def _search_fts_ids(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[int, float]]:
        if top_k <= 0:
            return []
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT rowid, bm25(chunks_fts) AS rank "
                "FROM chunks_fts "
                "WHERE chunks_fts MATCH ? "
                "ORDER BY rank "
                "LIMIT ?",
                (fts_query, top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(row[0]), float(row[1])) for row in rows]

    def _hydrate_results(
        self,
        scored_ids: Sequence[tuple[int, float]],
    ) -> list[SearchResult]:
        if not scored_ids:
            return []
        conn = self._get_conn()
        unique_ids = list(dict.fromkeys(rid for rid, _ in scored_ids))
        by_id: dict[int, tuple[str, int, str]] = {}
        for start in range(0, len(unique_ids), 900):
            batch = unique_ids[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT id, text, page, section FROM chunks WHERE id IN ({placeholders})",
                batch,
            ).fetchall()
            for row in rows:
                by_id[int(row[0])] = (row[1], row[2], row[3])

        results: list[SearchResult] = []
        for rid, distance in scored_ids:
            if rid not in by_id:
                continue
            text, page_num, section = by_id[rid]
            results.append(
                SearchResult(
                    text=text,
                    page_num=page_num,
                    section=section,
                    distance=distance,
                )
            )
        return results

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        with self._lock:
            return self._hydrate_results(self._search_vec_ids(query_embedding, top_k))

    def search_fts(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Full-text keyword search over indexed chunks using SQLite FTS5."""
        with self._lock:
            if top_k <= 0:
                return []
            fts_query = _build_fts_query(query)
            if not fts_query:
                return []
            conn = self._get_conn()
            try:
                rows = conn.execute(
                    "SELECT f.rowid, f.rank, c.text, c.page, c.section "
                    "FROM ("
                    "  SELECT rowid, bm25(chunks_fts) AS rank "
                    "  FROM chunks_fts "
                    "  WHERE chunks_fts MATCH ? "
                    "  ORDER BY rank "
                    "  LIMIT ?"
                    ") f "
                    "JOIN chunks c ON c.id = f.rowid "
                    "ORDER BY f.rank",
                    (fts_query, top_k),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
            return [
                SearchResult(
                    text=row[2],
                    page_num=row[3],
                    section=row[4],
                    distance=float(row[1]),
                )
                for row in rows
            ]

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
            vec_hits = self._search_vec_ids(query_embedding, candidate_k)
            fts_hits = self._search_fts_ids(query, candidate_k)

            scores: dict[int, float] = {}
            vec_rank: dict[int, int] = {}

            for rank, (rowid, _) in enumerate(vec_hits, start=1):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (rrf_k + rank)
                vec_rank[rowid] = rank

            for rank, (rowid, _) in enumerate(fts_hits, start=1):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (rrf_k + rank)

            ranked_ids = sorted(
                scores.keys(),
                key=lambda rid: (
                    -scores[rid],
                    vec_rank.get(rid, candidate_k + 1),
                    rid,
                ),
            )[:top_k]

            scored = [(rid, round(1.0 / (1.0 + scores[rid]), 6)) for rid in ranked_ids]
            return self._hydrate_results(scored)

    def clear(self) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM chunks")
            conn.execute("DROP TABLE IF EXISTS vec_chunks")
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute("DELETE FROM metadata")
            self._create_vec_table(conn)
            self._create_fts_table(conn)
            conn.execute(
                "INSERT INTO index_meta (key, value) VALUES ('fts_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (FTS_VERSION,),
            )
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
