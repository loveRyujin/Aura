"""Multi-session chat management with SQLite or JSON persistence."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aura.paths import atomic_write_json as _atomic_write_json
from aura.paths import normalize_path as _normalize_path

if TYPE_CHECKING:
    import sqlite3

    from aura.storage import AuraDatabase

_SESSION_COLUMNS = "id, title, book_path, compressed_summary, current_page, created_at, updated_at"


def serialize_message_sources(sources: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Convert RetrievedChunk objects or source dicts into JSON-serializable dicts."""
    if not sources:
        return []
    out: list[dict[str, Any]] = []
    for item in sources:
        if isinstance(item, dict):
            raw_text = item.get("text", "")
            raw_page = item.get("page_num")
            raw_section = item.get("section", "")
            raw_distance = item.get("distance", 0.0)
        else:
            raw_text = getattr(item, "text", "")
            raw_page = getattr(item, "page_num", None)
            raw_section = getattr(item, "section", "")
            raw_distance = getattr(item, "distance", 0.0)
        if raw_page is None:
            continue
        try:
            page_num = int(raw_page)
        except (TypeError, ValueError):
            continue
        try:
            distance = float(raw_distance)
        except (TypeError, ValueError):
            distance = 0.0
        out.append(
            {
                "page_num": page_num,
                "section": str(raw_section or ""),
                "text": str(raw_text or ""),
                "distance": distance,
            }
        )
    return out


def _parse_sources_json(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, list):
        return serialize_message_sources(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:
            return []
        if isinstance(parsed, list):
            return serialize_message_sources(parsed)
    return []


@dataclass
class ChatMessage:
    role: str
    content: str
    pinned: bool = False
    sources: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SessionSummary:
    """Lightweight session metadata for pickers without loading message bodies."""

    id: str
    title: str
    book_path: str
    message_count: int
    updated_at: str = ""


@dataclass
class ChatSession:
    id: str
    title: str
    book_path: str
    messages: list[ChatMessage] = field(default_factory=list)
    compressed_summary: str = ""
    current_page: int = 0
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = datetime.now(UTC).isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def touch(self) -> None:
        self.updated_at = datetime.now(UTC).isoformat()


def display_session_title(title: str, book_path: str = "") -> str:
    """Return a clean session title without falling back to the book filename."""
    clean = title.strip()
    if not clean:
        return "New Chat"
    if book_path:
        legacy_stem = Path(_normalize_path(book_path)).stem[:40].strip()
        if clean == legacy_stem:
            return "AI Chat"
    return clean


def _book_hash(book_path: str) -> str:
    normalized = _normalize_path(book_path)
    return hashlib.md5(normalized.encode()).hexdigest()[:8]


_DEFAULT_DIR = Path.home() / ".config" / "aura" / "sessions"


class SessionManager:
    """CRUD for chat sessions with SQLite or JSON file persistence."""

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        db: AuraDatabase | None = None,
    ) -> None:
        self._db: AuraDatabase | None = None
        self._owns_db = False
        if db is not None:
            self._db = db
            self._base_dir = db.db_path
        elif base_dir is not None and base_dir.suffix.lower() == ".db":
            from aura.storage import AuraDatabase as _AuraDatabase

            self._db = _AuraDatabase(base_dir, auto_migrate_legacy=False)
            self._owns_db = True
            self._base_dir = base_dir
        else:
            self._base_dir = base_dir or _DEFAULT_DIR
            self._base_dir.mkdir(parents=True, exist_ok=True)
        self._active: ChatSession | None = None

    def close(self) -> None:
        if self._owns_db and self._db is not None:
            self._db.close()
            self._db = None
            self._owns_db = False

    @property
    def active_session(self) -> ChatSession | None:
        return self._active

    def set_active(self, session: ChatSession) -> None:
        self._active = session

    # ── CRUD ─────────────────────────────────────────────────────

    def create_session(self, book_path: str = "", title: str = "") -> ChatSession:
        normalized_path = _normalize_path(book_path)
        if not title:
            if normalized_path:
                existing_titles = {
                    s.title for s in self.list_session_summaries(normalized_path, limit=200)
                }
                idx = 1
                while f"Chat {idx}" in existing_titles:
                    idx += 1
                title = f"Chat {idx}"
            else:
                title = "New Chat"
        session = ChatSession(
            id=uuid.uuid4().hex[:12],
            title=title,
            book_path=normalized_path,
        )
        self.save_session(session)
        return session

    def _load_messages_sql(self, conn: sqlite3.Connection, session_id: str) -> list[ChatMessage]:
        rows = conn.execute(
            "SELECT role, content, pinned, sources_json FROM session_messages "
            "WHERE session_id = ? ORDER BY position ASC, id ASC",
            (session_id,),
        ).fetchall()
        return [
            ChatMessage(
                role=str(r["role"]),
                content=str(r["content"]),
                pinned=bool(r["pinned"]),
                sources=_parse_sources_json(r["sources_json"]),
            )
            for r in rows
        ]

    def _row_to_session(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        messages: list[ChatMessage] | None = None,
    ) -> ChatSession:
        sid = str(row["id"])
        return ChatSession(
            id=sid,
            title=str(row["title"]),
            book_path=str(row["book_path"]),
            messages=(messages if messages is not None else self._load_messages_sql(conn, sid)),
            compressed_summary=str(row["compressed_summary"]),
            current_page=int(row["current_page"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _write_session_sql(self, conn: sqlite3.Connection, session: ChatSession) -> None:
        """Upsert *session* and rewrite its ``session_messages`` inside an open transaction."""
        conn.execute(
            "INSERT INTO sessions "
            "(id, title, book_path, compressed_summary, current_page, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "title = excluded.title, "
            "book_path = excluded.book_path, "
            "compressed_summary = excluded.compressed_summary, "
            "current_page = excluded.current_page, "
            "updated_at = excluded.updated_at",
            (
                session.id,
                session.title,
                session.book_path,
                session.compressed_summary,
                session.current_page,
                session.created_at,
                session.updated_at,
            ),
        )
        conn.execute(
            "DELETE FROM session_messages WHERE session_id = ?",
            (session.id,),
        )
        if session.messages:
            conn.executemany(
                "INSERT INTO session_messages "
                "(session_id, position, role, content, pinned, sources_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        session.id,
                        idx,
                        msg.role,
                        msg.content,
                        1 if msg.pinned else 0,
                        json.dumps(
                            serialize_message_sources(msg.sources),
                            ensure_ascii=False,
                        ),
                    )
                    for idx, msg in enumerate(session.messages)
                ],
            )

    def list_sessions(self, book_path: str | None = None) -> list[ChatSession]:
        target = _normalize_path(book_path) if book_path is not None else None
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                if target is None:
                    rows = conn.execute(
                        f"SELECT {_SESSION_COLUMNS} FROM sessions "
                        "ORDER BY updated_at DESC, rowid DESC"
                    ).fetchall()
                    if not rows:
                        return []
                    msg_rows = conn.execute(
                        "SELECT m.session_id, m.role, m.content, m.pinned, m.sources_json "
                        "FROM session_messages m "
                        "JOIN sessions s ON s.id = m.session_id "
                        "ORDER BY m.session_id, m.position ASC, m.id ASC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE book_path = ? "
                        "ORDER BY updated_at DESC, rowid DESC",
                        (target,),
                    ).fetchall()
                    if not rows:
                        return []
                    msg_rows = conn.execute(
                        "SELECT m.session_id, m.role, m.content, m.pinned, m.sources_json "
                        "FROM session_messages m "
                        "JOIN sessions s ON s.id = m.session_id "
                        "WHERE s.book_path = ? "
                        "ORDER BY m.session_id, m.position ASC, m.id ASC",
                        (target,),
                    ).fetchall()
                messages_by_sid: dict[str, list[ChatMessage]] = {}
                for r in msg_rows:
                    sid = str(r["session_id"])
                    messages_by_sid.setdefault(sid, []).append(
                        ChatMessage(
                            role=str(r["role"]),
                            content=str(r["content"]),
                            pinned=bool(r["pinned"]),
                            sources=_parse_sources_json(r["sources_json"]),
                        )
                    )
                return [
                    self._row_to_session(
                        conn,
                        row,
                        messages=messages_by_sid.get(str(row["id"]), []),
                    )
                    for row in rows
                ]

        sessions: list[ChatSession] = []
        for fp in sorted(self._base_dir.glob("*.json"), reverse=True):
            try:
                s = self._load_file(fp)
                if target is None or s.book_path == target:
                    sessions.append(s)
            except Exception:
                continue
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def list_session_summaries(
        self,
        book_path: str | None = None,
        *,
        limit: int | None = None,
    ) -> list[SessionSummary]:
        """Return lightweight session metadata + message counts without loading message bodies."""
        if limit is not None and limit <= 0:
            return []
        target = _normalize_path(book_path) if book_path is not None else None
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                sql = (
                    "SELECT s.id, s.title, s.book_path, s.updated_at, "
                    "(SELECT COUNT(*) FROM session_messages m WHERE m.session_id = s.id) "
                    "AS msg_count "
                    "FROM sessions s"
                )
                params: list[object] = []
                if target is not None:
                    sql += " WHERE s.book_path = ?"
                    params.append(target)
                sql += " ORDER BY s.updated_at DESC, s.rowid DESC"
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(limit)
                rows = conn.execute(sql, params).fetchall()
                return [
                    SessionSummary(
                        id=str(r["id"]),
                        title=str(r["title"]),
                        book_path=str(r["book_path"]),
                        message_count=int(r["msg_count"]),
                        updated_at=str(r["updated_at"]),
                    )
                    for r in rows
                ]

        sessions = self.list_sessions(book_path)
        if limit is not None:
            sessions = sessions[:limit]
        return [
            SessionSummary(
                id=s.id,
                title=s.title,
                book_path=s.book_path,
                message_count=len(s.messages),
                updated_at=s.updated_at,
            )
            for s in sessions
        ]

    def get_session(self, session_id: str) -> ChatSession | None:
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                row = conn.execute(
                    f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
                return self._row_to_session(conn, row) if row is not None else None

        for fp in self._base_dir.glob(f"*_{session_id}.json"):
            try:
                return self._load_file(fp)
            except Exception:
                return None
        return None

    def delete_session(self, session_id: str) -> None:
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                conn.commit()
        else:
            for fp in self._base_dir.glob(f"*_{session_id}.json"):
                fp.unlink(missing_ok=True)
        if self._active and self._active.id == session_id:
            self._active = None

    def rename_session(self, session_id: str, title: str) -> ChatSession | None:
        cleaned = title.strip()
        if not cleaned:
            return None
        new_title = cleaned[:40]

        if self._db is not None:
            if self._active and self._active.id == session_id:
                session = self._active
                session.title = new_title
                session.book_path = _normalize_path(session.book_path)
                session.touch()
                with self._db.lock:
                    conn = self._db.connection()
                    cur = conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (session.title, session.updated_at, session.id),
                    )
                    if cur.rowcount == 0:
                        self._write_session_sql(conn, session)
                    conn.commit()
                return session

            now = datetime.now(UTC).isoformat()
            with self._db.lock:
                conn = self._db.connection()
                cur = conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (new_title, now, session_id),
                )
                if cur.rowcount == 0:
                    return None
                conn.commit()
            return self.get_session(session_id)

        if self._active and self._active.id == session_id:
            session = self._active
        else:
            loaded = self.get_session(session_id)
            if not loaded:
                return None
            session = loaded

        session.title = new_title
        self.save_session(session)
        return session

    def update_session_progress(
        self,
        session: ChatSession | None = None,
        *,
        commit: bool = True,
    ) -> None:
        """Persist only ``current_page`` and ``updated_at`` without rewriting messages.

        When *commit* is False (SQLite mode only), callers may batch this update
        with other tables inside a single ``with self._db.lock:`` transaction.
        """
        session = session or self._active
        if not session:
            return
        session.book_path = _normalize_path(session.book_path)
        session.touch()

        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                cur = conn.execute(
                    "UPDATE sessions SET current_page = ?, updated_at = ? WHERE id = ?",
                    (session.current_page, session.updated_at, session.id),
                )
                if cur.rowcount == 0:
                    self._write_session_sql(conn, session)
                if commit:
                    conn.commit()
            return

        for msg in session.messages:
            if msg.sources:
                msg.sources = serialize_message_sources(msg.sources)
        h = _book_hash(session.book_path) if session.book_path else "global"
        fp = self._base_dir / f"{h}_{session.id}.json"
        _atomic_write_json(fp, asdict(session))

    def save_session(self, session: ChatSession | None = None) -> None:
        session = session or self._active
        if not session:
            return
        session.book_path = _normalize_path(session.book_path)
        session.touch()

        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                self._write_session_sql(conn, session)
                conn.commit()
            return

        for msg in session.messages:
            if msg.sources:
                msg.sources = serialize_message_sources(msg.sources)
        h = _book_hash(session.book_path) if session.book_path else "global"
        fp = self._base_dir / f"{h}_{session.id}.json"
        _atomic_write_json(fp, asdict(session))

    def toggle_message_pin(self, session: ChatSession, message_index: int) -> bool | None:
        """Toggle the pinned flag on ``session.messages[message_index]`` and persist."""
        if message_index < 0 or message_index >= len(session.messages):
            return None
        msg = session.messages[message_index]
        if msg.role != "assistant":
            return None
        msg.pinned = not msg.pinned

        if self._db is not None:
            session.book_path = _normalize_path(session.book_path)
            session.touch()
            with self._db.lock:
                conn = self._db.connection()
                cur = conn.execute(
                    "UPDATE session_messages SET pinned = ? WHERE session_id = ? AND position = ?",
                    (1 if msg.pinned else 0, session.id, message_index),
                )
                if cur.rowcount != 1:
                    self._write_session_sql(conn, session)
                else:
                    sess_cur = conn.execute(
                        "UPDATE sessions SET updated_at = ? WHERE id = ?",
                        (session.updated_at, session.id),
                    )
                    if sess_cur.rowcount == 0:
                        self._write_session_sql(conn, session)
                conn.commit()
            return msg.pinned

        self.save_session(session)
        return msg.pinned

    def load_or_create_for_book(self, book_path: str, *, set_active: bool = True) -> ChatSession:
        """Resume the most recent session for *book_path*, or create one."""
        normalized_path = _normalize_path(book_path)
        session: ChatSession | None = None
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                row = conn.execute(
                    f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE book_path = ? "
                    "ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                    (normalized_path,),
                ).fetchone()
                if row is not None:
                    session = self._row_to_session(conn, row)
        else:
            existing = self.list_sessions(normalized_path)
            if existing:
                session = existing[0]
        if session is None:
            session = self.create_session(normalized_path)
        if set_active:
            self._active = session
        return session

    def get_or_create_for_book(self, book_path: str) -> ChatSession:
        """Resume the most recent session for *book_path*, or create one."""
        return self.load_or_create_for_book(book_path, set_active=True)

    # ── Internal ─────────────────────────────────────────────────

    @staticmethod
    def _load_file(fp: Path) -> ChatSession:
        data = json.loads(fp.read_text(encoding="utf-8"))
        raw_msgs = data.pop("messages", [])
        msgs = [
            ChatMessage(
                role=str(m.get("role", "user")),
                content=str(m.get("content", "")),
                pinned=bool(m.get("pinned", False)),
                sources=serialize_message_sources(m.get("sources")),
            )
            for m in raw_msgs
            if isinstance(m, dict)
        ]
        session = ChatSession(**data, messages=msgs)
        session.book_path = _normalize_path(session.book_path)
        return session
