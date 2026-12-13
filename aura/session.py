"""Multi-session chat management with SQLite or JSON persistence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from aura.paths import normalize_path as _normalize_path

if TYPE_CHECKING:
    import sqlite3

    from aura.storage import AuraDatabase


def _atomic_write_json(target: Path, data: object) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass
class ChatMessage:
    role: str
    content: str
    pinned: bool = False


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

    def create_session(
        self, book_path: str = "", title: str = ""
    ) -> ChatSession:
        normalized_path = _normalize_path(book_path)
        if not title and normalized_path:
            title = Path(normalized_path).stem[:40]
        title = title or "New Chat"
        session = ChatSession(
            id=uuid.uuid4().hex[:12],
            title=title,
            book_path=normalized_path,
        )
        self.save_session(session)
        return session

    def _load_messages_sql(
        self, conn: sqlite3.Connection, session_id: str
    ) -> list[ChatMessage]:
        rows = conn.execute(
            "SELECT role, content, pinned FROM session_messages "
            "WHERE session_id = ? ORDER BY position ASC, id ASC",
            (session_id,),
        ).fetchall()
        return [
            ChatMessage(
                role=str(r["role"]),
                content=str(r["content"]),
                pinned=bool(r["pinned"]),
            )
            for r in rows
        ]

    def _row_to_session(
        self, conn: sqlite3.Connection, row: sqlite3.Row
    ) -> ChatSession:
        sid = str(row["id"])
        return ChatSession(
            id=sid,
            title=str(row["title"]),
            book_path=str(row["book_path"]),
            messages=self._load_messages_sql(conn, sid),
            compressed_summary=str(row["compressed_summary"]),
            current_page=int(row["current_page"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def list_sessions(self, book_path: str | None = None) -> list[ChatSession]:
        target = _normalize_path(book_path) if book_path is not None else None
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                if target is None:
                    rows = conn.execute(
                        "SELECT id, title, book_path, compressed_summary, current_page, "
                        "created_at, updated_at FROM sessions "
                        "ORDER BY updated_at DESC, rowid DESC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, title, book_path, compressed_summary, current_page, "
                        "created_at, updated_at FROM sessions WHERE book_path = ? "
                        "ORDER BY updated_at DESC, rowid DESC",
                        (target,),
                    ).fetchall()
                return [self._row_to_session(conn, row) for row in rows]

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

    def get_session(self, session_id: str) -> ChatSession | None:
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                row = conn.execute(
                    "SELECT id, title, book_path, compressed_summary, current_page, "
                    "created_at, updated_at FROM sessions WHERE id = ?",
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
        if self._active and self._active.id == session_id:
            session = self._active
        else:
            loaded = self.get_session(session_id)
            if not loaded:
                return None
            session = loaded

        session.title = cleaned[:40]
        self.save_session(session)
        return session

    def save_session(self, session: ChatSession | None = None) -> None:
        session = session or self._active
        if not session:
            return
        session.book_path = _normalize_path(session.book_path)
        session.touch()

        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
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
                        "(session_id, position, role, content, pinned) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [
                            (
                                session.id,
                                idx,
                                msg.role,
                                msg.content,
                                1 if msg.pinned else 0,
                            )
                            for idx, msg in enumerate(session.messages)
                        ],
                    )
                conn.commit()
            return

        h = _book_hash(session.book_path) if session.book_path else "global"
        fp = self._base_dir / f"{h}_{session.id}.json"
        _atomic_write_json(fp, asdict(session))

    def toggle_message_pin(
        self, session: ChatSession, message_index: int
    ) -> bool | None:
        """Toggle the pinned flag on ``session.messages[message_index]`` and persist."""
        if message_index < 0 or message_index >= len(session.messages):
            return None
        msg = session.messages[message_index]
        if msg.role != "assistant":
            return None
        msg.pinned = not msg.pinned
        self.save_session(session)
        return msg.pinned

    def load_or_create_for_book(
        self, book_path: str, *, set_active: bool = True
    ) -> ChatSession:
        """Resume the most recent session for *book_path*, or create one."""
        normalized_path = _normalize_path(book_path)
        existing = self.list_sessions(normalized_path)
        if existing:
            session = existing[0]
        else:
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
        msgs = [ChatMessage(**m) for m in data.pop("messages", [])]
        session = ChatSession(**data, messages=msgs)
        session.book_path = _normalize_path(session.book_path)
        return session
