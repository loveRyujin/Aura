"""Multi-session chat management with JSON persistence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _normalize_path(path: str) -> str:
    if not path:
        return ""
    return os.path.abspath(os.path.expanduser(path))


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
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()


def _book_hash(book_path: str) -> str:
    normalized = _normalize_path(book_path)
    return hashlib.md5(normalized.encode()).hexdigest()[:8]


_DEFAULT_DIR = Path.home() / ".config" / "aura" / "sessions"


class SessionManager:
    """CRUD for chat sessions with JSON file persistence."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or _DEFAULT_DIR
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._active: ChatSession | None = None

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

    def list_sessions(self, book_path: str | None = None) -> list[ChatSession]:
        target = _normalize_path(book_path) if book_path is not None else None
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
        for fp in self._base_dir.glob(f"*_{session_id}.json"):
            try:
                return self._load_file(fp)
            except Exception:
                return None
        return None

    def delete_session(self, session_id: str) -> None:
        for fp in self._base_dir.glob(f"*_{session_id}.json"):
            fp.unlink(missing_ok=True)
        if self._active and self._active.id == session_id:
            self._active = None

    def rename_session(self, session_id: str, title: str) -> ChatSession | None:
        session = self.get_session(session_id)
        cleaned = title.strip()
        if not session or not cleaned:
            return None

        session.title = cleaned[:40]
        self.save_session(session)
        if self._active and self._active.id == session_id:
            self._active = session
        return session

    def save_session(self, session: ChatSession | None = None) -> None:
        session = session or self._active
        if not session:
            return
        session.book_path = _normalize_path(session.book_path)
        session.touch()
        h = _book_hash(session.book_path) if session.book_path else "global"
        fp = self._base_dir / f"{h}_{session.id}.json"
        _atomic_write_json(fp, asdict(session))

    def get_or_create_for_book(self, book_path: str) -> ChatSession:
        """Resume the most recent session for *book_path*, or create one."""
        normalized_path = _normalize_path(book_path)
        existing = self.list_sessions(normalized_path)
        if existing:
            session = existing[0]
        else:
            session = self.create_session(normalized_path)
        self._active = session
        return session

    # ── Internal ─────────────────────────────────────────────────

    @staticmethod
    def _load_file(fp: Path) -> ChatSession:
        data = json.loads(fp.read_text(encoding="utf-8"))
        msgs = [ChatMessage(**m) for m in data.pop("messages", [])]
        session = ChatSession(**data, messages=msgs)
        session.book_path = _normalize_path(session.book_path)
        return session
