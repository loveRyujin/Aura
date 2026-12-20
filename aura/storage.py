"""Unified SQLite storage for bookmarks, chat sessions, and recent files."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from aura.paths import get_legacy_config_dir, get_state_db_path, normalize_path

_DEFAULT_DB_PATH = get_state_db_path()
_LEGACY_DIR = get_legacy_config_dir()
_INITIAL_DEFAULT_DB_PATH = _DEFAULT_DB_PATH
_INITIAL_LEGACY_DIR = _LEGACY_DIR


def _effective_default_db_path() -> Path:
    if _DEFAULT_DB_PATH != _INITIAL_DEFAULT_DB_PATH:
        return _DEFAULT_DB_PATH
    return get_state_db_path()


def _effective_legacy_dir() -> Path:
    if _LEGACY_DIR != _INITIAL_LEGACY_DIR:
        return _LEGACY_DIR
    return get_legacy_config_dir()


class AuraDatabase:
    """Thread-safe SQLite store with one-time legacy JSON import."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        auto_migrate_legacy: bool = True,
        legacy_dir: Path | None = None,
    ) -> None:
        self._db_path = db_path if db_path is not None else _effective_default_db_path()
        self._auto_migrate = auto_migrate_legacy
        self._legacy_dir = (
            legacy_dir
            if legacy_dir is not None
            else (_effective_legacy_dir() if db_path is None else None)
        )
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def connection(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
                try:
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                    conn.execute("PRAGMA foreign_keys=ON")
                    self._ensure_schema(conn)
                    if self._auto_migrate and self._legacy_dir is not None:
                        self._maybe_migrate_legacy(conn, self._legacy_dir)
                except Exception:
                    conn.close()
                    raise
                self._conn = conn
            return self._conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bookmarks (
                book_path TEXT NOT NULL,
                page INTEGER NOT NULL,
                title TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                excerpt TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (book_path, page)
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                book_path TEXT NOT NULL,
                compressed_summary TEXT NOT NULL DEFAULT '',
                current_page INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_book
            ON sessions (book_path, updated_at DESC);

            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                sources_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_session_messages_sid
            ON session_messages (session_id, position);

            CREATE TABLE IF NOT EXISTS recent_files (
                path TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                last_opened TEXT NOT NULL,
                current_page INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        msg_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(session_messages)").fetchall()
        }
        if "sources_json" not in msg_cols:
            conn.execute(
                "ALTER TABLE session_messages ADD COLUMN sources_json TEXT NOT NULL DEFAULT '[]'"
            )
        conn.commit()

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _maybe_migrate_legacy(self, conn: sqlite3.Connection, legacy_dir: Path) -> dict[str, int]:
        counts = {"bookmarks": 0, "sessions": 0, "recent": 0}
        if not legacy_dir.exists():
            return counts

        migrated = {
            str(row["key"])
            for row in conn.execute(
                "SELECT key FROM meta WHERE key IN "
                "('migrated_bookmarks', 'migrated_sessions', 'migrated_recent') "
                "AND value = '1'"
            ).fetchall()
        }
        changed = False

        if "migrated_bookmarks" not in migrated:
            counts["bookmarks"] = self._import_legacy_bookmarks(conn, legacy_dir / "bookmarks.json")
            self._set_meta(conn, "migrated_bookmarks", "1")
            changed = True

        if "migrated_sessions" not in migrated:
            counts["sessions"] = self._import_legacy_sessions(conn, legacy_dir / "sessions")
            self._set_meta(conn, "migrated_sessions", "1")
            changed = True

        if "migrated_recent" not in migrated:
            counts["recent"] = self._import_legacy_recent(conn, legacy_dir / "recent_files.json")
            self._set_meta(conn, "migrated_recent", "1")
            changed = True

        if changed:
            conn.commit()
        return counts

    def migrate_legacy_json(self, legacy_dir: Path | None = None) -> dict[str, int]:
        """Run idempotent one-time import from legacy JSON files if not yet migrated."""
        target_dir = legacy_dir or self._legacy_dir or _effective_legacy_dir()
        with self._lock:
            conn = self.connection()
            return self._maybe_migrate_legacy(conn, target_dir)

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _import_legacy_bookmarks(self, conn: sqlite3.Connection, json_path: Path) -> int:
        data = self._read_json(json_path)
        if not isinstance(data, list):
            return 0
        imported = 0
        for row in data:
            if not isinstance(row, dict):
                continue
            try:
                book_path = normalize_path(row["book_path"])
                page = int(row["page"])
                title = str(row["title"])
                created_at = str(row.get("created_at", ""))
                note = str(row.get("note", ""))
                excerpt = str(row.get("excerpt", ""))
                updated_at = str(row.get("updated_at", ""))
            except Exception:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO bookmarks "
                "(book_path, page, title, note, excerpt, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (book_path, page, title, note, excerpt, created_at, updated_at),
            )
            if cur.rowcount > 0:
                imported += 1
        return imported

    def _import_legacy_sessions(self, conn: sqlite3.Connection, sessions_dir: Path) -> int:
        if not sessions_dir.is_dir():
            return 0
        imported = 0
        for fp in sorted(sessions_dir.glob("*.json")):
            data = self._read_json(fp)
            if not isinstance(data, dict):
                continue
            try:
                sid = str(data["id"])
                title = str(data["title"])
                book_path = normalize_path(str(data.get("book_path", "")))
                summary = str(data.get("compressed_summary", ""))
                current_page = int(data.get("current_page", 0))
                created_at = str(data.get("created_at", ""))
                updated_at = str(data.get("updated_at", ""))
                messages = data.get("messages", [])
            except Exception:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO sessions "
                "(id, title, book_path, compressed_summary, current_page, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sid, title, book_path, summary, current_page, created_at, updated_at),
            )
            if cur.rowcount > 0:
                imported += 1
                if isinstance(messages, list):
                    for idx, msg in enumerate(messages):
                        if not isinstance(msg, dict):
                            continue
                        role = str(msg.get("role", "user"))
                        content = str(msg.get("content", ""))
                        pinned = 1 if msg.get("pinned", False) else 0
                        raw_sources = msg.get("sources", [])
                        sources_json = (
                            json.dumps(
                                [s for s in raw_sources if isinstance(s, dict)],
                                ensure_ascii=False,
                            )
                            if isinstance(raw_sources, list)
                            else "[]"
                        )
                        conn.execute(
                            "INSERT INTO session_messages "
                            "(session_id, position, role, content, pinned, sources_json) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (sid, idx, role, content, pinned, sources_json),
                        )
        return imported

    def _import_legacy_recent(self, conn: sqlite3.Connection, json_path: Path) -> int:
        data = self._read_json(json_path)
        if not isinstance(data, list):
            return 0
        imported = 0
        for row in data:
            if not isinstance(row, dict):
                continue
            try:
                path = normalize_path(str(row["path"]))
                title = str(row["title"])
                last_opened = str(row["last_opened"])
                current_page = int(row.get("current_page", 0))
            except Exception:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO recent_files "
                "(path, title, last_opened, current_page) VALUES (?, ?, ?, ?)",
                (path, title, last_opened, current_page),
            )
            if cur.rowcount > 0:
                imported += 1
        return imported

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
