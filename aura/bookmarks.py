"""Bookmark and reading-note tracking with SQLite or JSON persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from aura.paths import normalize_path as _normalize_path

if TYPE_CHECKING:
    import sqlite3

    from aura.storage import AuraDatabase

_DEFAULT_PATH = Path.home() / ".config" / "aura" / "bookmarks.json"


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
class Bookmark:
    book_path: str
    page: int
    title: str
    created_at: str
    note: str = ""
    excerpt: str = ""
    updated_at: str = ""


class BookmarkManager:
    """Stores page-level bookmarks and notes for documents."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        db: AuraDatabase | None = None,
    ) -> None:
        self._db: AuraDatabase | None = None
        self._owns_db = False
        if db is not None:
            self._db = db
            self._path = db.db_path
        elif path is not None and path.suffix.lower() == ".db":
            from aura.storage import AuraDatabase as _AuraDatabase

            self._db = _AuraDatabase(path, auto_migrate_legacy=False)
            self._owns_db = True
            self._path = path
        else:
            self._path = path or _DEFAULT_PATH
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: list[Bookmark] | None = None
        self._cache_mtime_ns: int | None = None

    def close(self) -> None:
        if self._owns_db and self._db is not None:
            self._db.close()
            self._db = None
            self._owns_db = False

    @staticmethod
    def _row_to_bookmark(row: sqlite3.Row) -> Bookmark:
        return Bookmark(
            book_path=str(row["book_path"]),
            page=int(row["page"]),
            title=str(row["title"]),
            created_at=str(row["created_at"]),
            note=str(row["note"]),
            excerpt=str(row["excerpt"]),
            updated_at=str(row["updated_at"]),
        )

    def list_bookmarks(self, book_path: str) -> list[Bookmark]:
        target = _normalize_path(book_path)
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                rows = conn.execute(
                    "SELECT book_path, page, title, note, excerpt, created_at, updated_at "
                    "FROM bookmarks WHERE book_path = ? ORDER BY page ASC, created_at ASC",
                    (target,),
                ).fetchall()
                return [self._row_to_bookmark(row) for row in rows]

        items = [b for b in self._load_all() if b.book_path == target]
        return sorted(items, key=lambda b: (b.page, b.created_at))

    def get_bookmark(self, book_path: str, page: int) -> Bookmark | None:
        target = _normalize_path(book_path)
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                row = conn.execute(
                    "SELECT book_path, page, title, note, excerpt, created_at, updated_at "
                    "FROM bookmarks WHERE book_path = ? AND page = ?",
                    (target, page),
                ).fetchone()
                return self._row_to_bookmark(row) if row is not None else None

        for item in self._load_all():
            if item.book_path == target and item.page == page:
                return item
        return None

    def is_bookmarked(self, book_path: str, page: int) -> bool:
        return self.get_bookmark(book_path, page) is not None

    def add_bookmark(
        self,
        book_path: str,
        page: int,
        title: str,
        *,
        note: str = "",
        excerpt: str = "",
    ) -> Bookmark:
        target = _normalize_path(book_path)
        now = datetime.now(UTC).isoformat()
        clean_title = title.strip() or f"p.{page + 1}"

        if self._db is not None:
            with self._db.lock:
                existing = self.get_bookmark(target, page)
                if existing is not None:
                    return existing
                bookmark = Bookmark(
                    book_path=target,
                    page=page,
                    title=clean_title,
                    created_at=now,
                    note=note.strip(),
                    excerpt=excerpt.strip(),
                    updated_at=now,
                )
                conn = self._db.connection()
                conn.execute(
                    "INSERT INTO bookmarks "
                    "(book_path, page, title, note, excerpt, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        bookmark.book_path,
                        bookmark.page,
                        bookmark.title,
                        bookmark.note,
                        bookmark.excerpt,
                        bookmark.created_at,
                        bookmark.updated_at,
                    ),
                )
                conn.commit()
                return bookmark

        records = self._load_all()
        for existing in records:
            if existing.book_path == target and existing.page == page:
                return existing

        bookmark = Bookmark(
            book_path=target,
            page=page,
            title=clean_title,
            created_at=now,
            note=note.strip(),
            excerpt=excerpt.strip(),
            updated_at=now,
        )
        records.append(bookmark)
        self._save_all(records)
        return bookmark

    def update_bookmark(
        self,
        book_path: str,
        page: int,
        title: str | None = None,
        *,
        note: str | None = None,
        excerpt: str | None = None,
    ) -> Bookmark | None:
        target = _normalize_path(book_path)
        cleaned_title: str | None = None
        if title is not None:
            cleaned_title = title.strip()
            if not cleaned_title:
                return None

        now = datetime.now(UTC).isoformat()

        if self._db is not None:
            with self._db.lock:
                existing = self.get_bookmark(target, page)
                if existing is None:
                    return None
                new_title = cleaned_title if cleaned_title is not None else existing.title
                new_note = note.strip() if note is not None else existing.note
                new_excerpt = (
                    excerpt.strip() if excerpt is not None else existing.excerpt
                )
                conn = self._db.connection()
                conn.execute(
                    "UPDATE bookmarks SET title = ?, note = ?, excerpt = ?, updated_at = ? "
                    "WHERE book_path = ? AND page = ?",
                    (new_title, new_note, new_excerpt, now, target, page),
                )
                conn.commit()
                return Bookmark(
                    book_path=target,
                    page=page,
                    title=new_title,
                    created_at=existing.created_at,
                    note=new_note,
                    excerpt=new_excerpt,
                    updated_at=now,
                )

        records = self._load_all()
        for item in records:
            if item.book_path == target and item.page == page:
                if cleaned_title is not None:
                    item.title = cleaned_title
                if note is not None:
                    item.note = note.strip()
                if excerpt is not None:
                    item.excerpt = excerpt.strip()
                item.updated_at = now
                self._save_all(records)
                return item
        return None

    def upsert_note(
        self,
        book_path: str,
        page: int,
        title: str,
        note: str,
        excerpt: str = "",
    ) -> Bookmark:
        """Create or update a bookmark with optional note and excerpt."""
        target = _normalize_path(book_path)
        if self._db is not None:
            with self._db.lock:
                existing = self.get_bookmark(target, page)
                if existing is not None:
                    final_title = (
                        title.strip() or existing.title.strip() or f"p.{page + 1}"
                    )
                    updated = self.update_bookmark(
                        target,
                        page,
                        final_title,
                        note=note,
                        excerpt=excerpt,
                    )
                    assert updated is not None
                    return updated
                return self.add_bookmark(
                    target,
                    page,
                    title,
                    note=note,
                    excerpt=excerpt,
                )

        existing = self.get_bookmark(target, page)
        if existing is not None:
            final_title = title.strip() or existing.title.strip() or f"p.{page + 1}"
            updated = self.update_bookmark(
                target,
                page,
                final_title,
                note=note,
                excerpt=excerpt,
            )
            assert updated is not None
            return updated
        return self.add_bookmark(
            target,
            page,
            title,
            note=note,
            excerpt=excerpt,
        )

    def remove_bookmark(self, book_path: str, page: int) -> bool:
        target = _normalize_path(book_path)
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                cur = conn.execute(
                    "DELETE FROM bookmarks WHERE book_path = ? AND page = ?",
                    (target, page),
                )
                conn.commit()
                return cur.rowcount > 0

        records = self._load_all()
        filtered = [
            item
            for item in records
            if not (item.book_path == target and item.page == page)
        ]
        if len(filtered) == len(records):
            return False
        self._save_all(filtered)
        return True

    def toggle_bookmark(self, book_path: str, page: int, title: str) -> bool:
        if self.remove_bookmark(book_path, page):
            return False
        self.add_bookmark(book_path, page, title)
        return True

    def _current_mtime_ns(self) -> int | None:
        try:
            return self._path.stat().st_mtime_ns
        except OSError:
            return None

    def _invalidate_cache(self) -> None:
        self._cache = None
        self._cache_mtime_ns = None

    def _load_all(self) -> list[Bookmark]:
        mtime_ns = self._current_mtime_ns()
        if self._cache is not None and mtime_ns == self._cache_mtime_ns:
            return [replace(item) for item in self._cache]

        if mtime_ns is None:
            self._cache = []
            self._cache_mtime_ns = None
            return []

        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._invalidate_cache()
            return []

        if not isinstance(data, list):
            self._invalidate_cache()
            return []

        items: list[Bookmark] = []
        for row in data:
            try:
                item = Bookmark(**row)
                item.book_path = _normalize_path(item.book_path)
                items.append(item)
            except Exception:
                continue

        self._cache = items
        self._cache_mtime_ns = mtime_ns
        return [replace(item) for item in self._cache]

    def _save_all(self, records: list[Bookmark]) -> None:
        payload = [asdict(item) for item in records]
        _atomic_write_json(self._path, payload)
        self._invalidate_cache()
