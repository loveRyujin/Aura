"""Bookmark tracking with JSON persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_PATH = Path.home() / ".config" / "aura" / "bookmarks.json"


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
class Bookmark:
    book_path: str
    page: int
    title: str
    created_at: str


class BookmarkManager:
    """Stores page-level bookmarks for PDF files."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or _DEFAULT_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: list[Bookmark] | None = None
        self._cache_mtime_ns: int | None = None

    def list_bookmarks(self, book_path: str) -> list[Bookmark]:
        target = _normalize_path(book_path)
        items = [b for b in self._load_all() if b.book_path == target]
        return sorted(items, key=lambda b: (b.page, b.created_at))

    def get_bookmark(self, book_path: str, page: int) -> Bookmark | None:
        target = _normalize_path(book_path)
        for item in self._load_all():
            if item.book_path == target and item.page == page:
                return item
        return None

    def is_bookmarked(self, book_path: str, page: int) -> bool:
        return self.get_bookmark(book_path, page) is not None

    def add_bookmark(self, book_path: str, page: int, title: str) -> Bookmark:
        target = _normalize_path(book_path)
        records = self._load_all()
        for existing in records:
            if existing.book_path == target and existing.page == page:
                return existing

        bookmark = Bookmark(
            book_path=target,
            page=page,
            title=title.strip() or f"p.{page + 1}",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        records.append(bookmark)
        self._save_all(records)
        return bookmark

    def update_bookmark(
        self,
        book_path: str,
        page: int,
        title: str,
    ) -> Bookmark | None:
        target = _normalize_path(book_path)
        cleaned = title.strip()
        if not cleaned:
            return None

        records = self._load_all()
        for item in records:
            if item.book_path == target and item.page == page:
                item.title = cleaned
                self._save_all(records)
                return item
        return None

    def remove_bookmark(self, book_path: str, page: int) -> bool:
        target = _normalize_path(book_path)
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
