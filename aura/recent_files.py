"""Recent file tracking with SQLite or JSON persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from aura.paths import normalize_path as _normalize_path

if TYPE_CHECKING:
    from aura.storage import AuraDatabase

_DEFAULT_PATH = Path.home() / ".config" / "aura" / "recent_files.json"
_MAX_RECENT = 20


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
class RecentFile:
    path: str
    title: str
    last_opened: str
    current_page: int = 0


class RecentFileManager:
    """Tracks recently opened documents and their reading progress."""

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

    def close(self) -> None:
        if self._owns_db and self._db is not None:
            self._db.close()
            self._db = None
            self._owns_db = False

    def list_recent(self, limit: int = 8) -> list[RecentFile]:
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                rows = conn.execute(
                    "SELECT path, title, last_opened, current_page "
                    "FROM recent_files ORDER BY last_opened DESC"
                ).fetchall()
            records = [
                RecentFile(
                    path=str(r["path"]),
                    title=str(r["title"]),
                    last_opened=str(r["last_opened"]),
                    current_page=int(r["current_page"]),
                )
                for r in rows
            ]
            existing = [item for item in records if Path(item.path).exists()]
            return existing[:limit]

        records = self._load_all()
        records.sort(key=lambda item: item.last_opened, reverse=True)
        existing = [item for item in records if Path(item.path).exists()]
        return existing[:limit]

    def record_open(self, path: str, current_page: int = 0) -> None:
        target = _normalize_path(path)
        title = Path(target).name if target else ""
        now = datetime.now(UTC).isoformat()

        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                conn.execute(
                    "INSERT INTO recent_files (path, title, last_opened, current_page) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET "
                    "title = excluded.title, "
                    "last_opened = excluded.last_opened, "
                    "current_page = excluded.current_page",
                    (target, title, now, current_page),
                )
                conn.execute(
                    "DELETE FROM recent_files WHERE path NOT IN ("
                    "  SELECT path FROM recent_files ORDER BY last_opened DESC LIMIT ?"
                    ")",
                    (_MAX_RECENT,),
                )
                conn.commit()
            return

        records = self._load_all()
        updated = False
        for item in records:
            if item.path == target:
                item.last_opened = now
                item.current_page = current_page
                item.title = title
                updated = True
                break

        if not updated:
            records.append(
                RecentFile(
                    path=target,
                    title=title,
                    last_opened=now,
                    current_page=current_page,
                )
            )

        self._save_all(records)

    def update_progress(self, path: str, current_page: int) -> None:
        target = _normalize_path(path)
        if self._db is not None:
            with self._db.lock:
                conn = self._db.connection()
                conn.execute(
                    "UPDATE recent_files SET current_page = ? WHERE path = ?",
                    (current_page, target),
                )
                conn.commit()
            return

        records = self._load_all()
        for item in records:
            if item.path == target:
                item.current_page = current_page
                self._save_all(records)
                return

    def most_recent_dir(self) -> Path | None:
        recent = self.list_recent(limit=1)
        if not recent:
            return None
        return Path(recent[0].path).parent

    def _load_all(self) -> list[RecentFile]:
        if not self._path.exists():
            return []

        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return []

        if not isinstance(data, list):
            return []

        items: list[RecentFile] = []
        for row in data:
            try:
                item = RecentFile(**row)
                item.path = _normalize_path(item.path)
                items.append(item)
            except Exception:
                continue
        return items

    def _save_all(self, records: list[RecentFile]) -> None:
        deduped: dict[str, RecentFile] = {}
        for item in records:
            deduped[item.path] = item

        ordered = sorted(
            deduped.values(),
            key=lambda item: item.last_opened,
            reverse=True,
        )[:_MAX_RECENT]
        payload = [asdict(item) for item in ordered]
        _atomic_write_json(self._path, payload)
