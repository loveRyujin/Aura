"""Tests for XDG paths and unified SQLite storage + legacy JSON migration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aura.bookmarks import BookmarkManager
from aura.paths import (
    atomic_write_json,
    atomic_write_text,
    get_cache_dir,
    get_config_dir,
    get_config_file,
    get_data_dir,
    get_index_dir,
    get_state_db_path,
    normalize_path,
)
from aura.recent_files import RecentFileManager
from aura.session import ChatMessage, SessionManager
from aura.storage import AuraDatabase


class TestXDGPaths:
    def test_xdg_env_overrides_and_fallbacks(self, tmp_path: Path, monkeypatch):
        cfg_root = tmp_path / "cfg"
        data_root = tmp_path / "data"
        cache_root = tmp_path / "cache"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
        monkeypatch.setenv("XDG_DATA_HOME", str(data_root))
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))

        assert get_config_dir() == cfg_root / "aura"
        assert get_config_file() == cfg_root / "aura" / "aura.toml"
        assert get_data_dir() == data_root / "aura"
        assert get_state_db_path() == data_root / "aura" / "aura.db"
        assert get_cache_dir() == cache_root / "aura"
        assert get_index_dir() == cache_root / "aura" / "indexes"

        for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
            monkeypatch.delenv(var, raising=False)
        assert get_config_dir().name == "aura"
        assert get_data_dir().name == "aura"
        assert get_cache_dir().name == "aura"

    def test_normalize_path_preserves_non_resolved_symlink(self, tmp_path: Path):
        assert normalize_path("") == ""
        sample = tmp_path / "sub" / ".." / "book.pdf"
        assert normalize_path(sample) == os.path.abspath(str(sample))

    def test_atomic_write_text_mode_and_cleanup_on_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        target = tmp_path / "nested" / "secret.toml"
        atomic_write_text(target, "key = 'val'\n", mode=0o600)
        assert target.read_text(encoding="utf-8") == "key = 'val'\n"
        if os.name == "posix":
            assert target.stat().st_mode & 0o777 == 0o600

        json_target = tmp_path / "nested" / "data.json"
        atomic_write_json(json_target, {"ok": True})
        assert json.loads(json_target.read_text(encoding="utf-8")) == {"ok": True}

        def fail_replace(src: object, dst: object) -> None:
            raise OSError("boom")

        monkeypatch.setattr("aura.paths.os.replace", fail_replace)
        with pytest.raises(OSError, match="boom"):
            atomic_write_text(target, "corrupted")
        assert list(target.parent.glob("*.tmp")) == []
        assert target.read_text(encoding="utf-8") == "key = 'val'\n"


class TestUnifiedSQLiteStorage:
    def test_managers_crud_with_shared_database(self, tmp_path: Path):
        db_path = tmp_path / "aura.db"
        book = tmp_path / "sample.pdf"
        book.write_text("pdf")
        db = AuraDatabase(db_path, auto_migrate_legacy=False)

        bm_mgr = BookmarkManager(db=db)
        sess_mgr = SessionManager(db=db)
        recent_mgr = RecentFileManager(db=db)

        # Bookmarks with notes and excerpts
        added = bm_mgr.add_bookmark(
            str(book),
            3,
            "Important Page",
            note="First takeaway",
            excerpt="Exact quote line",
        )
        assert added.note == "First takeaway"
        assert added.excerpt == "Exact quote line"

        updated = bm_mgr.upsert_note(
            str(book),
            3,
            "Revised Title",
            "Updated note body",
            "Revised quote",
        )
        assert updated.title == "Revised Title"
        assert updated.note == "Updated note body"
        assert updated.excerpt == "Revised quote"

        listed = bm_mgr.list_bookmarks(str(book))
        assert len(listed) == 1
        assert listed[0].note == "Updated note body"

        # Sessions & pinned assistant messages
        sess = sess_mgr.create_session(str(book), "Study Session")
        sess.messages.append(ChatMessage(role="user", content="What is X?"))
        sess.messages.append(ChatMessage(role="assistant", content="X is Y."))
        sess_mgr.save_session(sess)
        toggled = sess_mgr.toggle_message_pin(sess, 1)
        assert toggled is True

        reloaded_sess = sess_mgr.get_session(sess.id)
        assert reloaded_sess is not None
        assert len(reloaded_sess.messages) == 2
        assert reloaded_sess.messages[1].pinned is True

        # Recent files
        recent_mgr.record_open(str(book), current_page=2)
        recent_mgr.update_progress(str(book), 5)
        recent = recent_mgr.list_recent()
        assert len(recent) == 1
        assert recent[0].current_page == 5

        db.close()

    def test_idempotent_legacy_json_migration(self, tmp_path: Path):
        legacy_dir = tmp_path / "legacy"
        sessions_dir = legacy_dir / "sessions"
        sessions_dir.mkdir(parents=True)
        book = tmp_path / "legacy_book.pdf"
        book.write_text("pdf")

        (legacy_dir / "bookmarks.json").write_text(
            json.dumps(
                [
                    {
                        "book_path": str(book),
                        "page": 2,
                        "title": "Legacy BM",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ]
            ),
            encoding="utf-8",
        )
        (legacy_dir / "recent_files.json").write_text(
            json.dumps(
                [
                    {
                        "path": str(book),
                        "title": "legacy_book.pdf",
                        "last_opened": "2026-01-02T00:00:00Z",
                        "current_page": 4,
                    }
                ]
            ),
            encoding="utf-8",
        )
        (sessions_dir / "abcd1234_sess99.json").write_text(
            json.dumps(
                {
                    "id": "sess99",
                    "title": "Legacy Chat",
                    "book_path": str(book),
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "World"},
                    ],
                    "compressed_summary": "",
                    "current_page": 4,
                    "created_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-02T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )

        db = AuraDatabase(tmp_path / "aura.db", legacy_dir=legacy_dir)
        bm_mgr = BookmarkManager(db=db)
        sess_mgr = SessionManager(db=db)
        recent_mgr = RecentFileManager(db=db)

        bms = bm_mgr.list_bookmarks(str(book))
        assert len(bms) == 1
        assert bms[0].title == "Legacy BM"

        sessions = sess_mgr.list_sessions(str(book))
        assert len(sessions) == 1
        assert [m.content for m in sessions[0].messages] == ["Hello", "World"]

        recents = recent_mgr.list_recent()
        assert len(recents) == 1
        assert recents[0].current_page == 4

        # Modifying migrated records and triggering migration again is a no-op
        bm_mgr.remove_bookmark(str(book), 2)
        second_counts = db.migrate_legacy_json(legacy_dir)
        assert second_counts == {"bookmarks": 0, "sessions": 0, "recent": 0}
        assert bm_mgr.list_bookmarks(str(book)) == []

        db.close()

    def test_db_path_managers_close_upsert_blank_title_and_conn_error_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        db_path = tmp_path / "owned.db"
        book = tmp_path / "doc.pdf"
        book.write_text("pdf")

        bm_mgr = BookmarkManager(db_path)
        sess_mgr = SessionManager(db_path)
        recent_mgr = RecentFileManager(db_path)

        # Simulate legacy empty-title row in SQLite; upsert_note must fall back cleanly to p.N
        conn = bm_mgr._db.connection()  # type: ignore[union-attr]
        conn.execute(
            "INSERT INTO bookmarks (book_path, page, title, note, excerpt, created_at, updated_at) "
            "VALUES (?, ?, ?, '', '', '2026-01-01', '')",
            (str(book), 1, "   "),
        )
        conn.commit()
        updated = bm_mgr.upsert_note(str(book), 1, "", "Recovered note", "Quote")
        assert updated.title == "p.2"
        assert updated.note == "Recovered note"

        bm_mgr.close()
        sess_mgr.close()
        recent_mgr.close()
        assert bm_mgr._db is None
        assert sess_mgr._db is None
        assert recent_mgr._db is None

        # Failed schema initialization leaves _conn unset
        broken_db = AuraDatabase(tmp_path / "broken.db", auto_migrate_legacy=False)
        monkeypatch.setattr(
            broken_db,
            "_ensure_schema",
            lambda _c: (_ for _ in ()).throw(RuntimeError("schema boom")),
        )
        with pytest.raises(RuntimeError, match="schema boom"):
            broken_db.connection()
        assert broken_db._conn is None

    def test_wal_synchronous_normal_and_noop_migration_skips_commit(self, tmp_path: Path):
        legacy_dir = tmp_path / "legacy"
        legacy_dir.mkdir()
        db = AuraDatabase(tmp_path / "aura.db", legacy_dir=legacy_dir)
        conn = db.connection()

        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 1  # NORMAL

        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        try:
            counts = db.migrate_legacy_json(legacy_dir)
        finally:
            conn.set_trace_callback(None)

        assert counts == {"bookmarks": 0, "sessions": 0, "recent": 0}
        meta_selects = [s for s in statements if "FROM meta" in s]
        commits = [s for s in statements if s.strip().upper().startswith("COMMIT")]
        assert len(meta_selects) == 1
        assert commits == []
        db.close()
