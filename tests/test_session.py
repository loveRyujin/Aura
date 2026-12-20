"""Tests for session.py - ChatSession and SessionManager."""

import os
import tempfile
from pathlib import Path

import pytest

from aura.rag import RetrievedChunk
from aura.session import (
    ChatMessage,
    ChatSession,
    SessionManager,
    SessionSummary,
    _book_hash,
    display_session_title,
    serialize_message_sources,
)
from aura.storage import AuraDatabase


class TestBookHash:
    """Tests for the _book_hash function."""

    def test_same_path_produces_same_hash(self):
        path = "/path/to/book.pdf"
        assert _book_hash(path) == _book_hash(path)

    def test_different_paths_produce_different_hashes(self):
        path1 = "/path/to/book1.pdf"
        path2 = "/path/to/book2.pdf"
        assert _book_hash(path1) != _book_hash(path2)

    def test_hash_length(self):
        path = "/path/to/book.pdf"
        assert len(_book_hash(path)) == 8


class TestChatSession:
    """Tests for the ChatSession dataclass."""

    def test_create_session(self):
        session = ChatSession(
            id="test123",
            title="Test Book",
            book_path="/path/to/book.pdf",
        )
        assert session.id == "test123"
        assert session.title == "Test Book"
        assert session.book_path == "/path/to/book.pdf"
        assert session.messages == []
        assert session.compressed_summary == ""
        assert session.current_page == 0
        assert session.created_at != ""
        assert session.updated_at != ""

    def test_current_page_default(self):
        session = ChatSession(
            id="test",
            title="Test",
            book_path="/test.pdf",
        )
        assert session.current_page == 0

    def test_current_page_can_be_set(self):
        session = ChatSession(
            id="test",
            title="Test",
            book_path="/test.pdf",
            current_page=42,
        )
        assert session.current_page == 42

    def test_touch_updates_timestamp(self):
        session = ChatSession(
            id="test",
            title="Test",
            book_path="/test.pdf",
        )
        original_updated_at = session.updated_at
        session.touch()
        assert session.updated_at >= original_updated_at


class TestSessionManager:
    """Tests for the SessionManager class."""

    def test_create_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Test Book")

            assert session.title == "Test Book"
            assert session.book_path == "/path/to/book.pdf"
            assert session.id != ""

    def test_save_and_load_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Test Book")
            session.current_page = 42
            mgr.save_session(session)

            loaded = mgr.get_session(session.id)
            assert loaded is not None
            assert loaded.id == session.id
            assert loaded.current_page == 42
            assert loaded.title == "Test Book"

    def test_list_sessions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            mgr.create_session("/path/to/book1.pdf", "Book 1")
            mgr.create_session("/path/to/book2.pdf", "Book 2")

            sessions = mgr.list_sessions()
            assert len(sessions) == 2

    def test_list_sessions_for_specific_book(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            mgr.create_session("/path/to/book1.pdf", "Book 1")
            mgr.create_session("/path/to/book1.pdf", "Book 1 Session 2")
            mgr.create_session("/path/to/book2.pdf", "Book 2")

            sessions = mgr.list_sessions("/path/to/book1.pdf")
            assert len(sessions) == 2

    def test_delete_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Test")

            mgr.delete_session(session.id)
            loaded = mgr.get_session(session.id)
            assert loaded is None

    def test_rename_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Old Title")

            renamed = mgr.rename_session(session.id, "New Title")

            assert renamed is not None
            assert renamed.title == "New Title"
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert reloaded.title == "New Title"

    def test_rename_session_rejects_blank_title(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Old Title")

            renamed = mgr.rename_session(session.id, "   ")

            assert renamed is None
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert reloaded.title == "Old Title"

    def test_get_or_create_for_book_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            existing = mgr.create_session("/path/to/book.pdf", "Existing")
            existing.current_page = 10
            mgr.save_session(existing)

            # Create again should return existing
            result = mgr.get_or_create_for_book("/path/to/book.pdf")
            assert result.id == existing.id
            assert result.current_page == 10

    def test_get_or_create_for_book_new(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            result = mgr.get_or_create_for_book("/path/to/new.pdf")

            assert result.book_path == "/path/to/new.pdf"
            assert result.current_page == 0  # New sessions start at page 0

    def test_set_active_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf")

            mgr.set_active(session)
            assert mgr.active_session == session

    def test_save_session_no_active(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            # Should not raise
            mgr.save_session(None)
            mgr.save_session()  # No args, uses active_session

    def test_path_normalization_matches_relative_and_absolute(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = Path(tmpdir) / "books"
            books_dir.mkdir()
            abs_book = str(books_dir / "book.pdf")
            dotdot_book = str(books_dir / ".." / "books" / "book.pdf")

            assert _book_hash(dotdot_book) == _book_hash(abs_book)

            mgr = SessionManager(base_dir=Path(tmpdir) / "sessions")
            session = mgr.create_session(dotdot_book, "Normalized Session")
            assert session.book_path == abs_book
            assert len(mgr.list_sessions(abs_book)) == 1
            assert mgr.get_or_create_for_book(abs_book).id == session.id

            monkeypatch.chdir(books_dir)
            cwd_book = os.path.abspath("book.pdf")
            assert _book_hash("./book.pdf") == _book_hash(cwd_book)

            rel_session = mgr.create_session("./book.pdf", "Relative Session")
            assert rel_session.book_path == cwd_book
            assert mgr.get_or_create_for_book("../books/book.pdf").id == rel_session.id

    def test_atomic_write_cleans_up_temp_file_on_error(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SessionManager(base_dir=Path(tmpdir))
            session = mgr.create_session("/path/to/book.pdf", "Original")
            session.current_page = 3
            mgr.save_session(session)

            def fail_replace(src, dst):
                raise OSError("simulated replace failure")

            monkeypatch.setattr("aura.paths.os.replace", fail_replace)

            session.current_page = 99
            with pytest.raises(OSError):
                mgr.save_session(session)

            assert list(Path(tmpdir).glob("*.tmp")) == []
            reloaded = SessionManager(base_dir=Path(tmpdir)).get_session(session.id)
            assert reloaded is not None
            assert reloaded.current_page == 3


class TestSessionManagerSQLiteOptimizations:
    """Tests for A3 targeted SQLite updates and A4 JOIN batch loading / summaries."""

    def test_sqlite_update_session_progress_preserves_message_rowids_and_tx_batching(
        self, tmp_path
    ):
        db = AuraDatabase(tmp_path / "aura.db", auto_migrate_legacy=False)
        mgr = SessionManager(db=db)
        try:
            session = mgr.create_session("/tmp/book.pdf", "Progress Book")
            session.messages.extend(
                [
                    ChatMessage(role="user", content="Q1"),
                    ChatMessage(role="assistant", content="A1"),
                ]
            )
            mgr.save_session(session)

            conn = db.connection()
            before_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (session.id,),
                ).fetchall()
            ]
            assert len(before_ids) == 2

            # Standalone targeted update must not rewrite session_messages
            session.current_page = 17
            mgr.update_session_progress(session)
            after_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (session.id,),
                ).fetchall()
            ]
            assert after_ids == before_ids
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert reloaded.current_page == 17

            # commit=False supports batching inside a caller transaction
            with db.lock:
                session.current_page = 29
                mgr.update_session_progress(session, commit=False)
                assert conn.in_transaction is True
                conn.commit()
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert reloaded.current_page == 29

            # Fallback when rowcount == 0 (unsaved in-memory session)
            unsaved = ChatSession(
                id="unsaved-1",
                title="Unsaved",
                book_path="/tmp/book.pdf",
                messages=[ChatMessage(role="user", content="Hi")],
                current_page=5,
            )
            mgr.update_session_progress(unsaved)
            loaded_unsaved = mgr.get_session("unsaved-1")
            assert loaded_unsaved is not None
            assert loaded_unsaved.current_page == 5
            assert len(loaded_unsaved.messages) == 1
        finally:
            db.close()

    def test_sqlite_rename_session_active_and_non_active_contracts(self, tmp_path):
        db = AuraDatabase(tmp_path / "aura.db", auto_migrate_legacy=False)
        mgr = SessionManager(db=db)
        try:
            s1 = mgr.create_session("/tmp/book.pdf", "First")
            s1.messages.extend(
                [
                    ChatMessage(role="user", content="Q1"),
                    ChatMessage(role="assistant", content="A1"),
                ]
            )
            mgr.save_session(s1)

            s2 = mgr.create_session("/tmp/book.pdf", "Second")
            s2.messages.append(ChatMessage(role="user", content="Q2"))
            mgr.save_session(s2)
            mgr.set_active(s1)

            conn = db.connection()
            s1_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (s1.id,),
                ).fetchall()
            ]
            s2_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (s2.id,),
                ).fetchall()
            ]

            # Rename active session: targeted UPDATE, returns self._active
            renamed_active = mgr.rename_session(s1.id, "First Renamed")
            assert renamed_active is s1
            assert s1.title == "First Renamed"
            assert [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (s1.id,),
                ).fetchall()
            ] == s1_ids

            # Rename non-active session: targeted UPDATE + returns populated ChatSession
            renamed_other = mgr.rename_session(s2.id, "Second Renamed")
            assert renamed_other is not None
            assert renamed_other.id == s2.id
            assert renamed_other.title == "Second Renamed"
            assert [m.content for m in renamed_other.messages] == ["Q2"]
            assert [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (s2.id,),
                ).fetchall()
            ] == s2_ids

            # Rename missing session returns None
            assert mgr.rename_session("does-not-exist", "Nope") is None

            # Rename active session not yet in DB falls back to full write
            ephemeral = ChatSession(
                id="ephemeral-1",
                title="Tmp",
                book_path="/tmp/book.pdf",
                messages=[ChatMessage(role="user", content="unsaved")],
            )
            mgr.set_active(ephemeral)
            assert mgr.rename_session("ephemeral-1", "Saved Title") is ephemeral
            reloaded = mgr.get_session("ephemeral-1")
            assert reloaded is not None
            assert reloaded.title == "Saved Title"
            assert [m.content for m in reloaded.messages] == ["unsaved"]
        finally:
            db.close()

    def test_sqlite_toggle_message_pin_targeted_and_fallback(self, tmp_path):
        db = AuraDatabase(tmp_path / "aura.db", auto_migrate_legacy=False)
        mgr = SessionManager(db=db)
        try:
            session = mgr.create_session("/tmp/book.pdf", "Pins")
            session.messages.extend(
                [
                    ChatMessage(role="user", content="Q1"),
                    ChatMessage(role="assistant", content="A1"),
                ]
            )
            mgr.save_session(session)

            conn = db.connection()
            before_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (session.id,),
                ).fetchall()
            ]

            assert mgr.toggle_message_pin(session, 1) is True
            after_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                    (session.id,),
                ).fetchall()
            ]
            assert after_ids == before_ids
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert reloaded.messages[1].pinned is True

            # Unsaved in-memory messages trigger rowcount != 1 fallback
            session.messages.extend(
                [
                    ChatMessage(role="user", content="Q2"),
                    ChatMessage(role="assistant", content="A2"),
                ]
            )
            assert mgr.toggle_message_pin(session, 3) is True
            reloaded = mgr.get_session(session.id)
            assert reloaded is not None
            assert len(reloaded.messages) == 4
            assert reloaded.messages[3].pinned is True
        finally:
            db.close()

    def test_sqlite_list_sessions_join_batch_summaries_and_limit1(self, tmp_path):
        db = AuraDatabase(tmp_path / "aura.db", auto_migrate_legacy=False)
        mgr = SessionManager(db=db)
        try:
            s1 = mgr.create_session("/tmp/book_a.pdf", "A1")
            s1.messages.extend(
                [
                    ChatMessage(role="user", content="a1-q"),
                    ChatMessage(role="assistant", content="a1-a", pinned=True),
                ]
            )
            mgr.save_session(s1)

            s2 = mgr.create_session("/tmp/book_a.pdf", "A2-empty")
            s3 = mgr.create_session("/tmp/book_b.pdf", "B1")
            s3.messages.append(ChatMessage(role="user", content="b1-q"))
            mgr.save_session(s3)

            # Filtered JOIN batch load preserves order and separate empty lists
            book_a = mgr.list_sessions("/tmp/book_a.pdf")
            assert [s.id for s in book_a] == [s2.id, s1.id]
            assert book_a[0].messages == []
            assert [(m.role, m.content, m.pinned) for m in book_a[1].messages] == [
                ("user", "a1-q", False),
                ("assistant", "a1-a", True),
            ]

            # Unfiltered JOIN batch load
            all_sessions = mgr.list_sessions()
            assert {s.id for s in all_sessions} == {s1.id, s2.id, s3.id}

            # Summaries with COUNT(*) and LIMIT
            summaries = mgr.list_session_summaries("/tmp/book_a.pdf", limit=1)
            assert len(summaries) == 1
            assert summaries[0] == SessionSummary(
                id=s2.id,
                title="A2-empty",
                book_path=s2.book_path,
                message_count=0,
                updated_at=s2.updated_at,
            )
            all_a_summaries = mgr.list_session_summaries("/tmp/book_a.pdf")
            assert [(x.id, x.message_count) for x in all_a_summaries] == [
                (s2.id, 0),
                (s1.id, 2),
            ]
            assert mgr.list_session_summaries("/tmp/book_a.pdf", limit=0) == []

            # load_or_create_for_book uses LIMIT 1 and resumes latest
            latest = mgr.load_or_create_for_book("/tmp/book_a.pdf", set_active=False)
            assert latest.id == s2.id

            # JSON fallback mode also supports list_session_summaries
            json_mgr = SessionManager(base_dir=tmp_path / "json_sessions")
            js = json_mgr.create_session("/tmp/book_c.pdf", "JsonSess")
            js.messages.append(ChatMessage(role="user", content="hello"))
            json_mgr.save_session(js)
            js_summaries = json_mgr.list_session_summaries("/tmp/book_c.pdf", limit=5)
            assert len(js_summaries) == 1
            assert js_summaries[0].id == js.id
            assert js_summaries[0].message_count == 1
        finally:
            db.close()

    def test_sequential_chat_default_titles_and_legacy_display_mask(self, tmp_path: Path):
        book = "/path/to/My_Long_Technical_Book.pdf"
        for idx, mgr_factory in enumerate(
            (
                lambda p: SessionManager(base_dir=p),
                lambda p: SessionManager(db=AuraDatabase(p / "sessions.db")),
            )
        ):
            mgr = mgr_factory(tmp_path / f"store_{idx}")
            try:
                s1 = mgr.create_session(book)
                s2 = mgr.create_session(book)
                s3 = mgr.create_session(book)
                assert [s1.title, s2.title, s3.title] == ["Chat 1", "Chat 2", "Chat 3"]
                assert "My_Long_Technical_Book" not in s1.title

                # Deleting Chat 1 leaves gap -> next creation reuses Chat 1 without collision
                mgr.delete_session(s1.id)
                s_reuse = mgr.create_session(book)
                assert s_reuse.title == "Chat 1"
                s4 = mgr.create_session(book)
                assert s4.title == "Chat 4"

                # Legacy book-stem titles are masked on display, while custom titles remain intact
                legacy_stem = Path(book).stem[:40]
                assert display_session_title(legacy_stem, book) == "AI Chat"
                assert display_session_title("Chapter 3 Notes", book) == "Chapter 3 Notes"
                assert display_session_title("   ", book) == "New Chat"
                spaced_book = "/path/to/" + ("A" * 39) + " B.pdf"
                assert display_session_title("A" * 39, spaced_book) == "AI Chat"
            finally:
                if mgr._db is not None:
                    mgr._db.close()

    def test_message_sources_persist_across_sqlite_json_and_legacy_schema_upgrade(
        self, tmp_path: Path
    ):
        import sqlite3

        chunks = [
            RetrievedChunk(
                text="Attention scales quadratically with sequence length.",
                page_num=4,
                section="3.2 Self-Attention",
                distance=0.125,
            ),
            RetrievedChunk(
                text="Multi-head projections allow parallel subspaces.",
                page_num=5,
                section="3.2.2 Multi-Head",
                distance=0.25,
            ),
        ]
        expected_sources = serialize_message_sources(chunks)
        assert expected_sources == [
            {
                "page_num": 4,
                "section": "3.2 Self-Attention",
                "text": "Attention scales quadratically with sequence length.",
                "distance": 0.125,
            },
            {
                "page_num": 5,
                "section": "3.2.2 Multi-Head",
                "text": "Multi-head projections allow parallel subspaces.",
                "distance": 0.25,
            },
        ]

        # 1. Pre-v0.2.1 SQLite DB without sources_json auto-upgrades idempotently
        legacy_db_path = tmp_path / "legacy_v020.db"
        raw_conn = sqlite3.connect(str(legacy_db_path))
        raw_conn.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                book_path TEXT NOT NULL,
                compressed_summary TEXT NOT NULL DEFAULT '',
                current_page INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO sessions VALUES (
                'old-s1', 'Chat 1', '/tmp/book.pdf', '', 2, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
            );
            INSERT INTO session_messages (session_id, position, role, content, pinned)
            VALUES ('old-s1', 0, 'user', 'Old Q', 0), ('old-s1', 1, 'assistant', 'Old A', 1);
            """
        )
        raw_conn.commit()
        raw_conn.close()

        db = AuraDatabase(legacy_db_path, auto_migrate_legacy=False)
        mgr = SessionManager(db=db)
        try:
            upgraded = mgr.get_session("old-s1")
            assert upgraded is not None
            assert [(m.role, m.content, m.pinned, m.sources) for m in upgraded.messages] == [
                ("user", "Old Q", False, []),
                ("assistant", "Old A", True, []),
            ]

            # Save new turn with sources, toggle pin, and verify both get_session and list_sessions
            upgraded.messages.append(ChatMessage(role="user", content="New Q"))
            upgraded.messages.append(
                ChatMessage(role="assistant", content="New A [p.5]", sources=expected_sources)
            )
            mgr.save_session(upgraded)
            assert mgr.toggle_message_pin(upgraded, 3) is True

            reloaded = mgr.get_session("old-s1")
            assert reloaded is not None
            assert reloaded.messages[3].pinned is True
            assert reloaded.messages[3].sources == expected_sources

            listed_filtered = mgr.list_sessions("/tmp/book.pdf")
            assert listed_filtered[0].messages[3].sources == expected_sources
            listed_all = mgr.list_sessions()
            assert listed_all[0].messages[3].sources == expected_sources
        finally:
            db.close()

        # Re-opening upgraded DB a second time is idempotent
        db2 = AuraDatabase(legacy_db_path, auto_migrate_legacy=False)
        try:
            reloaded2 = SessionManager(db=db2).get_session("old-s1")
            assert reloaded2 is not None
            assert reloaded2.messages[3].sources == expected_sources
        finally:
            db2.close()

        # 2. JSON SessionManager also round-trips sources and loads legacy JSON without sources
        json_dir = tmp_path / "json_sessions"
        jmgr = SessionManager(base_dir=json_dir)
        js = jmgr.create_session("/tmp/book.pdf", "JSON Sources")
        js.messages.extend(
            [
                ChatMessage(role="user", content="Q"),
                ChatMessage(role="assistant", content="A", sources=expected_sources),
            ]
        )
        jmgr.save_session(js)
        jloaded = jmgr.get_session(js.id)
        assert jloaded is not None
        assert jloaded.messages[1].sources == expected_sources
