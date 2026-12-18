"""Tests for bookmarks.py - bookmark persistence."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from aura.bookmarks import BookmarkManager


class TestBookmarkManager:
    def test_add_and_list_bookmarks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            manager.add_bookmark("/tmp/book.pdf", 5, "Chapter 1")

            items = manager.list_bookmarks("/tmp/book.pdf")
            assert len(items) == 1
            assert items[0].page == 5
            assert items[0].title == "Chapter 1"

    def test_toggle_bookmark_adds_then_removes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            assert manager.toggle_bookmark("/tmp/book.pdf", 1, "Intro") is True
            assert manager.is_bookmarked("/tmp/book.pdf", 1) is True
            assert manager.toggle_bookmark("/tmp/book.pdf", 1, "Intro") is False
            assert manager.is_bookmarked("/tmp/book.pdf", 1) is False

    def test_bookmarks_are_scoped_by_book(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            manager.add_bookmark("/tmp/book1.pdf", 1, "One")
            manager.add_bookmark("/tmp/book2.pdf", 2, "Two")

            assert len(manager.list_bookmarks("/tmp/book1.pdf")) == 1
            assert len(manager.list_bookmarks("/tmp/book2.pdf")) == 1

    def test_list_bookmarks_sorted_by_page(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            manager.add_bookmark("/tmp/book.pdf", 10, "Ten")
            manager.add_bookmark("/tmp/book.pdf", 2, "Two")

            pages = [item.page for item in manager.list_bookmarks("/tmp/book.pdf")]
            assert pages == [2, 10]

    def test_update_bookmark_title(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            manager.add_bookmark("/tmp/book.pdf", 3, "Old")
            updated = manager.update_bookmark("/tmp/book.pdf", 3, "New")

            assert updated is not None
            assert updated.title == "New"
            assert manager.get_bookmark("/tmp/book.pdf", 3).title == "New"

    def test_update_bookmark_rejects_blank_title(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            manager.add_bookmark("/tmp/book.pdf", 3, "Old")
            updated = manager.update_bookmark("/tmp/book.pdf", 3, "   ")

            assert updated is None
            assert manager.get_bookmark("/tmp/book.pdf", 3).title == "Old"

    def test_path_normalization_matches_relative_and_absolute(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = Path(tmpdir) / "books"
            books_dir.mkdir()
            abs_book = str(books_dir / "book.pdf")
            dotdot_book = str(books_dir / ".." / "books" / "book.pdf")

            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")
            manager.add_bookmark(dotdot_book, 4, "Norm")

            assert manager.is_bookmarked(abs_book, 4) is True
            items = manager.list_bookmarks(abs_book)
            assert len(items) == 1
            assert items[0].book_path == abs_book

            updated = manager.update_bookmark(dotdot_book, 4, "Updated")
            assert updated is not None
            assert manager.get_bookmark(abs_book, 4).title == "Updated"
            assert manager.remove_bookmark(abs_book, 4) is True
            assert manager.is_bookmarked(dotdot_book, 4) is False

            monkeypatch.chdir(books_dir)
            cwd_book = os.path.abspath("book.pdf")
            manager.add_bookmark("./book.pdf", 2, "Relative")
            assert manager.is_bookmarked(cwd_book, 2) is True
            assert manager.is_bookmarked("../books/book.pdf", 2) is True
            assert manager.list_bookmarks(cwd_book)[0].book_path == cwd_book

    def test_cache_hits_and_invalidates_on_external_change_and_local_write(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            bookmarks_path = Path(tmpdir) / "bookmarks.json"
            manager = BookmarkManager(bookmarks_path)
            manager.add_bookmark("/tmp/book.pdf", 2, "Page 3")

            orig_read_text = Path.read_text
            read_count = 0

            def counted_read_text(self: Path, *args, **kwargs) -> str:
                nonlocal read_count
                if self == bookmarks_path:
                    read_count += 1
                return orig_read_text(self, *args, **kwargs)

            monkeypatch.setattr(Path, "read_text", counted_read_text)

            assert manager.is_bookmarked("/tmp/book.pdf", 2) is True
            assert read_count == 1

            # Subsequent lookups / page flips should hit in-memory cache.
            assert manager.is_bookmarked("/tmp/book.pdf", 2) is True
            assert manager.is_bookmarked("/tmp/book.pdf", 99) is False
            assert len(manager.list_bookmarks("/tmp/book.pdf")) == 1
            assert read_count == 1

            # External write should change mtime and invalidate cache.
            prev_mtime = bookmarks_path.stat().st_mtime_ns
            payload = json.loads(orig_read_text(bookmarks_path, encoding="utf-8"))
            payload.append(
                {
                    "book_path": "/tmp/book.pdf",
                    "page": 7,
                    "title": "External",
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            )
            bookmarks_path.write_text(json.dumps(payload), encoding="utf-8")
            stat = bookmarks_path.stat()
            if stat.st_mtime_ns == prev_mtime:
                os.utime(bookmarks_path, ns=(stat.st_atime_ns, prev_mtime + 1_000_000))

            assert manager.is_bookmarked("/tmp/book.pdf", 7) is True
            assert read_count == 2
            assert manager.is_bookmarked("/tmp/book.pdf", 7) is True
            assert read_count == 2

            # Local write should invalidate cache so next read reloads cleanly.
            manager.add_bookmark("/tmp/book.pdf", 10, "Page 11")
            assert manager._cache is None
            assert manager.is_bookmarked("/tmp/book.pdf", 10) is True
            assert read_count == 3
            assert manager.is_bookmarked("/tmp/book.pdf", 10) is True
            assert read_count == 3

    def test_atomic_write_cleans_up_temp_file_on_error(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            bookmarks_path = Path(tmpdir) / "bookmarks.json"
            manager = BookmarkManager(bookmarks_path)
            manager.add_bookmark("/tmp/book.pdf", 1, "Keep")

            def fail_replace(src, dst):
                raise OSError("simulated replace failure")

            monkeypatch.setattr("aura.paths.os.replace", fail_replace)

            with pytest.raises(OSError):
                manager.add_bookmark("/tmp/book.pdf", 2, "Fail")

            tmp_files = list(Path(tmpdir).glob("*.tmp"))
            assert tmp_files == []

            fresh = BookmarkManager(bookmarks_path)
            assert fresh.is_bookmarked("/tmp/book.pdf", 1) is True
            assert fresh.is_bookmarked("/tmp/book.pdf", 2) is False

    def test_upsert_note_creates_and_updates_json_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BookmarkManager(Path(tmpdir) / "bookmarks.json")

            created = manager.upsert_note("/tmp/book.pdf", 4, "Intro", "First note", "Quote 1")
            assert created.title == "Intro"
            assert created.note == "First note"
            assert created.excerpt == "Quote 1"

            updated = manager.upsert_note("/tmp/book.pdf", 4, "", "Second note", "Quote 2")
            assert updated.title == "Intro"
            assert updated.note == "Second note"
            assert updated.excerpt == "Quote 2"
