"""Tests for recent_files.py - recent file tracking."""

import os
import tempfile
from pathlib import Path

import pytest

from aura.recent_files import RecentFileManager


class TestRecentFileManager:
    def test_record_open_and_list_recent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recent_path = Path(tmpdir) / "recent.json"
            book = Path(tmpdir) / "book.pdf"
            book.write_text("test")

            mgr = RecentFileManager(recent_path)
            mgr.record_open(str(book), current_page=3)

            items = mgr.list_recent()
            assert len(items) == 1
            assert items[0].path == str(book)
            assert items[0].current_page == 3
            assert items[0].title == "book.pdf"

    def test_update_progress(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recent_path = Path(tmpdir) / "recent.json"
            book = Path(tmpdir) / "book.pdf"
            book.write_text("test")

            mgr = RecentFileManager(recent_path)
            mgr.record_open(str(book), current_page=1)
            mgr.update_progress(str(book), 7)

            items = mgr.list_recent()
            assert items[0].current_page == 7

    def test_most_recent_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recent_path = Path(tmpdir) / "recent.json"
            books_dir = Path(tmpdir) / "books"
            books_dir.mkdir()
            book = books_dir / "book.pdf"
            book.write_text("test")

            mgr = RecentFileManager(recent_path)
            mgr.record_open(str(book))

            assert mgr.most_recent_dir() == books_dir

    def test_list_recent_skips_missing_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recent_path = Path(tmpdir) / "recent.json"
            missing = Path(tmpdir) / "missing.pdf"

            mgr = RecentFileManager(recent_path)
            mgr.record_open(str(missing))

            assert mgr.list_recent() == []

    def test_path_normalization_relative_and_dotdot(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            books_dir = Path(tmpdir) / "books"
            books_dir.mkdir()
            book = books_dir / "book.pdf"
            book.write_text("test")

            mgr = RecentFileManager(Path(tmpdir) / "recent.json")
            dotdot_book = str(books_dir / ".." / "books" / "book.pdf")
            mgr.record_open(dotdot_book, current_page=2)
            mgr.update_progress(str(book), 5)

            items = mgr.list_recent()
            assert len(items) == 1
            assert items[0].path == str(book)
            assert items[0].current_page == 5

            monkeypatch.chdir(books_dir)
            cwd_book = os.path.abspath("book.pdf")
            mgr2 = RecentFileManager(Path(tmpdir) / "recent2.json")
            mgr2.record_open("./book.pdf", current_page=1)
            mgr2.update_progress("../books/book.pdf", 6)
            mgr2.record_open(cwd_book, current_page=7)

            items2 = mgr2.list_recent()
            assert len(items2) == 1
            assert items2[0].path == cwd_book
            assert items2[0].current_page == 7

    def test_atomic_write_cleans_up_temp_file_on_error(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            recent_path = Path(tmpdir) / "recent.json"
            book = Path(tmpdir) / "book.pdf"
            book.write_text("test")

            mgr = RecentFileManager(recent_path)
            mgr.record_open(str(book), current_page=2)

            def fail_replace(src, dst):
                raise OSError("simulated replace failure")

            monkeypatch.setattr("aura.recent_files.os.replace", fail_replace)

            with pytest.raises(OSError):
                mgr.update_progress(str(book), 9)

            assert list(Path(tmpdir).glob("*.tmp")) == []
            assert RecentFileManager(recent_path).list_recent()[0].current_page == 2
