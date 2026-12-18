"""Tests for Obsidian/Logseq compatible Markdown export."""

from __future__ import annotations

from pathlib import Path

from aura.bookmarks import Bookmark
from aura.exporter import (
    default_export_path,
    export_book_notes,
    extract_qa_pairs,
    render_book_notes_markdown,
)
from aura.session import ChatMessage, ChatSession


class TestMarkdownExporter:
    def test_extract_qa_pairs_pinned_vs_all(self):
        sessions = [
            ChatSession(
                id="s1",
                title="Ch1 Notes",
                book_path="/tmp/book.pdf",
                messages=[
                    ChatMessage(role="user", content="Q1"),
                    ChatMessage(role="assistant", content="A1", pinned=False),
                    ChatMessage(role="user", content="Q2"),
                    ChatMessage(role="assistant", content="A2", pinned=True),
                ],
            )
        ]
        pinned_pairs = extract_qa_pairs(sessions, only_pinned=True)
        assert pinned_pairs == [("Ch1 Notes", "Q2", "A2")]

        all_pairs = extract_qa_pairs(sessions, only_pinned=False)
        assert all_pairs == [("Ch1 Notes", "Q1", "A1"), ("Ch1 Notes", "Q2", "A2")]

    def test_render_and_atomic_export(self, tmp_path: Path):
        book_path = tmp_path / "Deep Learning.pdf"
        bookmarks = [
            Bookmark(
                book_path=str(book_path),
                page=4,
                title="Attention Mechanism",
                created_at="2026-01-02T00:00:00Z",
                note="Key insight about scaled dot-product.",
                excerpt="Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V",
            ),
            Bookmark(
                book_path=str(book_path),
                page=1,
                title="Intro",
                created_at="2026-01-01T00:00:00Z",
            ),
        ]
        sessions = [
            ChatSession(
                id="s1",
                title="Transformers",
                book_path=str(book_path),
                messages=[
                    ChatMessage(role="user", content="Why scale by sqrt(d_k)?"),
                    ChatMessage(
                        role="assistant",
                        content="To keep dot products from pushing softmax into tiny gradients [p.5].",
                        pinned=True,
                    ),
                ],
            )
        ]

        md = render_book_notes_markdown(
            title="Deep Learning",
            book_path=str(book_path),
            bookmarks=bookmarks,
            sessions=sessions,
            include_bookmarks=True,
            only_pinned_qa=True,
            exported_at="2026-12-13T12:00:00Z",
        )
        assert '---\ntitle: "Deep Learning"' in md
        assert "bookmarks_count: 2" in md
        assert "qa_count: 1" in md
        assert "### p.2 — Intro" in md
        assert "### p.5 — Attention Mechanism" in md
        assert "> Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V" in md
        assert "Key insight about scaled dot-product." in md
        assert "## Selected AI Q&A" in md
        assert "### Q: Why scale by sqrt(d_k)?" in md

        # Sorted order: page 2 before page 5
        assert md.index("p.2 — Intro") < md.index("p.5 — Attention Mechanism")

        default_out = default_export_path(book_path)
        assert default_out == tmp_path / "Deep Learning_notes.md"

        written = export_book_notes(
            tmp_path / "vault" / "notes.md",
            title="Deep Learning",
            book_path=str(book_path),
            bookmarks=bookmarks,
            sessions=sessions,
        )
        assert written.exists()
        assert "Attention Mechanism" in written.read_text(encoding="utf-8")

    def test_empty_export_contains_placeholder(self, tmp_path: Path):
        md = render_book_notes_markdown(
            title="Empty",
            book_path=str(tmp_path / "empty.pdf"),
            bookmarks=[],
            sessions=[],
        )
        assert "No bookmarks, notes, or AI Q&A exported yet." in md

    def test_export_atomic_write_cleans_up_temp_file_on_error(self, tmp_path: Path, monkeypatch):
        out_path = tmp_path / "notes.md"

        def fail_replace(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("aura.paths.os.replace", fail_replace)
        try:
            export_book_notes(
                out_path,
                title="Empty",
                book_path=str(tmp_path / "empty.pdf"),
                bookmarks=[],
                sessions=[],
            )
        except OSError:
            pass
        else:
            raise AssertionError("Expected OSError")

        assert not out_path.exists()
        assert list(tmp_path.glob("*.tmp")) == []
