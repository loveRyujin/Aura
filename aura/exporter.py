"""Obsidian / Logseq compatible Markdown exporter for notes and AI Q&A."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from aura.bookmarks import Bookmark
from aura.paths import normalize_path
from aura.session import ChatSession


def extract_qa_pairs(
    sessions: list[ChatSession],
    *,
    only_pinned: bool = True,
) -> list[tuple[str, str, str]]:
    """Extract ``(session_title, question, answer)`` tuples from chat sessions."""
    pairs: list[tuple[str, str, str]] = []
    for session in sessions:
        last_user = ""
        for msg in session.messages:
            if msg.role == "user":
                last_user = msg.content.strip()
            elif msg.role == "assistant":
                if only_pinned and not msg.pinned:
                    continue
                answer = msg.content.strip()
                if not answer:
                    continue
                pairs.append((session.title, last_user, answer))
    return pairs


def render_book_notes_markdown(
    *,
    title: str,
    book_path: str,
    bookmarks: list[Bookmark],
    sessions: list[ChatSession],
    include_bookmarks: bool = True,
    only_pinned_qa: bool = True,
    exported_at: str | None = None,
) -> str:
    """Render bookmarks, reading notes, and selected AI Q&A as Markdown."""
    normalized_source = normalize_path(book_path) if book_path else ""
    timestamp = exported_at or datetime.now(UTC).isoformat()
    selected_bookmarks = (
        sorted(bookmarks, key=lambda b: (b.page, b.created_at))
        if include_bookmarks
        else []
    )
    qa_pairs = extract_qa_pairs(sessions, only_pinned=only_pinned_qa)

    lines: list[str] = [
        "---",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"source: {json.dumps(normalized_source, ensure_ascii=False)}",
        f"exported_at: {json.dumps(timestamp, ensure_ascii=False)}",
        "tags:",
        "  - aura",
        "  - reading-notes",
        f"bookmarks_count: {len(selected_bookmarks)}",
        f"qa_count: {len(qa_pairs)}",
        "---",
        "",
        f"# {title}",
        "",
    ]

    if selected_bookmarks:
        lines.append("## Bookmarks & Notes")
        lines.append("")
        for bm in selected_bookmarks:
            lines.append(f"### p.{bm.page + 1} — {bm.title}")
            lines.append("")
            excerpt = bm.excerpt.strip()
            if excerpt:
                for qline in excerpt.splitlines():
                    lines.append(f"> {qline}")
                lines.append("")
            note = bm.note.strip()
            if note:
                lines.append(note)
                lines.append("")

    if qa_pairs:
        heading = "## Selected AI Q&A" if only_pinned_qa else "## AI Q&A"
        lines.append(heading)
        lines.append("")
        for sess_title, question, answer in qa_pairs:
            single_line_q = " ".join(question.splitlines()).strip()
            q_label = single_line_q[:80] if single_line_q else sess_title
            if len(single_line_q) > 80:
                q_label = q_label.rstrip() + "..."
            lines.append(f"### Q: {q_label}")
            lines.append("")
            if question and ("\n" in question or len(single_line_q) > 80):
                lines.append(f"**Prompt ({sess_title}):**")
                lines.append("")
                lines.append(question)
                lines.append("")
            lines.append(answer)
            lines.append("")

    if not selected_bookmarks and not qa_pairs:
        lines.append("_No bookmarks, notes, or AI Q&A exported yet._")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def default_export_path(book_path: Path | str) -> Path:
    """Return the default ``<book_stem>_notes.md`` export path next to the document."""
    raw = str(book_path).strip()
    if not raw:
        return Path.cwd() / "aura_notes.md"
    norm = Path(normalize_path(raw))
    return norm.with_name(f"{norm.stem}_notes.md")


def export_book_notes(
    output_path: Path,
    *,
    title: str,
    book_path: str,
    bookmarks: list[Bookmark],
    sessions: list[ChatSession],
    include_bookmarks: bool = True,
    only_pinned_qa: bool = True,
    exported_at: str | None = None,
) -> Path:
    """Render and atomically write reading notes Markdown to *output_path*."""
    target = Path(normalize_path(output_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    content = render_book_notes_markdown(
        title=title,
        book_path=book_path,
        bookmarks=bookmarks,
        sessions=sessions,
        include_bookmarks=include_bookmarks,
        only_pinned_qa=only_pinned_qa,
        exported_at=exported_at,
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target
