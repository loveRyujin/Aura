"""AI assistant sidebar — chat UI with sessions, slash commands, and markdown."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.events import Click, Key, MouseDown, MouseMove, MouseUp, Resize
from textual.message import Message
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Label, Markdown, Static, TextArea

from aura.ai_service import (
    SLASH_COMMANDS,
    ContextScope,
    TokenUsage,
    extract_cited_pages,
    linkify_citations,
    parse_citation_href,
    parse_slash_command,
)
from aura.i18n import has_translation, is_zh, t, t_pair
from aura.markup import escape_markup as _escape_markup
from aura.rag import RetrievedChunk
from aura.session import (
    ChatSession,
    SessionSummary,
    display_session_title,
    serialize_message_sources,
)

MIN_WIDTH = 30
MAX_WIDTH_RATIO = 0.7
_MIN_VIEWER_WIDTH = 20
_STREAM_CHUNK_FREEZE_CHARS = 1600
_STREAM_SINGLE_LINE_MAX_CHARS = 8192

_AUTO_CHAT_TITLE_RE = re.compile(r"^Chat (\d+)$")
_TRAILING_CANCELLED_RE = re.compile(r"\n\n\*\[(?:Cancelled|已取消)\]\*\Z")
_RAG_READY_CHUNKS_RE = re.compile(
    r"^(?:Index ready \((\d+) chunks\)|索引已就绪（(\d+)\s*个片段）)$"
)
_RAG_FAILED_RE = re.compile(
    r"^(?:Index failed \(current-page mode\)|索引构建失败（当前页模式）):\s*(.*)$",
    re.DOTALL,
)
_RAG_INDEXING_PROG_RE = re.compile(
    r"^(?:Indexing (\d+)/(\d+) \(Page/Chapter Q&A ready\)\.\.\."
    r"|索引构建中 (\d+)/(\d+)（当前页/章节问答可用）\.\.\.)$"
)
_RAG_BUILDING_PROG_RE = re.compile(r"^(?:Building index|正在构建索引):\s*(\d+)/(\d+)$")
_RAG_READY_SUFFIX_RE = re.compile(
    r"^(.*?)(?: \(Page/Chapter Q&A ready\)\.\.\.|（当前页/章节问答可用）\.\.\.)$"
)

_SLASH_DESC_KEYS: dict[str, str] = {
    "summary": "ai.slash.summary.desc",
    "keypoints": "ai.slash.keypoints.desc",
    "translate": "ai.slash.translate.desc",
    "explain": "ai.slash.explain.desc",
    "quiz": "ai.slash.quiz.desc",
    "vision": "ai.slash.vision.desc",
    "model": "ai.slash.model.desc",
    "theme": "ai.slash.theme.desc",
    "lang": "ai.slash.lang.desc",
}


def _sidebar_slash_names() -> tuple[str, ...]:
    names = list(SLASH_COMMANDS.keys())
    if "lang" not in names:
        names.append("lang")
    return tuple(names)


def _slash_command_hint_line(name: str) -> str:
    display_cmd = "/lang [zh|en]" if name == "lang" else f"/{name}"
    desc_key = _SLASH_DESC_KEYS.get(name)
    if desc_key is not None:
        desc = t(desc_key)
    elif name in SLASH_COMMANDS:
        desc = SLASH_COMMANDS[name].description
    else:
        desc = ""
    return _escape_markup(f"  {display_cmd} — {desc}")


def _parse_lang_slash_command(raw_input: str) -> str | None:
    """If *raw_input* is ``/lang`` (with optional argument), return stripped arg; else None."""
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(maxsplit=1)
    if parts[0][1:].lower() != "lang":
        return None
    return parts[1].strip() if len(parts) > 1 else ""


def _localized_session_title(title: str, book_path: str = "") -> str:
    raw = display_session_title(title, book_path)
    if not is_zh():
        return raw
    if raw == "New Chat":
        return t("ai.new_chat")
    if raw == "AI Chat":
        return t("ai.ai_chat")
    m = _AUTO_CHAT_TITLE_RE.fullmatch(raw)
    if m:
        return f"对话 {m.group(1)}"
    return raw


def _localize_cancelled_markdown(markdown: str) -> str:
    if _TRAILING_CANCELLED_RE.search(markdown):
        return _TRAILING_CANCELLED_RE.sub(f"\n\n*{t('ai.cancelled_badge')}*", markdown)
    return markdown


def _localize_rag_base(base: str) -> str:
    cleaned = base.strip()
    if cleaned in ("Building retrieval index", "正在构建检索索引"):
        return t("ai.rag.building").removesuffix("...")
    if cleaned in ("Document changed, rebuilding index", "文档已变更，正在重建索引"):
        return t("ai.rag.stale").removesuffix("...")
    if cleaned in ("Building index", "正在构建索引"):
        return t_pair("Building index", "正在构建索引")
    return base


def _localize_rag_full(text: str) -> str:
    cleaned = text.strip()
    if cleaned in ("Building retrieval index...", "正在构建检索索引..."):
        return t("ai.rag.building")
    if cleaned in ("Document changed, rebuilding index...", "文档已变更，正在重建索引..."):
        return t("ai.rag.stale")
    if cleaned in ("Building index...", "正在构建索引..."):
        return t_pair("Building index...", "正在构建索引...")
    return text


def _localize_rag_status(raw_text: str, *, is_indexing: bool) -> str:
    stripped = raw_text.strip()
    if not stripped:
        return raw_text

    m_chunks = _RAG_READY_CHUNKS_RE.fullmatch(stripped)
    if m_chunks:
        count = m_chunks.group(1) or m_chunks.group(2)
        return t("ai.rag.ready_chunks", count=count)

    if stripped in ("Index ready", "索引已就绪"):
        return t("ai.rag.ready")

    if stripped in (
        "No extractable text (current-page mode)",
        "无可提取文本（当前页模式）",
    ):
        return t("ai.rag.no_text")

    m_failed = _RAG_FAILED_RE.fullmatch(stripped)
    if m_failed:
        return t("ai.rag.failed", error=m_failed.group(1))

    m_idx_prog = _RAG_INDEXING_PROG_RE.fullmatch(stripped)
    if m_idx_prog:
        done = m_idx_prog.group(1) or m_idx_prog.group(3)
        total = m_idx_prog.group(2) or m_idx_prog.group(4)
        return t("ai.rag.indexing_progress", done=done, total=total)

    if stripped in (
        "Indexing (Page/Chapter Q&A ready)...",
        "索引构建中（当前页/章节问答可用）...",
    ):
        return t("ai.rag.indexing_ready")

    m_build_prog = _RAG_BUILDING_PROG_RE.fullmatch(stripped)
    if m_build_prog:
        done, total = m_build_prog.group(1), m_build_prog.group(2)
        if is_indexing:
            return t("ai.rag.indexing_progress", done=done, total=total)
        return t("ai.rag.building_progress", done=done, total=total)

    m_suffixed = _RAG_READY_SUFFIX_RE.fullmatch(stripped)
    if m_suffixed:
        base = _localize_rag_base(m_suffixed.group(1))
        return t("ai.rag.page_chapter_ready_suffix", base=base)

    localized = _localize_rag_full(raw_text)
    if is_indexing and "ready" not in stripped.lower() and "可用" not in stripped:
        base = localized[:-3] if localized.endswith("...") else localized
        return t("ai.rag.page_chapter_ready_suffix", base=base)
    return localized


def _deserialize_sources(raw_sources: Sequence[dict[str, Any]] | None) -> list[RetrievedChunk]:
    """Reconstruct RetrievedChunk instances from persisted ChatMessage.sources dicts."""
    if not raw_sources:
        return []
    chunks: list[RetrievedChunk] = []
    for src in serialize_message_sources(raw_sources):
        chunks.append(
            RetrievedChunk(
                text=str(src["text"]),
                page_num=int(src["page_num"]),
                section=str(src["section"]),
                distance=float(src["distance"]),
            )
        )
    return chunks


class CompressedSummaryBanner(Vertical):
    """Subtle, collapsible banner indicating earlier turns were summarized."""

    DEFAULT_CSS = """
    CompressedSummaryBanner {
        width: 100%;
        height: auto;
        margin: 0 0 1 0;
        padding: 0 2;
        background: $surface-darken-1;
        border-left: solid $primary;
    }
    CompressedSummaryBanner #summary-toggle {
        width: 100%;
        height: 1;
        color: $text-muted;
    }
    CompressedSummaryBanner #summary-toggle:hover {
        color: $accent;
        text-style: bold;
    }
    CompressedSummaryBanner #summary-body {
        width: 100%;
        height: auto;
        display: none;
        padding: 1 0 0 0;
        color: $text-muted;
    }
    """

    def __init__(self, summary: str) -> None:
        super().__init__()
        self._summary = summary.strip()
        self._expanded = False

    @property
    def summary_text(self) -> str:
        return self._summary

    @property
    def expanded(self) -> bool:
        return self._expanded

    def _toggle_label(self) -> str:
        arrow = "▾" if self._expanded else "▸"
        return f"{_escape_markup(t('ai.summary_banner'))} {arrow}"

    def compose(self) -> ComposeResult:
        yield Static(self._toggle_label(), id="summary-toggle")
        yield Static(_escape_markup(self._summary), id="summary-body")

    def refresh_language(self) -> None:
        with suppress(NoMatches):
            self.query_one("#summary-toggle", Static).update(self._toggle_label())

    def on_click(self, event: Click) -> None:
        event.stop()
        self._expanded = not self._expanded
        self.query_one("#summary-body", Static).display = self._expanded
        self.query_one("#summary-toggle", Static).update(self._toggle_label())


# ── Chat bubble ──────────────────────────────────────────────────


class ChatBubble(Static):
    """A single chat message (plain text during streaming)."""

    DEFAULT_CSS = """
    ChatBubble {
        width: 100%;
        padding: 1 2;
        margin: 0 0 1 0;
    }
    ChatBubble.user-msg {
        background: $primary-darken-2;
        border-left: thick $primary;
    }
    ChatBubble.ai-msg {
        background: $surface;
        border-left: thick $success;
    }
    ChatBubble.error-msg {
        background: $error 20%;
        border-left: thick $error;
    }
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._bubble_kind: str = ""
        self._raw_text: str = ""
        self._i18n_key: str | None = None

    def refresh_language(self) -> None:
        if self._bubble_kind == "user":
            self.update(f"[bold cyan]{t('ai.user_label')}[/]\n{_escape_markup(self._raw_text)}")
        elif self._bubble_kind == "error":
            err_msg = t(self._i18n_key) if self._i18n_key else self._raw_text
            self.update(f"[bold red]{t('ai.error_label')}[/]\n{_escape_markup(err_msg)}")
        elif self._bubble_kind == "blocked_no_doc":
            self.update(f"[dim]{_escape_markup(t('ai.blocked.no_doc'))}[/]")
        elif self._bubble_kind == "blocked_indexing":
            self.update(f"[dim]{_escape_markup(t('ai.blocked.indexing'))}[/]")


class _StreamingBubble(Vertical):
    """Incremental streaming AI bubble that freezes completed newline chunks."""

    DEFAULT_CSS = """
    _StreamingBubble {
        width: 100%;
        height: auto;
        padding: 1 2;
        margin: 0 0 1 0;
        background: $surface;
        border-left: thick $success;
    }
    _StreamingBubble Static {
        width: 100%;
        height: auto;
        padding: 0;
        margin: 0;
    }
    """

    def __init__(self, model_name: str) -> None:
        super().__init__(classes="ai-msg")
        self._model_name = model_name
        self._tail_chunks: list[str] = []
        self._tail_len = 0
        self._has_frozen = False
        self._is_cancelled = False
        self._tail = Static(self._render_tail("", cursor=True))
        self._blocks: list[Static] = [self._tail]

    def compose(self) -> ComposeResult:
        yield from self._blocks

    def _render_tail(
        self,
        text: str,
        *,
        cursor: bool = False,
        cancelled: bool = False,
    ) -> Content:
        parts: list[str | tuple[str, str]] = []
        if not self._has_frozen:
            parts.append((self._model_name, "bold green"))
            parts.append("\n")
        if text:
            parts.append(text)
        if cursor:
            parts.append("▍")
        if cancelled:
            parts.append("\n")
            parts.append((t("ai.cancelled_badge"), "dim italic"))
        return Content.assemble(*parts)

    def append_text(self, delta: str) -> None:
        if not delta:
            return
        self._tail_chunks.append(delta)
        self._tail_len += len(delta)
        self._flush()

    def _flush(self) -> None:
        combined = "".join(self._tail_chunks)
        while len(combined) >= _STREAM_CHUNK_FREEZE_CHARS:
            split_at = combined.rfind("\n")
            if split_at != -1:
                frozen = combined[:split_at]
                combined = combined[split_at + 1 :]
                self._freeze_and_advance(frozen)
                continue
            if len(combined) > _STREAM_SINGLE_LINE_MAX_CHARS:
                ws = combined.rfind(" ", 0, _STREAM_SINGLE_LINE_MAX_CHARS)
                cut = ws + 1 if ws > 0 else _STREAM_SINGLE_LINE_MAX_CHARS
                frozen = combined[:cut]
                combined = combined[cut:]
                self._freeze_and_advance(frozen)
                continue
            break
        self._tail_chunks = [combined] if combined else []
        self._tail_len = len(combined)
        self._tail.update(self._render_tail(combined, cursor=True))

    def _freeze_and_advance(self, frozen: str) -> None:
        self._tail.update(self._render_tail(frozen, cursor=False))
        self._has_frozen = True
        new_tail = Static()
        self._tail = new_tail
        self._blocks.append(new_tail)
        if self.is_mounted:
            self.mount(new_tail)

    def mark_cancelled(self, pending_delta: str = "") -> None:
        self._is_cancelled = True
        if pending_delta:
            self._tail_chunks.append(pending_delta)
        combined = "".join(self._tail_chunks)
        self._tail_chunks = [combined] if combined else []
        self._tail_len = len(combined)
        self._tail.update(self._render_tail(combined, cursor=False, cancelled=True))

    def refresh_language(self) -> None:
        if self._is_cancelled:
            combined = "".join(self._tail_chunks)
            self._tail.update(self._render_tail(combined, cursor=False, cancelled=True))


class CitationSelected(Message):
    """Internal message posted when any citation chip, source, or link is clicked."""

    def __init__(self, page: int, snippet: str = "") -> None:
        super().__init__()
        self.page = page
        self.snippet = snippet


class PinToggled(Message):
    """Internal message posted when a PinChip is clicked."""

    def __init__(self, message_index: int) -> None:
        super().__init__()
        self.message_index = message_index


class AiMarkdownBubble(Markdown):
    """Rendered markdown bubble for finalized AI responses."""

    DEFAULT_CSS = """
    AiMarkdownBubble {
        width: 100%;
        padding: 1 2;
        margin: 0 0 1 0;
        background: $surface;
        border-left: thick $success;
    }
    """

    def __init__(
        self,
        markdown: str | None = None,
        *,
        raw_content: str | None = None,
        max_page: int | None = None,
    ) -> None:
        super().__init__(markdown)
        self._raw_content = raw_content
        self._max_page = max_page

    def refresh_language(self) -> None:
        if self._raw_content is None or not _TRAILING_CANCELLED_RE.search(self._raw_content):
            return
        localized = _localize_cancelled_markdown(self._raw_content)
        target_md = linkify_citations(localized, max_page=self._max_page)
        if target_md != getattr(self, "_markdown", None):
            self.update(target_md)

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        page = parse_citation_href(event.href)
        if page is not None:
            event.stop()
            self.post_message(CitationSelected(page))


class _CitedLabel(Static):
    """Inline prefix label before citation chips ('Cited:' / '引用:')."""

    DEFAULT_CSS = """
    _CitedLabel {
        width: auto;
        height: 1;
        margin-right: 1;
        color: $text-muted;
    }
    """

    def render(self) -> str:
        return t("ai.cited_label")


class CitationChip(Static):
    """Clickable inline citation badge (e.g. [p.12])."""

    DEFAULT_CSS = """
    CitationChip {
        width: auto;
        height: 1;
        padding: 0 1;
        margin-right: 1;
        background: $primary-darken-2;
        color: $accent;
    }
    CitationChip:hover {
        background: $primary;
        text-style: bold;
    }
    """

    def __init__(self, page: int) -> None:
        super().__init__()
        self._page = page

    def render(self) -> str:
        return f"\\[p.{self._page + 1}]"

    def on_click(self) -> None:
        self.post_message(CitationSelected(self._page))


class _SourcesToggle(Static):
    """Toggle button to expand/collapse retrieved source snippets."""

    DEFAULT_CSS = """
    _SourcesToggle {
        width: auto;
        height: 1;
        padding: 0 1;
        color: $text-muted;
    }
    _SourcesToggle:hover {
        color: $accent;
        text-style: bold;
    }
    """

    class Toggled(Message):
        """Posted when the user toggles the source preview list."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self._count = count
        self._expanded = False

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.refresh()

    def render(self) -> str:
        arrow = "▾" if self._expanded else "▸"
        return t("ai.sources_toggle", count=self._count, arrow=arrow)

    def on_click(self) -> None:
        self.post_message(self.Toggled())


class SourcePreviewItem(Static):
    """Clickable preview row for a retrieved RAG chunk."""

    DEFAULT_CSS = """
    SourcePreviewItem {
        width: 100%;
        height: auto;
        padding: 0 1;
        color: $text-muted;
    }
    SourcePreviewItem:hover {
        background: $primary-darken-2;
        color: $text;
    }
    """

    def __init__(self, chunk: RetrievedChunk) -> None:
        self._chunk = chunk
        snippet = " ".join(chunk.text.split())
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        sec = f" · {_escape_markup(chunk.section[:20])}" if chunk.section else ""
        super().__init__(f"[b]p.{chunk.page_num + 1}[/b]{sec}: {_escape_markup(snippet)}")

    def on_click(self) -> None:
        self.post_message(CitationSelected(self._chunk.page_num, snippet=self._chunk.text))


class PinChip(Static):
    """Clickable chip to pin/unpin an AI answer for Markdown export."""

    DEFAULT_CSS = """
    PinChip {
        width: auto;
        height: 1;
        padding: 0 1;
        margin-right: 1;
        color: $text-muted;
    }
    PinChip:hover {
        background: $primary-darken-2;
        color: $accent;
    }
    PinChip.-pinned {
        color: $warning;
        text-style: bold;
    }
    """

    def __init__(self, message_index: int, pinned: bool = False) -> None:
        super().__init__()
        self._message_index = message_index
        self._pinned = pinned

    def on_mount(self) -> None:
        if self._pinned:
            self.add_class("-pinned")

    def set_pinned(self, pinned: bool) -> None:
        self._pinned = pinned
        if pinned:
            self.add_class("-pinned")
        else:
            self.remove_class("-pinned")
        self.refresh()

    def render(self) -> str:
        return t("ai.pinned_chip") if self._pinned else t("ai.pin_chip")

    def on_click(self) -> None:
        self.post_message(PinToggled(self._message_index))


class CitationBar(Widget):
    """Citation badges, pin toggle, and collapsible source-snippet previews."""

    DEFAULT_CSS = """
    CitationBar {
        width: 100%;
        height: auto;
        margin: 0 0 1 0;
        padding: 0 2;
    }
    CitationBar #citation-row {
        width: 100%;
        height: 1;
        overflow-x: auto;
    }
    CitationBar #source-list {
        width: 100%;
        height: auto;
        display: none;
        padding: 0 1;
        background: $surface-darken-1;
        border-left: solid $accent;
    }
    """

    def __init__(
        self,
        cited_pages: list[int],
        sources: list[RetrievedChunk],
        *,
        message_index: int | None = None,
        pinned: bool = False,
    ) -> None:
        super().__init__()
        self._cited_pages = cited_pages
        self._sources = sources
        self._message_index = message_index
        self._pinned = pinned
        self._expanded = False

    @property
    def message_index(self) -> int | None:
        return self._message_index

    @property
    def pinned(self) -> bool:
        return self._pinned

    def set_pinned(self, pinned: bool) -> None:
        self._pinned = pinned
        with suppress(NoMatches):
            self.query_one(PinChip).set_pinned(pinned)

    def compose(self) -> ComposeResult:
        with Horizontal(id="citation-row"):
            if self._cited_pages:
                yield _CitedLabel()
            for page in self._cited_pages[:8]:
                yield CitationChip(page)
            if self._sources:
                yield _SourcesToggle(len(self._sources))
            if self._message_index is not None:
                yield PinChip(self._message_index, pinned=self._pinned)
        if self._sources:
            with Vertical(id="source-list"):
                for chunk in self._sources:
                    yield SourcePreviewItem(chunk)

    def refresh_language(self) -> None:
        for cited_lbl in self.query(_CitedLabel):
            cited_lbl.refresh()
        for toggle in self.query(_SourcesToggle):
            toggle.refresh()
        for pin in self.query(PinChip):
            pin.refresh()

    def on__sources_toggle_toggled(self, event: _SourcesToggle.Toggled) -> None:
        event.stop()
        self._expanded = not self._expanded
        self.query_one("#source-list", Vertical).display = self._expanded
        self.query_one(_SourcesToggle).set_expanded(self._expanded)


class _ToolbarButton(Static):
    """Clickable compact button inside sidebar headers and toolbars."""

    class Pressed(Message):
        def __init__(self, button_id: str | None) -> None:
            super().__init__()
            self.button_id = button_id

    def on_click(self, event: Click) -> None:
        event.stop()
        self.post_message(self.Pressed(self.id))


class ChatInput(TextArea):
    """Multi-line chat input with Enter-to-submit, newline shortcuts, and Up/Down history."""

    class Submitted(Message):
        def __init__(self, input_widget: ChatInput, value: str) -> None:
            super().__init__()
            self.input = input_widget
            self.value = value

    def __init__(
        self,
        text: str = "",
        *,
        placeholder: str = "",
        id: str | None = None,
    ) -> None:
        super().__init__(
            text,
            soft_wrap=True,
            show_line_numbers=False,
            placeholder=placeholder,
            id=id,
        )
        self._history: list[str] = []
        self._history_idx: int | None = None
        self._draft: str = ""
        self._tab_cycle_matches: list[str] = []
        self._tab_cycle_idx: int = -1
        self._tab_last_completed: str = ""

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, val: str) -> None:
        self._reset_tab_cycle()
        self.load_text(val)

    def _reset_tab_cycle(self) -> None:
        self._tab_cycle_matches = []
        self._tab_cycle_idx = -1
        self._tab_last_completed = ""

    def _try_tab_complete_slash(self) -> bool:
        """Complete a leading ``/cmd`` token on Tab; return True if handled."""
        raw = self.text
        if "\n" in raw:
            return False

        # Support cycling across multiple prefix matches on consecutive Tab presses.
        if (
            self._tab_cycle_matches
            and len(self._tab_cycle_matches) > 1
            and raw == self._tab_last_completed
        ):
            self._tab_cycle_idx = (self._tab_cycle_idx + 1) % len(self._tab_cycle_matches)
            matched_cmd = self._tab_cycle_matches[self._tab_cycle_idx]
            completed = f"/{matched_cmd} "
            self._tab_last_completed = completed
            self.load_text(completed)
            self.move_cursor((0, len(completed)))
            return True

        lstripped = raw.lstrip()
        if not lstripped.startswith("/"):
            return False

        lead_len = len(raw) - len(lstripped)
        parts = lstripped.split(maxsplit=1)
        cmd_token = parts[0] if parts else "/"
        partial = cmd_token[1:]
        rest = parts[1] if len(parts) > 1 else ""
        has_space_after_cmd = len(lstripped) > len(cmd_token)

        # Do not intercept Tab when user has already moved past a completed `/cmd ` into arguments.
        slash_names = _sidebar_slash_names()
        cursor_row, cursor_col = self.cursor_location
        if cursor_row != 0:
            return False
        if has_space_after_cmd and (
            rest or (partial.lower() in slash_names and cursor_col > lead_len + len(cmd_token))
        ):
            if partial.lower() in slash_names or cursor_col > lead_len + len(cmd_token):
                return False

        matches = [name for name in slash_names if name.startswith(partial.lower())]
        if not matches:
            return False

        matched_cmd = matches[0]
        prefix = f"/{matched_cmd} "
        new_text = f"{prefix}{rest}" if rest else prefix
        self._tab_cycle_matches = matches if not rest else []
        self._tab_cycle_idx = 0 if not rest else -1
        self._tab_last_completed = new_text if not rest else ""
        self.load_text(new_text)
        self.move_cursor((0, len(prefix)))
        return True

    def record_history(self, text: str) -> None:
        stripped = text.strip()
        if not stripped:
            return
        if not self._history or self._history[-1] != stripped:
            self._history.append(stripped)
        self._history_idx = None
        self._draft = ""
        self._reset_tab_cycle()

    async def _on_key(self, event: Key) -> None:
        if self.disabled or self.read_only:
            return
        key = event.key
        if key == "tab":
            if self._try_tab_complete_slash():
                event.stop()
                event.prevent_default()
                return
            await super()._on_key(event)
            return
        self._reset_tab_cycle()
        if key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self, self.text))
            return
        if key in ("shift+enter", "ctrl+j", "alt+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if key == "up" and self.cursor_location[0] == 0 and self._history:
            event.stop()
            event.prevent_default()
            if self._history_idx is None:
                self._draft = self.text
                self._history_idx = len(self._history) - 1
            elif self._history_idx > 0:
                self._history_idx -= 1
            self.load_text(self._history[self._history_idx])
            first_len = len(self.document.get_line(0))
            self.move_cursor((0, first_len))
            return
        if (
            key == "down"
            and self.cursor_location[0] == self.document.line_count - 1
            and self._history_idx is not None
        ):
            event.stop()
            event.prevent_default()
            if self._history_idx < len(self._history) - 1:
                self._history_idx += 1
                self.load_text(self._history[self._history_idx])
            else:
                self._history_idx = None
                self.load_text(self._draft)
            self.move_cursor(self.document.end)
            return
        await super()._on_key(event)


# ── Quick-prompt suggestion chip ─────────────────────────────────


class QuickPrompt(Static):
    """A clickable quick-prompt suggestion."""

    DEFAULT_CSS = """
    QuickPrompt {
        width: 100%;
        padding: 0 2;
        margin: 0 0 0 0;
        color: $accent;
    }
    QuickPrompt:hover {
        background: $primary-darken-2;
        text-style: bold;
    }
    """

    class Clicked(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, prompt_text: str, *, i18n_key: str | None = None) -> None:
        super().__init__()
        self._prompt = prompt_text
        self._i18n_key = i18n_key

    @property
    def prompt_text(self) -> str:
        return t(self._i18n_key) if self._i18n_key else self._prompt

    def render(self) -> str:
        return f"  › {self.prompt_text}"

    def on_click(self) -> None:
        self.post_message(self.Clicked(self.prompt_text))


# ── Session list item ────────────────────────────────────────────


class _SessionBarLabel(Label):
    """Keyboard-focusable session switcher header label."""

    can_focus = True

    class Toggled(Message):
        """Posted when the user activates the session switcher bar via keyboard."""

    def on_key(self, event: Key) -> None:
        if event.key in ("enter", "space", "down"):
            event.stop()
            event.prevent_default()
            self.post_message(self.Toggled())


class SessionItem(Static):
    """A clickable and keyboard-focusable session entry in the session picker."""

    can_focus = True

    DEFAULT_CSS = """
    SessionItem {
        width: 100%;
        padding: 0 2;
        height: 1;
    }
    SessionItem:hover {
        background: $primary-darken-2;
    }
    SessionItem:focus {
        background: $primary;
        color: $text;
        text-style: bold;
    }
    SessionItem.-active {
        color: $accent;
        text-style: bold;
    }
    SessionItem.-active:focus {
        background: $primary;
        color: $accent;
        text-style: bold;
    }
    """

    class Selected(Message):
        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    def __init__(self, session: ChatSession | SessionSummary, is_active: bool = False) -> None:
        super().__init__()
        self._session_id = session.id
        self._raw_title = session.title
        self._book_path = session.book_path
        self._title = display_session_title(session.title, session.book_path)
        self._message_count = (
            session.message_count if isinstance(session, SessionSummary) else len(session.messages)
        )
        self._is_active = is_active

    @property
    def session_id(self) -> str:
        return self._session_id

    def on_mount(self) -> None:
        if self._is_active:
            self.add_class("-active")

    def render(self) -> str:
        marker = "▸ " if self._is_active else "  "
        localized_title = _localized_session_title(self._raw_title, self._book_path)
        title = _escape_markup(localized_title[:30])
        msgs = t("ai.session_msgs", count=self._message_count)
        return f"{marker}{title} ({msgs})"

    def _sibling_items(self) -> list[SessionItem]:
        if isinstance(self.parent, Widget):
            return [c for c in self.parent.children if isinstance(c, SessionItem)]
        return [self]

    def on_key(self, event: Key) -> None:
        if event.key in ("enter", "space"):
            event.stop()
            event.prevent_default()
            self.post_message(self.Selected(self._session_id))
            return
        if event.key in ("up", "down", "home", "end"):
            items = self._sibling_items()
            if not items:
                return
            event.stop()
            event.prevent_default()
            try:
                idx = items.index(self)
            except ValueError:
                idx = 0
            if event.key == "up":
                target = items[max(0, idx - 1)]
            elif event.key == "down":
                target = items[min(len(items) - 1, idx + 1)]
            elif event.key == "home":
                target = items[0]
            else:
                target = items[-1]
            target.focus()
            target.scroll_visible(animate=False)

    def on_click(self) -> None:
        self.post_message(self.Selected(self._session_id))


SessionSelected = SessionItem.Selected


# ── Drag handle ──────────────────────────────────────────────────


class SidebarDragHandle(Widget):
    """A draggable resize handle on the left edge of the sidebar."""

    DEFAULT_CSS = """
    SidebarDragHandle {
        width: 1;
        height: 100%;
        dock: left;
        background: $primary-darken-1;
    }
    SidebarDragHandle:hover {
        background: $accent;
    }
    SidebarDragHandle.-active {
        background: $accent;
    }
    """

    class Resized(Message):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.width = width

    def __init__(self) -> None:
        super().__init__()
        self._dragging = False

    def on_mouse_down(self, event: MouseDown) -> None:
        self._dragging = True
        self.add_class("-active")
        self.capture_mouse()
        event.stop()

    def on_mouse_move(self, event: MouseMove) -> None:
        if not self._dragging:
            return
        new_width = self.screen.size.width - event.screen_x
        self.post_message(self.Resized(new_width))
        event.stop()

    def on_mouse_up(self, event: MouseUp) -> None:
        if self._dragging:
            self._dragging = False
            self.remove_class("-active")
            self.release_mouse()
            event.stop()

    def render(self) -> str:
        return "┃"


# ── Main sidebar ─────────────────────────────────────────────────

_QUICK_PROMPTS = [
    "Summarize the document",
    "Explain the key concepts",
    "What are the main takeaways?",
    "Translate to Chinese",
]

_QUICK_PROMPT_KEYS: tuple[str, ...] = (
    "ai.quick_prompt.summarize",
    "ai.quick_prompt.concepts",
    "ai.quick_prompt.takeaways",
    "ai.quick_prompt.translate",
)


class AISidebar(Widget):
    """Keyboard-driven AI chat sidebar with sessions, slash commands, and markdown."""

    DEFAULT_CSS = """
    AISidebar {
        width: 50;
        height: 100%;
        layout: horizontal;
    }
    AISidebar.hidden {
        display: none;
    }

    AISidebar #sidebar-body {
        width: 1fr;
        layout: vertical;
    }

    AISidebar #session-header {
        height: 1;
        width: 100%;
        padding: 0 1;
        background: $primary-background;
        color: $text;
    }
    AISidebar #session-bar {
        width: 1fr;
        height: 1;
        padding: 0;
        background: transparent;
        color: $text;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    AISidebar #session-bar:hover,
    AISidebar #session-bar:focus {
        color: $accent;
        text-style: bold;
    }
    AISidebar #session-actions {
        width: auto;
        height: 1;
        margin-left: 1;
    }
    AISidebar .session-action {
        width: auto;
        height: 1;
        margin-left: 1;
        color: $text-muted;
        text-wrap: nowrap;
    }
    AISidebar .session-action:hover {
        color: $accent;
        text-style: bold;
    }

    AISidebar #ai-toolbar {
        height: 1;
        width: 100%;
        padding: 0 1;
        background: $surface-darken-1;
        color: $text-muted;
    }
    AISidebar #scope-btn {
        width: auto;
        margin-right: 1;
        color: $accent;
        text-wrap: nowrap;
    }
    AISidebar #model-btn {
        width: 1fr;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    AISidebar #scope-btn:hover,
    AISidebar #model-btn:hover {
        color: $text;
        text-style: bold;
    }

    AISidebar #session-list {
        height: auto;
        max-height: 10;
        overflow-y: auto;
        display: none;
        background: $surface;
    }

    AISidebar #chat-scroll {
        height: 1fr;
        padding: 1 1;
    }
    AISidebar #chat-empty {
        color: $text-muted;
        text-align: center;
        padding: 2 1 0 1;
        width: 100%;
    }
    AISidebar #slash-hint {
        height: auto;
        display: none;
        padding: 0 2;
        color: $text-muted;
        background: $surface;
    }
    AISidebar #rag-status {
        height: 1;
        padding: 0 2;
        color: $warning;
    }
    AISidebar #rag-status.ready {
        color: $success;
    }
    AISidebar #status-line {
        height: 1;
        padding: 0 2;
        color: $text-muted;
    }
    AISidebar #ai-input {
        dock: bottom;
        height: auto;
        min-height: 3;
        max-height: 7;
        margin: 0 1 1 1;
        border: tall $primary-darken-1;
    }
    """

    # ── Messages ─────────────────────────────────────────────────

    class ChatMessageSent(Message):
        def __init__(self, text: str, raw_text: str = "") -> None:
            super().__init__()
            self.text = text
            self.raw_text = raw_text

    class CancelRequested(Message):
        """Ask the app to cancel the in-flight AI stream."""

    class SessionSwitched(Message):
        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    class NewSessionRequested(Message):
        """Ask the app to create a new session."""

    class RenameSessionRequested(Message):
        """Ask the app to rename the current session."""

    class DeleteSessionRequested(Message):
        """Ask the app to delete the current session."""

    class CitationClicked(Message):
        """Ask the app to jump to a 0-indexed cited page."""

        def __init__(self, page: int, snippet: str = "") -> None:
            super().__init__()
            self.page = page
            self.snippet = snippet

    class ContextScopeChanged(Message):
        """Notify the app that the AI context scope changed."""

        def __init__(self, scope: ContextScope) -> None:
            super().__init__()
            self.scope = scope

    class ModelSwitchRequested(Message):
        """Ask the app to open the model switcher modal."""

    class ThemeSwitchRequested(Message):
        """Ask the app to switch or list UI themes."""

        def __init__(self, theme_name: str) -> None:
            super().__init__()
            self.theme_name = theme_name

    class LanguageSwitchRequested(Message):
        """Ask the app to switch or list UI languages."""

        def __init__(self, language_arg: str) -> None:
            super().__init__()
            self.language_arg = language_arg

    class MessagePinToggled(Message):
        """Ask the app to toggle pin status on an assistant message."""

        def __init__(self, message_index: int, pinned: bool) -> None:
            super().__init__()
            self.message_index = message_index
            self.pinned = pinned

    # ── Init ─────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__()
        self._streaming = False
        self._is_indexing = False
        self._restore_input_focus = False
        self._ready_for_questions = False
        self._has_document = False
        self._max_page: int = 0
        self._empty_visible = True
        self._active_session: ChatSession | None = None
        self._pending_user_bubble: ChatBubble | None = None
        self._current_bubble: _StreamingBubble | None = None
        self._stream_scroll: VerticalScroll | None = None
        self._ai_tokens: list[str] = []
        self._flushed_token_count = 0
        self._stream_flush_pending = False
        self._stream_flush_timer: Timer | None = None
        self._session_list_open = False
        self._model_name = "AI"
        self._context_scope = ContextScope.BOOK
        self._last_cited_pages: list[int] = []
        self._citation_cycle_idx: int = -1
        self._last_assistant_idx: int | None = None
        self._has_context_info = False
        self._ctx_page = 0
        self._ctx_page_end: int | None = None
        self._ctx_section = ""
        self._ctx_compressed = False
        self._ctx_usage: TokenUsage | None = None
        self._session_bar_explicit = False
        self._rag_raw_text: str | None = None
        self._rag_ready = False
        self._rag_allow_questions: bool | None = None
        self._status_cancelled_only = False

    @property
    def context_scope(self) -> ContextScope:
        return self._context_scope

    @property
    def is_indexing(self) -> bool:
        return self._is_indexing

    @property
    def max_page(self) -> int:
        return self._max_page

    def _effective_max_page(self) -> int | None:
        return self._max_page if self._max_page > 0 else None

    def set_max_page(self, max_page: int) -> None:
        """Set the document page count upper bound to filter hallucinated citations."""
        new_max = max(0, int(max_page))
        old_max = self._max_page
        if new_max == old_max:
            return
        self._max_page = new_max
        self._last_cited_pages = [
            p for p in self._last_cited_pages if 0 <= p and (new_max <= 0 or p < new_max)
        ]
        self._citation_cycle_idx = -1
        if not self.is_mounted or self._streaming:
            return
        if new_max > 0:
            for chip in list(self.query(CitationChip)):
                if chip._page < 0 or chip._page >= new_max:
                    chip.remove()
            for bar in list(self.query(CitationBar)):
                if not list(bar.query(CitationChip)):
                    for cited_lbl in list(bar.query(_CitedLabel)):
                        cited_lbl.remove()
            if old_max > 0 and new_max > old_max and self._active_session is not None:
                self.rebuild_chat(self._active_session)

    def _format_scope_button(self) -> str:
        return t("ai.scope_btn", scope=self._context_scope.label)

    def _format_model_button(self) -> str:
        short = self._model_name or "AI"
        if len(short) > 16:
            short = short[:14] + ".."
        return t("ai.model_btn", model=_escape_markup(short))

    def _sync_binding_descriptions(self) -> None:
        key_map = self._bindings.key_to_bindings
        for key, bindings in list(key_map.items()):
            key_map[key] = [
                dataclasses.replace(b, description=t(f"binding.{b.id}"))
                if b.id and has_translation(f"binding.{b.id}")
                else b
                for b in bindings
            ]
        if self.is_mounted:
            self.refresh_bindings()

    def on_mount(self) -> None:
        self.border_title = t("ai.header_title")
        self._sync_binding_descriptions()

    def compose(self) -> ComposeResult:
        yield SidebarDragHandle()
        with Widget(id="sidebar-body"):
            with Horizontal(id="session-header"):
                yield _SessionBarLabel(t("ai.default_session_bar"), id="session-bar")
                with Horizontal(id="session-actions"):
                    yield _ToolbarButton(
                        t("ai.btn_new"), id="session-new-btn", classes="session-action"
                    )
                    yield _ToolbarButton(
                        t("ai.btn_rename"), id="session-rename-btn", classes="session-action"
                    )
                    yield _ToolbarButton(
                        t("ai.btn_delete"), id="session-del-btn", classes="session-action"
                    )
            with Horizontal(id="ai-toolbar"):
                yield _ToolbarButton(self._format_scope_button(), id="scope-btn")
                yield _ToolbarButton(self._format_model_button(), id="model-btn")
            with VerticalScroll(id="session-list"):
                pass
            with VerticalScroll(id="chat-scroll"):
                yield Label(t("ai.empty_prompt"), id="chat-empty")
                for key in _QUICK_PROMPT_KEYS:
                    yield QuickPrompt(t(key), i18n_key=key)
            yield Label("", id="slash-hint")
            yield Label("", id="rag-status")
            yield Label("", id="status-line")
            yield ChatInput(
                id="ai-input",
                placeholder=t("ai.input.placeholder_initial"),
            )

    BINDINGS = [
        Binding("escape", "cancel_stream", "Cancel", id="ai_cancel_stream"),
        Binding("ctrl+l", "clear_chat", "Clear", id="ai_clear_chat"),
        Binding("ctrl+n", "new_session", "New Session", id="ai_new_session"),
        Binding("ctrl+r", "rename_session", "Rename Session", id="ai_rename_session"),
        Binding(
            "ctrl+d",
            "delete_session",
            "Delete Session",
            priority=True,
            id="ai_delete_session",
        ),
        Binding("ctrl+s", "cycle_scope", "Scope", id="ai_cycle_scope"),
        Binding("ctrl+t", "switch_model", "Model", id="ai_switch_model"),
        Binding("ctrl+g", "jump_citation", "Jump Cite", id="ai_jump_citation"),
        Binding("ctrl+b", "pin_last_message", "Pin Q&A", id="ai_pin_message"),
    ]

    # ── Resize ───────────────────────────────────────────────────

    def _max_available_width(self) -> int:
        parent = self.parent
        screen_width = self.screen.size.width
        container_width = (
            parent.size.width
            if isinstance(parent, Widget) and parent.size.width > 0
            else screen_width
        )
        other_width = 0
        if isinstance(parent, Widget):
            for child in parent.children:
                if (
                    child is self
                    or child.has_class("hidden")
                    or not child.display
                    or type(child).__name__ == "PDFViewer"
                ):
                    continue
                sw = child.styles.width
                if sw is not None and sw.is_fraction:
                    continue
                w = child.outer_size.width
                if w <= 0 and sw is not None and sw.is_cells:
                    w = int(round(sw.value))
                other_width += max(0, w)
        return min(
            int(container_width * MAX_WIDTH_RATIO),
            max(1, container_width - other_width - _MIN_VIEWER_WIDTH),
        )

    def clamp_to_available_width(self) -> None:
        """Shrink sidebar width if needed so the PDF viewer retains readable space."""
        if not self.is_mounted or self.screen is None:
            return
        max_width = self._max_available_width()
        cur_w = self.outer_size.width
        if cur_w <= 0:
            sw = self.styles.width
            if sw is not None and sw.is_cells:
                cur_w = int(round(sw.value))
        if cur_w > max_width:
            self.styles.width = max_width

    def on_sidebar_drag_handle_resized(self, event: SidebarDragHandle.Resized) -> None:
        max_width = self._max_available_width()
        new_width = min(max_width, max(MIN_WIDTH, event.width))
        self.styles.width = new_width

    def on_resize(self, _event: Resize) -> None:
        with suppress(NoMatches):
            self.query_one("#session-actions").display = self.size.width >= 38

    # ── Input handling ───────────────────────────────────────────

    def _refresh_slash_hint(self, raw_text: str | None = None) -> None:
        with suppress(NoMatches):
            hint_label = self.query_one("#slash-hint", Label)
            if raw_text is None:
                raw_text = self.query_one("#ai-input", ChatInput).text
            text = raw_text.strip()
            if text.startswith("/") and "\n" not in text and not self._streaming:
                typed_cmd = text.split()[0][1:].lower() if text else ""
                lines = [
                    _slash_command_hint_line(name)
                    for name in _sidebar_slash_names()
                    if not typed_cmd or name.startswith(typed_cmd)
                ]
                if lines:
                    hint_label.update("\n".join(lines))
                    hint_label.display = True
                    return
            hint_label.display = False

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Show slash-command hints when input starts with /."""
        if event.text_area.id != "ai-input":
            return
        self._refresh_slash_hint(event.text_area.text)

    def _handle_input_submit(self) -> None:
        """Handle Enter key to submit the input."""
        input_widget = self.query_one("#ai-input", ChatInput)
        text = input_widget.value.strip()
        if not text or self._streaming:
            return
        lang_arg = _parse_lang_slash_command(text)
        if lang_arg is not None:
            input_widget.record_history(text)
            input_widget.value = ""
            self.query_one("#slash-hint", Label).display = False
            self.post_message(self.LanguageSwitchRequested(lang_arg))
            return
        parsed = parse_slash_command(text)
        if parsed and parsed.validation_error:
            self.query_one("#slash-hint", Label).display = False
            self.show_error(
                parsed.validation_error,
                i18n_key="ai.slash.explain.usage" if parsed.name == "explain" else None,
            )
            return
        if not (parsed and parsed.is_local) and not self._ready_for_questions:
            self.show_index_blocked_hint()
            return
        input_widget.record_history(text)
        input_widget.value = ""
        self.query_one("#slash-hint", Label).display = False
        if parsed and parsed.is_local:
            if parsed.name == "model":
                self.post_message(self.ModelSwitchRequested())
            elif parsed.name == "theme":
                self.post_message(self.ThemeSwitchRequested(parsed.expanded_prompt))
            return

        final_text = (parsed.expanded_prompt if parsed else "") or text
        self.post_message(self.ChatMessageSent(final_text, raw_text=text))

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        if event.input.id == "ai-input":
            self._handle_input_submit()

    def on_citation_selected(self, event: CitationSelected) -> None:
        event.stop()
        self.post_message(self.CitationClicked(event.page, snippet=event.snippet))

    def on_pin_toggled(self, event: PinToggled) -> None:
        event.stop()
        new_pinned = self._toggle_bar_pin_for_index(event.message_index)
        self.post_message(self.MessagePinToggled(event.message_index, new_pinned))

    def _toggle_bar_pin_for_index(self, message_index: int) -> bool:
        for bar in self.query(CitationBar):
            if bar.message_index == message_index:
                new_state = not bar.pinned
                bar.set_pinned(new_state)
                return new_state
        return True

    def set_message_pinned(self, message_index: int, pinned: bool) -> None:
        """Synchronize the PinChip state for *message_index*."""
        for bar in self.query(CitationBar):
            if bar.message_index == message_index:
                bar.set_pinned(pinned)

    def on__toolbar_button_pressed(self, event: _ToolbarButton.Pressed) -> None:
        event.stop()
        if event.button_id == "scope-btn":
            self.action_cycle_scope()
        elif event.button_id == "model-btn":
            self.action_switch_model()
        elif event.button_id == "session-new-btn":
            self.action_new_session()
        elif event.button_id == "session-rename-btn":
            self.action_rename_session()
        elif event.button_id == "session-del-btn":
            self.action_delete_session()

    # ── Quick prompts ────────────────────────────────────────────

    def on_quick_prompt_clicked(self, event: QuickPrompt.Clicked) -> None:
        if self._streaming:
            return
        if not self._ready_for_questions:
            self.show_index_blocked_hint()
            return
        self.post_message(self.ChatMessageSent(event.text))

    # ── Session picker ───────────────────────────────────────────

    def _render_session_bar(self) -> None:
        with suppress(NoMatches):
            bar = self.query_one("#session-bar", Label)
            if not self._session_bar_explicit:
                bar.update(t("ai.default_session_bar"))
                return
            session = self._active_session
            raw_title = (
                _localized_session_title(session.title, session.book_path)
                if session
                else t("ai.no_session")
            )
            title = _escape_markup(raw_title[:80])
            bar.update(f"{title} ▾")

    def update_session_bar(self, session: ChatSession | None) -> None:
        self._session_bar_explicit = True
        if session is None:
            self._active_session = None
        elif self._active_session is None or self._active_session.id != session.id:
            self._active_session = session
        else:
            self._active_session.title = session.title
        self._render_session_bar()

    def refresh_session_list(
        self,
        sessions: Sequence[ChatSession | SessionSummary],
        active_id: str,
    ) -> None:
        container = self.query_one("#session-list", VerticalScroll)
        container.remove_children()
        items = [SessionItem(s, is_active=(s.id == active_id)) for s in sessions]
        if items:
            container.mount_all(items)

    def _focus_active_session_item(self) -> None:
        if not self._session_list_open:
            return
        with suppress(NoMatches):
            container = self.query_one("#session-list", VerticalScroll)
            items = list(container.query(SessionItem))
            if not items:
                return
            target = next((it for it in items if it._is_active), items[0])
            target.focus()
            target.scroll_visible(animate=False)

    def toggle_session_list(self) -> None:
        container = self.query_one("#session-list", VerticalScroll)
        self._session_list_open = not self._session_list_open
        container.display = self._session_list_open
        if self._session_list_open:
            self.call_after_refresh(self._focus_active_session_item)

    def close_session_list(self) -> None:
        """Collapse the session dropdown if currently open."""
        self._session_list_open = False
        with suppress(NoMatches):
            self.query_one("#session-list", VerticalScroll).display = False

    def on__session_bar_label_toggled(self, event: _SessionBarLabel.Toggled) -> None:
        event.stop()
        self.toggle_session_list()

    def on_session_item_selected(self, event: SessionItem.Selected) -> None:
        self.close_session_list()
        self.post_message(self.SessionSwitched(event.session_id))

    def on_click(self, event) -> None:
        bar = self.query_one("#session-bar", Label)
        if bar.region.contains_point(event.screen_offset):
            self.toggle_session_list()

    # ── Chat display ─────────────────────────────────────────────

    def _set_empty_state(self, visible: bool) -> None:
        """Show or hide the initial empty-state label and quick prompts."""
        if self._empty_visible == visible:
            return
        self._empty_visible = visible
        self.query_one("#chat-empty", Label).display = visible
        for qp in self.query(QuickPrompt):
            qp.display = visible

    @staticmethod
    def _make_user_bubble(text: str) -> ChatBubble:
        bubble = ChatBubble(
            f"[bold cyan]{t('ai.user_label')}[/]\n{_escape_markup(text)}",
            classes="user-msg",
        )
        bubble._bubble_kind = "user"
        bubble._raw_text = text
        return bubble

    def _cancel_stream_flush_timer(self) -> None:
        if self._stream_flush_timer is not None:
            self._stream_flush_timer.stop()
            self._stream_flush_timer = None
        self._stream_flush_pending = False

    def _sync_input_disabled(self) -> None:
        with suppress(NoMatches):
            input_widget = self.query_one("#ai-input", ChatInput)
            can_enable = (
                not self._has_document or self._ready_for_questions
            ) and not self._streaming
            input_widget.disabled = not can_enable

    def _finish_streaming(self, *, remove_bubble: bool = True) -> str:
        """Stop streaming timer/state, return accumulated text, and optionally remove bubble."""
        self._streaming = False
        self._cancel_stream_flush_timer()
        text = "".join(self._ai_tokens)
        self._ai_tokens.clear()
        self._flushed_token_count = 0
        self._stream_scroll = None
        bubble = self._current_bubble
        self._current_bubble = None
        if remove_bubble and bubble is not None:
            bubble.remove()
        self._sync_input_disabled()
        if self._restore_input_focus:
            self._restore_input_focus = False
            if not self.has_class("hidden"):
                with suppress(NoMatches):
                    input_widget = self.query_one("#ai-input", ChatInput)
                    if not input_widget.disabled:
                        input_widget.focus()
        return text

    def _resolve_active_session(self) -> ChatSession | None:
        if self.is_mounted:
            app_mgr = getattr(self.app, "_session_mgr", None)
            app_active = getattr(app_mgr, "active_session", None)
            if isinstance(app_active, ChatSession):
                self._active_session = app_active
                return app_active
        return self._active_session

    def _clear_chat_widgets(self) -> VerticalScroll:
        """Remove all chat message widgets and reset citation/pin state."""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        to_remove = [
            child
            for child in scroll.children
            if isinstance(
                child,
                (
                    ChatBubble,
                    _StreamingBubble,
                    AiMarkdownBubble,
                    CitationBar,
                    CompressedSummaryBanner,
                ),
            )
        ]
        if to_remove:
            scroll.remove_children(to_remove)
        self._pending_user_bubble = None
        self._last_cited_pages = []
        self._citation_cycle_idx = -1
        self._last_assistant_idx = None
        return scroll

    def append_user_message(self, text: str) -> None:
        self._set_empty_state(False)
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        bubble = self._make_user_bubble(text)
        self._pending_user_bubble = bubble
        scroll.mount(bubble)
        scroll.scroll_end(animate=False)

    def begin_ai_response(self, model_name: str = "AI") -> None:
        self._cancel_stream_flush_timer()
        self._status_cancelled_only = False
        self._streaming = True
        self._model_name = model_name
        self._set_empty_state(False)
        self._ai_tokens.clear()
        self._flushed_token_count = 0
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        with suppress(NoMatches):
            self.query_one("#slash-hint", Label).display = False
            input_widget = self.query_one("#ai-input", ChatInput)
            self._restore_input_focus = input_widget.has_focus
            input_widget.disabled = True
            if self._restore_input_focus:
                scroll.focus()
        bubble = _StreamingBubble(model_name)
        scroll.mount(bubble)
        self._current_bubble = bubble
        self._stream_scroll = scroll
        scroll.scroll_end(animate=False)
        self.query_one("#status-line", Label).update(t("ai.thinking_status"))

    def append_ai_token(self, token: str) -> None:
        self._ai_tokens.append(token)
        if self._current_bubble and not self._stream_flush_pending:
            self._stream_flush_pending = True
            self._stream_flush_timer = self.set_timer(0.04, self._flush_stream_tokens)

    def _flush_stream_tokens(self) -> None:
        self._stream_flush_pending = False
        self._stream_flush_timer = None
        if not self._streaming or not self._current_bubble:
            return
        pending = "".join(self._ai_tokens[self._flushed_token_count :])
        self._flushed_token_count = len(self._ai_tokens)
        self._current_bubble.append_text(pending)
        scroll = self._stream_scroll or self.query_one("#chat-scroll", VerticalScroll)
        scroll.scroll_end(animate=False)

    def end_ai_response(
        self,
        sources: list[RetrievedChunk] | None = None,
        *,
        message_index: int | None = None,
        pinned: bool = False,
    ) -> None:
        self._status_cancelled_only = False
        self._pending_user_bubble = None
        text = self._finish_streaming(remove_bubble=True)
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        eff_max = self._effective_max_page()
        cited_pages = extract_cited_pages(text, max_page=eff_max)
        linked_text = linkify_citations(text, max_page=eff_max)
        md_bubble = AiMarkdownBubble(linked_text, raw_content=text, max_page=eff_max)
        scroll.mount(md_bubble)

        source_list = list(sources) if sources else []
        if source_list and message_index is not None:
            active_session = self._resolve_active_session()
            if (
                active_session is not None
                and 0 <= message_index < len(active_session.messages)
                and active_session.messages[message_index].role == "assistant"
            ):
                active_session.messages[message_index].sources = serialize_message_sources(
                    source_list
                )
        if cited_pages or source_list or message_index is not None:
            scroll.mount(
                CitationBar(
                    cited_pages,
                    source_list,
                    message_index=message_index,
                    pinned=pinned,
                )
            )
        if message_index is not None:
            self._last_assistant_idx = message_index

        jump_targets = list(cited_pages)
        if not jump_targets and source_list:
            seen_src: set[int] = set()
            for chunk in source_list:
                in_bounds = chunk.page_num >= 0 and (eff_max is None or chunk.page_num < eff_max)
                if in_bounds and chunk.page_num not in seen_src:
                    seen_src.add(chunk.page_num)
                    jump_targets.append(chunk.page_num)
        self._last_cited_pages = jump_targets
        self._citation_cycle_idx = -1

        scroll.scroll_end(animate=False)
        self._render_status_line()

    def end_ai_response_cancelled(self) -> None:
        """Finalize a partial response or roll back transient bubbles on 0-token cancel."""
        if not self._streaming and self._current_bubble is None:
            return
        full_text = "".join(self._ai_tokens)
        pending = "".join(self._ai_tokens[self._flushed_token_count :])
        if not full_text:
            stream_bubble = self._current_bubble
            user_bubble = self._pending_user_bubble
            self._pending_user_bubble = None
            self._finish_streaming(remove_bubble=True)
            if user_bubble is not None:
                with suppress(Exception):
                    user_bubble.remove()
            with suppress(NoMatches):
                scroll = self.query_one("#chat-scroll", VerticalScroll)
                has_chat_items = any(
                    child is not stream_bubble
                    and child is not user_bubble
                    and not getattr(child, "_pruning", False)
                    and isinstance(
                        child,
                        (
                            ChatBubble,
                            _StreamingBubble,
                            AiMarkdownBubble,
                            CitationBar,
                            CompressedSummaryBanner,
                        ),
                    )
                    for child in scroll.children
                )
                if not has_chat_items:
                    self._set_empty_state(True)
            self._render_status_line()
            if not self._has_context_info and not (
                self._ctx_usage and self._ctx_usage.total_tokens > 0
            ):
                self._status_cancelled_only = True
                with suppress(NoMatches):
                    self.query_one("#status-line", Label).update(
                        f"[dim]{t('ai.cancelled_status')}[/]"
                    )
            return

        self._status_cancelled_only = False
        self._pending_user_bubble = None
        bubble = self._current_bubble
        self._finish_streaming(remove_bubble=False)
        if bubble is not None:
            bubble.mark_cancelled(pending)
        self._render_status_line()

    def show_error(self, error: str, *, i18n_key: str | None = None) -> None:
        self._status_cancelled_only = False
        self._pending_user_bubble = None
        self._finish_streaming(remove_bubble=True)
        self._set_empty_state(False)
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        err_msg = t(i18n_key) if i18n_key else error
        bubble = ChatBubble(
            f"[bold red]{t('ai.error_label')}[/]\n{_escape_markup(err_msg)}",
            classes="error-msg",
        )
        bubble._bubble_kind = "error"
        bubble._raw_text = error
        bubble._i18n_key = i18n_key
        scroll.mount(bubble)
        scroll.scroll_end(animate=False)
        self._render_status_line()

    def reset_streaming_state(self) -> None:
        """Stop timers and clear any active streaming state cleanly."""
        self._status_cancelled_only = False
        self._pending_user_bubble = None
        self._finish_streaming(remove_bubble=True)
        self._render_status_line()

    def rebuild_chat(self, session: ChatSession) -> None:
        """Rebuild bubbles from a loaded session's history."""
        self._active_session = session
        self.reset_streaming_state()
        scroll = self._clear_chat_widgets()
        has_summary = bool(session.compressed_summary.strip())

        if not session.messages and not has_summary:
            self._set_empty_state(True)
            return

        self._set_empty_state(False)
        eff_max = self._effective_max_page()
        if has_summary:
            scroll.mount(CompressedSummaryBanner(session.compressed_summary))
        for idx, msg in enumerate(session.messages):
            if msg.role == "user":
                scroll.mount(self._make_user_bubble(msg.content))
            elif msg.role == "assistant":
                cited = extract_cited_pages(msg.content, max_page=eff_max)
                rebuilt_sources = _deserialize_sources(msg.sources)
                localized_md = _localize_cancelled_markdown(msg.content)
                md_bubble = AiMarkdownBubble(
                    linkify_citations(localized_md, max_page=eff_max),
                    raw_content=msg.content,
                    max_page=eff_max,
                )
                scroll.mount(md_bubble)
                scroll.mount(
                    CitationBar(
                        cited,
                        rebuilt_sources,
                        message_index=idx,
                        pinned=msg.pinned,
                    )
                )
                self._last_assistant_idx = idx
                jump_targets = list(cited)
                if not jump_targets and rebuilt_sources:
                    seen_src: set[int] = set()
                    for chunk in rebuilt_sources:
                        in_bounds = chunk.page_num >= 0 and (
                            eff_max is None or chunk.page_num < eff_max
                        )
                        if in_bounds and chunk.page_num not in seen_src:
                            seen_src.add(chunk.page_num)
                            jump_targets.append(chunk.page_num)
                if jump_targets:
                    self._last_cited_pages = jump_targets
        scroll.scroll_end(animate=False)

    # ── Actions ──────────────────────────────────────────────────

    def action_cancel_stream(self) -> None:
        if self._streaming:
            self.post_message(self.CancelRequested())
            return
        if self._session_list_open:
            self.close_session_list()
            self._focus_input()

    def action_clear_chat(self) -> None:
        if self._streaming:
            return
        self._clear_chat_widgets()
        self._set_empty_state(True)
        self.post_message(self.ChatMessageSent("__clear__"))

    def action_new_session(self) -> None:
        if self._streaming:
            return
        self.post_message(self.NewSessionRequested())

    def action_rename_session(self) -> None:
        if self._streaming:
            return
        self.post_message(self.RenameSessionRequested())

    def action_delete_session(self) -> None:
        if self._streaming:
            return
        self.post_message(self.DeleteSessionRequested())

    def set_context_scope(self, scope: ContextScope) -> None:
        self._context_scope = scope
        with suppress(NoMatches):
            self.query_one("#scope-btn", _ToolbarButton).update(self._format_scope_button())
        self._render_status_line()
        self.post_message(self.ContextScopeChanged(scope))

    def action_cycle_scope(self) -> None:
        self.set_context_scope(self._context_scope.next())

    def update_model_label(self, model_name: str) -> None:
        self._model_name = model_name or "AI"
        with suppress(NoMatches):
            self.query_one("#model-btn", _ToolbarButton).update(self._format_model_button())

    def action_switch_model(self) -> None:
        if self._streaming:
            return
        self.post_message(self.ModelSwitchRequested())

    def action_jump_citation(self) -> None:
        if not self._last_cited_pages:
            return
        self._citation_cycle_idx = (self._citation_cycle_idx + 1) % len(self._last_cited_pages)
        self.post_message(self.CitationClicked(self._last_cited_pages[self._citation_cycle_idx]))

    def action_pin_last_message(self) -> None:
        if self._streaming or self._last_assistant_idx is None:
            return
        new_pinned = self._toggle_bar_pin_for_index(self._last_assistant_idx)
        self.post_message(self.MessagePinToggled(self._last_assistant_idx, new_pinned))

    # ── Toggle ───────────────────────────────────────────────────

    def toggle(self) -> None:
        self.toggle_class("hidden")
        if not self.has_class("hidden"):
            self.call_later(self._focus_input)

    def _focus_input(self) -> None:
        with suppress(NoMatches):
            self.query_one("#ai-input", ChatInput).focus()

    # ── RAG status ────────────────────────────────────────────────

    def set_has_document(self, has_doc: bool) -> None:
        self._has_document = has_doc
        if not has_doc:
            self._is_indexing = False
            self._ready_for_questions = False
            self._max_page = 0
            self._rag_raw_text = None
            self._rag_ready = False
            self._rag_allow_questions = None
            self._sync_input_disabled()
            with suppress(NoMatches):
                input_widget = self.query_one("#ai-input", ChatInput)
                input_widget.placeholder = t("ai.input.placeholder_initial")
                input_widget.refresh()
        else:
            # Reset stale page bound from any previously loaded document until set_max_page runs.
            self._max_page = 0

    def set_indexing_progress(self, done: int, total: int) -> None:
        """Update non-blocking RAG indexing progress while keeping ``#ai-input`` enabled."""
        if total > 0:
            msg = t("ai.rag.indexing_progress", done=done, total=total)
        else:
            msg = t("ai.rag.indexing_ready")
        self.update_rag_status(msg, ready=False)

    def _apply_rag_status_display(self) -> None:
        if self._rag_raw_text is None:
            return
        text = self._rag_raw_text
        ready = self._rag_ready
        allow_questions = self._rag_allow_questions

        is_indexing = not ready and allow_questions is None
        self._is_indexing = is_indexing
        can_ask = True if allow_questions is None else allow_questions
        self._has_document = True
        self._ready_for_questions = can_ask

        display_text = _localize_rag_status(text, is_indexing=is_indexing)

        label = self.query_one("#rag-status", Label)
        label.update(_escape_markup(display_text))
        input_widget = self.query_one("#ai-input", ChatInput)
        input_widget.disabled = self._streaming or not can_ask
        if not can_ask:
            input_widget.placeholder = t("ai.input.placeholder_wait")
        elif ready:
            input_widget.placeholder = t("ai.input.placeholder_book")
        else:
            input_widget.placeholder = t("ai.input.placeholder_page")
        input_widget.refresh()
        if ready:
            label.add_class("ready")
        else:
            label.remove_class("ready")

    def update_rag_status(
        self,
        text: str,
        ready: bool = False,
        allow_questions: bool | None = None,
    ) -> None:
        self._rag_raw_text = text
        self._rag_ready = ready
        self._rag_allow_questions = allow_questions
        self._apply_rag_status_display()

    def show_index_blocked_hint(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        hint = ChatBubble(classes="ai-msg")
        if not self._has_document:
            hint._bubble_kind = "blocked_no_doc"
            hint.update(f"[dim]{_escape_markup(t('ai.blocked.no_doc'))}[/]")
        else:
            hint._bubble_kind = "blocked_indexing"
            hint.update(f"[dim]{_escape_markup(t('ai.blocked.indexing'))}[/]")
        scroll.mount(hint)
        scroll.scroll_end(animate=False)

    # ── Context indicator ────────────────────────────────────────

    def _render_status_line(self) -> None:
        if self._streaming:
            return
        with suppress(NoMatches):
            status_label = self.query_one("#status-line", Label)
            usage_str = self._ctx_usage.format_compact() if self._ctx_usage else ""
            if not self._has_context_info:
                status_label.update(usage_str)
                return
            self._status_cancelled_only = False
            page_str = (
                f"p.{self._ctx_page + 1}-{self._ctx_page_end + 1}"
                if self._ctx_page_end is not None and self._ctx_page_end > self._ctx_page
                else f"p.{self._ctx_page + 1}"
            )
            parts = [page_str, self._context_scope.label]
            if self._ctx_section:
                parts.append(_escape_markup(self._ctx_section[:16]))
            if self._ctx_compressed:
                parts.append(t("ai.compressed_tag"))
            if usage_str:
                parts.append(usage_str)
            status_label.update(" | ".join(parts))

    def update_context_info(
        self,
        page: int,
        section: str,
        compressed: bool,
        token_usage: TokenUsage | None = None,
        *,
        page_end: int | None = None,
    ) -> None:
        self._has_context_info = True
        self._status_cancelled_only = False
        self._ctx_page = page
        self._ctx_page_end = page_end
        self._ctx_section = section
        self._ctx_compressed = compressed
        if token_usage is not None:
            self._ctx_usage = token_usage
        self._render_status_line()

    # ── Live language refresh ────────────────────────────────────

    def refresh_language(self) -> None:
        """Update all mounted sidebar widgets in-place to match the active UI language."""
        self.border_title = t("ai.header_title")
        self._sync_binding_descriptions()
        if not self.is_mounted:
            return

        self._render_session_bar()
        with suppress(NoMatches):
            self.query_one("#session-new-btn", _ToolbarButton).update(t("ai.btn_new"))
            self.query_one("#session-rename-btn", _ToolbarButton).update(t("ai.btn_rename"))
            self.query_one("#session-del-btn", _ToolbarButton).update(t("ai.btn_delete"))
        with suppress(NoMatches):
            self.query_one("#scope-btn", _ToolbarButton).update(self._format_scope_button())
            self.query_one("#model-btn", _ToolbarButton).update(self._format_model_button())

        for item in self.query(SessionItem):
            item.refresh()

        with suppress(NoMatches):
            self.query_one("#chat-empty", Label).update(t("ai.empty_prompt"))
        for qp in self.query(QuickPrompt):
            qp.refresh()

        for banner in self.query(CompressedSummaryBanner):
            banner.refresh_language()
        for bubble in self.query(ChatBubble):
            bubble.refresh_language()
        for stream_bubble in self.query(_StreamingBubble):
            stream_bubble.refresh_language()
        for md_bubble in self.query(AiMarkdownBubble):
            md_bubble.refresh_language()
        for bar in self.query(CitationBar):
            bar.refresh_language()

        self._refresh_slash_hint()

        if self._rag_raw_text is not None:
            self._apply_rag_status_display()
        else:
            with suppress(NoMatches):
                input_widget = self.query_one("#ai-input", ChatInput)
                input_widget.placeholder = t("ai.input.placeholder_initial")
                input_widget.refresh()

        if self._streaming:
            with suppress(NoMatches):
                self.query_one("#status-line", Label).update(t("ai.thinking_status"))
        elif self._status_cancelled_only:
            with suppress(NoMatches):
                self.query_one("#status-line", Label).update(
                    f"[dim]{t('ai.cancelled_status')}[/]"
                )
        else:
            self._render_status_line()
