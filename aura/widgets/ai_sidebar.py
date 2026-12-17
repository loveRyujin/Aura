"""AI assistant sidebar — chat UI with sessions, slash commands, and markdown."""

from __future__ import annotations

import re

from rich.markup import escape as escape_markup
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key, MouseDown, MouseMove, MouseUp
from textual.message import Message
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Label, Markdown, Static, TextArea

from aura.ai_service import (
    SLASH_COMMANDS,
    ContextScope,
    TokenUsage,
    expand_slash_command,
    extract_cited_pages,
    linkify_citations,
    parse_citation_href,
    parse_slash_command,
)
from aura.rag import RetrievedChunk
from aura.session import ChatSession

MIN_WIDTH = 30
MAX_WIDTH_RATIO = 0.7


def _escape_markup(text: str) -> str:
    """Escape Rich/Textual markup tags and unclosed opening brackets."""
    return re.sub(r"(?<!\\)\[", r"\\[", escape_markup(text))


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


class CitationSelected(Message):
    """Internal message posted when any citation chip, source, or link is clicked."""

    def __init__(self, page: int) -> None:
        super().__init__()
        self.page = page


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

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        page = parse_citation_href(event.href)
        if page is not None:
            event.stop()
            self.post_message(CitationSelected(page))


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
        return f"Sources ({self._count}) {arrow}"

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
        super().__init__()
        self._chunk = chunk

    def render(self) -> str:
        snippet = " ".join(self._chunk.text.split())
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        sec = f" · {_escape_markup(self._chunk.section[:20])}" if self._chunk.section else ""
        return f"[b]p.{self._chunk.page_num + 1}[/b]{sec}: {_escape_markup(snippet)}"

    def on_click(self) -> None:
        self.post_message(CitationSelected(self._chunk.page_num))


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
        return "★ Pinned" if self._pinned else "☆ Pin"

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
        try:
            self.query_one(PinChip).set_pinned(pinned)
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        with Horizontal(id="citation-row"):
            for page in self._cited_pages[:8]:
                yield CitationChip(page)
            if self._sources:
                yield _SourcesToggle(len(self._sources))
            if self._message_index is not None:
                yield PinChip(self._message_index, pinned=self._pinned)
        with Vertical(id="source-list"):
            for chunk in self._sources:
                yield SourcePreviewItem(chunk)

    def on__sources_toggle_toggled(self, event: _SourcesToggle.Toggled) -> None:
        event.stop()
        self._expanded = not self._expanded
        self.query_one("#source-list", Vertical).display = self._expanded
        try:
            self.query_one(_SourcesToggle).set_expanded(self._expanded)
        except Exception:
            pass


class _ToolbarButton(Static):
    """Clickable compact button inside #ai-toolbar."""

    class Pressed(Message):
        def __init__(self, button_id: str | None) -> None:
            super().__init__()
            self.button_id = button_id

    def on_click(self) -> None:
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

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, val: str) -> None:
        self.load_text(val)

    def record_history(self, text: str) -> None:
        stripped = text.strip()
        if not stripped:
            return
        if not self._history or self._history[-1] != stripped:
            self._history.append(stripped)
        self._history_idx = None
        self._draft = ""

    async def _on_key(self, event: Key) -> None:
        if self.disabled or self.read_only:
            return
        key = event.key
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

    def __init__(self, prompt_text: str) -> None:
        super().__init__()
        self._prompt = prompt_text

    def render(self) -> str:
        return f"  › {self._prompt}"

    def on_click(self) -> None:
        self.post_message(self.Clicked(self._prompt))


# ── Session list item ────────────────────────────────────────────


class SessionItem(Static):
    """A clickable session entry in the session picker."""

    DEFAULT_CSS = """
    SessionItem {
        width: 100%;
        padding: 0 2;
        height: 1;
    }
    SessionItem:hover {
        background: $primary-darken-2;
    }
    SessionItem.-active {
        color: $accent;
        text-style: bold;
    }
    """

    class Selected(Message):
        def __init__(self, session_id: str) -> None:
            super().__init__()
            self.session_id = session_id

    def __init__(self, session: ChatSession, is_active: bool = False) -> None:
        super().__init__()
        self._session = session
        self._is_active = is_active

    def on_mount(self) -> None:
        if self._is_active:
            self.add_class("-active")

    def render(self) -> str:
        marker = "▸ " if self._is_active else "  "
        title = _escape_markup(self._session.title[:30])
        n = len(self._session.messages)
        return f"{marker}{title} ({n} msgs)"

    def on_click(self) -> None:
        self.post_message(self.Selected(self._session.id))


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


class AISidebar(Widget):
    """Keyboard-driven AI chat sidebar with sessions, slash commands, and markdown."""

    DEFAULT_CSS = """
    AISidebar {
        width: 50;
        dock: right;
        layout: horizontal;
    }
    AISidebar.hidden {
        display: none;
    }

    AISidebar #sidebar-body {
        width: 1fr;
        layout: vertical;
    }

    AISidebar #session-bar {
        height: 1;
        padding: 0 1;
        background: $primary-background;
        color: $text;
    }

    AISidebar #ai-toolbar {
        height: 1;
        padding: 0 1;
        background: $surface-darken-1;
        color: $text-muted;
    }
    AISidebar #scope-btn {
        width: auto;
        margin-right: 2;
        color: $accent;
    }
    AISidebar #model-btn {
        width: 1fr;
        color: $text-muted;
    }
    AISidebar #scope-btn:hover,
    AISidebar #model-btn:hover {
        color: $text;
        text-style: bold;
    }

    AISidebar #session-list {
        height: auto;
        max-height: 8;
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

        def __init__(self, page: int) -> None:
            super().__init__()
            self.page = page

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
        self._ready_for_questions = False
        self._has_document = False
        self._current_bubble: ChatBubble | None = None
        self._ai_tokens: list[str] = []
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

    @property
    def context_scope(self) -> ContextScope:
        return self._context_scope

    def compose(self) -> ComposeResult:
        yield SidebarDragHandle()
        with Widget(id="sidebar-body"):
            yield Label("Session ▾  [Ctrl+N] new", id="session-bar")
            with Horizontal(id="ai-toolbar"):
                yield _ToolbarButton("Scope: Book [^S]", id="scope-btn")
                yield _ToolbarButton("Model: AI [^T]", id="model-btn")
            with VerticalScroll(id="session-list"):
                pass
            with VerticalScroll(id="chat-scroll"):
                yield Label("Ask a question or try a quick prompt:", id="chat-empty")
                for prompt_text in _QUICK_PROMPTS:
                    yield QuickPrompt(prompt_text)
            yield Label("", id="slash-hint")
            yield Label("", id="rag-status")
            yield Label("", id="status-line")
            yield ChatInput(
                id="ai-input",
                placeholder="Ask about the book... (/ commands, Shift+Enter newline)",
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

    def on_sidebar_drag_handle_resized(self, event: SidebarDragHandle.Resized) -> None:
        screen_width = self.screen.size.width
        max_width = int(screen_width * MAX_WIDTH_RATIO)
        new_width = max(MIN_WIDTH, min(event.width, max_width))
        self.styles.width = new_width

    # ── Input handling ───────────────────────────────────────────

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Show slash-command hints when input starts with /."""
        if event.text_area.id != "ai-input":
            return
        hint_label = self.query_one("#slash-hint", Label)
        text = event.text_area.text.strip()
        if text.startswith("/") and "\n" not in text and not self._streaming:
            typed_cmd = text.split()[0][1:] if text else ""
            lines: list[str] = []
            for name, cmd in SLASH_COMMANDS.items():
                if not typed_cmd or name.startswith(typed_cmd):
                    lines.append(f"  /{name} — {cmd.description}")
            if lines:
                hint_label.update("\n".join(lines))
                hint_label.display = True
                return
        hint_label.display = False

    def _handle_input_submit(self) -> None:
        """Handle Enter key to submit the input."""
        input_widget = self.query_one("#ai-input", ChatInput)
        text = input_widget.value.strip()
        if not text or self._streaming:
            return
        parsed = parse_slash_command(text)
        if parsed and parsed.is_local:
            input_widget.record_history(text)
            input_widget.value = ""
            self.query_one("#slash-hint", Label).display = False
            if parsed.name == "model":
                self.post_message(self.ModelSwitchRequested())
            elif parsed.name == "theme":
                self.post_message(self.ThemeSwitchRequested(parsed.expanded_prompt))
            return
        if not self._ready_for_questions:
            self.show_index_blocked_hint()
            return
        input_widget.record_history(text)
        input_widget.value = ""
        self.query_one("#slash-hint", Label).display = False

        expanded = expand_slash_command(text)
        final_text = expanded if expanded else text

        self.post_message(self.ChatMessageSent(final_text, raw_text=text))

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        if event.input.id == "ai-input":
            self._handle_input_submit()

    def on_citation_selected(self, event: CitationSelected) -> None:
        event.stop()
        self.post_message(self.CitationClicked(event.page))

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

    # ── Quick prompts ────────────────────────────────────────────

    def on_quick_prompt_clicked(self, event: QuickPrompt.Clicked) -> None:
        if self._streaming:
            return
        if not self._ready_for_questions:
            self.show_index_blocked_hint()
            return
        self.post_message(self.ChatMessageSent(event.text))

    # ── Session picker ───────────────────────────────────────────

    def update_session_bar(self, session: ChatSession | None) -> None:
        title = _escape_markup(session.title[:25]) if session else "No session"
        self.query_one("#session-bar", Label).update(
            f"{title} ▾  [dim][Ctrl+N] new [Ctrl+R] rename [Ctrl+D] delete[/]"
        )

    def refresh_session_list(self, sessions: list[ChatSession], active_id: str) -> None:
        container = self.query_one("#session-list", VerticalScroll)
        container.remove_children()
        for s in sessions[:10]:
            container.mount(SessionItem(s, is_active=(s.id == active_id)))

    def toggle_session_list(self) -> None:
        container = self.query_one("#session-list", VerticalScroll)
        self._session_list_open = not self._session_list_open
        container.display = self._session_list_open

    def close_session_list(self) -> None:
        """Collapse the session dropdown if currently open."""
        self._session_list_open = False
        try:
            self.query_one("#session-list", VerticalScroll).display = False
        except Exception:
            pass

    def on_session_item_selected(self, event: SessionItem.Selected) -> None:
        self._session_list_open = False
        self.query_one("#session-list", VerticalScroll).display = False
        self.post_message(self.SessionSwitched(event.session_id))

    def on_click(self, event) -> None:
        try:
            label = self.query_one("#session-bar", Label)
            if label.region.contains_point(event.screen_offset):
                self.toggle_session_list()
        except Exception:
            pass

    # ── Chat display ─────────────────────────────────────────────

    def _hide_empty_and_prompts(self) -> None:
        try:
            empty = self.query_one("#chat-empty", Label)
            if empty.display:
                empty.display = False
        except Exception:
            pass
        for qp in self.query(QuickPrompt):
            qp.display = False

    def _cancel_stream_flush_timer(self) -> None:
        if self._stream_flush_timer is not None:
            self._stream_flush_timer.stop()
            self._stream_flush_timer = None
        self._stream_flush_pending = False

    def append_user_message(self, text: str) -> None:
        self._hide_empty_and_prompts()
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        bubble = ChatBubble(classes="user-msg")
        bubble.update(f"[bold cyan]You[/]\n{_escape_markup(text)}")
        scroll.mount(bubble)
        scroll.scroll_end(animate=False)

    def begin_ai_response(self, model_name: str = "AI") -> None:
        self._cancel_stream_flush_timer()
        self._streaming = True
        self._model_name = model_name
        self._hide_empty_and_prompts()
        self._ai_tokens.clear()
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        bubble = ChatBubble(classes="ai-msg")
        bubble.update(f"[bold green]{_escape_markup(model_name)}[/]\n▍")
        scroll.mount(bubble)
        self._current_bubble = bubble
        scroll.scroll_end(animate=False)
        self.query_one("#status-line", Label).update(
            "Thinking... [dim]Esc to cancel[/]"
        )

    def append_ai_token(self, token: str) -> None:
        self._ai_tokens.append(token)
        if self._current_bubble and not self._stream_flush_pending:
            self._stream_flush_pending = True
            self._stream_flush_timer = self.set_timer(
                0.04, self._flush_stream_tokens
            )

    def _flush_stream_tokens(self) -> None:
        self._stream_flush_pending = False
        self._stream_flush_timer = None
        if not self._streaming or not self._current_bubble:
            return
        text = _escape_markup("".join(self._ai_tokens))
        model = _escape_markup(self._model_name)
        self._current_bubble.update(f"[bold green]{model}[/]\n{text}▍")
        self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)

    def end_ai_response(
        self,
        sources: list[RetrievedChunk] | None = None,
        *,
        message_index: int | None = None,
        pinned: bool = False,
    ) -> None:
        self._streaming = False
        self._cancel_stream_flush_timer()
        text = "".join(self._ai_tokens)
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        if self._current_bubble:
            self._current_bubble.remove()
            self._current_bubble = None
        cited_pages = extract_cited_pages(text)
        linked_text = linkify_citations(text)
        md_bubble = AiMarkdownBubble(linked_text)
        scroll.mount(md_bubble)

        source_list = list(sources) if sources else []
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
                if chunk.page_num not in seen_src:
                    seen_src.add(chunk.page_num)
                    jump_targets.append(chunk.page_num)
        self._last_cited_pages = jump_targets
        self._citation_cycle_idx = -1

        scroll.scroll_end(animate=False)
        self._ai_tokens.clear()
        self._render_status_line()

    def end_ai_response_cancelled(self) -> None:
        """Finalize a partial response after cancellation."""
        self._streaming = False
        self._cancel_stream_flush_timer()
        text = _escape_markup("".join(self._ai_tokens))
        model = _escape_markup(self._model_name)
        if self._current_bubble:
            self._current_bubble.update(
                f"[bold green]{model}[/]\n{text}\n[dim italic]\\[Cancelled][/]"
            )
        self._current_bubble = None
        self._ai_tokens.clear()
        self._render_status_line()

    def show_error(self, error: str) -> None:
        self._streaming = False
        self._cancel_stream_flush_timer()
        self._hide_empty_and_prompts()
        if self._current_bubble:
            self._current_bubble.remove()
            self._current_bubble = None
        self._ai_tokens.clear()
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        bubble = ChatBubble(classes="error-msg")
        bubble.update(f"[bold red]Error[/]\n{_escape_markup(error)}")
        scroll.mount(bubble)
        scroll.scroll_end(animate=False)
        self._render_status_line()

    def _show_empty_state(self) -> None:
        """Re-show the initial empty-state label and quick prompts."""
        try:
            self.query_one("#chat-empty", Label).display = True
        except Exception:
            pass
        for qp in self.query(QuickPrompt):
            qp.display = True

    def reset_streaming_state(self) -> None:
        """Stop timers and clear any active streaming state cleanly."""
        self._streaming = False
        self._cancel_stream_flush_timer()
        self._ai_tokens.clear()
        if self._current_bubble is not None:
            try:
                self._current_bubble.remove()
            except Exception:
                pass
            self._current_bubble = None
        self._render_status_line()

    def rebuild_chat(self, session: ChatSession) -> None:
        """Rebuild bubbles from a loaded session's history."""
        self.reset_streaming_state()
        scroll = self.query_one("#chat-scroll", VerticalScroll)

        for child in list(scroll.children):
            if isinstance(child, (ChatBubble, AiMarkdownBubble, CitationBar)):
                child.remove()

        self._last_cited_pages = []
        self._citation_cycle_idx = -1
        self._last_assistant_idx = None

        if not session.messages:
            self._show_empty_state()
            return

        self._hide_empty_and_prompts()
        for idx, msg in enumerate(session.messages):
            if msg.role == "user":
                bubble = ChatBubble(classes="user-msg")
                bubble.update(f"[bold cyan]You[/]\n{_escape_markup(msg.content)}")
                scroll.mount(bubble)
            elif msg.role == "assistant":
                cited = extract_cited_pages(msg.content)
                md_bubble = AiMarkdownBubble(linkify_citations(msg.content))
                scroll.mount(md_bubble)
                scroll.mount(
                    CitationBar(
                        cited,
                        [],
                        message_index=idx,
                        pinned=msg.pinned,
                    )
                )
                self._last_assistant_idx = idx
                if cited:
                    self._last_cited_pages = cited
        scroll.scroll_end(animate=False)

    # ── Actions ──────────────────────────────────────────────────

    def action_cancel_stream(self) -> None:
        if self._streaming:
            self.post_message(self.CancelRequested())

    def action_clear_chat(self) -> None:
        if self._streaming:
            return
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        for child in list(scroll.children):
            if isinstance(child, (ChatBubble, AiMarkdownBubble, CitationBar)):
                child.remove()
        self._last_cited_pages = []
        self._citation_cycle_idx = -1
        self._last_assistant_idx = None
        self._show_empty_state()
        self.post_message(self.ChatMessageSent("__clear__"))

    def action_new_session(self) -> None:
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
        try:
            self.query_one("#scope-btn", _ToolbarButton).update(
                f"Scope: {scope.label} [^S]"
            )
        except Exception:
            pass
        self._render_status_line()
        self.post_message(self.ContextScopeChanged(scope))

    def action_cycle_scope(self) -> None:
        self.set_context_scope(self._context_scope.next())

    def update_model_label(self, model_name: str) -> None:
        self._model_name = model_name or "AI"
        short = self._model_name
        if len(short) > 16:
            short = short[:14] + ".."
        try:
            self.query_one("#model-btn", _ToolbarButton).update(
                f"Model: {_escape_markup(short)} [^T]"
            )
        except Exception:
            pass

    def action_switch_model(self) -> None:
        if self._streaming:
            return
        self.post_message(self.ModelSwitchRequested())

    def action_jump_citation(self) -> None:
        if not self._last_cited_pages:
            return
        self._citation_cycle_idx = (self._citation_cycle_idx + 1) % len(
            self._last_cited_pages
        )
        self.post_message(
            self.CitationClicked(self._last_cited_pages[self._citation_cycle_idx])
        )

    def action_pin_last_message(self) -> None:
        if self._streaming or self._last_assistant_idx is None:
            return
        new_pinned = self._toggle_bar_pin_for_index(self._last_assistant_idx)
        self.post_message(
            self.MessagePinToggled(self._last_assistant_idx, new_pinned)
        )

    # ── Toggle ───────────────────────────────────────────────────

    def toggle(self) -> None:
        self.toggle_class("hidden")
        if not self.has_class("hidden"):
            self.call_later(self._focus_input)

    def _focus_input(self) -> None:
        try:
            self.query_one("#ai-input", ChatInput).focus()
        except Exception:
            pass

    # ── RAG status ────────────────────────────────────────────────

    def set_has_document(self, has_doc: bool) -> None:
        self._has_document = has_doc

    def update_rag_status(
        self,
        text: str,
        ready: bool = False,
        allow_questions: bool | None = None,
    ) -> None:
        can_ask = ready if allow_questions is None else allow_questions
        self._has_document = True
        label = self.query_one("#rag-status", Label)
        label.update(_escape_markup(text))
        self._ready_for_questions = can_ask
        input_widget = self.query_one("#ai-input", ChatInput)
        input_widget.disabled = not can_ask
        if not can_ask:
            input_widget.placeholder = (
                "Wait for indexing to finish before asking questions"
            )
        elif ready:
            input_widget.placeholder = "Ask about the book... (/ for commands)"
        else:
            input_widget.placeholder = (
                "Ask about the current page... (/ for commands)"
            )
        if ready:
            label.add_class("ready")
        else:
            label.remove_class("ready")

    def show_index_blocked_hint(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        hint = ChatBubble(classes="ai-msg")
        if not self._has_document:
            hint.update(
                "[dim]No document loaded. Press 'o' to open a document first.[/]"
            )
        else:
            hint.update(
                "[dim]The retrieval index for this book is still being built. "
                "Please wait until indexing finishes before asking questions.[/]"
            )
        scroll.mount(hint)
        scroll.scroll_end(animate=False)

    # ── Context indicator ────────────────────────────────────────

    def _render_status_line(self) -> None:
        if self._streaming:
            return
        try:
            status_label = self.query_one("#status-line", Label)
        except Exception:
            return
        usage_str = self._ctx_usage.format_compact() if self._ctx_usage else ""
        if not self._has_context_info:
            status_label.update(usage_str)
            return
        page_str = (
            f"p.{self._ctx_page + 1}-{self._ctx_page_end + 1}"
            if self._ctx_page_end is not None and self._ctx_page_end > self._ctx_page
            else f"p.{self._ctx_page + 1}"
        )
        parts = [page_str, self._context_scope.label]
        if self._ctx_section:
            parts.append(_escape_markup(self._ctx_section[:16]))
        if self._ctx_compressed:
            parts.append("compressed")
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
        self._ctx_page = page
        self._ctx_page_end = page_end
        self._ctx_section = section
        self._ctx_compressed = compressed
        if token_usage is not None:
            self._ctx_usage = token_usage
        self._render_status_line()
