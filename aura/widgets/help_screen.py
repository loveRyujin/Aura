"""Categorized, scrollable, filterable `?` keybinding help modal for Aura."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, Label, Static

from aura.markup import escape_markup as _escape_markup


@dataclass(frozen=True)
class HelpEntry:
    """Single keybinding or command cheat-sheet row."""

    default_keys: str
    description: str
    action_id: str | None = None


_KEY_DISPLAY_ALIASES: dict[str, str] = {
    "question_mark": "?",
    "slash": "/",
    "equals_sign": "=",
    "plus": "+",
    "minus": "-",
    "escape": "Esc",
    "space": "Space",
    "enter": "Enter",
    "return": "Enter",
    "tab": "Tab",
    "backspace": "Backspace",
    "left": "←",
    "right": "→",
    "up": "↑",
    "down": "↓",
    "shift+left": "Shift+←",
    "shift+right": "Shift+→",
    "shift+up": "Shift+↑",
    "shift+down": "Shift+↓",
    "pagedown": "PgDn",
    "pageup": "PgUp",
}


def format_binding_spec(spec: str) -> str:
    """Format a Textual key specification (e.g. ``'right,l,space'``) for human display."""
    parts: list[str] = []
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        lower = token.lower()
        if lower in _KEY_DISPLAY_ALIASES:
            parts.append(_KEY_DISPLAY_ALIASES[lower])
        elif lower.startswith("ctrl+") and len(token) > 5:
            parts.append(f"Ctrl+{token[5:].upper()}")
        elif lower.startswith("alt+") and len(token) > 4:
            parts.append(f"Alt+{token[4:].upper()}")
        elif lower.startswith("shift+") and len(token) > 6:
            rest = token[6:]
            parts.append(f"Shift+{_KEY_DISPLAY_ALIASES.get(rest.lower(), rest.capitalize())}")
        else:
            parts.append(token)
    return " / ".join(parts) if parts else spec


HELP_CATEGORIES: tuple[tuple[str, tuple[HelpEntry, ...]], ...] = (
    (
        "Document & Navigation",
        (
            HelpEntry("o", "Open document (PDF / EPUB / MOBI / XPS / CBZ)", "open_file"),
            HelpEntry("t", "Toggle Table of Contents panel", "toggle_toc"),
            HelpEntry("→ / l", "Next page (or spread)", "next_page"),
            HelpEntry("← / h / b", "Previous page (or spread)", "prev_page"),
            HelpEntry("j / ↓", "Scroll down", "scroll_down"),
            HelpEntry("k / ↑", "Scroll up", "scroll_up"),
            HelpEntry("Ctrl+D / Ctrl+U", "Half-page scroll down / up", "half_page_down"),
            HelpEntry("PgDn / PgUp", "Full-page scroll down / up", "page_down"),
            HelpEntry("g / gg", "Go to page dialog / jump to first page", "g_prefix"),
            HelpEntry("G", "Jump to last page", "last_page"),
            HelpEntry("Ctrl+P", "Open Command Palette (actions, chapters, bookmarks, AI)"),
            HelpEntry("?", "Show this keybindings help overlay", "show_help"),
            HelpEntry("q", "Quit Aura", "quit"),
        ),
    ),
    (
        "View / Spread / Image Zoom & Recolor",
        (
            HelpEntry("v", "Toggle view mode (Markdown text / rendered image)", "toggle_view"),
            HelpEntry("d", "Toggle single-page / two-page spread layout", "toggle_layout"),
            HelpEntry("D", "Toggle solo cover page in spread layout", "toggle_cover_page"),
            HelpEntry("c", "Toggle paginated / continuous scroll mode", "toggle_scroll"),
            HelpEntry("+ / =", "Zoom in (image) or widen column (text)", "zoom_in"),
            HelpEntry("-", "Zoom out (image) or narrow column (text)", "zoom_out"),
            HelpEntry("0", "Reset zoom / text width to default", "zoom_reset"),
            HelpEntry(
                "f",
                "Cycle fit mode (Fit-Page / Fit-Width / Fit-Height) or text width",
                "toggle_fit_mode",
            ),
            HelpEntry("H / Shift+←", "Pan zoomed page left", "pan_left"),
            HelpEntry("L / Shift+→", "Pan zoomed page right", "pan_right"),
            HelpEntry(
                "i",
                "Cycle image recolor filter (none / dark / sepia)",
                "cycle_image_recolor",
            ),
        ),
    ),
    (
        "Search & Jump History",
        (
            HelpEntry("/", "Search in document (live, case-sensitive & regex)", "search"),
            HelpEntry("n", "Next search match (or next page when idle)", "next_match_or_page"),
            HelpEntry("N", "Previous search match", "prev_match"),
            HelpEntry("Esc", "Clear active search highlights", "clear_search"),
            HelpEntry("Ctrl+O", "Jump back in navigation history", "jump_back"),
            HelpEntry("Ctrl+I", "Jump forward in navigation history", "jump_forward"),
        ),
    ),
    (
        "Bookmarks / Notes / Yank & Export",
        (
            HelpEntry("m", "Toggle bookmark on current page", "toggle_bookmark"),
            HelpEntry(
                "M",
                "Edit bookmark title, reading note & excerpt / paragraph picker",
                "edit_bookmark",
            ),
            HelpEntry("B", "Show bookmarks list (e edit, d delete, x export)", "show_bookmarks"),
            HelpEntry("y", "Copy selected text to clipboard", "yank_selection"),
            HelpEntry("E", "Export bookmarks, notes & pinned Q&A to Markdown", "export_notes"),
        ),
    ),
    (
        "AI Assistant & Slash Commands",
        (
            HelpEntry("a", "Toggle AI assistant sidebar", "toggle_ai"),
            HelpEntry("Ctrl+N", "Start new chat session", "ai_new_session"),
            HelpEntry("Ctrl+R", "Rename active chat session", "ai_rename_session"),
            HelpEntry("Ctrl+D", "Delete active chat session (when AI focused)", "ai_delete_session"),
            HelpEntry("Ctrl+S", "Cycle AI context scope (Book / Chapter / Page)", "ai_cycle_scope"),
            HelpEntry("Ctrl+T", "Switch AI provider / model", "ai_switch_model"),
            HelpEntry("Ctrl+G", "Jump to cited page from latest AI reply", "ai_jump_citation"),
            HelpEntry("Ctrl+B", "Pin / unpin latest AI answer for Markdown export", "ai_pin_message"),
            HelpEntry("Ctrl+L", "Clear active chat messages", "ai_clear_chat"),
            HelpEntry("Shift+Enter / Ctrl+J", "Insert newline in AI chat input"),
            HelpEntry("↑ / ↓ / Tab", "Prompt history & slash-command completion in AI input"),
            HelpEntry("/summary [notes]", "Summarize current page or chapter"),
            HelpEntry("/keypoints [notes]", "Extract key takeaways as bullet points"),
            HelpEntry("/translate [lang]", "Translate content (default: Chinese <-> English)"),
            HelpEntry("/explain <concept>", "Explain a concept in document context"),
            HelpEntry("/quiz [notes]", "Generate quiz questions with answers"),
            HelpEntry("/vision [question]", "Analyze rendered page image (diagrams, formulas, scans)"),
            HelpEntry("/model", "Open AI provider / model configuration"),
            HelpEntry("/theme [name|list]", "Switch or list UI color themes"),
        ),
    ),
)


class HelpScreen(ModalScreen[None]):
    """Categorized, scrollable, filterable keybinding cheat-sheet overlay."""

    DEFAULT_CSS = """
    HelpScreen {
        align: center middle;
    }

    HelpScreen #help-container {
        width: 82%;
        max-width: 96;
        height: 82%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    HelpScreen #help-title {
        text-style: bold;
        color: $accent;
        padding-bottom: 1;
    }

    HelpScreen #help-filter {
        margin-bottom: 1;
    }

    HelpScreen #help-scroll {
        height: 1fr;
        border: tall $panel;
        padding: 0 1;
    }

    HelpScreen #help-content {
        width: 1fr;
    }

    HelpScreen #help-footer-hint {
        color: $text-muted;
        padding-top: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "close_help", "Close", priority=True),
        Binding("question_mark", "close_if_not_filtering", "Close", show=False),
        Binding("q", "close_if_not_filtering", "Close", show=False),
        Binding("slash", "focus_filter", "Filter", show=False),
        Binding("j,down", "scroll_down", "Down", show=False),
        Binding("k,up", "scroll_up", "Up", show=False),
        Binding("ctrl+d", "half_page_down", "Half Down", show=False),
        Binding("ctrl+u", "half_page_up", "Half Up", show=False),
        Binding("pagedown,space", "page_down", "Page Down", show=False),
        Binding("pageup", "page_up", "Page Up", show=False),
    ]

    def __init__(self, keybindings: Mapping[str, str] | None = None) -> None:
        super().__init__()
        self._explicit_keybindings = dict(keybindings) if keybindings is not None else None
        self._filter_query = ""
        self._last_plain_text = ""

    def _effective_overrides(self) -> dict[str, str]:
        if self._explicit_keybindings is not None:
            return {k: v for k, v in self._explicit_keybindings.items() if k and v}
        cfg = getattr(self.app, "config", None)
        ui = getattr(cfg, "ui", None)
        kb = getattr(ui, "keybindings", None)
        if isinstance(kb, Mapping):
            return {str(k): str(v) for k, v in kb.items() if k and v}
        return {}

    def compose(self) -> ComposeResult:
        with Vertical(id="help-container"):
            yield Label("Aura Keybindings & Commands", id="help-title")
            yield Input(
                placeholder="Press / to filter bindings & commands...",
                id="help-filter",
            )
            with VerticalScroll(id="help-scroll"):
                yield Static("", id="help-content")
            yield Label(
                "j/k/PgDn/PgUp: Scroll  •  /: Filter  •  ? / q / Esc: Close",
                id="help-footer-hint",
            )

    def on_mount(self) -> None:
        self._refresh_content()
        self.query_one("#help-scroll", VerticalScroll).focus()

    @property
    def rendered_text(self) -> str:
        """Plain-text snapshot of currently displayed help entries."""
        return self._last_plain_text

    def _resolve_entry_keys(self, entry: HelpEntry, overrides: Mapping[str, str]) -> tuple[str, bool]:
        if entry.action_id and entry.action_id in overrides:
            raw = overrides[entry.action_id].strip()
            if raw:
                return format_binding_spec(raw), True
        return entry.default_keys, False

    def _build_help_markup(self, query: str) -> tuple[str, str]:
        needle = query.strip().lower()
        overrides = self._effective_overrides()
        markup_lines: list[str] = []
        plain_lines: list[str] = []

        for category_name, entries in HELP_CATEGORIES:
            cat_matches_all = bool(needle and needle in category_name.lower())
            matched_rows: list[tuple[str, bool, HelpEntry]] = []
            for entry in entries:
                keys_label, is_custom = self._resolve_entry_keys(entry, overrides)
                if not needle or cat_matches_all:
                    matched_rows.append((keys_label, is_custom, entry))
                    continue
                haystack = " ".join(
                    filter(
                        None,
                        (
                            keys_label.lower(),
                            entry.default_keys.lower(),
                            entry.description.lower(),
                            (entry.action_id or "").lower(),
                        ),
                    )
                )
                if needle in haystack:
                    matched_rows.append((keys_label, is_custom, entry))

            if not matched_rows:
                continue

            if markup_lines:
                markup_lines.append("")
                plain_lines.append("")
            markup_lines.append(f"[bold $accent]{_escape_markup(category_name)}[/]")
            plain_lines.append(category_name)
            for keys_label, is_custom, entry in matched_rows:
                padded_key = keys_label.ljust(22)
                custom_badge = " [italic $warning](custom)[/]" if is_custom else ""
                custom_plain = " (custom)" if is_custom else ""
                markup_lines.append(
                    f"  [bold]{_escape_markup(padded_key)}[/] "
                    f"{_escape_markup(entry.description)}{custom_badge}"
                )
                plain_lines.append(f"  {padded_key} {entry.description}{custom_plain}")

        if not markup_lines:
            empty_msg = f"No keybindings matching '{query.strip()}'."
            return f"[dim]{_escape_markup(empty_msg)}[/]", empty_msg

        return "\n".join(markup_lines), "\n".join(plain_lines)

    def _refresh_content(self) -> None:
        markup, plain = self._build_help_markup(self._filter_query)
        self._last_plain_text = plain
        self.query_one("#help-content", Static).update(markup)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "help-filter":
            self._filter_query = event.value
            self._refresh_content()
            self.query_one("#help-scroll", VerticalScroll).scroll_home(animate=False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "help-filter":
            self.query_one("#help-scroll", VerticalScroll).focus()

    def on_key(self, event: events.Key) -> None:
        if isinstance(self.focused, Input) and event.key == "down":
            event.stop()
            self.query_one("#help-scroll", VerticalScroll).focus()

    def action_focus_filter(self) -> None:
        if not isinstance(self.focused, Input):
            self.query_one("#help-filter", Input).focus()

    def action_close_help(self) -> None:
        self.dismiss(None)

    def action_close_if_not_filtering(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.dismiss(None)

    def action_scroll_down(self) -> None:
        if not isinstance(self.focused, Input):
            self.query_one("#help-scroll", VerticalScroll).scroll_relative(y=3, animate=False)

    def action_scroll_up(self) -> None:
        if not isinstance(self.focused, Input):
            self.query_one("#help-scroll", VerticalScroll).scroll_relative(y=-3, animate=False)

    def action_half_page_down(self) -> None:
        if not isinstance(self.focused, Input):
            scroll = self.query_one("#help-scroll", VerticalScroll)
            step = max(3, scroll.size.height // 2)
            scroll.scroll_relative(y=step, animate=False)

    def action_half_page_up(self) -> None:
        if not isinstance(self.focused, Input):
            scroll = self.query_one("#help-scroll", VerticalScroll)
            step = max(3, scroll.size.height // 2)
            scroll.scroll_relative(y=-step, animate=False)

    def action_page_down(self) -> None:
        if not isinstance(self.focused, Input):
            scroll = self.query_one("#help-scroll", VerticalScroll)
            scroll.scroll_page_down(animate=False)

    def action_page_up(self) -> None:
        if not isinstance(self.focused, Input):
            scroll = self.query_one("#help-scroll", VerticalScroll)
            scroll.scroll_page_up(animate=False)
