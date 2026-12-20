"""Categorized, scrollable, filterable `?` keybinding help table modal for Aura."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.color import Color
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Input, Label, Static

from aura.i18n import get_catalog, t
from aura.markup import escape_markup as _escape_markup

_CATEGORY_COL_WIDTH = 13
_MIN_KEY_COL_WIDTH = 20
_MAX_KEY_COL_WIDTH = 26
_MIN_ACTION_COL_WIDTH = 20
_CONTAINER_WIDTH_PCT = 0.95
_CONTAINER_MAX_WIDTH = 114
_CONTAINER_CHROME_COLS = 8  # container border(2) + padding(4) + table border(2)


@dataclass(frozen=True)
class HelpEntry:
    """Single keybinding or command cheat-sheet row."""

    default_keys: str
    description: str
    action_id: str | None = None
    i18n_key: str | None = None


@dataclass(frozen=True)
class _ResolvedHelpRow:
    """Resolved row ready for DataTable rendering and plain-text snapshots."""

    category_full: str
    category_short: str
    keys_label: str
    description: str
    is_custom: bool
    is_category_first: bool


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
            HelpEntry(
                "o",
                "Open document (PDF / EPUB / MOBI / XPS / CBZ)",
                "open_file",
                "help.entry.open_file",
            ),
            HelpEntry(
                "t",
                "Toggle Table of Contents panel",
                "toggle_toc",
                "help.entry.toggle_toc",
            ),
            HelpEntry("→ / l", "Next page (or spread)", "next_page", "help.entry.next_page"),
            HelpEntry(
                "← / h / b",
                "Previous page (or spread)",
                "prev_page",
                "help.entry.prev_page",
            ),
            HelpEntry("j / ↓", "Scroll down", "scroll_down", "help.entry.scroll_down"),
            HelpEntry("k / ↑", "Scroll up", "scroll_up", "help.entry.scroll_up"),
            HelpEntry(
                "Ctrl+D / Ctrl+U",
                "Half-page scroll down / up",
                "half_page_down",
                "help.entry.half_page",
            ),
            HelpEntry(
                "PgDn / PgUp",
                "Full-page scroll down / up",
                "page_down",
                "help.entry.full_page",
            ),
            HelpEntry(
                "g / gg",
                "Go to page dialog / jump to first page",
                "g_prefix",
                "help.entry.g_prefix",
            ),
            HelpEntry("G", "Jump to last page", "last_page", "help.entry.last_page"),
            HelpEntry(
                "Ctrl+P",
                "Open Command Palette (actions, chapters, bookmarks, AI)",
                i18n_key="help.entry.command_palette",
            ),
            HelpEntry(
                "F2",
                "Toggle UI language (English / 简体中文)",
                "toggle_language",
                "help.entry.toggle_language",
            ),
            HelpEntry(
                "?",
                "Show this keybindings help overlay",
                "show_help",
                "help.entry.show_help",
            ),
            HelpEntry("q", "Quit Aura", "quit", "help.entry.quit"),
        ),
    ),
    (
        "View / Spread / Image Zoom & Recolor",
        (
            HelpEntry(
                "v",
                "Toggle view mode (Markdown text / rendered image)",
                "toggle_view",
                "help.entry.toggle_view",
            ),
            HelpEntry(
                "d",
                "Toggle single-page / two-page spread layout",
                "toggle_layout",
                "help.entry.toggle_layout",
            ),
            HelpEntry(
                "D",
                "Toggle solo cover page in spread layout",
                "toggle_cover_page",
                "help.entry.toggle_cover_page",
            ),
            HelpEntry(
                "c",
                "Toggle paginated / continuous scroll mode",
                "toggle_scroll",
                "help.entry.toggle_scroll",
            ),
            HelpEntry(
                "+ / =",
                "Zoom in (image) or widen column (text)",
                "zoom_in",
                "help.entry.zoom_in",
            ),
            HelpEntry(
                "-",
                "Zoom out (image) or narrow column (text)",
                "zoom_out",
                "help.entry.zoom_out",
            ),
            HelpEntry(
                "0",
                "Reset zoom / text width to default",
                "zoom_reset",
                "help.entry.zoom_reset",
            ),
            HelpEntry(
                "f",
                "Cycle fit mode (Fit-Page / Fit-Width / Fit-Height) or text width",
                "toggle_fit_mode",
                "help.entry.toggle_fit_mode",
            ),
            HelpEntry("H / Shift+←", "Pan zoomed page left", "pan_left", "help.entry.pan_left"),
            HelpEntry("L / Shift+→", "Pan zoomed page right", "pan_right", "help.entry.pan_right"),
            HelpEntry(
                "i",
                "Cycle image recolor filter (none / dark / sepia)",
                "cycle_image_recolor",
                "help.entry.cycle_image_recolor",
            ),
        ),
    ),
    (
        "Search & Jump History",
        (
            HelpEntry(
                "/",
                "Search in document (live, case-sensitive & regex)",
                "search",
                "help.entry.search",
            ),
            HelpEntry(
                "n",
                "Next search match (or next page when idle)",
                "next_match_or_page",
                "help.entry.next_match_or_page",
            ),
            HelpEntry("N", "Previous search match", "prev_match", "help.entry.prev_match"),
            HelpEntry(
                "Esc",
                "Clear active search highlights",
                "clear_search",
                "help.entry.clear_search",
            ),
            HelpEntry(
                "Ctrl+O",
                "Jump back in navigation history",
                "jump_back",
                "help.entry.jump_back",
            ),
            HelpEntry(
                "Ctrl+I",
                "Jump forward in navigation history",
                "jump_forward",
                "help.entry.jump_forward",
            ),
        ),
    ),
    (
        "Bookmarks / Notes / Yank & Export",
        (
            HelpEntry(
                "m",
                "Toggle bookmark on current page",
                "toggle_bookmark",
                "help.entry.toggle_bookmark",
            ),
            HelpEntry(
                "M",
                "Edit bookmark title, reading note & excerpt / paragraph picker",
                "edit_bookmark",
                "help.entry.edit_bookmark",
            ),
            HelpEntry(
                "B",
                "Show bookmarks list (e edit, d delete, x export)",
                "show_bookmarks",
                "help.entry.show_bookmarks",
            ),
            HelpEntry(
                "y",
                "Copy selected text to clipboard",
                "yank_selection",
                "help.entry.yank_selection",
            ),
            HelpEntry(
                "E",
                "Export bookmarks, notes & pinned Q&A to Markdown",
                "export_notes",
                "help.entry.export_notes",
            ),
        ),
    ),
    (
        "AI Assistant & Slash Commands",
        (
            HelpEntry("a", "Toggle AI assistant sidebar", "toggle_ai", "help.entry.toggle_ai"),
            HelpEntry(
                "Ctrl+N",
                "Start new chat session",
                "ai_new_session",
                "help.entry.ai_new_session",
            ),
            HelpEntry(
                "Ctrl+R",
                "Rename active chat session",
                "ai_rename_session",
                "help.entry.ai_rename_session",
            ),
            HelpEntry(
                "Ctrl+D",
                "Delete active chat session (when AI focused)",
                "ai_delete_session",
                "help.entry.ai_delete_session",
            ),
            HelpEntry(
                "Ctrl+S",
                "Cycle AI context scope (Book / Chapter / Page)",
                "ai_cycle_scope",
                "help.entry.ai_cycle_scope",
            ),
            HelpEntry(
                "Ctrl+T",
                "Switch AI provider / model",
                "ai_switch_model",
                "help.entry.ai_switch_model",
            ),
            HelpEntry(
                "Ctrl+G",
                "Jump to cited page from latest AI reply",
                "ai_jump_citation",
                "help.entry.ai_jump_citation",
            ),
            HelpEntry(
                "Ctrl+B",
                "Pin / unpin latest AI answer for Markdown export",
                "ai_pin_message",
                "help.entry.ai_pin_message",
            ),
            HelpEntry(
                "Ctrl+L",
                "Clear active chat messages",
                "ai_clear_chat",
                "help.entry.ai_clear_chat",
            ),
            HelpEntry(
                "Shift+Enter / Ctrl+J",
                "Insert newline in AI chat input",
                i18n_key="help.entry.ai_newline",
            ),
            HelpEntry(
                "↑ / ↓ / Tab",
                "Prompt history & slash-command completion in AI input",
                i18n_key="help.entry.ai_history_tab",
            ),
            HelpEntry(
                "/summary [notes]",
                "Summarize current page or chapter",
                i18n_key="help.entry.slash_summary",
            ),
            HelpEntry(
                "/keypoints [notes]",
                "Extract key takeaways as bullet points",
                i18n_key="help.entry.slash_keypoints",
            ),
            HelpEntry(
                "/translate [lang]",
                "Translate content (default: Chinese <-> English)",
                i18n_key="help.entry.slash_translate",
            ),
            HelpEntry(
                "/explain <concept>",
                "Explain a concept in document context",
                i18n_key="help.entry.slash_explain",
            ),
            HelpEntry(
                "/quiz [notes]",
                "Generate quiz questions with answers",
                i18n_key="help.entry.slash_quiz",
            ),
            HelpEntry(
                "/vision [question]",
                "Analyze rendered page image (diagrams, formulas, scans)",
                i18n_key="help.entry.slash_vision",
            ),
            HelpEntry(
                "/model",
                "Open AI provider / model configuration",
                i18n_key="help.entry.slash_model",
            ),
            HelpEntry(
                "/theme [name|list]",
                "Switch or list UI color themes",
                i18n_key="help.entry.slash_theme",
            ),
            HelpEntry(
                "/lang [zh|en]",
                "Switch UI language (English / 简体中文)",
                i18n_key="help.entry.slash_lang",
            ),
        ),
    ),
)

_CATEGORY_SHORT_LABELS: dict[str, str] = {
    "Document & Navigation": "Navigation",
    "View / Spread / Image Zoom & Recolor": "View & Zoom",
    "Search & Jump History": "Search",
    "Bookmarks / Notes / Yank & Export": "Bookmarks",
    "AI Assistant & Slash Commands": "AI & Commands",
}

_CATEGORY_I18N_KEYS: dict[str, tuple[str, str]] = {
    "Document & Navigation": ("help.cat.nav.full", "help.cat.nav.short"),
    "View / Spread / Image Zoom & Recolor": ("help.cat.view.full", "help.cat.view.short"),
    "Search & Jump History": ("help.cat.search.full", "help.cat.search.short"),
    "Bookmarks / Notes / Yank & Export": ("help.cat.bookmarks.full", "help.cat.bookmarks.short"),
    "AI Assistant & Slash Commands": ("help.cat.ai.full", "help.cat.ai.short"),
}


class _HelpDataTable(DataTable[Text]):
    """DataTable with Home/End mapped to first/last row for row-cursor browsing."""

    BINDINGS = [
        Binding("home", "scroll_top", "Top", show=False),
        Binding("end", "scroll_bottom", "Bottom", show=False),
    ]


class HelpScreen(ModalScreen[None]):
    """Categorized, scrollable, filterable keybinding cheat-sheet table overlay."""

    DEFAULT_CSS = """
    HelpScreen {
        align: center middle;
    }

    HelpScreen #help-container {
        width: 95%;
        max-width: 114;
        height: 88%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    HelpScreen #help-title {
        text-style: bold;
        color: $accent;
    }

    HelpScreen #help-filter {
        margin: 0;
    }

    HelpScreen #help-table {
        width: 1fr;
        height: 1fr;
        border: tall $panel;
    }

    HelpScreen #help-empty {
        width: 1fr;
        height: 1fr;
        border: tall $panel;
        padding: 1 2;
        color: $text-muted;
        display: none;
    }

    HelpScreen #help-footer-hint {
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("escape", "close_help", "Close", priority=True),
        Binding("question_mark", "close_if_not_filtering", "Close", show=False),
        Binding("q", "close_if_not_filtering", "Close", show=False),
        Binding("slash", "focus_filter", "Filter", show=False),
        Binding("j,down", "row_down", "Down", show=False),
        Binding("k,up", "row_up", "Up", show=False),
        Binding("ctrl+d", "half_page_down", "Half Down", show=False),
        Binding("ctrl+u", "half_page_up", "Half Up", show=False),
        Binding("pagedown,space", "page_down", "Page Down", show=False),
        Binding("pageup", "page_up", "Page Up", show=False),
        Binding("g,home", "first_row", "Top", show=False),
        Binding("G,end", "last_row", "Bottom", show=False),
    ]

    def __init__(self, keybindings: Mapping[str, str] | None = None) -> None:
        super().__init__()
        self._explicit_keybindings = dict(keybindings) if keybindings is not None else None
        self._filter_query = ""
        self._key_col_width = _MIN_KEY_COL_WIDTH
        self._action_col_width = 0
        self._last_plain_text = self._build_plain_snapshot(self._collect_filtered_rows(""), "")

    def _effective_overrides(self) -> dict[str, str]:
        if self._explicit_keybindings is not None:
            return {k: v for k, v in self._explicit_keybindings.items() if k and v}
        try:
            app = self.app
        except Exception:
            return {}
        cfg = getattr(app, "config", None)
        ui = getattr(cfg, "ui", None)
        kb = getattr(ui, "keybindings", None)
        if isinstance(kb, Mapping):
            return {str(k): str(v) for k, v in kb.items() if k and v}
        return {}

    def _theme_styles(self) -> tuple[Style, Style, Style, Style, Style]:
        """Return (cat_first, cat_repeat, key_default, key_custom_badge, custom_note) styles."""
        accent_raw = ""
        warning_raw = ""
        try:
            theme = self.app.current_theme
            accent_raw = theme.accent or ""
            warning_raw = theme.warning or ""
        except Exception:
            pass
        accent_color = Color.parse(accent_raw).rich_color if accent_raw else "cyan"
        warning_color = Color.parse(warning_raw).rich_color if warning_raw else "yellow"
        return (
            Style(color=accent_color, bold=True),
            Style(dim=True),
            Style(color=accent_color, bold=True),
            Style(color=warning_color, bold=True),
            Style(color=warning_color, italic=True),
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="help-container"):
            yield Label(t("help.title"), id="help-title")
            yield Input(
                placeholder=t("help.filter_placeholder"),
                id="help-filter",
            )
            yield _HelpDataTable(
                id="help-table",
                zebra_stripes=True,
                cursor_type="row",
                show_row_labels=False,
            )
            yield Static("", id="help-empty")
            yield Label(
                t("help.footer_hint"),
                id="help-footer-hint",
            )

    def refresh_language(self) -> None:
        """Re-render static labels, table columns, and rows for the active UI language."""
        if not self.is_mounted:
            return
        self.query_one("#help-title", Label).update(t("help.title"))
        self.query_one("#help-filter", Input).placeholder = t("help.filter_placeholder")
        self.query_one("#help-footer-hint", Label).update(t("help.footer_hint"))
        self._refresh_content(reset_cursor=False)

    def on_mount(self) -> None:
        self._refresh_content(reset_cursor=True)
        self.query_one("#help-table", DataTable).focus()

    def on_resize(self, _event: events.Resize) -> None:
        self._sync_column_widths()

    @property
    def rendered_text(self) -> str:
        """Plain-text table snapshot of currently displayed help entries."""
        return self._last_plain_text

    def _resolve_entry_keys(self, entry: HelpEntry, overrides: Mapping[str, str]) -> tuple[str, bool]:
        if entry.action_id and entry.action_id in overrides:
            raw = overrides[entry.action_id].strip()
            if raw:
                return format_binding_spec(raw), True
        return entry.default_keys, False

    def _collect_rows_for_needle(
        self,
        needle: str,
        overrides: Mapping[str, str],
        catalog: Mapping[str, tuple[str, str]],
    ) -> list[_ResolvedHelpRow]:
        rows: list[_ResolvedHelpRow] = []
        for category_name, entries in HELP_CATEGORIES:
            short_en = _CATEGORY_SHORT_LABELS.get(category_name, category_name)
            cat_keys = _CATEGORY_I18N_KEYS.get(category_name)
            if cat_keys is not None:
                full_key, short_key = cat_keys
                cat_full_display = t(full_key)
                cat_short_display = t(short_key)
                cat_full_en, cat_full_zh = catalog.get(full_key, (category_name, category_name))
                cat_short_en, cat_short_zh = catalog.get(short_key, (short_en, short_en))
            else:
                cat_full_display = category_name
                cat_short_display = short_en
                cat_full_en = cat_full_zh = category_name
                cat_short_en = cat_short_zh = short_en

            cat_haystack = " ".join(
                (cat_full_en, cat_full_zh, cat_short_en, cat_short_zh)
            ).lower()
            cat_matches_all = bool(needle and needle in cat_haystack)

            cat_rows: list[tuple[str, bool, str]] = []
            for entry in entries:
                keys_label, is_custom = self._resolve_entry_keys(entry, overrides)
                desc_display = t(entry.i18n_key) if entry.i18n_key else entry.description
                if entry.i18n_key and entry.i18n_key in catalog:
                    en_desc, zh_desc = catalog[entry.i18n_key]
                else:
                    en_desc = zh_desc = entry.description

                if not needle or cat_matches_all:
                    cat_rows.append((keys_label, is_custom, desc_display))
                    continue

                haystack = " ".join(
                    filter(
                        None,
                        (
                            keys_label.lower(),
                            entry.default_keys.lower(),
                            en_desc.lower(),
                            zh_desc.lower(),
                            (entry.action_id or "").lower(),
                            "custom 自定义" if is_custom else "",
                        ),
                    )
                )
                if needle in haystack:
                    cat_rows.append((keys_label, is_custom, desc_display))

            for idx, (keys_label, is_custom, desc_display) in enumerate(cat_rows):
                rows.append(
                    _ResolvedHelpRow(
                        category_full=cat_full_display,
                        category_short=cat_short_display,
                        keys_label=keys_label,
                        description=desc_display,
                        is_custom=is_custom,
                        is_category_first=(idx == 0),
                    )
                )
        return rows

    def _collect_filtered_rows(self, query: str) -> list[_ResolvedHelpRow]:
        needle = query.strip().lower()
        overrides = self._effective_overrides()
        catalog = get_catalog()
        rows = self._collect_rows_for_needle(needle, overrides, catalog)
        if not rows and needle.startswith("/") and needle[1:].strip():
            rows = self._collect_rows_for_needle(needle[1:].strip(), overrides, catalog)
        return rows

    @staticmethod
    def _build_plain_snapshot(rows: list[_ResolvedHelpRow], query: str) -> str:
        if not rows:
            return t("help.empty_filter", query=query.strip())

        col_cat = t("help.col.category")
        col_keys = t("help.col.keys")
        col_act = t("help.col.action")
        custom_suffix = t("help.custom_suffix")

        key_width = max(
            _MIN_KEY_COL_WIDTH,
            len(col_keys),
            max(len(r.keys_label) + (2 if r.is_custom else 0) for r in rows),
        )
        lines: list[str] = [
            f"{col_cat.ljust(_CATEGORY_COL_WIDTH)} | {col_keys.ljust(key_width)} | {col_act}",
            f"{'-' * _CATEGORY_COL_WIDTH}-+-{'-' * key_width}-+-------",
        ]
        for row in rows:
            if row.is_category_first:
                lines.append(f"[{row.category_full}]")
            key_display = f"{row.keys_label} *" if row.is_custom else row.keys_label
            action_display = (
                f"{row.description} {custom_suffix}" if row.is_custom else row.description
            )
            lines.append(
                f"{row.category_short.ljust(_CATEGORY_COL_WIDTH)} | "
                f"{key_display.ljust(key_width)} | "
                f"{action_display}"
            )
        return "\n".join(lines)

    def _build_help_markup(self, query: str) -> tuple[str, str]:
        """Build escaped markup and plain-text snapshots for ``query``."""
        rows = self._collect_filtered_rows(query)
        plain = self._build_plain_snapshot(rows, query)
        if not rows:
            return f"[dim]{_escape_markup(plain)}[/]", plain
        return _escape_markup(plain), plain

    def _compute_column_widths(self, rows: list[_ResolvedHelpRow]) -> tuple[int, int]:
        max_key_len = max(
            (len(r.keys_label) + (2 if r.is_custom else 0) for r in rows),
            default=_MIN_KEY_COL_WIDTH,
        )
        key_w = min(_MAX_KEY_COL_WIDTH, max(_MIN_KEY_COL_WIDTH, max_key_len))

        table = self.query_one("#help-table", DataTable)
        sb_v = table.styles.scrollbar_size_vertical or 2
        if table.display and table.content_size.width > 0:
            inner_avail = table.content_size.width - sb_v
        else:
            screen_w = self.size.width
            if screen_w <= 0:
                try:
                    screen_w = self.app.size.width
                except Exception:
                    screen_w = 100
            container_outer = min(_CONTAINER_MAX_WIDTH, int(screen_w * _CONTAINER_WIDTH_PCT))
            inner_avail = max(48, container_outer - _CONTAINER_CHROME_COLS - sb_v)

        padding_cells = 6 * table.cell_padding
        act_w = max(_MIN_ACTION_COL_WIDTH, inner_avail - (_CATEGORY_COL_WIDTH + key_w + padding_cells))
        return key_w, act_w

    def _sync_column_widths(self) -> None:
        table = self.query_one("#help-table", DataTable)
        if not table.display or table.row_count == 0:
            return
        rows = self._collect_filtered_rows(self._filter_query)
        key_w, act_w = self._compute_column_widths(rows)
        if key_w != self._key_col_width or act_w != self._action_col_width:
            self._refresh_content(reset_cursor=False)

    def _refresh_content(self, *, reset_cursor: bool = True) -> None:
        rows = self._collect_filtered_rows(self._filter_query)
        self._last_plain_text = self._build_plain_snapshot(rows, self._filter_query)

        table = self.query_one("#help-table", DataTable)
        empty = self.query_one("#help-empty", Static)

        if not rows:
            table.clear(columns=False)
            table.display = False
            empty.update(Text(self._last_plain_text, style="dim"))
            empty.display = True
            return

        was_hidden = not table.display
        prev_row = 0 if reset_cursor else max(0, table.cursor_row)

        empty.display = False
        table.display = True

        key_w, act_w = self._compute_column_widths(rows)
        self._key_col_width = key_w
        self._action_col_width = act_w

        table.clear(columns=True)
        table.add_column(t("help.col.category"), width=_CATEGORY_COL_WIDTH, key="category")
        table.add_column(t("help.col.keys"), width=key_w, key="keys")
        table.add_column(t("help.col.action"), width=act_w, key="action")

        cat_first_st, cat_repeat_st, key_st, badge_st, custom_note_st = self._theme_styles()
        custom_suffix = t("help.custom_suffix")

        for row in rows:
            cat_cell = Text(
                row.category_short,
                style=cat_first_st if row.is_category_first else cat_repeat_st,
            )
            key_cell = Text(row.keys_label, style=key_st)
            if row.is_custom:
                key_cell.append(" *", style=badge_st)

            act_cell = Text(row.description)
            if row.is_custom:
                act_cell.append(f" {custom_suffix}", style=custom_note_st)

            table.add_row(cat_cell, key_cell, act_cell, height=None)

        target_row = min(prev_row, len(rows) - 1)
        table.move_cursor(row=target_row, animate=False, scroll=True)
        if reset_cursor:
            table.scroll_home(animate=False)
        if was_hidden:
            self.call_after_refresh(self._sync_column_widths)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "help-filter":
            self._filter_query = event.value
            self._refresh_content(reset_cursor=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "help-filter":
            event.stop()
            table = self.query_one("#help-table", DataTable)
            if table.display and table.row_count > 0:
                table.focus()

    def on_key(self, event: events.Key) -> None:
        if isinstance(self.focused, Input) and event.key == "down":
            table = self.query_one("#help-table", DataTable)
            if table.display and table.row_count > 0:
                event.stop()
                table.focus()

    def action_focus_filter(self) -> None:
        if not isinstance(self.focused, Input):
            self.query_one("#help-filter", Input).focus()

    def action_close_help(self) -> None:
        self.dismiss(None)

    def action_close_if_not_filtering(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.dismiss(None)

    def action_row_down(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_cursor_down()

    def action_row_up(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_cursor_up()

    def action_half_page_down(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            visible = max(2, table.scrollable_content_region.height - table.header_height)
            step = max(3, visible // 2)
            target = min(table.row_count - 1, table.cursor_row + step)
            table.move_cursor(row=target, animate=False, scroll=True)

    def action_half_page_up(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            visible = max(2, table.scrollable_content_region.height - table.header_height)
            step = max(3, visible // 2)
            target = max(0, table.cursor_row - step)
            table.move_cursor(row=target, animate=False, scroll=True)

    def action_page_down(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_page_down()

    def action_page_up(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_page_up()

    def action_first_row(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_scroll_top()

    def action_last_row(self) -> None:
        if isinstance(self.focused, Input):
            return
        table = self.query_one("#help-table", DataTable)
        if table.display and table.row_count > 0:
            table.action_scroll_bottom()
