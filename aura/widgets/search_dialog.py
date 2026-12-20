"""Search dialog for finding text within the document."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Checkbox, Input, Label, ListItem, ListView

from aura.markup import escape_markup as _escape_markup


def _compile_search_pattern(
    query: str,
    *,
    case_sensitive: bool = False,
    regex: bool = False,
) -> re.Pattern[str] | None:
    if not query:
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        return re.compile(query if regex else re.escape(query), flags)
    except re.error:
        return None


def _format_snippet_text(
    page: int,
    snippet: str,
    pattern: re.Pattern[str] | None,
) -> Text:
    text = Text(no_wrap=True, overflow="crop")
    text.append(f"p.{page + 1}", style="bold")
    text.append("  ")
    if pattern is None:
        text.append(snippet)
        return text

    pos = 0
    for match in pattern.finditer(snippet):
        if match.start() == match.end():
            continue
        if match.start() > pos:
            text.append(snippet[pos : match.start()])
        text.append(match.group(0), style="reverse bold")
        pos = match.end()

    if pos < len(snippet):
        text.append(snippet[pos:])
    return text


@dataclass
class SearchSelection:
    """Selection payload dismissed from SearchDialog."""

    page: int
    query: str
    case_sensitive: bool
    regex: bool
    results: list[tuple[int, str]]


class SearchResult(ListItem):
    """A single search result entry."""

    def __init__(
        self,
        page: int,
        snippet: str,
        *,
        query: str = "",
        case_sensitive: bool = False,
        regex: bool = False,
        pattern: re.Pattern[str] | None = None,
    ) -> None:
        super().__init__()
        self.page = page
        self.snippet = snippet
        self._query = query
        self._case_sensitive = case_sensitive
        self._regex = regex
        compiled = (
            pattern
            if pattern is not None
            else _compile_search_pattern(
                query,
                case_sensitive=case_sensitive,
                regex=regex,
            )
        )
        self._rendered = _format_snippet_text(page, snippet, compiled)

    def render(self) -> Text:
        return self._rendered


class _SearchInput(Input):
    """Search query input that hands focus to the results list on Down arrow."""

    BINDINGS = [
        Binding("down", "focus_results", "Results", show=False),
    ]

    def action_focus_results(self) -> None:
        dialog = next((a for a in self.ancestors if isinstance(a, SearchDialog)), None)
        if dialog is not None:
            dialog.focus_results()


class SearchDialog(ModalScreen[SearchSelection | None]):
    """Modal search dialog that returns a SearchSelection."""

    _LIVE_DEBOUNCE_SECONDS = 0.18

    DEFAULT_CSS = """
    SearchDialog {
        align: center middle;
    }

    SearchDialog #search-container {
        width: 70%;
        height: 60%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    SearchDialog #search-title {
        text-style: bold;
        padding: 1 0;
        color: $accent;
    }

    SearchDialog #search-input {
        margin-bottom: 1;
    }

    SearchDialog #search-options {
        height: auto;
        margin-bottom: 0;
    }

    SearchDialog #search-options Checkbox {
        width: auto;
        margin-right: 2;
    }

    SearchDialog #search-status {
        height: 1;
        color: $text-muted;
    }

    SearchDialog ListView {
        height: 1fr;
    }

    SearchDialog #search-results > SearchResult {
        height: 1;
    }

    SearchDialog #no-results {
        color: $text-muted;
        padding: 0 0 1 0;
    }
    """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("alt+c", "toggle_case", "Case"),
        ("alt+r", "toggle_regex", "Regex"),
    ]

    class SearchRequested(Message):
        """Emitted immediately when Enter submits a search query."""

        def __init__(
            self,
            query: str,
            *,
            case_sensitive: bool = False,
            regex: bool = False,
            request_id: int = 0,
        ) -> None:
            super().__init__()
            self.query = query
            self.case_sensitive = case_sensitive
            self.regex = regex
            self.request_id = request_id

    # Alias for callers referencing SearchDialog.SearchSubmitted.
    SearchSubmitted = SearchRequested

    class LiveQueryChanged(Message):
        """Emitted after a short debounce while typing in #search-input."""

        def __init__(
            self,
            query: str,
            *,
            case_sensitive: bool = False,
            regex: bool = False,
            request_id: int = 0,
        ) -> None:
            super().__init__()
            self.query = query
            self.case_sensitive = case_sensitive
            self.regex = regex
            self.request_id = request_id

    def __init__(
        self,
        initial_query: str = "",
        *,
        case_sensitive: bool = False,
        regex: bool = False,
    ) -> None:
        super().__init__()
        self._initial_query = initial_query
        self._case_sensitive = case_sensitive
        self._regex = regex
        self._last_query = initial_query
        self._last_results: list[tuple[int, str]] = []
        self._request_id: int = 0
        self._searching: bool = False
        self._debounce_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="search-container"):
            yield Label("Search in Document", id="search-title")
            yield _SearchInput(
                value=self._initial_query,
                placeholder="Type to search...",
                id="search-input",
            )
            with Horizontal(id="search-options"):
                yield Checkbox(
                    "Case sensitive (Alt+C)",
                    value=self._case_sensitive,
                    id="opt-case",
                )
                yield Checkbox(
                    "Regex (Alt+R)",
                    value=self._regex,
                    id="opt-regex",
                )
            yield Label("", id="search-status")
            yield Label("", id="no-results")
            yield ListView(id="search-results")

    def on_mount(self) -> None:
        self.query_one("#search-results", ListView).display = False
        self.query_one("#no-results", Label).display = False
        input_widget = self.query_one("#search-input", Input)
        input_widget.focus()
        if self._initial_query:
            input_widget.action_end()

    def on_unmount(self) -> None:
        self._cancel_debounce()

    def _cancel_debounce(self) -> None:
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
            self._debounce_timer = None

    def _clear_results(self) -> None:
        lv = self.query_one("#search-results", ListView)
        if lv.children:
            lv.clear()
        lv.display = False
        self._last_results = []
        self._searching = False
        self.query_one("#search-status", Label).update("")
        self.query_one("#no-results", Label).display = False

    def set_searching(self, searching: bool = True) -> None:
        """Show or clear the ``Searching...`` progress status label."""
        self._searching = searching
        status = self.query_one("#search-status", Label)
        if searching:
            self.query_one("#no-results", Label).display = False
            status.update("Searching...")
        elif str(status.content) == "Searching...":
            status.update("")

    def focus_results(self) -> None:
        """Move focus from the search input into the results ListView if visible."""
        lv = self.query_one("#search-results", ListView)
        if lv.display and lv.children:
            lv.focus()
            if lv.index is None:
                lv.index = 0

    def _emit_live_query(self) -> None:
        self._debounce_timer = None
        if not self.is_mounted:
            return
        query = self.query_one("#search-input", Input).value.strip()
        if query == "":
            self._last_query = ""
            self._request_id += 1
            self.set_searching(False)
            self.post_message(
                self.LiveQueryChanged(
                    "",
                    case_sensitive=self._case_sensitive,
                    regex=self._regex,
                    request_id=self._request_id,
                )
            )
        elif len(query) >= 2:
            self._last_query = query
            self._request_id += 1
            self.post_message(
                self.LiveQueryChanged(
                    query,
                    case_sensitive=self._case_sensitive,
                    regex=self._regex,
                    request_id=self._request_id,
                )
            )

    def _submit_search(self) -> None:
        self._cancel_debounce()
        query = self.query_one("#search-input", Input).value.strip()
        if not query:
            return
        self._last_query = query
        self._request_id += 1
        self.post_message(
            self.SearchRequested(
                query,
                case_sensitive=self._case_sensitive,
                regex=self._regex,
                request_id=self._request_id,
            )
        )

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search-input":
            self._cancel_debounce()
            self._clear_results()
            stripped = event.value.strip()
            if stripped == "" and self._request_id > 0:
                # Invalidate any in-flight search immediately when input is cleared.
                self._request_id += 1
            if stripped == "" or len(stripped) >= 2:
                self._debounce_timer = self.set_timer(
                    self._LIVE_DEBOUNCE_SECONDS,
                    self._emit_live_query,
                )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search-input":
            self._submit_search()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "opt-case":
            self._case_sensitive = event.value
        elif event.checkbox.id == "opt-regex":
            self._regex = event.value
        else:
            return
        self._cancel_debounce()
        self._clear_results()
        if self.query_one("#search-input", Input).value.strip():
            self._submit_search()

    def action_toggle_case(self) -> None:
        cb = self.query_one("#opt-case", Checkbox)
        cb.value = not cb.value

    def action_toggle_regex(self) -> None:
        cb = self.query_one("#opt-regex", Checkbox)
        cb.value = not cb.value

    def set_results(
        self,
        results: list[tuple[int, str]],
        *,
        request_id: int | None = None,
    ) -> None:
        """Populate search results and update the ``#search-status`` summary."""
        if request_id is not None and request_id != self._request_id:
            return
        self._searching = False
        lv = self.query_one("#search-results", ListView)
        status = self.query_one("#search-status", Label)
        no_results = self.query_one("#no-results", Label)
        if lv.children:
            lv.clear()
        self._last_results = list(results)
        no_results.display = False

        if not results:
            status.update("No matches found")
            lv.display = False
            return

        count = len(results)
        status.update("1 match" if count == 1 else f"{count} matches")
        lv.display = True
        pattern = _compile_search_pattern(
            self._last_query,
            case_sensitive=self._case_sensitive,
            regex=self._regex,
        )
        lv.extend(
            SearchResult(
                page,
                snippet,
                query=self._last_query,
                case_sensitive=self._case_sensitive,
                regex=self._regex,
                pattern=pattern,
            )
            for page, snippet in results
        )

    def show_results(
        self,
        results: list[tuple[int, str]],
        *,
        request_id: int | None = None,
    ) -> None:
        """Backward-compatible alias for :meth:`set_results`."""
        self.set_results(results, request_id=request_id)

    def show_error(
        self,
        message: str,
        *,
        request_id: int | None = None,
    ) -> None:
        if request_id is not None and request_id != self._request_id:
            return
        self._clear_results()
        no_results = self.query_one("#no-results", Label)
        no_results.update(f"[red]{_escape_markup(message)}[/]")
        no_results.display = True

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, SearchResult):
            self.dismiss(
                SearchSelection(
                    page=item.page,
                    query=self._last_query,
                    case_sensitive=self._case_sensitive,
                    regex=self._regex,
                    results=list(self._last_results),
                )
            )

    def action_cancel(self) -> None:
        self._cancel_debounce()
        self.dismiss(None)
