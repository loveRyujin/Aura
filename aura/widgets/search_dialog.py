"""Search dialog for finding text within the document."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rich.markup import escape as escape_markup
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Checkbox, Input, Label, ListItem, ListView


def _escape_markup(text: str) -> str:
    return re.sub(r"(?<!\\)\[", r"\\[", escape_markup(text))


def _format_snippet(
    snippet: str,
    query: str,
    *,
    case_sensitive: bool = False,
    regex: bool = False,
) -> str:
    if not query:
        return _escape_markup(snippet)

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        pattern = re.compile(query if regex else re.escape(query), flags)
    except re.error:
        return _escape_markup(snippet)

    parts: list[str] = []
    pos = 0
    for match in pattern.finditer(snippet):
        if match.start() == match.end():
            continue
        if match.start() > pos:
            parts.append(_escape_markup(snippet[pos : match.start()]))
        parts.append(f"[reverse bold]{_escape_markup(match.group(0))}[/]")
        pos = match.end()

    if pos < len(snippet):
        parts.append(_escape_markup(snippet[pos:]))
    return "".join(parts) if parts else _escape_markup(snippet)


@dataclass
class SearchSelection:
    """Selection payload dismissed from SearchDialog."""

    page: int
    query: str
    case_sensitive: bool
    regex: bool
    results: list[tuple[int, str]]
    selected_index: int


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
    ) -> None:
        super().__init__()
        self.page = page
        self.snippet = snippet
        self._query = query
        self._case_sensitive = case_sensitive
        self._regex = regex

    def compose(self) -> ComposeResult:
        formatted = _format_snippet(
            self.snippet,
            self._query,
            case_sensitive=self._case_sensitive,
            regex=self._regex,
        )
        yield Label(f"[b]p.{self.page + 1}[/b]  {formatted}")


class SearchDialog(ModalScreen[SearchSelection | int | None]):
    """Modal search dialog that returns a SearchSelection or page number."""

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
        margin-bottom: 1;
    }

    SearchDialog #search-options Checkbox {
        width: auto;
        margin-right: 2;
    }

    SearchDialog ListView {
        height: 1fr;
    }

    SearchDialog #no-results {
        color: $text-muted;
        padding: 1 0;
    }
    """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("alt+c", "toggle_case", "Case"),
        ("alt+r", "toggle_regex", "Regex"),
    ]

    class SearchRequested(Message):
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

    def compose(self) -> ComposeResult:
        with Vertical(id="search-container"):
            yield Label("Search in Document", id="search-title")
            yield Input(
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
            yield Label("", id="no-results")
            yield ListView(id="search-results")

    def on_mount(self) -> None:
        self.query_one("#search-results", ListView).display = False
        input_widget = self.query_one("#search-input", Input)
        input_widget.focus()
        if self._initial_query:
            input_widget.action_end()

    def _clear_results(self) -> None:
        lv = self.query_one("#search-results", ListView)
        lv.clear()
        lv.display = False
        self._last_results = []
        self.query_one("#no-results", Label).display = False

    def _submit_search(self) -> None:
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
            self._clear_results()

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
        self._clear_results()
        if self.query_one("#search-input", Input).value.strip():
            self._submit_search()

    def action_toggle_case(self) -> None:
        cb = self.query_one("#opt-case", Checkbox)
        cb.value = not cb.value

    def action_toggle_regex(self) -> None:
        cb = self.query_one("#opt-regex", Checkbox)
        cb.value = not cb.value

    def show_results(
        self,
        results: list[tuple[int, str]],
        *,
        request_id: int | None = None,
    ) -> None:
        if request_id is not None and request_id != self._request_id:
            return
        lv = self.query_one("#search-results", ListView)
        no_results = self.query_one("#no-results", Label)
        lv.clear()
        self._last_results = list(results)

        if not results:
            no_results.update("No results found.")
            no_results.display = True
            lv.display = False
            return

        no_results.display = False
        lv.display = True
        for page, snippet in results:
            lv.append(
                SearchResult(
                    page,
                    snippet,
                    query=self._last_query,
                    case_sensitive=self._case_sensitive,
                    regex=self._regex,
                )
            )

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
            lv = self.query_one("#search-results", ListView)
            idx = lv.index if lv.index is not None else 0
            self.dismiss(
                SearchSelection(
                    page=item.page,
                    query=self._last_query,
                    case_sensitive=self._case_sensitive,
                    regex=self._regex,
                    results=list(self._last_results),
                    selected_index=idx,
                )
            )

    def action_cancel(self) -> None:
        self.dismiss(None)
