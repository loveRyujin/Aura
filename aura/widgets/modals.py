"""Modal screens for bookmarks, navigation, and session management."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from rich.markup import escape as escape_markup
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Label, ListItem, ListView
from textual.widgets import Input as TextInput

from aura.bookmarks import Bookmark
from aura.config import ENV_API_KEY_MAP, PROVIDER_DEFAULTS, AIConfig


def _escape_markup(text: str) -> str:
    """Escape Rich/Textual markup tags and unclosed opening brackets."""
    return re.sub(r"(?<!\\)\[", r"\\[", escape_markup(text))


class BookmarkAction:
    """Represents an edit/delete action triggered inside BookmarksScreen."""

    def __init__(self, action: str, page: int) -> None:
        self.action = action
        self.page = page


class BookmarkItem(ListItem):
    """A single bookmark entry."""

    def __init__(self, bookmark: Bookmark) -> None:
        super().__init__()
        self.bookmark = bookmark

    def compose(self) -> ComposeResult:
        title = _escape_markup(self.bookmark.title)
        yield Label(f"[b]p.{self.bookmark.page + 1}[/b]  {title}")


class BookmarksScreen(ModalScreen[int | BookmarkAction | None]):
    """Modal to jump to a bookmark in the current book."""

    DEFAULT_CSS = """
    BookmarksScreen {
        align: center middle;
    }

    BookmarksScreen #bookmarks-container {
        width: 70%;
        height: 60%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    BookmarksScreen #bookmarks-title {
        text-style: bold;
        padding: 1 0;
        color: $accent;
    }
    """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("e", "edit_selected", "Edit"),
        ("d", "delete_selected", "Delete"),
    ]

    def __init__(self, bookmarks: list[Bookmark]) -> None:
        super().__init__()
        self._bookmarks = bookmarks

    def compose(self) -> ComposeResult:
        with Vertical(id="bookmarks-container"):
            yield Label("Bookmarks", id="bookmarks-title")
            if self._bookmarks:
                with ListView(id="bookmarks-list"):
                    for item in self._bookmarks:
                        yield BookmarkItem(item)
            else:
                yield Label("No bookmarks for this document yet.")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, BookmarkItem):
            self.dismiss(item.bookmark.page)

    def _selected_item(self) -> BookmarkItem | None:
        try:
            list_view = self.query_one("#bookmarks-list", ListView)
        except Exception:
            return None
        item = list_view.highlighted_child
        return item if isinstance(item, BookmarkItem) else None

    def action_edit_selected(self) -> None:
        item = self._selected_item()
        if item:
            self.dismiss(BookmarkAction("edit", item.bookmark.page))

    def action_delete_selected(self) -> None:
        item = self._selected_item()
        if item:
            self.dismiss(BookmarkAction("delete", item.bookmark.page))

    def action_cancel(self) -> None:
        self.dismiss(None)


class EditBookmarkScreen(ModalScreen[str | None]):
    """Modal to edit a bookmark title."""

    DEFAULT_CSS = """
    EditBookmarkScreen {
        align: center middle;
    }

    EditBookmarkScreen #bookmark-edit-container {
        width: 60;
        height: auto;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, title: str) -> None:
        super().__init__()
        self._title = title

    def compose(self) -> ComposeResult:
        with Vertical(id="bookmark-edit-container"):
            yield Label("Edit bookmark title:")
            yield TextInput(value=self._title, id="bookmark-title-input")

    def on_mount(self) -> None:
        input_widget = self.query_one("#bookmark-title-input", TextInput)
        input_widget.focus()
        input_widget.action_end()

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        value = event.value.strip()
        self.dismiss(value or None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class GoToPageScreen(ModalScreen[int | None]):
    """Simple modal to enter a page number."""

    DEFAULT_CSS = """
    GoToPageScreen {
        align: center middle;
    }

    GoToPageScreen #goto-container {
        width: 40;
        height: auto;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, total_pages: int) -> None:
        super().__init__()
        self._total = total_pages

    def compose(self) -> ComposeResult:
        with Vertical(id="goto-container"):
            yield Label(f"Go to page (1-{self._total}):")
            yield TextInput(placeholder="Page number", id="goto-input")

    def on_mount(self) -> None:
        self.query_one("#goto-input", TextInput).focus()

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        try:
            page = int(event.value)
            if 1 <= page <= self._total:
                self.dismiss(page - 1)
            else:
                self.notify(f"Page must be 1-{self._total}", severity="error")
        except ValueError:
            self.notify("Enter a valid number", severity="error")

    def action_cancel(self) -> None:
        self.dismiss(None)


class RenameSessionScreen(ModalScreen[str | None]):
    """Modal to rename the current chat session."""

    DEFAULT_CSS = """
    RenameSessionScreen {
        align: center middle;
    }

    RenameSessionScreen #rename-container {
        width: 60;
        height: auto;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, current_title: str) -> None:
        super().__init__()
        self._current_title = current_title

    def compose(self) -> ComposeResult:
        with Vertical(id="rename-container"):
            yield Label("Rename session:")
            yield TextInput(value=self._current_title, id="rename-input")

    def on_mount(self) -> None:
        input_widget = self.query_one("#rename-input", TextInput)
        input_widget.focus()
        input_widget.action_end()

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        title = event.value.strip()
        self.dismiss(title or None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmDeleteScreen(ModalScreen[bool]):
    """Modal to confirm deleting the current chat session."""

    DEFAULT_CSS = """
    ConfirmDeleteScreen {
        align: center middle;
    }

    ConfirmDeleteScreen #delete-container {
        width: 60;
        height: auto;
        border: thick $error;
        background: $surface;
        padding: 1 2;
    }
    """

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("y", "confirm", "Delete"),
        ("n", "cancel", "Cancel"),
    ]

    def __init__(self, title: str) -> None:
        super().__init__()
        self._title = title

    def compose(self) -> ComposeResult:
        with Vertical(id="delete-container"):
            yield Label(f"Delete session '{_escape_markup(self._title)}'?")
            yield Label("Press Y to delete or Esc/N to cancel.")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


@dataclass
class ModelConfigResult:
    """Result returned by ModelConfigScreen."""

    provider: str
    model: str
    api_key: str
    api_base: str
    save_to_file: bool


class ModelConfigScreen(ModalScreen[ModelConfigResult | None]):
    """Modal for first-run AI setup and runtime model switching."""

    DEFAULT_CSS = """
    ModelConfigScreen {
        align: center middle;
    }

    ModelConfigScreen #model-cfg-container {
        width: 70;
        height: auto;
        max-height: 92%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    ModelConfigScreen #cfg-title {
        text-style: bold;
        color: $accent;
        padding: 0 0 1 0;
    }

    ModelConfigScreen #cfg-hint {
        color: $text-muted;
        padding: 0 0 1 0;
    }

    ModelConfigScreen #cfg-fields {
        height: auto;
        max-height: 1fr;
    }

    ModelConfigScreen .cfg-row {
        height: auto;
        align-vertical: middle;
        margin: 0 0 1 0;
    }

    ModelConfigScreen .cfg-label {
        width: 11;
        padding: 0 1 0 0;
    }

    ModelConfigScreen .cfg-input {
        width: 1fr;
    }

    ModelConfigScreen #cfg-save {
        margin: 0;
    }

    ModelConfigScreen #cfg-actions {
        height: auto;
        margin: 1 0 0 0;
        align-horizontal: right;
    }

    ModelConfigScreen #cfg-apply {
        margin-right: 1;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, current: AIConfig, *, is_first_run: bool = False) -> None:
        super().__init__()
        self._current = current
        self._is_first_run = is_first_run

    def compose(self) -> ComposeResult:
        title = "AI Setup Wizard" if self._is_first_run else "Switch AI Model"
        env_var = ENV_API_KEY_MAP.get(self._current.provider, "")
        env_present = bool(env_var and os.environ.get(env_var, "").strip())
        key_placeholder = (
            f"Using {env_var} from environment (or enter key)"
            if env_present
            else "API key (optional for Ollama / env vars)"
        )
        providers_hint = ", ".join(PROVIDER_DEFAULTS.keys())

        with Vertical(id="model-cfg-container"):
            yield Label(_escape_markup(title), id="cfg-title")
            if self._is_first_run:
                yield Label(
                    _escape_markup(
                        "No aura.toml or API key env var detected "
                        "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY). "
                        "Configure a provider or choose ollama for local models."
                    ),
                    id="cfg-hint",
                )
            with VerticalScroll(id="cfg-fields"):
                with Horizontal(classes="cfg-row"):
                    yield Label("Provider:", classes="cfg-label")
                    yield TextInput(
                        value=self._current.provider,
                        placeholder=providers_hint,
                        id="cfg-provider",
                        classes="cfg-input",
                        compact=True,
                    )
                with Horizontal(classes="cfg-row"):
                    yield Label("Model:", classes="cfg-label")
                    yield TextInput(
                        value=self._current.model,
                        placeholder="e.g. gpt-4o-mini, claude-3-haiku-20240307, llama3",
                        id="cfg-model",
                        classes="cfg-input",
                        compact=True,
                    )
                with Horizontal(classes="cfg-row"):
                    yield Label("API Key:", classes="cfg-label")
                    yield TextInput(
                        value=self._current.api_key,
                        placeholder=key_placeholder,
                        password=True,
                        id="cfg-api-key",
                        classes="cfg-input",
                        compact=True,
                    )
                with Horizontal(classes="cfg-row"):
                    yield Label("API Base:", classes="cfg-label")
                    yield TextInput(
                        value=self._current.api_base,
                        placeholder="Optional custom endpoint URL",
                        id="cfg-api-base",
                        classes="cfg-input",
                        compact=True,
                    )
            yield Checkbox(
                "Save to ~/.config/aura/aura.toml",
                value=self._is_first_run,
                id="cfg-save",
                compact=True,
            )
            with Horizontal(id="cfg-actions"):
                yield Button("Apply", variant="primary", id="cfg-apply", compact=True)
                yield Button("Cancel", id="cfg-cancel", compact=True)

    def on_mount(self) -> None:
        target = "#cfg-provider" if self._is_first_run else "#cfg-model"
        widget = self.query_one(target, TextInput)
        widget.focus()
        widget.action_end()

    def _submit(self) -> None:
        provider = self.query_one("#cfg-provider", TextInput).value.strip().lower()
        model = self.query_one("#cfg-model", TextInput).value.strip()
        api_key = self.query_one("#cfg-api-key", TextInput).value.strip()
        api_base = self.query_one("#cfg-api-base", TextInput).value.strip()
        save_to_file = self.query_one("#cfg-save", Checkbox).value

        if not provider:
            self.notify("Provider cannot be empty.", severity="error")
            return
        if not model:
            model = PROVIDER_DEFAULTS.get(provider, {}).get("model", "")
        if not model:
            self.notify("Model cannot be empty.", severity="error")
            return

        self.dismiss(
            ModelConfigResult(
                provider=provider,
                model=model,
                api_key=api_key,
                api_base=api_base,
                save_to_file=save_to_file,
            )
        )

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        event.stop()
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cfg-apply":
            self._submit()
        elif event.button.id == "cfg-cancel":
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


_BookmarkAction = BookmarkAction
_BookmarkItem = BookmarkItem
_BookmarksScreen = BookmarksScreen
_EditBookmarkScreen = EditBookmarkScreen
_GoToPageScreen = GoToPageScreen
_RenameSessionScreen = RenameSessionScreen
_ConfirmDeleteScreen = ConfirmDeleteScreen
