"""Modal screens for bookmarks, navigation, and session management."""

from __future__ import annotations

import re

from rich.markup import escape as escape_markup
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input as TextInput
from textual.widgets import Label, ListItem, ListView

from aura.bookmarks import Bookmark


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


_BookmarkAction = BookmarkAction
_BookmarkItem = BookmarkItem
_BookmarksScreen = BookmarksScreen
_EditBookmarkScreen = EditBookmarkScreen
_GoToPageScreen = GoToPageScreen
_RenameSessionScreen = RenameSessionScreen
_ConfirmDeleteScreen = ConfirmDeleteScreen
