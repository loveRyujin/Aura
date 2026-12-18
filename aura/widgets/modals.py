"""Modal screens for bookmarks, navigation, and session management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar, TypeVar, cast

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Label, ListItem, ListView, TextArea
from textual.widgets import Input as TextInput

from aura.bookmarks import Bookmark
from aura.config import ENV_API_KEY_MAP, PROVIDER_DEFAULTS, AIConfig
from aura.markup import escape_markup as _escape_markup
from aura.paths import get_config_file

_ModalResultT = TypeVar("_ModalResultT")


class _BaseModal(ModalScreen[_ModalResultT]):
    """Shared layout, styling, Escape binding, and focus helpers for modals."""

    DEFAULT_CSS = """
    _BaseModal {
        align: center middle;
    }

    _BaseModal .modal-container {
        width: 70;
        height: auto;
        max-height: 92%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    _BaseModal .modal-title {
        text-style: bold;
        color: $accent;
        padding: 0 0 1 0;
    }

    _BaseModal .modal-muted {
        color: $text-muted;
        padding: 0 0 1 0;
    }
    """

    BINDINGS = [("escape", "cancel", "Cancel")]

    def _focus_end(self, selector: str) -> None:
        widget = self.query_one(selector, TextInput)
        widget.focus()
        widget.action_end()

    def action_cancel(self) -> None:
        self.dismiss(cast(_ModalResultT, None))


class _FormModal(_BaseModal[_ModalResultT]):
    """Base modal with Enter-to-submit inputs and confirm/cancel action buttons."""

    DEFAULT_CSS = """
    _FormModal .modal-actions {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }

    _FormModal .modal-primary {
        margin-right: 1;
    }
    """

    _confirm_button_id: ClassVar[str] = ""
    _cancel_button_id: ClassVar[str] = ""

    def _submit(self) -> None:
        raise NotImplementedError

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        event.stop()
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == self._confirm_button_id:
            self._submit()
        elif event.button.id == self._cancel_button_id:
            self.action_cancel()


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
        detail = self.bookmark.note.strip() or self.bookmark.excerpt.strip()
        if detail:
            preview = " ".join(detail.split())
            if len(preview) > 40:
                preview = preview[:37] + "..."
            yield Label(
                f"[b]p.{self.bookmark.page + 1}[/b]  {title}  "
                f"[dim]\\[note] {_escape_markup(preview)}[/]"
            )
        else:
            yield Label(f"[b]p.{self.bookmark.page + 1}[/b]  {title}")


class BookmarksScreen(_BaseModal[int | BookmarkAction | None]):
    """Modal to jump to a bookmark in the current book."""

    DEFAULT_CSS = """
    BookmarksScreen #bookmarks-container {
        width: 70%;
        height: 60%;
    }

    BookmarksScreen #bookmarks-title {
        padding: 1 0;
    }
    """

    BINDINGS = [
        ("e", "edit_selected", "Edit"),
        ("d", "delete_selected", "Delete"),
        ("x", "export_notes", "Export"),
    ]

    def __init__(self, bookmarks: list[Bookmark]) -> None:
        super().__init__()
        self._bookmarks = bookmarks

    def compose(self) -> ComposeResult:
        with Vertical(id="bookmarks-container", classes="modal-container"):
            yield Label(
                "Bookmarks (Enter: jump, e: note/edit, d: delete, x: export)",
                id="bookmarks-title",
                classes="modal-title",
            )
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

    def action_export_notes(self) -> None:
        self.dismiss(BookmarkAction("export", -1))


@dataclass
class BookmarkEditResult:
    """Result returned by EditBookmarkScreen."""

    title: str
    note: str
    excerpt: str


class EditBookmarkScreen(_FormModal[BookmarkEditResult | None]):
    """Modal to edit a bookmark title, reading note, and optional excerpt."""

    DEFAULT_CSS = """
    EditBookmarkScreen #bookmark-note-input {
        height: 4;
        margin: 0 0 1 0;
        border: tall $primary-darken-1;
    }
    """

    BINDINGS = [("ctrl+s", "save", "Save")]

    _confirm_button_id = "bookmark-save"
    _cancel_button_id = "bookmark-cancel"

    def __init__(self, title: str, note: str = "", excerpt: str = "") -> None:
        super().__init__()
        self._title = title
        self._note = note
        self._excerpt = excerpt

    def compose(self) -> ComposeResult:
        with Vertical(id="bookmark-edit-container", classes="modal-container"):
            yield Label(
                "Bookmark & Reading Note",
                id="bookmark-edit-heading",
                classes="modal-title",
            )
            yield Label("Title:")
            yield TextInput(
                value=self._title,
                id="bookmark-title-input",
                compact=True,
            )
            yield Label("Note:")
            yield TextArea(
                self._note,
                soft_wrap=True,
                show_line_numbers=False,
                placeholder="Write reading notes or takeaways...",
                id="bookmark-note-input",
            )
            yield Label("Excerpt / Quote (optional):")
            yield TextInput(
                value=self._excerpt,
                placeholder="Quoted passage from this page",
                id="bookmark-excerpt-input",
                compact=True,
            )
            with Horizontal(id="bookmark-actions", classes="modal-actions"):
                yield Button(
                    "Save",
                    variant="primary",
                    id="bookmark-save",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button("Cancel", id="bookmark-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#bookmark-title-input")

    def _submit(self) -> None:
        title = self.query_one("#bookmark-title-input", TextInput).value.strip()
        note = self.query_one("#bookmark-note-input", TextArea).text.strip()
        excerpt = self.query_one("#bookmark-excerpt-input", TextInput).value.strip()
        if not title:
            self.notify("Bookmark title cannot be empty.", severity="error")
            return
        self.dismiss(BookmarkEditResult(title=title, note=note, excerpt=excerpt))

    def action_save(self) -> None:
        self._submit()


@dataclass
class ExportNotesResult:
    """Result returned by ExportNotesScreen."""

    output_path: str
    include_bookmarks: bool
    only_pinned_qa: bool


class ExportNotesScreen(_FormModal[ExportNotesResult | None]):
    """Modal to export bookmarks, notes, and AI Q&A to Markdown."""

    DEFAULT_CSS = """
    ExportNotesScreen #export-path {
        margin: 0 0 1 0;
    }
    """

    _confirm_button_id = "export-confirm"
    _cancel_button_id = "export-cancel"

    def __init__(
        self,
        default_path: str,
        bookmarks_count: int,
        pinned_qa_count: int,
        total_qa_count: int,
    ) -> None:
        super().__init__()
        self._default_path = default_path
        self._bookmarks_count = bookmarks_count
        self._pinned_qa_count = pinned_qa_count
        self._total_qa_count = total_qa_count

    def compose(self) -> ComposeResult:
        with Vertical(id="export-container", classes="modal-container"):
            yield Label(
                "Export Notes & Q&A (Markdown)",
                id="export-title",
                classes="modal-title",
            )
            yield Label(
                f"Bookmarks/notes: {self._bookmarks_count}  |  "
                f"Pinned Q&A: {self._pinned_qa_count}/{self._total_qa_count}",
                id="export-summary",
                classes="modal-muted",
            )
            yield Label("Output path (Obsidian / Logseq compatible):")
            yield TextInput(
                value=self._default_path,
                id="export-path",
                compact=True,
            )
            yield Checkbox(
                "Include bookmarks and reading notes",
                value=True,
                id="export-bookmarks",
                compact=True,
            )
            yield Checkbox(
                "Export pinned AI Q&A only (uncheck for all Q&A)",
                value=self._pinned_qa_count > 0,
                id="export-pinned-only",
                compact=True,
            )
            with Horizontal(id="export-actions", classes="modal-actions"):
                yield Button(
                    "Export",
                    variant="primary",
                    id="export-confirm",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button("Cancel", id="export-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#export-path")

    def _submit(self) -> None:
        output_path = self.query_one("#export-path", TextInput).value.strip()
        if not output_path:
            self.notify("Output path cannot be empty.", severity="error")
            return
        include_bookmarks = self.query_one("#export-bookmarks", Checkbox).value
        only_pinned_qa = self.query_one("#export-pinned-only", Checkbox).value
        self.dismiss(
            ExportNotesResult(
                output_path=output_path,
                include_bookmarks=include_bookmarks,
                only_pinned_qa=only_pinned_qa,
            )
        )


class GoToPageScreen(_BaseModal[int | None]):
    """Simple modal to enter a page number."""

    DEFAULT_CSS = """
    GoToPageScreen #goto-container {
        width: 40;
    }
    """

    def __init__(self, total_pages: int) -> None:
        super().__init__()
        self._total = total_pages

    def compose(self) -> ComposeResult:
        with Vertical(id="goto-container", classes="modal-container"):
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


class RenameSessionScreen(_BaseModal[str | None]):
    """Modal to rename the current chat session."""

    DEFAULT_CSS = """
    RenameSessionScreen #rename-container {
        width: 60;
    }
    """

    def __init__(self, current_title: str) -> None:
        super().__init__()
        self._current_title = current_title

    def compose(self) -> ComposeResult:
        with Vertical(id="rename-container", classes="modal-container"):
            yield Label("Rename session:")
            yield TextInput(value=self._current_title, id="rename-input")

    def on_mount(self) -> None:
        self._focus_end("#rename-input")

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        title = event.value.strip()
        self.dismiss(title or None)


class ConfirmDeleteScreen(_BaseModal[bool]):
    """Modal to confirm deleting the current chat session."""

    DEFAULT_CSS = """
    ConfirmDeleteScreen #delete-container {
        width: 60;
        border: thick $error;
    }
    """

    BINDINGS = [
        ("y", "confirm", "Delete"),
        ("n", "cancel", "Cancel"),
    ]

    def __init__(self, title: str) -> None:
        super().__init__()
        self._title = title

    def compose(self) -> ComposeResult:
        with Vertical(id="delete-container", classes="modal-container"):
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


class ModelConfigScreen(_FormModal[ModelConfigResult | None]):
    """Modal for first-run AI setup and runtime model switching."""

    DEFAULT_CSS = """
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
    """

    _confirm_button_id = "cfg-apply"
    _cancel_button_id = "cfg-cancel"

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
        rows = (
            ("Provider:", self._current.provider, providers_hint, False, "cfg-provider"),
            (
                "Model:",
                self._current.model,
                "e.g. gpt-4o-mini, claude-3-haiku-20240307, llama3",
                False,
                "cfg-model",
            ),
            ("API Key:", self._current.api_key, key_placeholder, True, "cfg-api-key"),
            (
                "API Base:",
                self._current.api_base,
                "Optional custom endpoint URL",
                False,
                "cfg-api-base",
            ),
        )

        with Vertical(id="model-cfg-container", classes="modal-container"):
            yield Label(title, id="cfg-title", classes="modal-title")
            if self._is_first_run:
                yield Label(
                    "No aura.toml or API key env var detected "
                    "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY). "
                    "Configure a provider or choose ollama for local models.",
                    id="cfg-hint",
                    classes="modal-muted",
                )
            with VerticalScroll(id="cfg-fields"):
                for label_text, value, placeholder, password, input_id in rows:
                    with Horizontal(classes="cfg-row"):
                        yield Label(label_text, classes="cfg-label")
                        yield TextInput(
                            value=value,
                            placeholder=placeholder,
                            password=password,
                            id=input_id,
                            classes="cfg-input",
                            compact=True,
                        )
            yield Checkbox(
                _escape_markup(f"Save to {get_config_file()}"),
                value=self._is_first_run,
                id="cfg-save",
                compact=True,
            )
            with Horizontal(id="cfg-actions", classes="modal-actions"):
                yield Button(
                    "Apply",
                    variant="primary",
                    id="cfg-apply",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button("Cancel", id="cfg-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#cfg-provider" if self._is_first_run else "#cfg-model")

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
