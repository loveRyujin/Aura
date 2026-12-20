"""Modal screens for bookmarks, navigation, and session management."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, TypeVar, cast

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Label, ListItem, ListView, TextArea
from textual.widgets import Input as TextInput

from aura.bookmarks import Bookmark
from aura.config import ENV_API_KEY_MAP, PROVIDER_DEFAULTS, AIConfig
from aura.i18n import t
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

    _BINDING_KEYS: ClassVar[dict[str, str]] = {
        "cancel": "binding.cancel",
        "edit_selected": "binding.edit",
        "delete_selected": "binding.delete",
        "export_notes": "binding.export",
        "save": "binding.save",
        "confirm": "binding.delete",
    }

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self) -> None:
        super().__init__()
        self._sync_binding_labels()

    def _sync_binding_labels(self) -> None:
        for key, bindings in list(self._bindings.key_to_bindings.items()):
            self._bindings.key_to_bindings[key] = [
                dataclasses.replace(b, description=t(self._BINDING_KEYS[b.action]))
                if b.action in self._BINDING_KEYS
                else b
                for b in bindings
            ]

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

    def _handle_input_submitted(self, event: TextInput.Submitted) -> None:
        self._submit()

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        event.stop()
        self._handle_input_submitted(event)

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
            note_tag = _escape_markup(t("modal.bookmarks.note_tag"))
            yield Label(
                f"[b]p.{self.bookmark.page + 1}[/b]  {title}  "
                f"[dim]\\[{note_tag}] {_escape_markup(preview)}[/]"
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
                t("modal.bookmarks.title"),
                id="bookmarks-title",
                classes="modal-title",
            )
            if self._bookmarks:
                with ListView(id="bookmarks-list"):
                    for item in self._bookmarks:
                        yield BookmarkItem(item)
            else:
                yield Label(t("modal.bookmarks.empty"))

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


class BookmarkParagraphItem(ListItem):
    """A selectable page paragraph inside EditBookmarkScreen."""

    def __init__(self, paragraph: str, *, selected: bool = False) -> None:
        super().__init__()
        self.paragraph = paragraph
        self._selected = selected

    @property
    def is_selected(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.refresh()

    def render(self) -> Text:
        preview = " ".join(self.paragraph.split())
        line = Text(no_wrap=True, overflow="ellipsis")
        marker = "[x] " if self._selected else "[ ] "
        line.append(marker, style="bold" if self._selected else "dim")
        line.append(preview, style="bold" if self._selected else "")
        return line


class _BookmarkParagraphList(ListView):
    """Keyboard-navigable paragraph list supporting both Enter and Space toggling."""

    BINDINGS = [
        Binding("space", "select_cursor", "Toggle Paragraph", show=False),
    ]

    def __init__(self, *children: ListItem, **kwargs: object) -> None:
        super().__init__(*children, **kwargs)  # type: ignore[arg-type]
        for key, bindings in list(self._bindings.key_to_bindings.items()):
            self._bindings.key_to_bindings[key] = [
                dataclasses.replace(
                    b,
                    description=t("modal.edit_bookmark.toggle_paragraph"),
                )
                if b.action == "select_cursor"
                else b
                for b in bindings
            ]


class EditBookmarkScreen(_FormModal[BookmarkEditResult | None]):
    """Modal to edit a bookmark title, reading note, and optional excerpt."""

    DEFAULT_CSS = """
    EditBookmarkScreen #bookmark-edit-container {
        height: 92%;
        max-height: 30;
    }

    EditBookmarkScreen #bookmark-edit-container.-no-paragraphs {
        max-height: 23;
    }

    EditBookmarkScreen #bookmark-fields {
        height: 1fr;
    }

    EditBookmarkScreen #bookmark-title-input {
        margin: 0 0 1 0;
    }

    EditBookmarkScreen #bookmark-note-input {
        height: 4;
        margin: 0 0 1 0;
        border: tall $primary-darken-1;
    }

    EditBookmarkScreen #bookmark-paragraphs-label {
        padding: 0;
    }

    EditBookmarkScreen #bookmark-paragraph-list {
        height: auto;
        max-height: 5;
        margin: 0 0 1 0;
        border: tall $primary-darken-1;
    }

    EditBookmarkScreen #bookmark-paragraph-list > BookmarkParagraphItem {
        height: 1;
    }

    EditBookmarkScreen #bookmark-excerpt-input {
        height: 4;
        margin: 0;
        border: tall $primary-darken-1;
    }
    """

    BINDINGS = [Binding("ctrl+s", "save", "Save", priority=True)]

    _confirm_button_id = "bookmark-save"
    _cancel_button_id = "bookmark-cancel"

    def __init__(
        self,
        current_title: str = "",
        note: str = "",
        excerpt: str = "",
        paragraphs: Sequence[str] = (),
        *,
        title: str | None = None,
    ) -> None:
        super().__init__()
        self._title = title if title is not None else current_title
        self._note = note
        self._excerpt = excerpt
        self._paragraphs = [p.strip() for p in paragraphs if p and p.strip()]

    @staticmethod
    def _split_excerpt_blocks(text: str) -> list[str]:
        stripped = text.strip()
        if not stripped:
            return []
        return [block.strip() for block in stripped.split("\n\n") if block.strip()]

    def compose(self) -> ComposeResult:
        selected_blocks = set(self._split_excerpt_blocks(self._excerpt))
        container_classes = (
            "modal-container" if self._paragraphs else "modal-container -no-paragraphs"
        )
        with Vertical(id="bookmark-edit-container", classes=container_classes):
            yield Label(
                t("modal.edit_bookmark.heading"),
                id="bookmark-edit-heading",
                classes="modal-title",
            )
            with VerticalScroll(id="bookmark-fields"):
                yield Label(t("modal.edit_bookmark.title_label"))
                yield TextInput(
                    value=self._title,
                    id="bookmark-title-input",
                    compact=True,
                )
                yield Label(t("modal.edit_bookmark.note_label"))
                yield TextArea(
                    self._note,
                    soft_wrap=True,
                    show_line_numbers=False,
                    placeholder=t("modal.edit_bookmark.note_placeholder"),
                    id="bookmark-note-input",
                )
                if self._paragraphs:
                    yield Label(
                        t("modal.edit_bookmark.paragraphs_label"),
                        id="bookmark-paragraphs-label",
                        classes="modal-muted",
                    )
                    with _BookmarkParagraphList(id="bookmark-paragraph-list"):
                        for para in self._paragraphs:
                            yield BookmarkParagraphItem(
                                para,
                                selected=para in selected_blocks,
                            )
                yield Label(t("modal.edit_bookmark.excerpt_label"))
                yield TextArea(
                    self._excerpt,
                    soft_wrap=True,
                    show_line_numbers=False,
                    placeholder=t("modal.edit_bookmark.excerpt_placeholder"),
                    id="bookmark-excerpt-input",
                )
            with Horizontal(id="bookmark-actions", classes="modal-actions"):
                yield Button(
                    t("modal.save"),
                    variant="primary",
                    id="bookmark-save",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button(t("modal.cancel"), id="bookmark-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#bookmark-title-input")

    def _handle_input_submitted(self, event: TextInput.Submitted) -> None:
        """Move focus from title to note instead of prematurely closing the modal."""
        if event.input.id == "bookmark-title-input":
            self.query_one("#bookmark-note-input", TextArea).focus()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "bookmark-paragraph-list" and isinstance(
            event.item, BookmarkParagraphItem
        ):
            event.stop()
            self._toggle_paragraph(event.item.paragraph)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "bookmark-excerpt-input" and self._paragraphs:
            self._sync_paragraph_markers(event.text_area.text)

    def _toggle_paragraph(self, paragraph: str) -> None:
        target = paragraph.strip()
        if not target:
            return
        excerpt_area = self.query_one("#bookmark-excerpt-input", TextArea)
        blocks = self._split_excerpt_blocks(excerpt_area.text)
        if target in blocks:
            new_blocks = [b for b in blocks if b != target]
        else:
            new_blocks = [*blocks, target]
        new_text = "\n\n".join(new_blocks)
        excerpt_area.load_text(new_text)
        self._sync_paragraph_markers(new_text)

    def _sync_paragraph_markers(self, excerpt_text: str) -> None:
        selected = set(self._split_excerpt_blocks(excerpt_text))
        for item in self.query(BookmarkParagraphItem):
            item.set_selected(item.paragraph in selected)

    def _submit(self) -> None:
        title = self.query_one("#bookmark-title-input", TextInput).value.strip()
        note = self.query_one("#bookmark-note-input", TextArea).text.strip()
        excerpt = self.query_one("#bookmark-excerpt-input", TextArea).text.strip()
        if not title:
            self.notify(t("modal.edit_bookmark.title_empty_error"), severity="error")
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
                t("modal.export.title"),
                id="export-title",
                classes="modal-title",
            )
            yield Label(
                t(
                    "modal.export.summary",
                    bookmarks_count=self._bookmarks_count,
                    pinned_qa_count=self._pinned_qa_count,
                    total_qa_count=self._total_qa_count,
                ),
                id="export-summary",
                classes="modal-muted",
            )
            yield Label(t("modal.export.path_label"))
            yield TextInput(
                value=self._default_path,
                id="export-path",
                compact=True,
            )
            yield Checkbox(
                t("modal.export.include_bookmarks"),
                value=True,
                id="export-bookmarks",
                compact=True,
            )
            yield Checkbox(
                t("modal.export.only_pinned_qa"),
                value=self._pinned_qa_count > 0,
                id="export-pinned-only",
                compact=True,
            )
            with Horizontal(id="export-actions", classes="modal-actions"):
                yield Button(
                    t("modal.export"),
                    variant="primary",
                    id="export-confirm",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button(t("modal.cancel"), id="export-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#export-path")

    def _submit(self) -> None:
        output_path = self.query_one("#export-path", TextInput).value.strip()
        if not output_path:
            self.notify(t("modal.export.path_empty_error"), severity="error")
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
            yield Label(t("modal.goto.label", total=self._total))
            yield TextInput(placeholder=t("modal.goto.placeholder"), id="goto-input")

    def on_mount(self) -> None:
        self.query_one("#goto-input", TextInput).focus()

    def on_input_submitted(self, event: TextInput.Submitted) -> None:
        try:
            page = int(event.value)
            if 1 <= page <= self._total:
                self.dismiss(page - 1)
            else:
                self.notify(t("modal.goto.range_error", total=self._total), severity="error")
        except ValueError:
            self.notify(t("modal.goto.invalid_number"), severity="error")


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
            yield Label(t("modal.rename_session.label"))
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
            yield Label(t("modal.delete_session.prompt", title=_escape_markup(self._title)))
            yield Label(t("modal.delete_session.hint"))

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

    def __init__(
        self,
        current: AIConfig,
        *,
        is_first_run: bool = False,
        save_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._current = current
        self._is_first_run = is_first_run
        self._save_path = save_path
        self._active_provider = current.provider.strip().lower()
        self._last_auto_model = current.model.strip()
        self._last_auto_api_base = current.api_base.strip()
        self._known_default_models = {
            d["model"] for d in PROVIDER_DEFAULTS.values() if d.get("model")
        }
        self._known_default_api_bases = {
            d["api_base"] for d in PROVIDER_DEFAULTS.values() if d.get("api_base")
        }

    @staticmethod
    def _model_placeholder_for(provider: str) -> str:
        default_model = PROVIDER_DEFAULTS.get(provider, {}).get("model", "")
        if default_model:
            return t("modal.model.default_placeholder", value=default_model)
        return t("modal.model.model_examples")

    @staticmethod
    def _api_key_placeholder_for(provider: str) -> str:
        if provider == "ollama":
            return t("modal.model.key_ollama")
        env_var = ENV_API_KEY_MAP.get(provider, "")
        if env_var and os.environ.get(env_var, "").strip():
            return t("modal.model.key_from_env", env_var=env_var)
        if env_var:
            return t("modal.model.key_enter_or_env", env_var=env_var)
        return t("modal.model.key_optional")

    @staticmethod
    def _api_base_placeholder_for(provider: str) -> str:
        default_base = PROVIDER_DEFAULTS.get(provider, {}).get("api_base", "")
        if default_base:
            return t("modal.model.default_placeholder", value=default_base)
        return t("modal.model.base_optional")

    def _update_placeholders(self, provider: str) -> None:
        self.query_one("#cfg-model", TextInput).placeholder = self._model_placeholder_for(provider)
        self.query_one("#cfg-api-key", TextInput).placeholder = self._api_key_placeholder_for(
            provider
        )
        self.query_one("#cfg-api-base", TextInput).placeholder = self._api_base_placeholder_for(
            provider
        )

    def compose(self) -> ComposeResult:
        title = (
            t("modal.model.title_wizard")
            if self._is_first_run
            else t("modal.model.title_switch")
        )
        provider_norm = self._active_provider
        providers_hint = ", ".join(PROVIDER_DEFAULTS.keys())
        rows = (
            (
                t("modal.model.provider_label"),
                self._current.provider,
                providers_hint,
                False,
                "cfg-provider",
            ),
            (
                t("modal.model.model_label"),
                self._current.model,
                self._model_placeholder_for(provider_norm),
                False,
                "cfg-model",
            ),
            (
                t("modal.model.api_key_label"),
                self._current.api_key,
                self._api_key_placeholder_for(provider_norm),
                True,
                "cfg-api-key",
            ),
            (
                t("modal.model.api_base_label"),
                self._current.api_base,
                self._api_base_placeholder_for(provider_norm),
                False,
                "cfg-api-base",
            ),
        )
        target_save_path = self._save_path if self._save_path is not None else get_config_file()

        with Vertical(id="model-cfg-container", classes="modal-container"):
            yield Label(title, id="cfg-title", classes="modal-title")
            if self._is_first_run:
                yield Label(
                    t("modal.model.first_run_hint"),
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
                _escape_markup(t("modal.model.save_to_path", path=target_save_path)),
                value=self._is_first_run,
                id="cfg-save",
                compact=True,
            )
            with Horizontal(id="cfg-actions", classes="modal-actions"):
                yield Button(
                    t("modal.apply"),
                    variant="primary",
                    id="cfg-apply",
                    classes="modal-primary",
                    compact=True,
                )
                yield Button(t("modal.cancel"), id="cfg-cancel", compact=True)

    def on_mount(self) -> None:
        self._focus_end("#cfg-provider" if self._is_first_run else "#cfg-model")

    def on_input_changed(self, event: TextInput.Changed) -> None:
        if event.input.id != "cfg-provider":
            return
        new_provider = event.value.strip().lower()
        self._update_placeholders(new_provider)
        if new_provider not in PROVIDER_DEFAULTS or new_provider == self._active_provider:
            return

        defaults = PROVIDER_DEFAULTS[new_provider]
        default_model = defaults.get("model", "")
        model_input = self.query_one("#cfg-model", TextInput)
        cur_model = model_input.value.strip()
        if default_model and (
            not cur_model
            or cur_model == self._last_auto_model
            or cur_model in self._known_default_models
        ):
            model_input.value = default_model
            self._last_auto_model = default_model

        base_input = self.query_one("#cfg-api-base", TextInput)
        cur_base = base_input.value.strip()
        if (
            cur_base
            and cur_base == self._last_auto_api_base
            and cur_base in self._known_default_api_bases
        ):
            base_input.value = ""
            self._last_auto_api_base = ""

        self._active_provider = new_provider

    def _submit(self) -> None:
        provider = self.query_one("#cfg-provider", TextInput).value.strip().lower()
        model = self.query_one("#cfg-model", TextInput).value.strip()
        api_key = self.query_one("#cfg-api-key", TextInput).value.strip()
        api_base = self.query_one("#cfg-api-base", TextInput).value.strip()
        save_to_file = self.query_one("#cfg-save", Checkbox).value

        if not provider:
            self.notify(t("modal.model.provider_empty_error"), severity="error")
            return

        provider_default_model = PROVIDER_DEFAULTS.get(provider, {}).get("model", "")
        other_default_models = {
            d["model"]
            for p, d in PROVIDER_DEFAULTS.items()
            if p != provider and d.get("model")
        }
        if not model:
            model = provider_default_model
        elif provider_default_model and (
            model in other_default_models
            or (provider != self._active_provider and model == self._last_auto_model)
        ):
            model = provider_default_model

        if not model:
            self.notify(t("modal.model.model_empty_error"), severity="error")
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
