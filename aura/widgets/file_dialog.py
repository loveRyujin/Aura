"""File browser dialog for selecting PDF files."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, DirectoryTree, Input, Label, ListItem, ListView

from aura.i18n import t
from aura.markup import escape_markup as _escape_markup
from aura.pdf_engine import is_supported_document
from aura.recent_files import RecentFile


class FilteredDirectoryTree(DirectoryTree):
    """DirectoryTree that only shows supported documents and directories."""

    show_hidden: bool = False

    BINDINGS = [
        Binding("backspace", "parent_directory", "Parent Directory", show=False),
    ]

    def __init__(
        self,
        path: str | Path,
        *,
        show_hidden: bool = False,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        self.show_hidden = show_hidden
        super().__init__(path, name=name, id=id, classes=classes, disabled=disabled)
        self.refresh_language()

    def refresh_language(self) -> None:
        for key, bindings in list(self._bindings.key_to_bindings.items()):
            self._bindings.key_to_bindings[key] = [
                dataclasses.replace(b, description=t("binding.parent_directory"))
                if b.action == "parent_directory"
                else b
                for b in bindings
            ]

    def filter_paths(self, paths: Iterable[Path]) -> list[Path]:
        reveal_hidden = getattr(self, "show_hidden", False)
        visible: list[Path] = []
        for path in paths:
            if not reveal_hidden and path.name.startswith("."):
                continue
            try:
                if path.is_dir() or is_supported_document(path):
                    visible.append(path)
            except OSError:
                continue
        return visible

    def action_parent_directory(self) -> None:
        dialog = next((a for a in self.ancestors if isinstance(a, FileDialog)), None)
        if dialog is not None:
            dialog.action_go_up()


# Internal alias referenced by P1 specs/tests.
_PDFDirectoryTree = FilteredDirectoryTree


class RecentFileItem(ListItem):
    """A single recent PDF entry."""

    def __init__(self, entry: RecentFile) -> None:
        super().__init__()
        self.entry = entry

    def compose(self) -> ComposeResult:
        page = self.entry.current_page + 1 if self.entry.current_page >= 0 else 1
        yield Label(f"[b]{_escape_markup(self.entry.title)}[/b]  [dim]p.{page}[/]")
        yield Label(f"[dim]{_escape_markup(self.entry.path)}[/]")


class FileDialog(ModalScreen[Path | None]):
    """Modal file picker that filters for supported document files."""

    DEFAULT_CSS = """
    FileDialog {
        align: center middle;
    }

    FileDialog #dialog-container {
        width: 74%;
        height: 82%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }

    FileDialog #dialog-title {
        text-style: bold;
        padding: 0 0 0 0;
        color: $accent;
    }

    FileDialog #dialog-hint {
        color: $text-muted;
        padding: 0 0 1 0;
    }

    FileDialog #file-nav-bar {
        height: auto;
        align-vertical: middle;
        margin-bottom: 1;
    }

    FileDialog #file-up-btn,
    FileDialog #file-home-btn {
        margin-right: 1;
        min-width: 6;
    }

    FileDialog #file-path-input {
        width: 1fr;
        margin-right: 1;
    }

    FileDialog #file-show-hidden {
        width: auto;
    }

    FileDialog #recent-title {
        padding: 0;
        color: $accent;
    }

    FileDialog #recent-list {
        height: auto;
        max-height: 7;
        margin-bottom: 1;
    }

    FileDialog DirectoryTree {
        height: 1fr;
    }
    """

    _BINDING_KEYS = {
        "cancel": "binding.cancel",
        "toggle_hidden": "binding.hidden",
    }

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+h", "toggle_hidden", "Hidden"),
    ]

    def __init__(
        self,
        start_dir: Path | None = None,
        recent_files: list[RecentFile] | None = None,
        *,
        show_hidden: bool = False,
    ) -> None:
        super().__init__()
        self._start_dir = start_dir or Path.home()
        initial = self._start_dir.expanduser()
        if initial.is_file():
            initial = initial.parent
        if not initial.is_dir():
            initial = Path.home()
        self._current_dir = initial.resolve()
        self._recent_files = recent_files or []
        self._show_hidden = show_hidden
        self._sync_binding_labels()

    def _sync_binding_labels(self) -> None:
        for key, bindings in list(self._bindings.key_to_bindings.items()):
            self._bindings.key_to_bindings[key] = [
                dataclasses.replace(b, description=t(self._BINDING_KEYS[b.action]))
                if b.action in self._BINDING_KEYS
                else b
                for b in bindings
            ]

    @property
    def current_dir(self) -> Path:
        return self._current_dir

    @property
    def show_hidden(self) -> bool:
        return self._show_hidden

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog-container"):
            yield Label(t("file_dialog.title"), id="dialog-title")
            yield Label(
                t("file_dialog.hint"),
                id="dialog-hint",
            )
            with Horizontal(id="file-nav-bar"):
                yield Button(t("file_dialog.up_btn"), id="file-up-btn", compact=True)
                yield Button(t("file_dialog.home_btn"), id="file-home-btn", compact=True)
                yield Input(
                    value=str(self._current_dir),
                    placeholder=t("file_dialog.path_placeholder"),
                    id="file-path-input",
                    compact=True,
                )
                yield Checkbox(
                    t("file_dialog.show_hidden"),
                    value=self._show_hidden,
                    id="file-show-hidden",
                    compact=True,
                )
            if self._recent_files:
                yield Label(t("file_dialog.recent_title"), id="recent-title")
                with ListView(id="recent-list"):
                    for entry in self._recent_files:
                        yield RecentFileItem(entry)
            yield FilteredDirectoryTree(
                self._current_dir,
                show_hidden=self._show_hidden,
                id="file-tree",
            )

    def refresh_language(self) -> None:
        """Refresh all FileDialog labels, buttons, placeholders, and bindings in-place."""
        self._sync_binding_labels()
        if not self.is_mounted:
            return
        with suppress(NoMatches):
            self.query_one("#dialog-title", Label).update(t("file_dialog.title"))
        with suppress(NoMatches):
            self.query_one("#dialog-hint", Label).update(t("file_dialog.hint"))
        with suppress(NoMatches):
            self.query_one("#file-up-btn", Button).label = t("file_dialog.up_btn")
        with suppress(NoMatches):
            self.query_one("#file-home-btn", Button).label = t("file_dialog.home_btn")
        with suppress(NoMatches):
            self.query_one("#file-path-input", Input).placeholder = t(
                "file_dialog.path_placeholder"
            )
        with suppress(NoMatches):
            self.query_one("#file-show-hidden", Checkbox).label = t("file_dialog.show_hidden")
        with suppress(NoMatches):
            self.query_one("#recent-title", Label).update(t("file_dialog.recent_title"))
        with suppress(NoMatches):
            self.query_one(FilteredDirectoryTree).refresh_language()
        self.refresh_bindings()

    def on_mount(self) -> None:
        self.query_one(FilteredDirectoryTree).focus()

    def _set_directory(self, target: Path) -> None:
        resolved = target.expanduser().resolve()
        if not resolved.is_dir():
            self.notify(
                t("file_dialog.dir_not_found", path=_escape_markup(str(target))),
                severity="error",
            )
            return
        self._current_dir = resolved
        tree = self.query_one(FilteredDirectoryTree)
        tree.path = resolved
        self.query_one("#file-path-input", Input).value = str(resolved)

    def action_go_up(self) -> None:
        parent = self._current_dir.parent
        if parent != self._current_dir:
            self._set_directory(parent)

    def action_go_home(self) -> None:
        self._set_directory(Path.home())

    def action_toggle_hidden(self) -> None:
        checkbox = self.query_one("#file-show-hidden", Checkbox)
        checkbox.value = not checkbox.value

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "file-up-btn":
            self.action_go_up()
            self.query_one(FilteredDirectoryTree).focus()
        elif event.button.id == "file-home-btn":
            self.action_go_home()
            self.query_one(FilteredDirectoryTree).focus()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "file-show-hidden":
            self._show_hidden = event.value
            tree = self.query_one(FilteredDirectoryTree)
            tree.show_hidden = event.value
            tree.reload()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "file-path-input":
            return
        event.stop()
        raw = event.value.strip()
        if not raw:
            return
        expanded = Path(raw).expanduser()
        candidate = expanded if expanded.is_absolute() else (self._current_dir / expanded)
        try:
            resolved = candidate.resolve()
        except OSError:
            self.notify(
                t("file_dialog.invalid_path", path=_escape_markup(raw)),
                severity="error",
            )
            return

        if resolved.is_dir():
            self._set_directory(resolved)
            self.query_one(FilteredDirectoryTree).focus()
            return
        if resolved.is_file():
            if is_supported_document(resolved):
                self.dismiss(resolved)
            else:
                self.notify(
                    t("file_dialog.unsupported_format", name=_escape_markup(resolved.name)),
                    severity="error",
                )
            return
        self.notify(
            t("file_dialog.path_not_found", path=_escape_markup(raw)),
            severity="error",
        )

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, RecentFileItem):
            self.dismiss(Path(item.entry.path))

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        path = Path(str(event.path))
        if is_supported_document(path):
            self.dismiss(path)

    def action_cancel(self) -> None:
        self.dismiss(None)
