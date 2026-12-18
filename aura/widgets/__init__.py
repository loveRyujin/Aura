"""Aura TUI widgets (lazily exported to avoid eager heavy imports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aura.widgets.ai_sidebar import AISidebar
    from aura.widgets.file_dialog import FileDialog
    from aura.widgets.modals import (
        BookmarksScreen,
        ConfirmDeleteScreen,
        EditBookmarkScreen,
        ExportNotesScreen,
        GoToPageScreen,
        ModelConfigScreen,
        RenameSessionScreen,
    )
    from aura.widgets.pdf_viewer import PDFViewer
    from aura.widgets.search_dialog import SearchDialog
    from aura.widgets.toc_panel import TOCPanel

_EXPORTS: dict[str, tuple[str, str]] = {
    "AISidebar": ("aura.widgets.ai_sidebar", "AISidebar"),
    "BookmarksScreen": ("aura.widgets.modals", "BookmarksScreen"),
    "ConfirmDeleteScreen": ("aura.widgets.modals", "ConfirmDeleteScreen"),
    "EditBookmarkScreen": ("aura.widgets.modals", "EditBookmarkScreen"),
    "ExportNotesScreen": ("aura.widgets.modals", "ExportNotesScreen"),
    "FileDialog": ("aura.widgets.file_dialog", "FileDialog"),
    "GoToPageScreen": ("aura.widgets.modals", "GoToPageScreen"),
    "ModelConfigScreen": ("aura.widgets.modals", "ModelConfigScreen"),
    "PDFViewer": ("aura.widgets.pdf_viewer", "PDFViewer"),
    "RenameSessionScreen": ("aura.widgets.modals", "RenameSessionScreen"),
    "SearchDialog": ("aura.widgets.search_dialog", "SearchDialog"),
    "TOCPanel": ("aura.widgets.toc_panel", "TOCPanel"),
}

__all__ = [
    "AISidebar",
    "BookmarksScreen",
    "ConfirmDeleteScreen",
    "EditBookmarkScreen",
    "ExportNotesScreen",
    "FileDialog",
    "GoToPageScreen",
    "ModelConfigScreen",
    "PDFViewer",
    "RenameSessionScreen",
    "SearchDialog",
    "TOCPanel",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
