"""Textual Ctrl+P Command Palette provider for Aura reader actions, chapters, bookmarks & AI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from textual.command import DiscoveryHit, Hit, Hits, Provider

if TYPE_CHECKING:
    from aura.app import AuraApp


@dataclass(frozen=True)
class _PaletteEntry:
    title: str
    help_text: str
    callback: Callable[[], Any]


_QUICK_SLASH_SPECS: tuple[tuple[str, str], ...] = (
    ("/summary", "Summarize current page or section with AI"),
    ("/keypoints", "Extract key bullet points from current page with AI"),
    ("/translate", "Translate current page content with AI"),
    ("/quiz", "Generate study quiz questions & answers with AI"),
    ("/vision", "Analyze rendered page image (formulas, diagrams, scans) with AI"),
)


class AuraCommandProvider(Provider):
    """Command palette provider exposing reader actions, TOC jumps, bookmarks, and AI commands."""

    def _aura_app(self) -> AuraApp | None:
        app = self.app
        if hasattr(app, "action_open_file") and hasattr(app, "_bookmarks"):
            return app  # type: ignore[return-value]
        return None

    def _collect_entries(self) -> list[_PaletteEntry]:
        app = self._aura_app()
        if app is None:
            return []

        entries: list[_PaletteEntry] = [
            _PaletteEntry(
                "Open file",
                "Open a PDF, EPUB, MOBI, XPS, or CBZ document (o)",
                app.action_open_file,
            ),
            _PaletteEntry(
                "Toggle TOC panel",
                "Show or hide the Table of Contents sidebar (t)",
                app.action_toggle_toc,
            ),
            _PaletteEntry(
                "Toggle AI sidebar",
                "Show or hide the AI reading assistant sidebar (a)",
                app.action_toggle_ai,
            ),
            _PaletteEntry(
                "Toggle view mode (text / image)",
                "Switch between Markdown text and rendered page image modes (v)",
                app.action_toggle_view,
            ),
            _PaletteEntry(
                "Toggle two-page spread layout",
                "Switch between single-page and two-page spread view (d)",
                app.action_toggle_layout,
            ),
            _PaletteEntry(
                "Toggle spread cover page",
                "Toggle solo cover page pairing in two-page spread mode (D)",
                app.action_toggle_cover_page,
            ),
            _PaletteEntry(
                "Toggle scroll mode (paginated / continuous)",
                "Switch between paginated and continuous scrolling (c)",
                app.action_toggle_scroll,
            ),
            _PaletteEntry(
                "Cycle fit mode / text width",
                "Cycle Fit-Page / Fit-Width / Fit-Height in image mode or comfort/full width (f)",
                app.action_toggle_fit_mode,
            ),
            _PaletteEntry(
                "Cycle image recolor (none / dark / sepia)",
                "Cycle dark-mode or sepia page image recoloring filter (i)",
                app.action_cycle_image_recolor,
            ),
            _PaletteEntry(
                "Search in document",
                "Open full-text search dialog with case & regex options (/)",
                app.action_search,
            ),
            _PaletteEntry(
                "Go to page",
                "Jump directly to a page number (g)",
                app.action_go_to_page,
            ),
            _PaletteEntry(
                "Copy selected text",
                "Yank active screen selection to clipboard (y)",
                app.action_yank_selection,
            ),
            _PaletteEntry(
                "Toggle bookmark on current page",
                "Add or remove a bookmark on the current page (m)",
                app.action_toggle_bookmark,
            ),
            _PaletteEntry(
                "Edit bookmark & reading note",
                "Edit bookmark title, reading note, and excerpt on current page (M)",
                app.action_edit_bookmark,
            ),
            _PaletteEntry(
                "Show bookmarks",
                "Browse, edit, delete, or export saved bookmarks (B)",
                app.action_show_bookmarks,
            ),
            _PaletteEntry(
                "Export notes to Markdown",
                "Export bookmarks, excerpts, notes, and pinned Q&A to Markdown (E)",
                app.action_export_notes,
            ),
            _PaletteEntry(
                "Switch AI model",
                "Configure or switch AI provider and model (Ctrl+T / /model)",
                app.action_switch_ai_model,
            ),
            _PaletteEntry(
                "Keybindings help",
                "Open categorized keybindings & slash-command cheat sheet (?)",
                app.action_show_help,
            ),
        ]

        for slash_cmd, desc in _QUICK_SLASH_SPECS:
            entries.append(
                _PaletteEntry(
                    f"AI {slash_cmd} — {desc}",
                    f"Open AI sidebar and run {slash_cmd} on current document",
                    partial(app.run_quick_slash_command, slash_cmd),
                )
            )

        entries.extend(self._collect_bookmark_entries(app))
        entries.extend(self._collect_chapter_entries(app))
        return entries

    def _collect_chapter_entries(self, app: AuraApp) -> list[_PaletteEntry]:
        entries: list[_PaletteEntry] = []
        toc_entries = app.get_palette_toc_entries()
        for entry in toc_entries:
            if entry.page < 0:
                continue
            title = entry.title.strip()
            if not title:
                continue
            label = f"Chapter: {title} (p.{entry.page + 1})"
            entries.append(
                _PaletteEntry(
                    label,
                    f"Jump to TOC section on page {entry.page + 1}",
                    partial(app.jump_to_document_page, entry.page),
                )
            )
        return entries

    def _collect_bookmark_entries(self, app: AuraApp) -> list[_PaletteEntry]:
        entries: list[_PaletteEntry] = []
        for bm in app.get_palette_bookmarks():
            bm_title = (bm.title or "").strip() or "Untitled"
            label = f"Bookmark: p.{bm.page + 1} — {bm_title}"
            detail = (bm.note or bm.excerpt or f"Jump to bookmarked page {bm.page + 1}").strip()
            detail_one_line = " ".join(detail.split())[:80]
            entries.append(
                _PaletteEntry(
                    label,
                    detail_one_line,
                    partial(app.jump_to_document_page, bm.page),
                )
            )
        return entries

    async def discover(self) -> Hits:
        for item in self._collect_entries():
            yield DiscoveryHit(
                display=item.title,
                command=item.callback,
                text=item.title,
                help=item.help_text,
            )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for item in self._collect_entries():
            score = matcher.match(item.title)
            if score <= 0 and item.help_text:
                help_score = matcher.match(f"{item.title} {item.help_text}")
                if help_score > 0:
                    score = help_score * 0.75
            if score > 0:
                yield Hit(
                    score=score,
                    match_display=matcher.highlight(item.title),
                    command=item.callback,
                    text=item.title,
                    help=item.help_text,
                )
