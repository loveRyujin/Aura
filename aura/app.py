"""Aura TUI application."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import sys
import threading
from collections.abc import Callable, Coroutine, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any, cast

from rich.cells import cell_len
from rich.color import Color
from rich.segment import Segment, Segments
from rich.style import Style
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.events import Resize
from textual.scrollbar import ScrollBar, ScrollBarRender
from textual.theme import Theme
from textual.timer import Timer
from textual.widgets import Footer, Header, Input, ListView, TextArea, Tree
from textual.worker import Worker

import aura.pdf_engine as _pdf_engine_mod
from aura.ai_service import (
    AIService,
    ContextScope,
    encode_pil_image_data_url,
    parse_slash_command,
)
from aura.bookmarks import Bookmark, BookmarkManager
from aura.command_palette import AuraCommandProvider
from aura.config import AppConfig
from aura.exporter import default_export_path, export_book_notes
from aura.i18n import (
    SUPPORTED_LANGUAGES,
    get_language,
    has_translation,
    language_label,
    parse_language,
    set_language,
    t,
    t_pair,
)
from aura.markup import escape_markup as _escape_markup
from aura.paths import normalize_path
from aura.pdf_engine import PDFEngine, TOCEntry, is_supported_document
from aura.rag import RAGService, RetrievedChunk
from aura.recent_files import RecentFileManager
from aura.session import ChatSession, SessionManager, SessionSummary, display_session_title
from aura.storage import AuraDatabase
from aura.widgets.ai_sidebar import AISidebar
from aura.widgets.file_dialog import FileDialog
from aura.widgets.help_screen import HelpScreen
from aura.widgets.modals import (
    BookmarkAction,
    BookmarkEditResult,
    BookmarksScreen,
    ConfirmDeleteScreen,
    EditBookmarkScreen,
    ExportNotesResult,
    ExportNotesScreen,
    GoToPageScreen,
    ModelConfigResult,
    ModelConfigScreen,
    RenameSessionScreen,
)
from aura.widgets.pdf_viewer import PageLayout, PDFViewer, ViewMode
from aura.widgets.search_dialog import SearchDialog, SearchSelection
from aura.widgets.tgp_image import (
    drain_tgp_sequences,
    ensure_terminal_probed,
    set_tgp_sync_mode,
)
from aura.widgets.toc_panel import TOCPanel

_INDEX_BUILDING_MSG = "Building retrieval index..."
_INDEX_READY_MSG = "Index ready"
_INDEX_STALE_MSG = "Document changed, rebuilding index..."
_PROGRESS_SAVE_DELAY = 0.5
_G_CHORD_TIMEOUT = 0.22


def _normalize_path(path: Path | str) -> Path:
    return Path(normalize_path(path))


def _is_encrypted_pdf_error(exc: BaseException) -> bool:
    encrypted_cls = getattr(_pdf_engine_mod, "EncryptedPDFError", None)
    if isinstance(encrypted_cls, type) and issubclass(encrypted_cls, BaseException):
        if isinstance(exc, encrypted_cls):
            return True
    if type(exc).__name__ == "EncryptedPDFError":
        return True
    return isinstance(exc, ValueError) and "password" in str(exc).lower()


def _truncate_display_width(text: str, max_cells: int) -> str:
    """Truncate *text* so its terminal cell width is at most *max_cells*."""
    if max_cells <= 0 or cell_len(text) <= max_cells:
        return text
    if max_cells == 1:
        return "…"
    kept: list[str] = []
    used = 0
    limit = max_cells - 1
    for ch in text:
        w = cell_len(ch)
        if used + w > limit:
            break
        kept.append(ch)
        used += w
    return "".join(kept).rstrip() + "…"


_DEFAULT_SCROLLBAR_BACK = Color.parse("#555555")
_DEFAULT_SCROLLBAR_BAR = Color.parse("bright_magenta")


class _CleanScrollBarRender(ScrollBarRender):
    """Slim half-cell scrollbar renderer free of East-Asian-Ambiguous glyphs."""

    @classmethod
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = _DEFAULT_SCROLLBAR_BACK,
        bar_color: Color = _DEFAULT_SCROLLBAR_BAR,
    ) -> Segments:
        int_size = max(0, int(size))
        width_thickness = max(1, thickness) if vertical else 1
        blank = " " * width_thickness

        if window_size and int_size and virtual_size and int_size != virtual_size:
            thumb_len = max(1, min(int_size, round(int_size * (window_size / virtual_size))))
            max_pos = virtual_size - window_size
            pos_ratio = min(1.0, max(0.0, position / max_pos)) if max_pos > 0 else 0.0
            start_idx = min(
                int_size - thumb_len,
                max(0, round((int_size - thumb_len) * pos_ratio)),
            )
            end_idx = start_idx + thumb_len

            upper_seg = Segment(blank, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_up"}))
            lower_seg = Segment(
                blank, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_down"})
            )
            grab_meta = {"@mouse.down": "grab"}
            if vertical:
                thumb_glyph = (" " * (width_thickness - 1)) + "▐"
                thumb_seg = Segment(
                    thumb_glyph,
                    Style(color=bar_color, bgcolor=back_color, meta=grab_meta),
                )
            else:
                thumb_seg = Segment(
                    blank,
                    Style(color=bar_color, reverse=True, meta=grab_meta),
                )

            segments = [upper_seg] * int_size
            segments[start_idx:end_idx] = [thumb_seg] * thumb_len
            segments[end_idx:] = [lower_seg] * (int_size - end_idx)
        else:
            segments = [Segment(blank, Style(bgcolor=back_color))] * int_size

        if vertical:
            return Segments(segments, new_lines=True)
        return Segments((segments + [Segment.line()]) * thickness, new_lines=False)


ScrollBar.renderer = _CleanScrollBarRender


class AuraApp(App):
    """A modern TUI PDF reader with AI assistant."""

    TITLE = "Aura PDF Reader"
    CSS_PATH = "styles/app.tcss"
    COMMANDS = App.COMMANDS | {AuraCommandProvider}

    BINDINGS = [
        Binding("q", "quit", "Quit", id="quit"),
        Binding("o", "open_file", "Open", id="open_file"),
        Binding("t", "toggle_toc", "TOC", id="toggle_toc"),
        Binding("a", "toggle_ai", "AI", id="toggle_ai"),
        Binding("v", "toggle_view", "View", id="toggle_view"),
        Binding("d", "toggle_layout", "Spread", id="toggle_layout"),
        Binding("D", "toggle_cover_page", "Cover", show=False, id="toggle_cover_page"),
        Binding("c", "toggle_scroll", "Scroll", id="toggle_scroll"),
        Binding("i", "cycle_image_recolor", "Recolor", show=False, id="cycle_image_recolor"),
        Binding("slash", "search", "Search", id="search"),
        Binding("g", "g_prefix", "Go to", id="g_prefix"),
        Binding("G", "last_page", "Last Page", show=False, id="last_page"),
        Binding("m", "toggle_bookmark", "Bookmark", id="toggle_bookmark"),
        Binding("M", "edit_bookmark", "Edit Note", id="edit_bookmark"),
        Binding("B", "show_bookmarks", "Bookmarks", id="show_bookmarks"),
        Binding("y", "yank_selection", "Copy", show=False, id="yank_selection"),
        Binding("E", "export_notes", "Export", id="export_notes"),
        Binding("question_mark", "show_help", "Help", id="show_help"),
        Binding("f2", "toggle_language", "Lang", show=False, id="toggle_language"),
        Binding("right,l", "next_page", "Next", id="next_page"),
        Binding("left,h,b", "prev_page", "Prev", id="prev_page"),
        Binding("n", "next_match_or_page", "Next", show=False, id="next_match_or_page"),
        Binding("N", "prev_match", "Prev Match", show=False, id="prev_match"),
        Binding("escape", "clear_search", "Clear Search", show=False, id="clear_search"),
        Binding("j,down", "scroll_down", "Down", show=False, id="scroll_down"),
        Binding("k,up", "scroll_up", "Up", show=False, id="scroll_up"),
        Binding("ctrl+d", "half_page_down", "Half Down", show=False, id="half_page_down"),
        Binding("ctrl+u", "half_page_up", "Half Up", show=False, id="half_page_up"),
        Binding("pagedown", "page_down", "Page Down", show=False, id="page_down"),
        Binding("pageup", "page_up", "Page Up", show=False, id="page_up"),
        Binding("ctrl+o", "jump_back", "Back", show=False, id="jump_back"),
        Binding("ctrl+i", "jump_forward", "Forward", show=False, id="jump_forward"),
        Binding("plus,equals_sign", "zoom_in", "Zoom+", show=False, id="zoom_in"),
        Binding("minus", "zoom_out", "Zoom-", show=False, id="zoom_out"),
        Binding("0", "zoom_reset", "Zoom 100%", show=False, id="zoom_reset"),
        Binding("f", "toggle_fit_mode", "Fit W/H", show=False, id="toggle_fit_mode"),
        Binding("H,shift+left", "pan_left", "Pan Left", show=False, id="pan_left"),
        Binding("L,shift+right", "pan_right", "Pan Right", show=False, id="pan_right"),
    ]

    def __init__(
        self,
        file_path: Path | None = None,
        config: AppConfig | None = None,
        *,
        initial_page: int | None = None,
        resume_recent: bool = False,
    ):
        super().__init__()
        self.file_path = _normalize_path(file_path) if file_path else None
        self._initial_page = initial_page
        self._resume_recent = resume_recent
        self._explicit_config = config is not None
        self.config = config or AppConfig.load()
        if not self._explicit_config and (
            not AppConfig.has_config_file() or self.config.load_error is not None
        ):
            self.config.apply_env_provider_fallback()
        active_lang = set_language(self.config.ui.language)
        self.config.ui.language = active_lang
        self.title = t("app.title")
        self._sync_binding_descriptions()
        self._setup_wizard_shown = False
        self._ai_service = AIService(self.config.ai)
        self._db = AuraDatabase()
        self._bookmarks = BookmarkManager(db=self._db)
        self._rag_service = RAGService(self.config.embedding)
        self._recent_files = RecentFileManager(db=self._db)
        self._session_mgr = SessionManager(db=self._db)
        self._ai_worker: Worker | None = None
        self._rag_worker: Worker | None = None
        self._open_worker: Worker | None = None
        self._search_worker: Worker[Any] | None = None
        self._open_seq: int = 0
        self._rag_cancel_event: threading.Event | None = None
        self._progress_timer: Timer | None = None
        self._pending_progress: tuple[str, int] | None = None
        self._g_pending = False
        self._g_timer: Timer | None = None
        self._search_query = ""
        self._search_case_sensitive = False
        self._search_regex = False
        self._search_matches: list[int] = []
        self._search_match_idx = -1
        self._rag_indexing = False
        self._rag_failed = False
        self._pending_chat_rebuild = False
        self._active_book_path = ""
        self._auto_switched_image_for_cbz = False
        self._toc_entries: list[TOCEntry] = []

    def run(self, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("headless", False):
            ensure_terminal_probed()
        return super().run(*args, **kwargs)

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-body"):
            yield TOCPanel()
            yield PDFViewer()
            yield AISidebar()
        yield Footer()

    def _apply_ui_config(self) -> None:
        """Apply custom theme colors, selected theme, and keymap overrides."""
        theme_color_fields = {
            "primary",
            "secondary",
            "warning",
            "error",
            "success",
            "accent",
            "foreground",
            "background",
            "surface",
            "panel",
            "boost",
        }
        colors = self.config.ui.colors
        target_theme = self.config.ui.theme
        try:
            if colors:
                theme_kwargs: dict[str, Any] = {
                    k: v for k, v in colors.items() if k in theme_color_fields
                }
                if theme_kwargs:
                    primary = str(theme_kwargs.pop("primary", "#0178D4"))
                    dark = colors.get("dark", "true").lower() != "false"
                    custom_theme = Theme(name="custom", primary=primary, dark=dark, **theme_kwargs)
                    custom_theme.to_color_system()
                    self.register_theme(custom_theme)
                    if target_theme == "textual-dark":
                        target_theme = "custom"

            if target_theme in self.available_themes:
                self.theme = target_theme
        except Exception as exc:
            self.notify(
                t("app.invalid_theme_config", error=_escape_markup(str(exc))),
                severity="warning",
            )

        if self.config.ui.keybindings:
            valid_ids = {
                b.id
                for b in (*self.BINDINGS, *AISidebar.BINDINGS)
                if isinstance(b, Binding) and b.id
            }
            keymap = {
                action_id: keys
                for action_id, keys in self.config.ui.keybindings.items()
                if action_id in valid_ids and keys
            }
            if keymap:
                self.set_keymap(keymap)

    def _begin_update(self) -> None:
        super()._begin_update()
        if self._driver is not None:
            pending = drain_tgp_sequences()
            if pending:
                self._driver.write(pending)

    def _end_update(self) -> None:
        if self._driver is not None:
            pending = drain_tgp_sequences()
            if pending:
                self._driver.write(pending)
        super()._end_update()

    def on_mount(self) -> None:
        ScrollBar.renderer = _CleanScrollBarRender
        if not self.is_headless and self._driver is not None:
            set_tgp_sync_mode(True)
        active_lang = set_language(self.config.ui.language)
        self.config.ui.language = active_lang
        self.title = t("app.title")
        self._apply_ui_config()
        self._sync_binding_descriptions()
        self.refresh_bindings()
        if self.config.load_error:
            self.notify(
                _escape_markup(self.config.load_error),
                title=t("app.config_error_title"),
                severity="warning",
            )
        viewer = self.query_one(PDFViewer)
        viewer.configure_defaults(self.config.ui)
        self._apply_viewer_image_recolor(viewer)
        toc_panel = self.query_one(TOCPanel)
        toc_panel.add_class("hidden")
        sidebar = self.query_one(AISidebar)
        sidebar.add_class("hidden")
        sidebar.update_model_label(self.config.ai.resolved_model)
        if active_lang != "en":
            for widget in (viewer, toc_panel, sidebar):
                refresh_fn = getattr(widget, "refresh_language", None)
                if callable(refresh_fn):
                    refresh_fn()
        self.query_one("#pdf-scroll").focus()

        if self.file_path and self.file_path.exists():
            self._open_pdf(self.file_path, initial_page=self._consume_initial_page())
        elif self._resume_recent:
            resumed = self._find_most_recent_existing_file()
            override_page = self._consume_initial_page()
            if resumed is not None:
                self.file_path = resumed
                self._open_pdf(resumed, initial_page=override_page)
            else:
                self.notify(t("app.no_recent_documents"), severity="warning")

    def _consume_initial_page(self) -> int | None:
        page = self._initial_page
        self._initial_page = None
        return page

    def _find_most_recent_existing_file(self) -> Path | None:
        for rec in self._recent_files.list_recent(limit=50):
            candidate = Path(rec.path).expanduser()
            if candidate.is_file() and is_supported_document(candidate):
                return _normalize_path(candidate)
        return None

    def _apply_viewer_image_recolor(self, viewer: PDFViewer) -> None:
        set_recolor = getattr(viewer, "set_image_recolor", None)
        if callable(set_recolor):
            set_recolor(self.config.ui.image_recolor)

    def on_unmount(self) -> None:
        self._flush_progress_save()
        if self._g_timer is not None:
            self._g_timer.stop()
            self._g_timer = None
        self._cancel_rag_worker()
        for worker in (
            self._ai_worker,
            self._open_worker,
            self._search_worker,
        ):
            if worker and worker.is_running:
                worker.cancel()
        self._rag_service.close()
        self._db.close()
        try:
            viewer = self.query_one(PDFViewer)
            if viewer.engine:
                viewer.engine.close()
        except Exception:
            pass
        set_tgp_sync_mode(False)
        pending_tgp = drain_tgp_sequences()
        if pending_tgp:
            try:
                if self._driver is not None and not self.is_headless:
                    self._driver.write(pending_tgp)
                    self._driver.flush()
                elif sys.__stdout__:
                    sys.__stdout__.write(pending_tgp)
                    sys.__stdout__.flush()
            except Exception:
                pass

    # ── PDF lifecycle ────────────────────────────────────────────

    def _cancel_ai_stream_if_running(self) -> None:
        if self._ai_worker and self._ai_worker.is_running:
            self._ai_worker.cancel()
        self._ai_worker = None
        try:
            self.query_one(AISidebar).reset_streaming_state()
        except Exception:
            pass

    def _open_pdf(self, path: Path, *, initial_page: int | None = None) -> None:
        self._flush_progress_save()
        self._cancel_ai_stream_if_running()
        if self._search_worker and self._search_worker.is_running:
            self._search_worker.cancel()
            self._search_worker = None
        if self._open_worker and self._open_worker.is_running:
            self._open_worker.cancel()
            self._open_worker = None
        self._reset_search_state()

        self._open_seq += 1
        seq = self._open_seq
        normalized = _normalize_path(path)
        opening_msg = t("app.opening_file", name=normalized.name)
        self.sub_title = opening_msg
        self.query_one(PDFViewer).show_loading(opening_msg)
        self._open_worker = self.run_worker(
            partial(self._open_pdf_async, normalized, seq, initial_page),
            exclusive=True,
            group="pdf-open",
        )

    async def _open_pdf_async(
        self,
        normalized: Path,
        seq: int,
        initial_page_override: int | None = None,
    ) -> None:
        book_path = str(normalized)

        def _load_book_state():
            engine = PDFEngine(normalized)
            try:
                session = self._session_mgr.load_or_create_for_book(book_path, set_active=False)
                target_page = (
                    initial_page_override
                    if initial_page_override is not None
                    else session.current_page
                )
                start_page = min(
                    max(0, target_page),
                    max(0, engine.page_count - 1),
                )
                if initial_page_override is not None and session.current_page != start_page:
                    session.current_page = start_page
                    self._session_mgr.update_session_progress(session)
                self._recent_files.record_open(book_path, current_page=start_page)
                rag_status = self._rag_service.get_index_status(book_path)
                toc_entries = engine.get_toc()
                toc_outline = engine.get_toc_outline()
                return (
                    engine,
                    session,
                    start_page,
                    rag_status,
                    toc_entries,
                    toc_outline,
                )
            except Exception:
                engine.close()
                raise

        try:
            (
                engine,
                session,
                start_page,
                rag_status,
                toc_entries,
                toc_outline,
            ) = await asyncio.to_thread(_load_book_state)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if seq == self._open_seq:
                viewer = self.query_one(PDFViewer)
                viewer.restore_state()
                if viewer.engine:
                    label = viewer.get_visible_page_label() or f"p.{viewer.current_page + 1}"
                    self.sub_title = self._format_header_subtitle(
                        viewer.engine.filename,
                        f"{label}/{viewer.engine.page_count}",
                    )
                else:
                    self.sub_title = ""
                if _is_encrypted_pdf_error(exc):
                    self.notify(
                        t("app.encrypted_pdf_msg", name=_escape_markup(normalized.name)),
                        title=t("app.encrypted_pdf_title"),
                        severity="warning",
                    )
                else:
                    self.notify(t("app.open_pdf_failed", error=exc), severity="error")
            return

        if seq != self._open_seq or not self.is_running:
            engine.close()
            return

        self._cancel_rag_worker(reset_failed=True)

        viewer = self.query_one(PDFViewer)
        viewer.load_pdf(engine, initial_page=start_page)
        if normalized.suffix.lower() == ".cbz":
            if viewer.view_mode == ViewMode.TEXT:
                viewer.view_mode = ViewMode.IMAGE
                self._auto_switched_image_for_cbz = True
        elif self._auto_switched_image_for_cbz:
            self._auto_switched_image_for_cbz = False
            if viewer.view_mode == ViewMode.IMAGE:
                viewer.view_mode = ViewMode.TEXT
        self._apply_viewer_image_recolor(viewer)
        self._active_book_path = book_path
        self._toc_entries = list(toc_entries)

        toc_panel = self.query_one(TOCPanel)
        toc_panel.load_toc(toc_entries)

        self._ai_service.clear_all()
        self._ai_service.set_pdf_metadata(
            filename=engine.filename,
            page_count=engine.page_count,
            toc_outline=toc_outline,
        )

        sidebar = self.query_one(AISidebar)
        sidebar.set_has_document(True)
        set_max_page = getattr(sidebar, "set_max_page", None)
        if callable(set_max_page):
            set_max_page(engine.page_count)
        self._activate_session(session, sync_context=False)
        self._sync_viewer_header()

        if rag_status.ready:
            self._rag_indexing = False
            ready_msg = (
                t("ai.rag.ready_chunks", count=rag_status.chunk_count)
                if rag_status.chunk_count
                else t("ai.rag.ready")
            )
            sidebar.update_rag_status(ready_msg, ready=True)
        else:
            start_msg = t("ai.rag.stale") if rag_status.stale else t("ai.rag.building")
            self._start_rag_worker(engine, book_path, start_msg)

    def _update_ai_location(self) -> None:
        viewer = self.query_one(PDFViewer)
        if viewer.engine:
            page = viewer.current_page
            section = viewer.engine.get_section_for_page(page)
            self._ai_service.update_location(page, section)

    # ── Page change & debounced progress ─────────────────────────

    def _schedule_progress_save(self, book_path: str, page: int) -> None:
        self._pending_progress = (book_path, page)
        if self._progress_timer is not None:
            self._progress_timer.stop()
        self._progress_timer = self.set_timer(_PROGRESS_SAVE_DELAY, self._flush_progress_save)

    def _flush_progress_save(self) -> None:
        if self._progress_timer is not None:
            self._progress_timer.stop()
            self._progress_timer = None
        if not self._pending_progress:
            return
        book_path, page = self._pending_progress
        self._pending_progress = None

        session = self._session_mgr.active_session
        save_session = session is not None and session.book_path == book_path
        if save_session and session is not None:
            session.current_page = page

        if (
            getattr(self._session_mgr, "_db", None) is self._db
            and getattr(self._recent_files, "_db", None) is self._db
        ):
            if save_session or book_path:
                with self._db.lock:
                    conn = self._db.connection()
                    try:
                        if save_session:
                            self._session_mgr.update_session_progress(session, commit=False)
                        if book_path:
                            self._recent_files.update_progress(book_path, page, commit=False)
                        conn.commit()
                    except BaseException:
                        conn.rollback()
                        raise
        else:
            if save_session:
                self._session_mgr.update_session_progress(session)
            if book_path:
                self._recent_files.update_progress(book_path, page)

    def _update_sidebar_context(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        visible = viewer.get_visible_pages()
        page = visible[0] if visible else viewer.current_page
        page_end = visible[1] if len(visible) == 2 else None
        session = self._session_mgr.active_session
        self.query_one(AISidebar).update_context_info(
            page=page,
            page_end=page_end,
            section=viewer.engine.get_section_for_page(page),
            compressed=bool(session and session.compressed_summary),
            token_usage=self._ai_service.session_usage,
        )

    def _format_header_subtitle(self, filename: str, page_part: str) -> str:
        if self.size.width <= 0:
            return f"{filename}  {page_part}"
        overhead = cell_len(self.title) + 21
        max_sub = max(12, self.size.width - overhead)
        max_name = max_sub - cell_len(page_part) - 2
        if max_name >= 6:
            return f"{_truncate_display_width(filename, max_name)}  {page_part}"
        return page_part

    def _refresh_header_title(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        visible = viewer.get_visible_pages()
        page = visible[0] if visible else viewer.current_page
        label = viewer.get_visible_page_label() or f"p.{page + 1}"
        self.sub_title = self._format_header_subtitle(
            viewer.engine.filename,
            f"{label}/{viewer.engine.page_count}",
        )

    def _sync_active_chapter(self, page: int | None = None) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        visible = viewer.get_visible_pages()
        active_page = (
            page if page is not None else (visible[0] if visible else viewer.current_page)
        )
        toc = self.query_one(TOCPanel)
        set_active_fn = getattr(toc, "set_active_page", None)
        if callable(set_active_fn):
            chapter = str(set_active_fn(active_page) or "")
        else:
            chapter = viewer.engine.get_section_for_page(active_page)
        set_chapter_fn = getattr(viewer, "set_chapter_title", None)
        if callable(set_chapter_fn):
            set_chapter_fn(chapter)

    def _sync_viewer_header(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        self._refresh_header_title()
        self._update_ai_location()
        self._update_bookmark_indicator()
        self._update_sidebar_context()
        self._sync_active_chapter()

    def on_resize(self, _event: Resize) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self._refresh_header_title()
            sidebar = self.query_one(AISidebar)
            if not sidebar.has_class("hidden"):
                sidebar.clamp_to_available_width()
            toc = self.query_one(TOCPanel)
            if not toc.has_class("hidden"):
                clamp_toc = getattr(toc, "clamp_to_available_width", None)
                if callable(clamp_toc):
                    clamp_toc()

    def on_pdfviewer_page_changed(self, event: PDFViewer.PageChanged) -> None:
        viewer = self.query_one(PDFViewer)
        if viewer.engine:
            visible = viewer.get_visible_pages()
            page = visible[0] if visible else event.page
            self._sync_viewer_header()
            session = self._session_mgr.active_session
            if session:
                session.current_page = page
            if self._active_book_path:
                self._schedule_progress_save(self._active_book_path, page)

    def on_pdfviewer_layout_changed(self, _event: PDFViewer.LayoutChanged) -> None:
        self._sync_viewer_header()

    def on_tocpanel_entry_selected(self, event: TOCPanel.EntrySelected) -> None:
        self.query_one(PDFViewer).go_to_page(event.page)

    # ── RAG indexing ────────────────────────────────────────────

    async def _build_rag_index(
        self,
        engine: PDFEngine,
        book_path: str,
        cancel_event: threading.Event | None = None,
    ) -> None:
        sidebar = self.query_one(AISidebar)

        def _on_progress(done: int, total: int) -> None:
            if self._active_book_path == book_path:
                sidebar.update_rag_status(
                    t("ai.rag.building_progress", done=done, total=total),
                    ready=False,
                    allow_questions=True,
                )

        try:
            count = await self._rag_service.build_index(
                engine,
                book_path,
                on_progress=_on_progress,
                cancel_event=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                return
            status = await asyncio.to_thread(self._rag_service.get_index_status, book_path)
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._active_book_path == book_path:
                chunk_count = status.chunk_count or count
                self._rag_failed = False
                if status.ready and chunk_count > 0:
                    sidebar.update_rag_status(
                        t("ai.rag.ready_chunks", count=chunk_count), ready=True
                    )
                else:
                    sidebar.update_rag_status(
                        t("ai.rag.no_text"),
                        ready=False,
                        allow_questions=True,
                    )
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._active_book_path == book_path:
                self._rag_failed = True
                sidebar.update_rag_status(
                    t("ai.rag.failed", error=f"{exc!s:.40}"),
                    ready=False,
                    allow_questions=True,
                )
        finally:
            if self._active_book_path == book_path and (
                cancel_event is None or self._rag_cancel_event is cancel_event
            ):
                self._rag_indexing = False

    def on_aisidebar_chat_message_sent(self, event: AISidebar.ChatMessageSent) -> None:
        if event.text == "__clear__":
            self._pending_chat_rebuild = False
            session = self._session_mgr.active_session
            if session:
                session.messages.clear()
                session.compressed_summary = ""
                self._session_mgr.save_session(session)
            self._ai_service.reset_session_stats()
            self._update_sidebar_context()
            self._refresh_session_list()
            return

        self._update_ai_location()
        sidebar = self.query_one(AISidebar)
        sidebar.append_user_message(event.text)
        self._ai_worker = self.run_worker(
            partial(self._run_ai_query, event.text, raw_text=event.raw_text),
            exclusive=True,
            group="ai-query",
        )

    async def _run_ai_query(self, text: str, raw_text: str = "") -> None:
        """Resolve scope/RAG/vision context, then stream the AI response."""
        rag_context = ""
        page_context = ""
        page_context_label = ""
        image_data_url = ""
        retrieved_chunks: list[RetrievedChunk] = []
        sidebar = self.query_one(AISidebar)
        scope = sidebar.context_scope

        viewer = self.query_one(PDFViewer)
        try:
            if viewer.engine:
                engine = viewer.engine
                book_path = str(engine.path)
                visible = viewer.get_visible_pages() or (viewer.current_page,)
                current_page = visible[0]

                async def _fetch_visible_page_context() -> tuple[str, str]:
                    if len(visible) == 2:
                        left_md, right_md = await asyncio.to_thread(
                            lambda: (
                                engine.get_page_markdown(visible[0]),
                                engine.get_page_markdown(visible[1]),
                            )
                        )
                        joined = "\n\n".join(
                            f"--- Page {p + 1} ---\n{md}"
                            for p, md in ((visible[0], left_md), (visible[1], right_md))
                        )
                        label = f"Current spread content (p.{visible[0] + 1}-p.{visible[1] + 1})"
                        return joined, label
                    md = await asyncio.to_thread(engine.get_page_markdown, current_page)
                    return md, ""

                cmd = parse_slash_command(raw_text)
                if cmd and cmd.needs_vision:
                    if len(visible) == 2:
                        img = await asyncio.to_thread(
                            engine.render_spread_image, visible[0], visible[1], 1400
                        )
                    else:
                        img = await asyncio.to_thread(engine.render_page_image, current_page, 1200)
                    image_data_url = await asyncio.to_thread(encode_pil_image_data_url, img)
                elif scope == ContextScope.CHAPTER:
                    start, end = engine.get_section_page_range(current_page, max_pages=10)
                    page_context = await asyncio.to_thread(engine.get_page_range_text, start, end)
                    if page_context:
                        page_context_label = f"Current chapter content (p.{start + 1}-p.{end})"
                elif (
                    (
                        cmd
                        and (
                            cmd.needs_page_context
                            or (self._rag_indexing and cmd.name == "explain")
                        )
                    )
                    or scope == ContextScope.PAGE
                ):
                    page_context, page_context_label = await _fetch_visible_page_context()
                elif self._rag_indexing:
                    self.notify(
                        t("app.index_building_fallback"),
                        severity="information",
                    )
                    page_context, page_context_label = await _fetch_visible_page_context()
                elif await self._rag_service.has_index_async(book_path):
                    try:
                        retrieved_chunks = await self._rag_service.retrieve(text, book_path)
                        rag_context = RAGService.format_context(retrieved_chunks)
                    except Exception:
                        page_context, page_context_label = await _fetch_visible_page_context()
                else:
                    page_context, page_context_label = await _fetch_visible_page_context()
        except Exception as exc:
            sidebar.show_error(str(exc))
            return

        stream_kwargs: dict[str, str] = {}
        if image_data_url:
            stream_kwargs["image_data_url"] = image_data_url
        if page_context_label:
            stream_kwargs["page_context_label"] = page_context_label

        stream = self._ai_service.stream_response(
            text,
            rag_context=rag_context,
            page_context=page_context,
            **stream_kwargs,
        )
        await self._consume_stream(stream, sources=retrieved_chunks)

    async def _consume_stream(self, stream, *, sources: list[RetrievedChunk] | None = None) -> None:
        sidebar = self.query_one(AISidebar)
        starting_session = self._session_mgr.active_session
        sidebar.begin_ai_response(self._ai_service.model_name)
        try:
            async for token in stream:
                sidebar.append_ai_token(token)
        except asyncio.CancelledError:
            if self.is_running:
                if sidebar._streaming:
                    sidebar.end_ai_response_cancelled()
                session = self._session_mgr.active_session
                if session is not None and session is starting_session:
                    self._finalize_stream_session(sidebar, session)
            raise
        except Exception as exc:
            sidebar.show_error(str(exc))
        else:
            session = self._session_mgr.active_session
            msg_idx: int | None = None
            msg_pinned = False
            if session and session.messages and session.messages[-1].role == "assistant":
                msg_idx = len(session.messages) - 1
                msg_pinned = session.messages[-1].pinned
            sidebar.end_ai_response(
                sources=sources,
                message_index=msg_idx,
                pinned=msg_pinned,
            )

        self._finalize_stream_session(sidebar, self._session_mgr.active_session)

        self._start_worker(
            self._maybe_compress_session,
            exclusive=False,
            group="ai-compress",
        )

    def _finalize_stream_session(
        self,
        sidebar: AISidebar,
        session: ChatSession | None,
    ) -> None:
        if session is not None:
            self._session_mgr.save_session(session)
            if self._pending_chat_rebuild and not sidebar._streaming:
                self._pending_chat_rebuild = False
                sidebar.rebuild_chat(session)
        self._update_sidebar_context()

    def _start_worker(
        self,
        work: Callable[[], Coroutine[Any, Any, None]] | partial[Any],
        *,
        exclusive: bool = False,
        group: str = "default",
    ) -> Worker[Any]:
        return self.run_worker(
            cast(Any, work),
            exclusive=exclusive,
            group=group,
        )

    async def _maybe_compress_session(self) -> None:
        session = self._session_mgr.active_session
        compressed = await self._ai_service.maybe_compress()
        if compressed and session is not None and session is self._session_mgr.active_session:
            self._session_mgr.save_session(session)
            sidebar = self.query_one(AISidebar)
            if not sidebar._streaming:
                self._pending_chat_rebuild = False
                sidebar.rebuild_chat(session)
            else:
                self._pending_chat_rebuild = True
            self._update_sidebar_context()

    def on_aisidebar_citation_clicked(self, event: AISidebar.CitationClicked) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        if 0 <= event.page < viewer.engine.page_count:
            viewer.go_to_page(event.page, record_history=True)
        else:
            self.notify(
                t("app.cited_page_out_of_range", page=event.page + 1),
                severity="warning",
            )

    def action_switch_ai_model(self) -> None:
        self.push_screen(
            ModelConfigScreen(
                self.config.ai,
                is_first_run=False,
                save_path=self.config.save_target_path,
            ),
            callback=self._on_model_configured,
        )

    def on_aisidebar_model_switch_requested(self, event: AISidebar.ModelSwitchRequested) -> None:
        self.action_switch_ai_model()

    def on_aisidebar_theme_switch_requested(self, event: AISidebar.ThemeSwitchRequested) -> None:
        name = event.theme_name.strip()
        themes = sorted(self.available_themes.keys())
        if not name or name == "list":
            self.notify(t("app.themes_list", themes=", ".join(themes)), severity="information")
            return
        if name not in self.available_themes:
            self.notify(
                t("app.unknown_theme", name=_escape_markup(name)),
                severity="warning",
            )
            return
        self.theme = name
        self.config.ui.theme = name
        should_persist = not self.config.load_error and (
            self.config.source_path is not None
            or AppConfig.has_config_file()
            or not self._explicit_config
        )
        if should_persist:
            try:
                self.config.save()
            except OSError as exc:
                self.notify(
                    t(
                        "app.theme_switched_save_failed",
                        name=name,
                        error=_escape_markup(str(exc)),
                    ),
                    severity="warning",
                )
                return
        self.notify(t("app.theme_switched", name=name), severity="information")

    def _sync_binding_descriptions(self) -> None:
        owners: list[Any] = [self]
        if self.is_running:
            for widget_cls in (PDFViewer, TOCPanel, AISidebar):
                with suppress(NoMatches):
                    owners.append(self.query_one(widget_cls))
            owners.extend(self.screen_stack)
        for owner in owners:
            bindings_obj = getattr(owner, "_bindings", None)
            key_map = getattr(bindings_obj, "key_to_bindings", None)
            if not isinstance(key_map, dict):
                continue
            for key, blist in list(key_map.items()):
                key_map[key] = [
                    dataclasses.replace(b, description=t(f"binding.{b.id}"))
                    if isinstance(b, Binding) and b.id and has_translation(f"binding.{b.id}")
                    else b
                    for b in blist
                ]

    def set_ui_language(
        self,
        lang: str,
        *,
        persist: bool = True,
        notify_user: bool = True,
    ) -> str:
        """Apply *lang* across active bindings and mounted panels, optionally persisting to TOML."""
        target = set_language(lang)
        self.config.ui.language = target
        self.title = t("app.title")
        self._sync_binding_descriptions()

        if self.is_running:
            self.refresh_bindings()
            with suppress(Exception):
                self.screen.refresh_bindings()
            for widget_cls in (PDFViewer, TOCPanel, AISidebar):
                with suppress(NoMatches):
                    widget = self.query_one(widget_cls)
                    refresh_fn = getattr(widget, "refresh_language", None)
                    if callable(refresh_fn):
                        refresh_fn()
            if self.screen_stack:
                screen_refresh = getattr(self.screen, "refresh_language", None)
                if callable(screen_refresh):
                    screen_refresh()
            with suppress(NoMatches):
                self._refresh_header_title()
                self._update_sidebar_context()

        save_error: OSError | None = None
        should_persist = (
            persist
            and not self.config.load_error
            and (not self._explicit_config or self.config.source_path is not None)
        )
        if should_persist:
            try:
                self.config.save()
            except OSError as exc:
                save_error = exc

        if notify_user:
            label = language_label(target)
            if save_error is not None:
                self.notify(
                    t(
                        "app.language_switched_save_failed",
                        label=label,
                        error=_escape_markup(str(save_error)),
                    ),
                    severity="warning",
                )
            else:
                self.notify(
                    t("app.language_switched", label=label),
                    severity="information",
                )
        return target

    def action_toggle_language(self) -> None:
        next_lang = "zh" if get_language() == "en" else "en"
        self.set_ui_language(next_lang)

    def on_aisidebar_language_switch_requested(self, event: Any) -> None:
        raw_arg = getattr(event, "language_arg", None)
        if raw_arg is None:
            raw_arg = getattr(event, "language", "")
        arg = str(raw_arg).strip()
        if not arg:
            self.action_toggle_language()
            return
        if arg.lower() == "list":
            langs_str = ", ".join(
                f"{code} ({language_label(code)})" for code in SUPPORTED_LANGUAGES
            )
            cur = get_language()
            self.notify(
                t_pair(
                    "Languages: {langs} (current: {current})",
                    "可用语言: {langs}（当前: {current}）",
                    langs=langs_str,
                    current=f"{cur} ({language_label(cur)})",
                ),
                severity="information",
            )
            return
        parsed = parse_language(arg)
        if parsed is not None:
            self.set_ui_language(parsed)
            return
        self.notify(
            t_pair(
                "Unknown language '{name}'. Use /lang zh or /lang en (supported: en, zh).",
                "未知语言「{name}」。请使用 /lang zh 或 /lang en（支持: en, zh）。",
                name=_escape_markup(arg),
            ),
            severity="warning",
        )

    def on_aisidebar_message_pin_toggled(self, event: AISidebar.MessagePinToggled) -> None:
        session = self._session_mgr.active_session
        if not session:
            return
        sidebar = self.query_one(AISidebar)
        pinned = self._session_mgr.toggle_message_pin(session, event.message_index)
        if pinned is None:
            sidebar.rebuild_chat(session)
            return
        sidebar.set_message_pinned(event.message_index, pinned)
        self.notify(
            t("app.qa_pinned") if pinned else t("app.qa_unpinned"),
            severity="information",
        )

    def _on_model_configured(self, result: ModelConfigResult | None) -> None:
        if not result:
            return
        old_provider = self.config.ai.provider
        old_key = self.config.ai.api_key
        old_base = self.config.ai.api_base

        self.config.ai.provider = result.provider
        self.config.ai.model = result.model
        self.config.ai.api_key = result.api_key
        self.config.ai.api_base = result.api_base
        self._ai_service.update_config(self.config.ai)

        embedding_changed = self.config.sync_embedding_with_ai(
            old_ai_provider=old_provider,
            old_ai_key=old_key,
            old_ai_base=old_base,
        )

        if embedding_changed:
            self._cancel_rag_worker()
            self._rag_service.close()
            self._rag_service = RAGService(self.config.embedding)

        sidebar = self.query_one(AISidebar)
        sidebar.update_model_label(self.config.ai.resolved_model)

        viewer = self.query_one(PDFViewer)
        rag_ready_badge = False
        with suppress(NoMatches):
            rag_ready_badge = sidebar.query_one("#rag-status").has_class("ready")
        if viewer.engine and (
            embedding_changed
            or self._rag_failed
            or (
                not self._rag_indexing
                and (not sidebar._ready_for_questions or not rag_ready_badge)
            )
        ):
            self._start_worker(
                partial(
                    self._ensure_rag_index_after_config,
                    viewer.engine,
                    str(viewer.engine.path),
                ),
                exclusive=True,
                group="rag-config-check",
            )

        if result.save_to_file:
            try:
                saved_path = self.config.save()
            except OSError as exc:
                self.notify(t("app.save_config_failed", error=exc), severity="error")
                return
            self.notify(
                t(
                    "app.model_switched_saved",
                    model=self.config.ai.resolved_model,
                    filename=saved_path.name,
                ),
                severity="information",
            )
        else:
            self.notify(
                t("app.model_switched", model=self.config.ai.resolved_model),
                severity="information",
            )

    def _cancel_rag_worker(self, *, reset_failed: bool = False) -> None:
        if self._rag_cancel_event is not None:
            self._rag_cancel_event.set()
            self._rag_cancel_event = None
        if self._rag_worker and self._rag_worker.is_running:
            self._rag_worker.cancel()
        self._rag_worker = None
        self._rag_indexing = False
        if reset_failed:
            self._rag_failed = False

    def _start_rag_worker(self, engine: PDFEngine, book_path: str, status_msg: str) -> None:
        self._rag_indexing = True
        self.query_one(AISidebar).update_rag_status(
            status_msg,
            ready=False,
            allow_questions=True,
        )
        cancel_event = threading.Event()
        self._rag_cancel_event = cancel_event
        self._rag_worker = self.run_worker(
            partial(self._build_rag_index, engine, book_path, cancel_event),
            exclusive=True,
            group="rag-index",
        )

    def _is_active_book(self, engine: PDFEngine, book_path: str) -> bool:
        return (
            self.is_running
            and self._active_book_path == book_path
            and self.query_one(PDFViewer).engine is engine
        )

    async def _ensure_rag_index_after_config(self, engine: PDFEngine, book_path: str) -> None:
        if not self._is_active_book(engine, book_path):
            return
        if await self._rag_service.has_index_async(book_path):
            self._rag_failed = False
            return
        if not self._is_active_book(engine, book_path):
            return
        if self._rag_worker and self._rag_worker.is_running:
            return
        self._rag_failed = False
        self._start_rag_worker(engine, book_path, t("ai.rag.building"))

    # ── Cancel ───────────────────────────────────────────────────

    def on_aisidebar_cancel_requested(self, event: AISidebar.CancelRequested) -> None:
        if self._ai_worker and self._ai_worker.is_running:
            self._ai_worker.cancel()
            sidebar = self.query_one(AISidebar)
            sidebar.end_ai_response_cancelled()

    # ── Session management ───────────────────────────────────────

    def on_aisidebar_new_session_requested(self, event: AISidebar.NewSessionRequested) -> None:
        self._flush_progress_save()
        self._cancel_ai_stream_if_running()
        viewer = self.query_one(PDFViewer)
        book_path = str(viewer.engine.path) if viewer.engine else ""
        self._session_mgr.save_session()
        session = self._session_mgr.create_session(book_path)
        self._activate_session(session)

    def on_aisidebar_session_switched(self, event: AISidebar.SessionSwitched) -> None:
        self._flush_progress_save()
        self._cancel_ai_stream_if_running()
        self._session_mgr.save_session()
        session = self._session_mgr.get_session(event.session_id)
        if not session:
            return
        self._activate_session(session)

    def on_aisidebar_rename_session_requested(
        self, event: AISidebar.RenameSessionRequested
    ) -> None:
        session = self._session_mgr.active_session
        if not session:
            self.notify(t("app.no_session_to_rename"), severity="warning")
            return
        self.push_screen(
            RenameSessionScreen(display_session_title(session.title, session.book_path)),
            callback=self._on_session_renamed,
        )

    def _on_session_renamed(self, title: str | None) -> None:
        if not title:
            return
        self._flush_progress_save()
        session = self._session_mgr.active_session
        if not session:
            return
        renamed = self._session_mgr.rename_session(session.id, title)
        if not renamed:
            return
        session.title = renamed.title
        self._session_mgr.set_active(session)
        self.query_one(AISidebar).update_session_bar(renamed)
        self._refresh_session_list()
        self.notify(
            t("app.session_renamed", title=_escape_markup(renamed.title)),
            severity="information",
        )

    def on_aisidebar_delete_session_requested(
        self, event: AISidebar.DeleteSessionRequested
    ) -> None:
        session = self._session_mgr.active_session
        if not session:
            self.notify(t("app.no_session_to_delete"), severity="warning")
            return
        self.push_screen(
            ConfirmDeleteScreen(display_session_title(session.title, session.book_path)),
            callback=self._on_session_deleted,
        )

    def _on_session_deleted(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        self._cancel_ai_stream_if_running()
        session = self._session_mgr.active_session
        if not session:
            return

        deleted_title = session.title
        deleted_id = session.id
        book_path = session.book_path
        self._session_mgr.delete_session(deleted_id)

        remaining = [
            s
            for s in self._session_mgr.list_session_summaries(book_path)
            if s.id != deleted_id
        ]
        fallback: ChatSession | None = None
        if remaining:
            fallback = self._session_mgr.get_session(remaining[0].id)
        if fallback is None:
            fallback = self._session_mgr.create_session(book_path)
            prefetched: Sequence[ChatSession | SessionSummary] | None = [fallback]
        else:
            prefetched = remaining

        viewer = self.query_one(PDFViewer)
        if not viewer.engine or str(viewer.engine.path) != book_path:
            prefetched = None

        self._activate_session(fallback, session_summaries=prefetched)
        self.notify(
            t("app.session_deleted", title=_escape_markup(deleted_title)),
            severity="information",
        )

    def _refresh_session_list(
        self,
        sessions: Sequence[ChatSession | SessionSummary] | None = None,
    ) -> None:
        sidebar = self.query_one(AISidebar)
        if sidebar.has_class("hidden"):
            return
        if sessions is None:
            viewer = self.query_one(PDFViewer)
            book_path = str(viewer.engine.path) if viewer.engine else None
            sessions = self._session_mgr.list_session_summaries(book_path)
        active = self._session_mgr.active_session
        active_id = active.id if active else ""
        sidebar.refresh_session_list(sessions, active_id)

    def _update_bookmark_indicator(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        book_path = str(viewer.engine.path)
        visible = viewer.get_visible_pages() or (viewer.current_page,)
        is_marked = any(self._bookmarks.is_bookmarked(book_path, p) for p in visible)
        viewer.set_bookmarked(is_marked)

    def _default_bookmark_title(self, engine: PDFEngine, page: int) -> str:
        section = engine.get_section_for_page(page).strip()
        if section:
            return f"{section} (p.{page + 1})"
        return f"{engine.filename} (p.{page + 1})"

    def _activate_session(
        self,
        session: ChatSession,
        *,
        sync_context: bool = True,
        session_summaries: Sequence[ChatSession | SessionSummary] | None = None,
    ) -> None:
        self._pending_chat_rebuild = False
        self._session_mgr.set_active(session)
        self._ai_service.bind_session(session)
        sidebar = self.query_one(AISidebar)
        sidebar.close_session_list()
        sidebar.update_session_bar(session)
        sidebar.rebuild_chat(session)
        if sync_context:
            self._update_sidebar_context()
        self._refresh_session_list(session_summaries)

    # ── Actions ──────────────────────────────────────────────────

    def _reader_action_blocked(self) -> bool:
        focused = self.focused
        if isinstance(focused, (Input, TextArea, ListView)):
            return True
        if isinstance(focused, Tree):
            try:
                return not self.query_one(TOCPanel).has_class("hidden")
            except Exception:
                return True
        return False

    def _reset_search_state(self, *, clear_viewer: bool = False) -> None:
        self._search_query = ""
        self._search_case_sensitive = False
        self._search_regex = False
        self._search_matches.clear()
        self._search_match_idx = -1
        if clear_viewer:
            self.query_one(PDFViewer).clear_search_highlight()

    def action_search(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_document_loaded"), severity="warning")
            return
        dialog = SearchDialog(
            initial_query=self._search_query,
            case_sensitive=self._search_case_sensitive,
            regex=self._search_regex,
        )
        self.push_screen(dialog, callback=self._on_search_result)

    def _on_search_result(self, result: SearchSelection | None) -> None:
        if self._search_worker and self._search_worker.is_running:
            self._search_worker.cancel()
        self._search_worker = None
        if result is None:
            return
        viewer = self.query_one(PDFViewer)

        self._search_query = result.query
        self._search_case_sensitive = result.case_sensitive
        self._search_regex = result.regex
        unique_pages = list(dict.fromkeys(page for page, _snippet in result.results))
        self._search_matches = unique_pages

        if result.page in unique_pages:
            self._search_match_idx = unique_pages.index(result.page)
        else:
            self._search_match_idx = 0 if unique_pages else -1

        viewer.set_search_highlight(
            result.query,
            case_sensitive=result.case_sensitive,
            regex=result.regex,
            refresh=False,
        )
        if self._search_matches and self._search_match_idx >= 0:
            viewer.set_search_status(f"[{self._search_match_idx + 1}/{len(self._search_matches)}]")
        viewer.go_to_page(result.page, record_history=True)

    def _dispatch_dialog_search(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        regex: bool = False,
        request_id: int | None = None,
    ) -> None:
        viewer = self.query_one(PDFViewer)
        engine = viewer.engine
        if not engine:
            return
        dialog = next(
            (s for s in reversed(self.screen_stack) if isinstance(s, SearchDialog)),
            None,
        )
        if dialog is None:
            return
        clean_query = query.strip()
        set_searching = getattr(dialog, "set_searching", None)
        if not clean_query:
            if self._search_worker and self._search_worker.is_running:
                self._search_worker.cancel()
                self._search_worker = None
            if callable(set_searching):
                set_searching(False)
            return
        if callable(set_searching):
            set_searching(True)
        self._search_worker = self._start_worker(
            partial(
                self._run_search,
                engine,
                clean_query,
                case_sensitive=case_sensitive,
                regex=regex,
                dialog=dialog,
                request_id=request_id,
            ),
            exclusive=True,
            group="pdf-search",
        )

    def on_search_dialog_search_requested(self, event: SearchDialog.SearchRequested) -> None:
        self._dispatch_dialog_search(
            event.query,
            case_sensitive=event.case_sensitive,
            regex=event.regex,
            request_id=getattr(event, "request_id", None),
        )

    def on_search_dialog_search_submitted(self, event: Any) -> None:
        self._dispatch_dialog_search(
            str(getattr(event, "query", "")),
            case_sensitive=bool(getattr(event, "case_sensitive", False)),
            regex=bool(getattr(event, "regex", False)),
            request_id=getattr(event, "request_id", None),
        )

    def on_search_dialog_live_query_changed(self, event: Any) -> None:
        self._dispatch_dialog_search(
            str(getattr(event, "query", "")),
            case_sensitive=bool(getattr(event, "case_sensitive", False)),
            regex=bool(getattr(event, "regex", False)),
            request_id=getattr(event, "request_id", None),
        )

    async def _run_search(
        self,
        engine: PDFEngine,
        query: str,
        *,
        case_sensitive: bool = False,
        regex: bool = False,
        dialog: SearchDialog | None = None,
        request_id: int | None = None,
    ) -> None:
        error_msg = ""
        results: list[tuple[int, str]] = []
        try:
            results = await asyncio.to_thread(
                partial(
                    engine.search_text,
                    query,
                    case_sensitive=case_sensitive,
                    regex=regex,
                )
            )
        except ValueError as exc:
            error_msg = str(exc)

        viewer = self.query_one(PDFViewer)
        if viewer.engine is not engine:
            return
        target = dialog or next(
            (s for s in reversed(self.screen_stack) if isinstance(s, SearchDialog)),
            None,
        )
        if target is None or target not in self.screen_stack:
            return
        if error_msg:
            target.show_error(error_msg, request_id=request_id)
        else:
            target.show_results(results, request_id=request_id)

    def action_go_to_page(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return
        self.push_screen(
            GoToPageScreen(viewer.engine.page_count),
            callback=self._on_goto_page,
        )

    def _on_goto_page(self, page: int | None) -> None:
        if page is not None:
            self.query_one(PDFViewer).go_to_page(page, record_history=True)

    def action_g_prefix(self) -> None:
        if self._reader_action_blocked():
            return
        if self._g_pending:
            self._g_pending = False
            if self._g_timer is not None:
                self._g_timer.stop()
                self._g_timer = None
            self.query_one(PDFViewer).first_page()
            return
        self._g_pending = True
        if self._g_timer is not None:
            self._g_timer.stop()
        self._g_timer = self.set_timer(_G_CHORD_TIMEOUT, self._trigger_go_to_page_dialog)

    def _trigger_go_to_page_dialog(self) -> None:
        self._g_timer = None
        if not self._g_pending:
            return
        self._g_pending = False
        self.action_go_to_page()

    def action_last_page(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).last_page()

    def action_next_match_or_page(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        if self._search_matches:
            self._search_match_idx = (self._search_match_idx + 1) % len(self._search_matches)
            viewer.set_search_status(f"[{self._search_match_idx + 1}/{len(self._search_matches)}]")
            viewer.go_to_page(
                self._search_matches[self._search_match_idx],
                record_history=True,
            )
        else:
            viewer.next_page()

    def action_prev_match(self) -> None:
        if self._reader_action_blocked() or not self._search_matches:
            return
        viewer = self.query_one(PDFViewer)
        self._search_match_idx = (self._search_match_idx - 1) % len(self._search_matches)
        viewer.set_search_status(f"[{self._search_match_idx + 1}/{len(self._search_matches)}]")
        viewer.go_to_page(
            self._search_matches[self._search_match_idx],
            record_history=True,
        )

    def action_clear_search(self) -> None:
        if self._reader_action_blocked():
            return
        if self._search_matches or self._search_query:
            self._reset_search_state(clear_viewer=True)

    def action_scroll_down(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_lines(3)

    def action_scroll_up(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_lines(-3)

    def action_half_page_down(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_half_page(1)

    def action_half_page_up(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_half_page(-1)

    def action_page_down(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_page(1)

    def action_page_up(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).scroll_page(-1)

    def action_jump_back(self) -> None:
        if isinstance(self.focused, (Input, TextArea)):
            return
        self.query_one(PDFViewer).jump_back()

    def action_jump_forward(self) -> None:
        if isinstance(self.focused, (Input, TextArea)):
            return
        self.query_one(PDFViewer).jump_forward()

    def action_zoom_in(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).zoom_in()

    def action_zoom_out(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).zoom_out()

    def action_zoom_reset(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).zoom_reset()

    def action_toggle_fit_mode(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).toggle_fit_mode()

    def action_pan_left(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        viewer.scroll_horizontal(-viewer._PAN_STEP)

    def action_pan_right(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        viewer.scroll_horizontal(viewer._PAN_STEP)

    def action_open_file(self) -> None:
        viewer = self.query_one(PDFViewer)
        recent = self._recent_files.list_recent()
        if viewer.engine:
            start_dir = viewer.engine.path.parent
        else:
            start_dir = Path(recent[0].path).parent if recent else Path.home()
        self.push_screen(
            FileDialog(start_dir=start_dir, recent_files=recent),
            callback=self._on_file_selected,
        )

    def action_toggle_bookmark(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_pdf_loaded"), severity="warning")
            return

        page = viewer.current_page
        title = self._default_bookmark_title(viewer.engine, page)
        added = self._bookmarks.toggle_bookmark(
            str(viewer.engine.path),
            page,
            title,
        )
        self._update_bookmark_indicator()
        if added:
            self.notify(t("app.bookmark_added", page=page + 1), severity="information")
        else:
            self.notify(t("app.bookmark_removed", page=page + 1), severity="information")

    def _selected_screen_text(self, viewer: PDFViewer | None = None) -> str:
        selected = (self.screen.get_selected_text() or "").strip()
        if not selected and viewer is not None:
            viewer_sel = getattr(viewer, "get_selected_text", None)
            if callable(viewer_sel):
                selected = str(viewer_sel() or "").strip()
        return selected

    def _build_edit_bookmark_screen(
        self,
        title: str,
        *,
        note: str = "",
        excerpt: str = "",
        paragraphs: Sequence[str] = (),
    ) -> EditBookmarkScreen:
        kwargs: dict[str, Any] = {"note": note, "excerpt": excerpt}
        if "paragraphs" in inspect.signature(EditBookmarkScreen.__init__).parameters:
            kwargs["paragraphs"] = paragraphs
        return EditBookmarkScreen(title, **kwargs)

    def action_yank_selection(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        selected = self._selected_screen_text(viewer)
        if not selected:
            self.notify(t("app.no_text_selected"), severity="warning")
            return
        self.copy_to_clipboard(selected)
        self.notify(t("app.copied_selection"), severity="information")

    def action_cycle_image_recolor(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        cycle_fn = getattr(viewer, "cycle_image_recolor", None)
        if callable(cycle_fn):
            new_mode = str(cycle_fn())
        else:
            order = ("none", "dark", "sepia")
            cur = self.config.ui.image_recolor
            idx = order.index(cur) if cur in order else 0
            new_mode = order[(idx + 1) % len(order)]
        self.config.ui.image_recolor = new_mode
        mode_key = f"viewer.recolor.{new_mode}"
        mode_label = t(mode_key) if has_translation(mode_key) else new_mode
        self.notify(t("app.image_recolor", mode=mode_label), severity="information")

    def action_show_help(self) -> None:
        if isinstance(self.screen, HelpScreen):
            self.screen.dismiss(None)
            return
        self.push_screen(HelpScreen(self.config.ui.keybindings))

    def get_palette_toc_entries(self) -> list[TOCEntry]:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return []
        if self._toc_entries:
            return list(self._toc_entries)
        return viewer.engine.get_toc()

    def get_palette_bookmarks(self) -> list[Bookmark]:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            return []
        return self._bookmarks.list_bookmarks(str(viewer.engine.path))

    def jump_to_document_page(self, page: int) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_document_loaded"), severity="warning")
            return
        if 0 <= page < viewer.engine.page_count:
            viewer.go_to_page(page, record_history=True)

    def run_quick_slash_command(self, raw_command: str) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_document_loaded"), severity="warning")
            return
        if self._ai_worker and self._ai_worker.is_running:
            self.notify(t("app.ai_in_progress"), severity="warning")
            return
        sidebar = self.query_one(AISidebar)
        if sidebar.has_class("hidden"):
            self.action_toggle_ai()
        parsed = parse_slash_command(raw_command)
        expanded = (parsed.expanded_prompt if parsed else "") or raw_command
        self.on_aisidebar_chat_message_sent(
            AISidebar.ChatMessageSent(expanded, raw_text=raw_command)
        )

    def action_edit_bookmark(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_document_loaded"), severity="warning")
            return

        book_path = str(viewer.engine.path)
        page = viewer.current_page
        bookmark = self._bookmarks.get_bookmark(book_path, page)
        initial_title = (
            bookmark.title if bookmark else self._default_bookmark_title(viewer.engine, page)
        )
        initial_note = bookmark.note if bookmark else ""
        initial_excerpt = bookmark.excerpt if bookmark else ""
        if not initial_excerpt:
            selected = self._selected_screen_text(viewer)
            if selected:
                initial_excerpt = selected
        get_paras = getattr(viewer, "get_current_page_paragraphs", None)
        paragraphs: Sequence[str] = get_paras() if callable(get_paras) else ()

        self.push_screen(
            self._build_edit_bookmark_screen(
                initial_title,
                note=initial_note,
                excerpt=initial_excerpt,
                paragraphs=paragraphs,
            ),
            callback=lambda res: self._on_bookmark_edited(book_path, page, res),
        )

    def action_show_bookmarks(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_pdf_loaded"), severity="warning")
            return
        bookmarks = self._bookmarks.list_bookmarks(str(viewer.engine.path))
        self.push_screen(
            BookmarksScreen(bookmarks),
            callback=self._on_bookmark_selected,
        )

    def action_export_notes(self) -> None:
        viewer = self.query_one(PDFViewer)
        if not viewer.engine:
            self.notify(t("app.no_document_loaded"), severity="warning")
            return
        book_path = str(viewer.engine.path)
        bookmarks = self._bookmarks.list_bookmarks(book_path)
        sessions = self._session_mgr.list_sessions(book_path)
        pinned_qa = 0
        total_qa = 0
        for session in sessions:
            for msg in session.messages:
                if msg.role == "assistant" and msg.content.strip():
                    total_qa += 1
                    if msg.pinned:
                        pinned_qa += 1
        default_out = str(default_export_path(book_path))
        title = viewer.engine.path.stem
        self.push_screen(
            ExportNotesScreen(default_out, len(bookmarks), pinned_qa, total_qa),
            callback=lambda res: self._on_export_notes(
                title=title,
                book_path=book_path,
                bookmarks=bookmarks,
                sessions=sessions,
                result=res,
            ),
        )

    def _on_export_notes(
        self,
        *,
        title: str,
        book_path: str,
        bookmarks: list[Bookmark],
        sessions: list[ChatSession],
        result: ExportNotesResult | None,
    ) -> None:
        if not result:
            return
        try:
            written = export_book_notes(
                Path(result.output_path),
                title=title,
                book_path=book_path,
                bookmarks=bookmarks,
                sessions=sessions,
                include_bookmarks=result.include_bookmarks,
                only_pinned_qa=result.only_pinned_qa,
            )
        except OSError as exc:
            self.notify(t("app.export_failed", error=exc), severity="error")
            return
        self.notify(
            t("app.export_succeeded", path=_escape_markup(str(written))),
            severity="information",
        )

    def _on_bookmark_selected(self, result) -> None:
        if result is None:
            return
        if isinstance(result, BookmarkAction):
            viewer = self.query_one(PDFViewer)
            if not viewer.engine:
                return
            book_path = str(viewer.engine.path)
            if result.action == "export":
                self.action_export_notes()
            elif result.action == "delete":
                removed = self._bookmarks.remove_bookmark(book_path, result.page)
                if removed:
                    self._update_bookmark_indicator()
                    self.notify(
                        t("app.bookmark_removed", page=result.page + 1),
                        severity="information",
                    )
            elif result.action == "edit":
                bookmark = self._bookmarks.get_bookmark(book_path, result.page)
                if bookmark:
                    paragraphs: Sequence[str] = ()
                    if result.page == viewer.current_page:
                        get_paras = getattr(viewer, "get_current_page_paragraphs", None)
                        if callable(get_paras):
                            paragraphs = get_paras()
                    self.push_screen(
                        self._build_edit_bookmark_screen(
                            bookmark.title,
                            note=bookmark.note,
                            excerpt=bookmark.excerpt,
                            paragraphs=paragraphs,
                        ),
                        callback=lambda res: self._on_bookmark_edited(
                            book_path,
                            result.page,
                            res,
                        ),
                    )
            return
        self.query_one(PDFViewer).go_to_page(result, record_history=True)

    def _on_bookmark_edited(
        self,
        book_path: str,
        page: int,
        result: BookmarkEditResult | None,
    ) -> None:
        if not result:
            return
        self._bookmarks.upsert_note(
            book_path,
            page,
            result.title,
            result.note,
            result.excerpt,
        )
        self._update_bookmark_indicator()
        self.notify(
            t("app.bookmark_note_saved", page=page + 1),
            severity="information",
        )

    def _on_file_selected(self, path: Path | None) -> None:
        if path:
            self._open_pdf(path)

    def action_toggle_toc(self) -> None:
        toc = self.query_one(TOCPanel)
        toc.toggle()
        if toc.has_class("hidden"):
            self.query_one("#pdf-scroll").focus()
        else:
            sidebar = self.query_one(AISidebar)
            if not sidebar.has_class("hidden"):
                sidebar.clamp_to_available_width()
            clamp_toc = getattr(toc, "clamp_to_available_width", None)
            if callable(clamp_toc):
                clamp_toc()
            self._sync_active_chapter()

    def action_toggle_ai(self) -> None:
        sidebar = self.query_one(AISidebar)
        sidebar.toggle()
        if sidebar.has_class("hidden"):
            self.query_one("#pdf-scroll").focus()
        else:
            sidebar.clamp_to_available_width()
            self._refresh_session_list()
            if (
                not self._explicit_config
                and not self._setup_wizard_shown
                and not AppConfig.has_config_file()
                and not self.config.is_ai_configured()
            ):
                self._setup_wizard_shown = True
                self.push_screen(
                    ModelConfigScreen(
                        self.config.ai,
                        is_first_run=True,
                        save_path=self.config.save_target_path,
                    ),
                    callback=self._on_model_configured,
                )

    def action_toggle_view(self) -> None:
        self._auto_switched_image_for_cbz = False
        self.query_one(PDFViewer).toggle_view_mode()

    def action_toggle_layout(self) -> None:
        if self._reader_action_blocked():
            return
        viewer = self.query_one(PDFViewer)
        viewer.toggle_layout()
        if viewer.page_layout == PageLayout.SPREAD and viewer.effective_layout == PageLayout.SINGLE:
            self.notify(
                t("app.spread_narrow_fallback", min_width=viewer.effective_spread_min_width),
                severity="information",
            )

    def action_toggle_cover_page(self) -> None:
        if self._reader_action_blocked():
            return
        if not self.query_one(PDFViewer).toggle_cover_page():
            self.notify(t("app.enable_spread_first"), severity="information")

    def action_toggle_scroll(self) -> None:
        if not self.query_one(PDFViewer).toggle_scroll_mode():
            self.notify(
                t("app.continuous_requires_single"),
                severity="information",
            )

    def action_next_page(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).next_page()

    def action_prev_page(self) -> None:
        if self._reader_action_blocked():
            return
        self.query_one(PDFViewer).prev_page()
