"""Integration tests for AuraApp and modal screens."""

from __future__ import annotations

import asyncio
import io
import sqlite3
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
from PIL import Image
from textual.events import MouseMove, Resize
from textual.geometry import Region, Size
from textual.widgets import Checkbox, Footer, Header, Input, Label, ListView, TextArea

from aura.ai_service import ContextScope
from aura.app import AuraApp
from aura.bookmarks import Bookmark
from aura.config import AIConfig, AppConfig, EmbeddingConfig, UIConfig
from aura.pdf_engine import PDFEngine
from aura.rag import RetrievedChunk
from aura.session import ChatMessage, SessionManager
from aura.storage import AuraDatabase
from aura.widgets.ai_sidebar import (
    AISidebar,
    ChatBubble,
    ChatInput,
    CitationChip,
    PinChip,
    SessionItem,
    SidebarDragHandle,
)
from aura.widgets.file_dialog import FileDialog, RecentFileItem
from aura.widgets.help_screen import HelpScreen
from aura.widgets.modals import (
    BookmarksScreen,
    ConfirmDeleteScreen,
    EditBookmarkScreen,
    ExportNotesScreen,
    GoToPageScreen,
    ModelConfigResult,
    ModelConfigScreen,
    RenameSessionScreen,
)
from aura.widgets.pdf_viewer import (
    PageIndicator,
    PageLayout,
    PDFViewer,
    ScrollMode,
    ViewMode,
    ZoomMode,
)
from aura.widgets.search_dialog import SearchDialog, SearchResult
from aura.widgets.toc_panel import ResizeHandle, TOCPanel


def _create_sample_pdf(path: Path, pages: int = 4) -> Path:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Chapter {i + 1}\n\nUnique keyword page_{i + 1} content [1].")
    doc.set_toc([[1, "Intro [sec]", 1], [1, "Body", 3]])
    doc.save(str(path))
    doc.close()
    return path


async def _wait_for_zoom_flush(pilot, viewer: PDFViewer, timeout: float = 3.0) -> None:
    if viewer._zoom_timer is None:
        await pilot.pause()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while (
        viewer._zoom_timer is not None
        or viewer._image_render_in_flight
        or viewer._image_render_pending
    ) and loop.time() < deadline:
        if viewer._zoom_timer is not None:
            await pilot.pause(0.02)
        else:
            await viewer.app.workers.wait_for_complete()
            await pilot.pause()
    assert viewer._zoom_timer is None
    await viewer.app.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for_page_settle(pilot, viewer: PDFViewer, timeout: float = 3.0) -> None:
    await pilot.pause()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while (
        viewer._pending_render
        or viewer._image_render_in_flight
        or viewer._image_render_pending
        or bool(viewer._loading_pages)
    ) and loop.time() < deadline:
        if viewer._pending_render:
            await pilot.pause(0.02)
        else:
            await viewer.app.workers.wait_for_complete()
            await pilot.pause()
    assert not viewer._pending_render
    await viewer.app.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for_resize_settle(pilot, viewer: PDFViewer, timeout: float = 3.0) -> None:
    await pilot.pause()
    await pilot.pause()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while (
        viewer._resize_timer is not None
        or viewer._pending_render
        or viewer._image_render_in_flight
        or viewer._image_render_pending
        or bool(viewer._loading_pages)
    ) and loop.time() < deadline:
        if viewer._resize_timer is not None or viewer._pending_render:
            await pilot.pause(0.02)
        else:
            await viewer.app.workers.wait_for_complete()
            await pilot.pause()
    assert viewer._resize_timer is None
    await viewer.app.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for_scroll_settle(pilot, viewer: PDFViewer, timeout: float = 3.0) -> None:
    await pilot.pause()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while (
        viewer._scroll_check_scheduled or bool(viewer._loading_pages)
    ) and loop.time() < deadline:
        if viewer._scroll_check_scheduled:
            await pilot.pause()
        else:
            await viewer.app.workers.wait_for_complete()
            await pilot.pause()
    assert not viewer._scroll_check_scheduled
    await viewer.app.workers.wait_for_complete()
    await pilot.pause()


@pytest.fixture()
def isolated_aura_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setattr("aura.storage._DEFAULT_DB_PATH", tmp_path / "aura.db")
    monkeypatch.setattr("aura.storage._LEGACY_DIR", tmp_path / "legacy")
    monkeypatch.setattr("aura.bookmarks._DEFAULT_PATH", tmp_path / "bookmarks.json")
    monkeypatch.setattr("aura.recent_files._DEFAULT_PATH", tmp_path / "recent.json")
    monkeypatch.setattr("aura.session._DEFAULT_DIR", tmp_path / "sessions")
    monkeypatch.setattr("aura.rag._INDEX_DIR", tmp_path / "indexes")
    monkeypatch.setattr("aura.config.USER_CONFIG_PATH", tmp_path / "aura.toml")
    monkeypatch.setattr("aura.config.DEFAULT_CONFIG_PATHS", [tmp_path / "aura.toml"])
    return tmp_path


class TestAuraAppIntegration:
    def test_launch_and_vim_arrow_navigation(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "sample.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.build_index",
                    AsyncMock(return_value=4),
                ),
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()
                    viewer = app.query_one(PDFViewer)
                    assert viewer.engine is not None
                    assert viewer.current_page == 0

                    await pilot.press("l")
                    await pilot.pause()
                    assert viewer.current_page == 1

                    await pilot.press("n")
                    await pilot.pause()
                    assert viewer.current_page == 2

                    await pilot.press("h")
                    await pilot.pause()
                    assert viewer.current_page == 1

                    await pilot.press("b")
                    await pilot.pause()
                    assert viewer.current_page == 0

                    # Navigate forward so debounced progress save is pending, then unmount flushes it
                    await pilot.press("l")
                    await pilot.pause()
                    assert viewer.current_page == 1

                # Verify unmount flushed progress to session and recent files
                recent = app._recent_files.list_recent()
                assert len(recent) == 1
                assert recent[0].current_page == 1
                sessions = app._session_mgr.list_sessions(str(pdf_path))
                assert len(sessions) == 1
                assert sessions[0].current_page == 1

        asyncio.run(_run())

    def test_modals_render_brackets_without_markup_error(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "brackets_[1].pdf", pages=2)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )
        evil = "[bold red]bad[/] [unclosed"

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=2),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Bookmark modal with bracket-heavy title
                    bm = Bookmark(
                        book_path=str(pdf_path),
                        page=0,
                        title=evil,
                        created_at="2026-01-01T00:00:00Z",
                    )
                    app.push_screen(BookmarksScreen([bm]))
                    await pilot.pause()
                    assert isinstance(app.screen, BookmarksScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    # ConfirmDeleteScreen modal with bracket-heavy title
                    app.push_screen(ConfirmDeleteScreen(evil))
                    await pilot.pause()
                    assert isinstance(app.screen, ConfirmDeleteScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    # EditBookmarkScreen and RenameSessionScreen
                    app.push_screen(EditBookmarkScreen(evil))
                    await pilot.pause()
                    assert isinstance(app.screen, EditBookmarkScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    app.push_screen(RenameSessionScreen(evil))
                    await pilot.pause()
                    assert isinstance(app.screen, RenameSessionScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    # SearchDialog with bracket-heavy snippet & FileDialog with bracket-heavy recent path
                    sd = SearchDialog()
                    app.push_screen(sd)
                    await pilot.pause()
                    sd.show_results([(0, evil)])
                    await pilot.pause()
                    assert len(list(sd.query(SearchResult))) == 1
                    await pilot.press("escape")
                    await pilot.pause()

                    recent = app._recent_files.list_recent()
                    fd = FileDialog(start_dir=isolated_aura_env, recent_files=recent)
                    app.push_screen(fd)
                    await pilot.pause()
                    assert len(list(fd.query(RecentFileItem))) >= 1
                    await pilot.press("escape")
                    await pilot.pause()

        asyncio.run(_run())

    def test_rag_failure_enables_current_page_fallback_and_slash_context(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "fallback.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )
        captured_calls: list[dict[str, str]] = []

        def _fake_stream(user_input: str, rag_context: str = "", page_context: str = ""):
            captured_calls.append(
                {
                    "user_input": user_input,
                    "rag_context": rag_context,
                    "page_context": page_context,
                }
            )

            async def _gen():
                yield "Summary [1] ok."

            return _gen()

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=False, ready=False, stale=False, chunk_count=0
                    ),
                ),
                patch(
                    "aura.rag.RAGService.build_index",
                    AsyncMock(side_effect=RuntimeError("Ollama down")),
                ),
                patch(
                    "aura.rag.RAGService.has_index_async",
                    AsyncMock(return_value=False),
                ),
                patch.object(AuraApp, "_maybe_compress_session", AsyncMock(return_value=None)),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                with patch.object(app._ai_service, "stream_response", side_effect=_fake_stream):
                    async with app.run_test() as pilot:
                        if app._open_worker:
                            await app._open_worker.wait()
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        sidebar = app.query_one(AISidebar)
                        ai_input = sidebar.query_one("#ai-input", ChatInput)
                        rag_label = sidebar.query_one("#rag-status", Label)

                        assert ai_input.disabled is False
                        assert sidebar._ready_for_questions is True
                        assert not rag_label.has_class("ready")
                        assert "current-page mode" in str(rag_label.content).lower()

                        # Go to page 2 (0-indexed 1) and send /summary
                        await pilot.press("l")
                        await pilot.pause()
                        assert app.query_one(PDFViewer).current_page == 1

                        await pilot.press("a")
                        await pilot.pause()
                        ai_input.value = "/summary"
                        sidebar._handle_input_submit()
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        assert len(captured_calls) == 1
                        assert captured_calls[0]["rag_context"] == ""
                        assert "page_2" in captured_calls[0]["page_context"]

        asyncio.run(_run())

    def test_async_search_dialog_navigates_to_match(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "search.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=3),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()
                    await pilot.press("slash")
                    await pilot.pause()
                    assert isinstance(app.screen, SearchDialog)

                    search_input = app.screen.query_one("#search-input", Input)
                    search_input.value = "page_3"
                    await pilot.press("enter")
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    results_lv = app.screen.query_one("#search-results", ListView)
                    assert results_lv.display is True
                    assert len(results_lv.children) == 1

                    results_lv.focus()
                    await pilot.pause()
                    await pilot.press("down")
                    await pilot.press("enter")
                    await pilot.pause()
                    assert app.query_one(PDFViewer).current_page == 2

        asyncio.run(_run())

    def test_async_open_resumes_initial_page_cancels_stale_and_handles_invalid_pdf(
        self, isolated_aura_env: Path
    ):
        pdf_a = _create_sample_pdf(isolated_aura_env / "book_a.pdf", pages=5)
        pdf_b = _create_sample_pdf(isolated_aura_env / "book_b.pdf", pages=10)
        bad_pdf = isolated_aura_env / "corrupt.pdf"
        bad_pdf.write_text("not a pdf")
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=10),
            ):
                app = AuraApp(config=config)
                # Pre-create session for pdf_b resuming on page 6 (0-indexed).
                session_b = app._session_mgr.create_session(str(pdf_b))
                session_b.current_page = 6
                app._session_mgr.save_session(session_b)

                rendered_pages: list[int] = []
                orig_get_md = PDFEngine.get_page_markdown

                def _spy_get_md(self: PDFEngine, page_num: int) -> str:
                    if self.filename == "book_b.pdf":
                        rendered_pages.append(page_num)
                    return orig_get_md(self, page_num)

                with patch.object(PDFEngine, "get_page_markdown", _spy_get_md):
                    async with app.run_test() as pilot:
                        # Trigger rapid sequential opens: pdf_a then pdf_b; pdf_a must be discarded.
                        app._open_pdf(pdf_a)
                        app._open_pdf(pdf_b)
                        if app._open_worker:
                            await app._open_worker.wait()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        viewer = app.query_one(PDFViewer)
                        assert viewer.engine is not None
                        assert viewer.engine.path == pdf_b
                        assert viewer.current_page == 6
                        # Page 0 must not be rendered before resuming to page 6.
                        assert 0 not in rendered_pages
                        assert 6 in rendered_pages

                        # Opening an invalid PDF notifies and restores active pdf_b state.
                        with patch.object(app, "notify") as mock_notify:
                            app._open_pdf(bad_pdf)
                            if app._open_worker:
                                await app._open_worker.wait()
                            await pilot.pause()
                            mock_notify.assert_called()
                            assert "Failed to open PDF" in mock_notify.call_args.args[0]
                            assert viewer.engine.path == pdf_b

        asyncio.run(_run())

    def test_jump_history_vim_navigation_and_gg_g_chord(self, isolated_aura_env: Path):
        doc = pymupdf.open()
        for i in range(6):
            pg = doc.new_page()
            body = "\n\n".join(
                f"Page {i + 1} paragraph {ln} with enough words to wrap across terminal rows."
                for ln in range(30)
            )
            rc = pg.insert_textbox(pymupdf.Rect(50, 50, 545, 790), body, fontsize=9)
            assert rc >= 0
        pdf_path = isolated_aura_env / "vim_nav.pdf"
        doc.save(str(pdf_path))
        doc.close()

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=6),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(80, 20)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    scroll = viewer.query_one("#pdf-scroll")
                    assert viewer.current_page == 0

                    # Vim line & half-page scroll
                    await pilot.press("j")
                    await pilot.pause()
                    assert scroll.scroll_y > 0
                    await pilot.press("ctrl+d")
                    await pilot.pause()
                    mid_y = scroll.scroll_y
                    await pilot.press("ctrl+u")
                    await pilot.pause()
                    assert scroll.scroll_y < mid_y
                    await pilot.press("k")
                    await pilot.pause()

                    # G jumps to last page, gg jumps to first page
                    await pilot.press("G")
                    await pilot.pause()
                    assert viewer.current_page == 5

                    with patch("aura.app._G_CHORD_TIMEOUT", 60.0):
                        await pilot.press("g")
                        await pilot.press("g")
                        await pilot.pause()
                    assert viewer.current_page == 0

                    # Jump history Ctrl+o / Ctrl+i
                    await pilot.press("ctrl+o")
                    await pilot.pause()
                    assert viewer.current_page == 5

                    await pilot.press("ctrl+i")
                    await pilot.pause()
                    assert viewer.current_page == 0

                    # Single g opens GoToPageScreen after chord timeout
                    await pilot.press("g")
                    await asyncio.sleep(0.4)
                    await pilot.pause()
                    assert isinstance(app.screen, GoToPageScreen)
                    await pilot.press("escape")
                    await pilot.pause()

        asyncio.run(_run())

    def test_search_options_highlight_and_match_navigation(self, isolated_aura_env: Path):
        doc = pymupdf.open()
        texts = [
            "Intro page without token",
            "Page two has Match_101 token",
            "Page three has match_202 lowercase",
            "Page four has Match_303 token",
        ]
        for text in texts:
            pg = doc.new_page()
            pg.insert_text((72, 72), text)
        pdf_path = isolated_aura_env / "search_phase2.pdf"
        doc.save(str(pdf_path))
        doc.close()

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    await pilot.press("slash")
                    await pilot.pause()
                    assert isinstance(app.screen, SearchDialog)

                    # Enable Case sensitive and Regex
                    app.screen.query_one("#opt-case", Checkbox).value = True
                    app.screen.query_one("#opt-regex", Checkbox).value = True
                    search_input = app.screen.query_one("#search-input", Input)

                    # Invalid regex reports error without crashing
                    search_input.value = "[bad"
                    await pilot.press("enter")
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    err_label = app.screen.query_one("#no-results", Label)
                    assert err_label.display is True
                    assert "Invalid regex" in str(err_label.content)

                    # Valid case-sensitive regex matches only pages 1 and 3 (not lowercase page 2)
                    search_input.value = r"Match_\d+"
                    await pilot.press("enter")
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    results_lv = app.screen.query_one("#search-results", ListView)
                    assert results_lv.display is True
                    assert len(results_lv.children) == 2

                    results_lv.focus()
                    await pilot.pause()
                    await pilot.press("down")
                    await pilot.press("enter")
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert viewer.current_page == 1
                    assert viewer._search_query == r"Match_\d+"
                    indicator = viewer.query_one(PageIndicator)
                    assert indicator.search_status == "[1/2]"

                    # n cycles forward to page 3, N cycles back to page 1
                    await pilot.press("n")
                    await pilot.pause()
                    assert viewer.current_page == 3
                    assert indicator.search_status == "[2/2]"

                    await pilot.press("N")
                    await pilot.pause()
                    assert viewer.current_page == 1
                    assert indicator.search_status == "[1/2]"

                    # Escape clears search, returning n to normal next_page
                    await pilot.press("escape")
                    await pilot.pause()
                    assert viewer._search_query == ""
                    assert indicator.search_status == ""

                    await pilot.press("n")
                    await pilot.pause()
                    assert viewer.current_page == 2

        asyncio.run(_run())

    def test_image_zoom_shortcuts_and_cbz_auto_image_mode(self, isolated_aura_env: Path):
        cbz_path = isolated_aura_env / "comic.cbz"
        buf = io.BytesIO()
        Image.new("RGB", (120, 160), (20, 160, 80)).save(buf, format="PNG")
        with zipfile.ZipFile(cbz_path, "w") as zf:
            zf.writestr("001.png", buf.getvalue())

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=1),
            ):
                app = AuraApp(file_path=cbz_path, config=config)
                async with app.run_test(size=(80, 24)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    indicator = viewer.query_one(PageIndicator)
                    assert viewer.view_mode == ViewMode.IMAGE
                    assert indicator.zoom_label == "FIT-P"

                    # '-' at FIT-P stays at centered minimum FIT-P
                    await pilot.press("minus")
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_PAGE

                    # Repeated '+' steps smoothly by 5% up to FIT-W and stays bounded safely
                    first_scale = round(
                        min(
                            0.95,
                            int((viewer._effective_image_zoom_scale() + 1e-6) / 0.05 + 1) * 0.05,
                        ),
                        2,
                    )
                    scale = first_scale
                    while scale < 1.0 - 1e-6:
                        await pilot.press("plus")
                        await pilot.pause()
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == scale
                        scale = round(scale + 0.05, 2)

                    # '+' at 95% snaps to FIT-W and stays bounded at 100% viewport width
                    scroll = viewer.query_one("#pdf-scroll")
                    for _ in range(5):
                        await pilot.press("plus")
                    await _wait_for_zoom_flush(pilot, viewer)
                    assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                    assert indicator.zoom_label == "FIT-W"
                    assert scroll.max_scroll_x == 0
                    avail = viewer._stable_image_cols(scroll.size.width, scroll)
                    assert viewer.query_one("#pdf-image").region.width <= avail

                    # '-' from FIT-W steps smoothly to 95%
                    await pilot.press("minus")
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.CUSTOM
                    assert viewer._zoom_scale == 0.95
                    assert indicator.zoom_label == "95%"

                    # '0' resets to FIT-P, 'f' cycles FIT-P -> FIT-W (-> FIT-H) -> FIT-P
                    await pilot.press("0")
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                    assert indicator.zoom_label == "FIT-P"

                    await pilot.press("f")
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                    assert indicator.zoom_label == "FIT-W"

                    await pilot.press("f")
                    await pilot.pause()
                    if viewer._zoom_mode == ZoomMode.FIT_HEIGHT:
                        assert indicator.zoom_label == "FIT-H"
                        await pilot.press("f")
                        await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                    assert indicator.zoom_label == "FIT-P"

        asyncio.run(_run())

    def test_citation_jump_scope_switching_and_vision_query(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "phase3.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )
        calls: list[dict] = []

        def _fake_stream(
            user_input: str,
            rag_context: str = "",
            page_context: str = "",
            **kwargs,
        ):
            calls.append(
                {
                    "user_input": user_input,
                    "rag_context": rag_context,
                    "page_context": page_context,
                    "kwargs": kwargs,
                }
            )

            async def _gen():
                yield "Answer references [p.4]."

            return _gen()

        async def _run():
            retrieved = [
                RetrievedChunk(
                    text="Book chunk from page four",
                    page_num=3,
                    section="Body",
                    distance=0.05,
                )
            ]
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch(
                    "aura.rag.RAGService.has_index_async",
                    AsyncMock(return_value=True),
                ),
                patch(
                    "aura.rag.RAGService.retrieve",
                    AsyncMock(return_value=retrieved),
                ),
                patch.object(AuraApp, "_maybe_compress_session", AsyncMock(return_value=None)),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                with patch.object(app._ai_service, "stream_response", side_effect=_fake_stream):
                    async with app.run_test() as pilot:
                        if app._open_worker:
                            await app._open_worker.wait()
                        await pilot.pause()

                        viewer = app.query_one(PDFViewer)
                        sidebar = app.query_one(AISidebar)
                        ai_input = sidebar.query_one("#ai-input", ChatInput)

                        # Open sidebar and ask in Book scope -> RAG + citation jump to p.4
                        await pilot.press("a")
                        await pilot.pause()
                        ai_input.value = "Where is page_4?"
                        sidebar._handle_input_submit()
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        assert "Book chunk from page four" in calls[-1]["rag_context"]
                        chips = list(sidebar.query(CitationChip))
                        assert len(chips) == 1
                        chips[0].on_click()
                        await pilot.pause()
                        assert viewer.current_page == 3

                        # Jump history goes back to page 0 after citation jump
                        sidebar.blur()
                        app.query_one("#pdf-scroll").focus()
                        await pilot.pause()
                        await pilot.press("ctrl+o")
                        await pilot.pause()
                        assert viewer.current_page == 0

                        # Chapter scope injects section pages [0, 2) for "Intro [sec]"
                        await pilot.press("a")
                        await pilot.pause()
                        sidebar.action_cycle_scope()
                        ai_input.value = "Summarize section"
                        sidebar._handle_input_submit()
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert "page_1" in calls[-1]["page_context"]
                        assert "page_2" in calls[-1]["page_context"]
                        assert (
                            "Current chapter content" in calls[-1]["kwargs"]["page_context_label"]
                        )

                        # /vision renders current page image and sends data URL
                        ai_input.value = "/vision explain diagram"
                        sidebar._handle_input_submit()
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert calls[-1]["kwargs"]["image_data_url"].startswith(
                            "data:image/png;base64,"
                        )

        asyncio.run(_run())

    def test_first_run_setup_wizard_and_runtime_model_switch(
        self, isolated_aura_env: Path, monkeypatch: pytest.MonkeyPatch
    ):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        pdf_path = _create_sample_pdf(isolated_aura_env / "wizard.pdf", pages=2)

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=2),
            ):
                app = AuraApp(file_path=pdf_path)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # First-run opening AI sidebar pushes ModelConfigScreen wizard
                    await pilot.press("a")
                    await pilot.pause()
                    assert isinstance(app.screen, ModelConfigScreen)

                    app.screen.query_one("#cfg-provider", Input).value = "ollama"
                    app.screen.query_one("#cfg-model", Input).value = "qwen2.5"
                    app.screen.query_one("#cfg-save", Checkbox).value = True
                    await pilot.click("#cfg-apply")
                    await pilot.pause()

                    assert app.config.ai.provider == "ollama"
                    assert app.config.ai.model == "qwen2.5"
                    assert app.config.embedding.provider == "ollama"
                    assert app.config.embedding.model == "nomic-embed-text"
                    assert app._ai_service.model_name == "ollama/qwen2.5"
                    saved_toml = isolated_aura_env / "aura.toml"
                    assert saved_toml.exists()
                    assert AppConfig.load(saved_toml).embedding.provider == "ollama"

                    # Subsequent /model opens switcher without first-run wizard hint
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/model"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert isinstance(app.screen, ModelConfigScreen)
                    app.screen.query_one("#cfg-provider", Input).value = "openai"
                    app.screen.query_one("#cfg-model", Input).value = "gpt-4o"
                    app.screen.query_one("#cfg-save", Checkbox).value = False
                    await pilot.click("#cfg-apply")
                    await pilot.pause()
                    assert app._ai_service._config.resolved_model == "gpt-4o"

        asyncio.run(_run())

    def test_bookmark_notes_pinning_and_markdown_export(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "study.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _fake_acompletion(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="Pinned answer [p.1]."))]
                )

            return _gen()

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=3
                    ),
                ),
                patch(
                    "aura.rag.RAGService.has_index_async",
                    AsyncMock(return_value=False),
                ),
                patch("aura.ai_service.acompletion", side_effect=_fake_acompletion),
                patch.object(AuraApp, "_maybe_compress_session", AsyncMock(return_value=None)),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Press M to create/edit bookmark note & excerpt on current page
                    await pilot.press("M")
                    await pilot.pause()
                    assert isinstance(app.screen, EditBookmarkScreen)
                    app.screen.query_one("#bookmark-title-input", Input).value = "Key Section"
                    app.screen.query_one("#bookmark-note-input", TextArea).load_text(
                        "My study note"
                    )
                    excerpt_widget = app.screen.query_one("#bookmark-excerpt-input")
                    if isinstance(excerpt_widget, TextArea):
                        excerpt_widget.load_text("Verbatim quote")
                    else:
                        assert isinstance(excerpt_widget, Input)
                        excerpt_widget.value = "Verbatim quote"
                    await pilot.click("#bookmark-save")
                    await pilot.pause()

                    bms = app._bookmarks.list_bookmarks(str(pdf_path))
                    assert len(bms) == 1
                    assert bms[0].note == "My study note"
                    assert bms[0].excerpt == "Verbatim quote"

                    # Ask AI a question, then pin the answer via PinChip
                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "Summarize page 1"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    pin_chip = sidebar.query_one(PinChip)
                    pin_chip.on_click()
                    await pilot.pause()
                    session = app._session_mgr.active_session
                    assert session is not None
                    assert session.messages[-1].pinned is True

                    # Return focus to reader and press E to export Markdown
                    app.query_one("#pdf-scroll").focus()
                    await pilot.pause()
                    await pilot.press("a")
                    await pilot.pause()
                    await pilot.press("E")
                    await pilot.pause()
                    assert isinstance(app.screen, ExportNotesScreen)
                    export_path = isolated_aura_env / "study_notes.md"
                    app.screen.query_one("#export-path", Input).value = str(export_path)
                    await pilot.click("#export-confirm")
                    await pilot.pause()

                    assert export_path.exists()
                    content = export_path.read_text(encoding="utf-8")
                    assert "Key Section" in content
                    assert "My study note" in content
                    assert "> Verbatim quote" in content
                    assert "Pinned answer [p.1]." in content

        asyncio.run(_run())

    def test_custom_theme_keymap_and_runtime_theme_command(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "themed.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(
                theme="textual-dark",
                colors={"primary": "#7AA2F7", "accent": "#7DCFFF"},
                keybindings={"next_page": "space"},
            ),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Custom colors registered & applied automatically
                    assert "custom" in app.available_themes
                    assert app.theme == "custom"

                    # Rebound next_page -> space works
                    viewer = app.query_one(PDFViewer)
                    assert viewer.current_page == 0
                    await pilot.press("space")
                    await pilot.pause()
                    assert viewer.current_page == 1

                    # Runtime /theme command switches to built-in nord theme
                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/theme nord"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert app.theme == "nord"
                    assert app.config.ui.theme == "nord"

        asyncio.run(_run())

    def test_invalid_theme_sidebar_keymap_prestream_error_and_clear_reset(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "audit.pdf", pages=2)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(
                theme="custom",
                colors={"primary": "not-a-valid-color"},
                keybindings={"ai_cycle_scope": "f2"},
            ),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=2
                    ),
                ),
                patch.object(
                    PDFEngine,
                    "render_page_image",
                    side_effect=RuntimeError("render boom"),
                ),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Startup stays alive on invalid [ui.colors]
                    assert app.is_running is True

                    # Remapped AISidebar binding f2 cycles scope
                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    assert sidebar.context_scope == ContextScope.BOOK
                    await pilot.press("f2")
                    await pilot.pause()
                    assert sidebar.context_scope == ContextScope.CHAPTER

                    # Pre-stream exception inside _run_ai_query surfaces an error bubble
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/vision inspect chart"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    err_bubbles = [b for b in sidebar.query(".error-msg")]
                    assert len(err_bubbles) == 1

                    # __clear__ resets session stats and status line compressed flag
                    app._ai_service._session_usage.total_tokens = 250
                    app._ai_service._rounds_since_compress = 4
                    assert app._session_mgr.active_session is not None
                    app._session_mgr.active_session.compressed_summary = "Old summary"
                    sidebar.action_clear_chat()
                    await pilot.pause()
                    assert app._ai_service.session_usage.total_tokens == 0
                    assert app._ai_service._rounds_since_compress == 0
                    assert "compressed" not in str(sidebar.query_one("#status-line", Label).content)

        asyncio.run(_run())

    def test_failed_open_preserves_active_rag_worker_and_scanned_pdf_fallback(
        self, isolated_aura_env: Path
    ):
        pdf_a = _create_sample_pdf(isolated_aura_env / "good_a.pdf", pages=3)
        bad_pdf = isolated_aura_env / "broken_b.pdf"
        bad_pdf.write_text("not a valid pdf")

        # Create a 1-page scanned-style PDF with no extractable text (blank/image only)
        scanned_pdf = isolated_aura_env / "scanned.pdf"
        sdoc = pymupdf.open()
        sdoc.new_page()
        sdoc.save(str(scanned_pdf))
        sdoc.close()

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            gate = asyncio.Event()
            call_num = 0

            async def _gated_build_index(
                self, engine, book_path, on_progress=None, cancel_event=None
            ):
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    await gate.wait()
                    if cancel_event is not None and cancel_event.is_set():
                        return 0
                    return 3
                return 0

            def _fake_status(self, book_path: str):
                if Path(book_path).name == "good_a.pdf" and gate.is_set():
                    return SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=3)
                return SimpleNamespace(exists=False, ready=False, stale=False, chunk_count=0)

            with (
                patch("aura.rag.RAGService.get_index_status", _fake_status),
                patch("aura.rag.RAGService.build_index", _gated_build_index),
            ):
                app = AuraApp(file_path=pdf_a, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    assert app._rag_worker is not None
                    assert app._rag_worker.is_running
                    cancel_ev = app._rag_cancel_event
                    assert cancel_ev is not None
                    assert not cancel_ev.is_set()

                    # Attempt to open corrupt Book B -> must NOT cancel Book A's RAG worker
                    with patch.object(app, "notify") as mock_notify:
                        app._open_pdf(bad_pdf)
                        if app._open_worker:
                            await app._open_worker.wait()
                        await pilot.pause()
                        mock_notify.assert_called()
                        assert "Failed to open PDF" in mock_notify.call_args.args[0]

                    assert app.query_one(PDFViewer).engine.path == pdf_a
                    assert app._rag_worker is not None
                    assert app._rag_worker.is_running
                    assert app._rag_cancel_event is cancel_ev
                    assert not cancel_ev.is_set()

                    # Release Book A's indexing -> #ai-input becomes enabled
                    gate.set()
                    await app._rag_worker.wait()
                    await pilot.pause()

                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    rag_label = sidebar.query_one("#rag-status", Label)
                    assert ai_input.disabled is False
                    assert sidebar._ready_for_questions is True
                    assert "Index ready (3 chunks)" in str(rag_label.content)

                    # Now open scanned/0-chunk PDF -> fallback current-page mode, NOT "Index ready"
                    app._open_pdf(scanned_pdf)
                    if app._open_worker:
                        await app._open_worker.wait()
                    if app._rag_worker:
                        await app._rag_worker.wait()
                    await pilot.pause()

                    assert "No extractable text (current-page mode)" in str(rag_label.content)
                    assert not rag_label.has_class("ready")
                    assert ai_input.disabled is False
                    assert sidebar._ready_for_questions is True

        asyncio.run(_run())

    def test_session_rename_preserves_usage_and_compress_state_and_streaming_rebuild(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "rename.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=3),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    sidebar = app.query_one(AISidebar)
                    session = app._session_mgr.active_session
                    assert session is not None

                    # Populate usage, compression round counter, and chat UI
                    app._ai_service._session_usage.total_tokens = 420
                    app._ai_service._rounds_since_compress = 4
                    sidebar.append_user_message("Existing question")

                    # Schedule debounced progress on page 2, then rename
                    app.query_one(PDFViewer).go_to_page(1)
                    await pilot.pause()
                    app._on_session_renamed("Study Notes")
                    await pilot.pause()

                    assert session.title == "Study Notes"
                    assert app._session_mgr.active_session is session
                    assert app._ai_service._session is session
                    assert app._ai_service.session_usage.total_tokens == 420
                    assert app._ai_service._rounds_since_compress == 4
                    assert "Study Notes" in str(sidebar.query_one("#session-bar", Label).content)
                    assert len(list(sidebar.query(".user-msg"))) == 1
                    assert app._pending_progress is None
                    reloaded = app._session_mgr.get_session(session.id)
                    assert reloaded is not None
                    assert reloaded.current_page == 1

                    # Compression finishing while streaming defers rebuild until stream ends
                    for i in range(5):
                        session.messages.append(ChatMessage(role="user", content=f"q{i}"))
                        session.messages.append(ChatMessage(role="assistant", content=f"a{i}"))
                    app._ai_service._rounds_since_compress = 5
                    sidebar.append_user_message("Streaming question")
                    assert len(list(sidebar.query(ChatBubble))) == 2

                    async def _fake_stream_tokens():
                        with patch.object(
                            app._ai_service,
                            "maybe_compress",
                            AsyncMock(return_value=True),
                        ):
                            await app._maybe_compress_session()
                        assert app._pending_chat_rebuild is True
                        assert sidebar._streaming is True
                        # Compressed summary replaces older messages before rebuild
                        session.messages = session.messages[-2:]
                        session.compressed_summary = "Compressed summary"
                        yield "Streamed answer"

                    with patch.object(
                        app._ai_service,
                        "maybe_compress",
                        AsyncMock(return_value=False),
                    ):
                        await app._consume_stream(_fake_stream_tokens())
                    await pilot.pause()
                    assert app._pending_chat_rebuild is False
                    assert sidebar._streaming is False
                    # rebuild_chat replaced old user-msg bubbles with the 2 remaining messages
                    assert len(list(sidebar.query(".user-msg"))) == 1

        asyncio.run(_run())

    def test_model_configured_cancels_rag_syncs_dimension_and_key_and_refreshes_index(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "reconfig.pdf", pages=2)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key=""),
            embedding=EmbeddingConfig(provider="openai", api_key="", dimension=512),
        )

        async def _run():
            gate = asyncio.Event()
            ready_now = False
            build_calls: list[tuple[str, int, str]] = []

            async def _fake_build(self, engine, book_path, on_progress=None, cancel_event=None):
                nonlocal ready_now
                build_calls.append(
                    (
                        self._config.provider,
                        self._config.dimension,
                        self._config.api_key,
                    )
                )
                if len(build_calls) == 1:
                    await gate.wait()
                    return 0
                ready_now = True
                return 2

            def _fake_status(self, book_path: str):
                if ready_now:
                    return SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=2)
                return SimpleNamespace(exists=False, ready=False, stale=False, chunk_count=0)

            with (
                patch("aura.rag.RAGService.get_index_status", _fake_status),
                patch("aura.rag.RAGService.build_index", _fake_build),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    assert app._rag_worker is not None
                    assert app._rag_worker.is_running
                    old_worker = app._rag_worker
                    old_cancel = app._rag_cancel_event
                    assert old_cancel is not None

                    # Switch to Ollama while old worker is running -> cancels old worker, sets dim=768
                    app._on_model_configured(
                        ModelConfigResult(
                            provider="ollama",
                            model="llama3",
                            api_key="",
                            api_base="",
                            save_to_file=False,
                        )
                    )
                    assert old_cancel.is_set()
                    assert app.config.embedding.provider == "ollama"
                    assert app.config.embedding.dimension == 768

                    gate.set()
                    for _ in range(100):
                        if (
                            len(build_calls) >= 2
                            and app._rag_worker is not None
                            and app._rag_worker is not old_worker
                            and app._rag_worker.is_finished
                        ):
                            break
                        await asyncio.sleep(0.01)
                    await pilot.pause()
                    assert old_worker.is_cancelled
                    assert build_calls[-1] == ("ollama", 768, "")

                    # Same-provider OpenAI config syncs api_key & refreshes failed index
                    ready_now = False
                    app.config.embedding.provider = "openai"
                    app.config.embedding.model = "text-embedding-3-small"
                    app.config.embedding.api_key = ""
                    app.config.embedding.dimension = 512
                    app._rag_failed = True
                    app._on_model_configured(
                        ModelConfigResult(
                            provider="openai",
                            model="gpt-4o-mini",
                            api_key="sk-synced",
                            api_base="",
                            save_to_file=False,
                        )
                    )
                    assert app.config.embedding.provider == "openai"
                    assert app.config.embedding.dimension == 512
                    assert app.config.embedding.api_key == "sk-synced"

                    for _ in range(100):
                        if len(build_calls) >= 3 and not app._rag_indexing:
                            break
                        await asyncio.sleep(0.01)
                    await pilot.pause()
                    assert build_calls[-1] == ("openai", 512, "sk-synced")
                    assert "Index ready (2 chunks)" in str(
                        app.query_one("#rag-status", Label).content
                    )

        asyncio.run(_run())

    def test_search_dialog_dismiss_cancels_worker_and_ignores_stale_dialog(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "search_cancel.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            started = threading.Event()
            release = threading.Event()

            def _slow_search(self, query, *, case_sensitive=False, regex=False):
                started.set()
                release.wait(timeout=2.0)
                return [(2, "stale match")]

            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=3
                    ),
                ),
                patch.object(PDFEngine, "search_text", _slow_search),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    await pilot.press("slash")
                    await pilot.pause()
                    dialog_a = app.screen
                    assert isinstance(dialog_a, SearchDialog)
                    dialog_a.query_one("#search-input", Input).value = "page_3"
                    await pilot.press("enter")
                    for _ in range(50):
                        if started.is_set():
                            break
                        await asyncio.sleep(0.01)
                    assert started.is_set()

                    worker = app._search_worker
                    assert worker is not None
                    assert worker.is_running

                    # Dismiss dialog A -> worker must be cancelled
                    await pilot.press("escape")
                    await pilot.pause()
                    assert app._search_worker is None
                    assert worker.is_cancelled or worker.is_finished

                    release.set()
                    await pilot.pause()

                    # Open dialog B and ensure a stale _run_search scoped to dialog_a
                    # does NOT populate dialog_b
                    await pilot.press("slash")
                    await pilot.pause()
                    dialog_b = app.screen
                    assert isinstance(dialog_b, SearchDialog)
                    assert dialog_b is not dialog_a
                    await app._run_search(
                        app.query_one(PDFViewer).engine,
                        "page_3",
                        dialog=dialog_a,
                    )
                    assert len(dialog_b.query_one("#search-results", ListView).children) == 0

        asyncio.run(_run())

    def test_text_zoom_spread_shortcuts_pan_and_config_defaults(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "spread_keys.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(
                default_layout="spread",
                text_width="80",
                image_fit="fit-width",
                spread_cover_page=True,
                spread_min_width=110,
            ),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(130, 32)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    indicator = viewer.query_one(PageIndicator)
                    sidebar = app.query_one(AISidebar)

                    # Configured UI defaults applied at startup
                    assert viewer.effective_layout == PageLayout.SPREAD
                    assert indicator.text_width_label == "80%"

                    # Step forward onto spread (1, 2) -> subtitle & sidebar reflect p.2-3
                    await pilot.press("l")
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.get_visible_pages() == (1, 2)
                    assert "p.2-3/4" in app.sub_title
                    assert "p.2-3" in str(sidebar.query_one("#status-line", Label).content)

                    # Bookmark on right visible page (page 2) lights up BM in spread
                    app._bookmarks.toggle_bookmark(str(viewer.engine.path), 2, "Right page")
                    app._update_bookmark_indicator()
                    assert indicator.bookmarked is True

                    # Press 'c' in spread -> stays paginated (no continuous spread yet)
                    await pilot.press("c")
                    await pilot.pause()
                    assert viewer.effective_scroll_mode == ScrollMode.PAGINATED

                    # Press 'D' -> toggle cover pairing off -> (0, 1)
                    await pilot.press("D")
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.get_visible_pages() == (0, 1)
                    assert indicator.layout_label == "2P"

                    # Opening TOC + AI sidebars narrows viewer < 110 -> auto fallback 2P->1P
                    await pilot.press("t")
                    await pilot.press("a")
                    await _wait_for_resize_settle(pilot, viewer)
                    assert viewer.effective_layout == PageLayout.SINGLE
                    assert indicator.layout_label == "2P→1P"

                    # Closing sidebars restores 2P spread
                    app.query_one("#pdf-scroll").focus()
                    await pilot.pause()
                    await pilot.press("t")
                    await pilot.press("a")
                    await _wait_for_resize_settle(pilot, viewer)
                    assert viewer.effective_layout == PageLayout.SPREAD

                    # Single page TEXT width keys (+, -, f, 0)
                    await pilot.press("d")
                    await pilot.pause()
                    assert viewer.page_layout == PageLayout.SINGLE
                    await pilot.press("minus")
                    await pilot.pause()
                    assert indicator.text_width_label == "70%"
                    await pilot.press("f")
                    await pilot.pause()
                    assert indicator.text_width_label == "100%"
                    await pilot.press("0")
                    await pilot.pause()
                    assert indicator.text_width_label == "80%"

                    # IMAGE mode respects configured FIT-W, stays bounded on '+', and steps on '-' / '0'
                    await pilot.press("v")
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    scroll = viewer.query_one("#pdf-scroll")
                    assert indicator.zoom_label == "FIT-W"
                    assert scroll.max_scroll_x == 0
                    for _ in range(5):
                        await pilot.press("plus")
                    await _wait_for_zoom_flush(pilot, viewer)
                    assert indicator.zoom_label == "FIT-W"
                    assert scroll.max_scroll_x == 0
                    await pilot.press("minus")
                    await pilot.pause()
                    assert indicator.zoom_label == "95%"
                    await pilot.press("0")
                    await pilot.pause()
                    assert indicator.zoom_label == "FIT-W"

        asyncio.run(_run())

    def test_spread_ai_page_context_and_vision(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "spread_ai.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )
        calls: list[dict] = []

        def _fake_stream(
            user_input: str,
            rag_context: str = "",
            page_context: str = "",
            **kwargs,
        ):
            calls.append(
                {
                    "user_input": user_input,
                    "rag_context": rag_context,
                    "page_context": page_context,
                    "kwargs": kwargs,
                }
            )

            async def _gen():
                yield "Spread answer."

            return _gen()

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch(
                    "aura.rag.RAGService.has_index_async",
                    AsyncMock(return_value=False),
                ),
                patch.object(AuraApp, "_maybe_compress_session", AsyncMock(return_value=None)),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                with patch.object(app._ai_service, "stream_response", side_effect=_fake_stream):
                    async with app.run_test(size=(165, 32)) as pilot:
                        if app._open_worker:
                            await app._open_worker.wait()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        viewer = app.query_one(PDFViewer)
                        sidebar = app.query_one(AISidebar)
                        ai_input = sidebar.query_one("#ai-input", ChatInput)

                        # Toggle spread and move onto (1, 2)
                        await pilot.press("d")
                        await pilot.press("l")
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.get_visible_pages() == (1, 2)

                        # Ask in PAGE scope -> both page_2 and page_3 sent to AI
                        await pilot.press("a")
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SPREAD
                        sidebar.action_cycle_scope()  # Book -> Chapter
                        sidebar.action_cycle_scope()  # Chapter -> Current Page
                        assert sidebar.context_scope == ContextScope.PAGE
                        ai_input.value = "Compare these two pages"
                        sidebar._handle_input_submit()
                        await asyncio.sleep(0.05)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        assert "page_2" in calls[-1]["page_context"]
                        assert "page_3" in calls[-1]["page_context"]
                        assert (
                            calls[-1]["kwargs"].get("page_context_label")
                            == "Current spread content (p.2-p.3)"
                        )

                        # /vision on spread captures composite spread image
                        with patch.object(
                            viewer.engine,
                            "render_spread_image",
                            wraps=viewer.engine.render_spread_image,
                        ) as spy_spread:
                            ai_input.value = "/vision"
                            sidebar._handle_input_submit()
                            await asyncio.sleep(0.05)
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            spy_spread.assert_called_once_with(1, 2, 1400)
                        assert (
                            calls[-1]["kwargs"]
                            .get("image_data_url", "")
                            .startswith("data:image/png;base64,")
                        )

        asyncio.run(_run())

    def test_hidden_sidebar_skips_session_list_refresh_until_unhide_and_dedupes_delete(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "sessions.pdf", pages=3)
        # Pre-seed 3 sessions (latest with 2 messages to verify rebuild_chat is NOT deferred)
        seed_db = AuraDatabase()
        seed_mgr = SessionManager(db=seed_db)
        for idx in range(3):
            s = seed_mgr.create_session(str(pdf_path), title=f"Session {idx}")
            s.messages.append(ChatMessage(role="user", content=f"Q{idx}"))
            s.messages.append(ChatMessage(role="assistant", content=f"A{idx}"))
            seed_mgr.save_session(s)
        seed_db.close()

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with (
                patch("aura.rag.RAGService.build_index", AsyncMock(return_value=3)),
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=3
                    ),
                ),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                with (
                    patch.object(
                        app._session_mgr,
                        "list_session_summaries",
                        wraps=app._session_mgr.list_session_summaries,
                    ) as spy_summaries,
                    patch.object(
                        app._session_mgr,
                        "list_sessions",
                        wraps=app._session_mgr.list_sessions,
                    ) as spy_full,
                ):
                    async with app.run_test(size=(120, 32)) as pilot:
                        if app._open_worker:
                            await app._open_worker.wait()
                        await pilot.pause()

                        sidebar = app.query_one(AISidebar)
                        assert sidebar.has_class("hidden")
                        # Hidden sidebar skipped session list queries & SessionItem mounting
                        spy_summaries.assert_not_called()
                        spy_full.assert_not_called()
                        assert len(list(sidebar.query(SessionItem))) == 0
                        # rebuild_chat() was NOT deferred: active session history is mounted
                        assert len(list(sidebar.query(".user-msg"))) == 1

                        # Unhiding sidebar triggers a single lightweight summary query
                        await pilot.press("a")
                        await pilot.pause()
                        assert not sidebar.has_class("hidden")
                        assert spy_summaries.call_count == 1
                        spy_full.assert_not_called()
                        assert len(list(sidebar.query(SessionItem))) == 3

                        # Deleting active session queries summaries only ONCE (no double refresh)
                        spy_summaries.reset_mock()
                        app._on_session_deleted(True)
                        await pilot.pause()
                        assert spy_summaries.call_count == 1
                        spy_full.assert_not_called()
                        assert len(list(sidebar.query(SessionItem))) == 2

        asyncio.run(_run())

    def test_flush_progress_save_is_synchronous_single_txn_without_rewriting_messages(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "progress.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with (
                patch("aura.rag.RAGService.build_index", AsyncMock(return_value=4)),
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch("aura.app._PROGRESS_SAVE_DELAY", 60.0),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    session = app._session_mgr.active_session
                    assert session is not None
                    session.messages.append(ChatMessage(role="user", content="Keep me"))
                    session.messages.append(ChatMessage(role="assistant", content="Kept answer"))
                    app._session_mgr.save_session(session)

                    conn = app._db.connection()
                    before_msg_ids = [
                        r[0]
                        for r in conn.execute(
                            "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                            (session.id,),
                        ).fetchall()
                    ]
                    assert len(before_msg_ids) == 2

                    app.query_one(PDFViewer).go_to_page(2)
                    await pilot.pause()
                    assert app._pending_progress == (str(pdf_path), 2)

                    with (
                        patch.object(
                            app._session_mgr,
                            "save_session",
                            wraps=app._session_mgr.save_session,
                        ) as spy_save_full,
                        patch.object(
                            app._session_mgr,
                            "update_session_progress",
                            wraps=app._session_mgr.update_session_progress,
                        ) as spy_sess_prog,
                        patch.object(
                            app._recent_files,
                            "update_progress",
                            wraps=app._recent_files.update_progress,
                        ) as spy_recent_prog,
                    ):
                        app._flush_progress_save()

                    spy_save_full.assert_not_called()
                    spy_sess_prog.assert_called_once_with(session, commit=False)
                    spy_recent_prog.assert_called_once_with(str(pdf_path), 2, commit=False)

                    # Verify committed synchronously to disk without touching session_messages rows
                    verify_conn = sqlite3.connect(str(app._db.db_path))
                    try:
                        sess_page = verify_conn.execute(
                            "SELECT current_page FROM sessions WHERE id = ?",
                            (session.id,),
                        ).fetchone()[0]
                        recent_page = verify_conn.execute(
                            "SELECT current_page FROM recent_files WHERE path = ?",
                            (str(pdf_path),),
                        ).fetchone()[0]
                        after_msg_ids = [
                            r[0]
                            for r in verify_conn.execute(
                                "SELECT id FROM session_messages WHERE session_id = ? ORDER BY position",
                                (session.id,),
                            ).fetchall()
                        ]
                    finally:
                        verify_conn.close()

                    assert sess_page == 2
                    assert recent_page == 2
                    assert after_msg_ids == before_msg_ids

        asyncio.run(_run())

    def test_open_file_single_recent_query_and_export_single_pass_qa_counts(
        self, isolated_aura_env: Path
    ):
        books_dir = isolated_aura_env / "books"
        books_dir.mkdir()
        pdf_path = _create_sample_pdf(books_dir / "doc.pdf", pages=2)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            with (
                patch("aura.rag.RAGService.build_index", AsyncMock(return_value=2)),
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=2
                    ),
                ),
            ):
                # 1) Empty launch: action_open_file calls list_recent() once and derives start_dir
                app = AuraApp(file_path=None, config=config)
                app._recent_files.record_open(str(pdf_path), current_page=0)
                async with app.run_test() as pilot:
                    with (
                        patch.object(
                            app._recent_files,
                            "list_recent",
                            wraps=app._recent_files.list_recent,
                        ) as spy_recent,
                        patch.object(
                            app._recent_files,
                            "most_recent_dir",
                            wraps=app._recent_files.most_recent_dir,
                        ) as spy_dir,
                    ):
                        app.action_open_file()
                        await pilot.pause()

                    spy_recent.assert_called_once()
                    spy_dir.assert_not_called()
                    assert isinstance(app.screen, FileDialog)
                    assert app.screen._start_dir == books_dir
                    await pilot.press("escape")
                    await pilot.pause()

                    # 2) Open doc & verify single-pass Q&A count on action_export_notes
                    app._open_pdf(pdf_path)
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    session = app._session_mgr.active_session
                    assert session is not None
                    session.messages.extend(
                        [
                            ChatMessage(role="user", content="Q1"),
                            ChatMessage(role="assistant", content="A1 pinned", pinned=True),
                            ChatMessage(role="user", content="Q2"),
                            ChatMessage(role="assistant", content="   ", pinned=True),
                            ChatMessage(role="assistant", content="A3 unpinned", pinned=False),
                        ]
                    )
                    app._session_mgr.save_session(session)

                    app.action_export_notes()
                    await pilot.pause()
                    assert isinstance(app.screen, ExportNotesScreen)
                    assert app.screen._pinned_qa_count == 1
                    assert app.screen._total_qa_count == 2

        asyncio.run(_run())

    def test_image_spread_stays_compressed_with_ai_sidebar_until_past_ratio(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "img_spread_ai.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="spread", spread_min_width=110),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(155, 45)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    sidebar = app.query_one(AISidebar)
                    scroll = viewer.query_one("#pdf-scroll")
                    img = viewer.query_one("#pdf-image")
                    indicator = viewer.query_one(PageIndicator)

                    with patch.object(viewer.engine, "_render_with_pdf2image", return_value=None):
                        await pilot.press("v")
                        await pilot.press("l")
                        await _wait_for_page_settle(pilot, viewer)

                        assert viewer.view_mode == ViewMode.IMAGE
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)
                        natural_ar = img.image.width / img.image.height

                        # Open 50-col AI sidebar -> viewer shrinks 155 -> 105 cols
                        await pilot.press("a")
                        await pilot.pause()
                        await pilot.pause()
                        assert not sidebar.has_class("hidden")
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)
                        assert scroll.max_scroll_x == 0
                        assert scroll.max_scroll_y == 0

                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert indicator.layout_label == "2P·C"
                        assert "p.2-3/4" in app.sub_title

                        if viewer._compressed_image_target_aspect(105, 42) is None:
                            assert img.region.width == 104
                            assert img.region.height <= scroll.size.height
                            assert scroll.max_scroll_x == 0
                            assert scroll.max_scroll_y == 0
                            assert abs((img.image.width / img.image.height) - natural_ar) < 0.02

                            scroll.focus()
                            await pilot.pause()
                            await pilot.press("f")
                            await _wait_for_zoom_flush(pilot, viewer)
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            assert img.region.width == 104
                            assert abs((img.image.width / img.image.height) - natural_ar) < 0.02

                            sidebar.styles.width = 105
                            await _wait_for_resize_settle(pilot, viewer)
                            assert viewer.effective_layout == PageLayout.SINGLE
                            assert viewer.get_visible_pages() == (1,)
                            assert indicator.layout_label == "2P→1P"
                            assert img.region.width <= 49

                            sidebar.styles.width = 50
                            await _wait_for_resize_settle(pilot, viewer)
                            assert viewer.effective_layout == PageLayout.SPREAD
                            assert viewer.get_visible_pages() == (1, 2)
                            assert img.region.width == 104
                        else:
                            assert img.region.width == 104
                            assert img.region.height == scroll.size.height == 42
                            assert scroll.max_scroll_x == 0
                            assert scroll.max_scroll_y == 0
                            assert (
                                abs((img.image.width / img.image.height) - (104 / (42 * 2.0)))
                                < 0.02
                            )

                            # Same full-height horizontal compression holds in FIT_WIDTH mode when AI is open
                            scroll.focus()
                            await pilot.pause()
                            await pilot.press("f")
                            await _wait_for_zoom_flush(pilot, viewer)
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            assert img.region.width == 104
                            assert img.region.height == scroll.size.height == 42

                            # Drag AI sidebar wider (105 cols -> 50 cols left): falls back to 2P->1P
                            # and single page still fills full vertical height (42 rows) + 49 cols.
                            sidebar.styles.width = 105
                            await _wait_for_resize_settle(pilot, viewer)
                            assert viewer.effective_layout == PageLayout.SINGLE
                            assert viewer.get_visible_pages() == (1,)
                            assert indicator.layout_label == "2P→1P"
                            assert img.region.width == 49
                            assert img.region.height == scroll.size.height == 42
                            assert scroll.max_scroll_x == 0
                            assert scroll.max_scroll_y == 0

                            # Narrow AI sidebar back to 50 cols: restores 2P spread
                            sidebar.styles.width = 50
                            await _wait_for_resize_settle(pilot, viewer)
                            assert viewer.effective_layout == PageLayout.SPREAD
                            assert viewer.get_visible_pages() == (1, 2)
                            assert img.region.width == 104
                            assert img.region.height == scroll.size.height == 42

                        # Close AI sidebar: restores undistorted aspect ratio
                        app.action_toggle_ai()
                        await _wait_for_resize_settle(pilot, viewer)
                        assert sidebar.has_class("hidden")
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert abs((img.image.width / img.image.height) - natural_ar) < 0.02

        asyncio.run(_run())

    def test_header_footer_never_occluded_by_sidebars_and_truncates_long_title(
        self, isolated_aura_env: Path
    ):
        long_name = (
            "Cloud_Native_AI_on_Kubernetes_Operationalizing_Large_Language_Models_"
            "Roland_Huss_Very_Long_Edition_Title_For_Truncation_2026.pdf"
        )
        pdf_path = _create_sample_pdf(isolated_aura_env / long_name, pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini-very-long-model-name", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="spread", spread_min_width=110),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(155, 45)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    header = app.query_one(Header)
                    footer = app.query_one(Footer)
                    toc = app.query_one(TOCPanel)
                    sidebar = app.query_one(AISidebar)
                    viewer = app.query_one(PDFViewer)

                    await pilot.press("l")
                    await _wait_for_page_settle(pilot, viewer)
                    assert "…" in app.sub_title
                    assert app.sub_title.endswith("p.2-3/4")

                    await pilot.press("t")
                    await pilot.press("a")
                    await _wait_for_resize_settle(pilot, viewer)

                    # Sidebars stay strictly between Header (row 0) and Footer (row 44)
                    assert header.region == Region(0, 0, 155, 1)
                    assert footer.region == Region(0, 44, 155, 1)
                    assert toc.region.y >= 1
                    assert toc.region.bottom <= footer.region.y
                    assert sidebar.region.y >= 1
                    assert sidebar.region.bottom <= footer.region.y

                    # Widening AI sidebar never steals Header or Footer rows
                    sidebar.styles.width = 75
                    await _wait_for_resize_settle(pilot, viewer)
                    assert header.region == Region(0, 0, 155, 1)
                    assert footer.region == Region(0, 44, 155, 1)
                    assert sidebar.region.y >= 1
                    assert sidebar.region.bottom <= footer.region.y

                    # Long book title stays truncated cleanly with current page label intact
                    assert "…" in app.sub_title
                    assert app.sub_title.endswith("p.2/4")
                    header_title_width = header.query_one("HeaderTitle").region.width
                    assert len(app.TITLE) + 3 + len(app.sub_title) <= header_title_width

                    # Session header, bar, action buttons, and toolbar fit within sidebar width
                    sidebar.styles.width = 50
                    await _wait_for_resize_settle(pilot, viewer)
                    shdr = sidebar.query_one("#session-header")
                    sbar = sidebar.query_one("#session-bar", Label)
                    actions = sidebar.query_one("#session-actions")
                    tbar = sidebar.query_one("#ai-toolbar")
                    model_btn = sidebar.query_one("#model-btn")
                    assert actions.display is True
                    assert "Chat 1" in str(sbar.content)
                    assert "Cloud_Native" not in str(sbar.content)
                    assert shdr.region.right <= sidebar.region.right
                    assert sbar.region.right <= sidebar.region.right
                    assert actions.region.right <= sidebar.region.right
                    assert tbar.region.right <= sidebar.region.right
                    assert model_btn.region.right <= sidebar.region.right

                    # Clickable header buttons run session actions without opening dropdown
                    await pilot.click("#session-new-btn")
                    await pilot.pause()
                    assert sidebar._session_list_open is False
                    assert "Chat 2" in str(sbar.content)

                    await pilot.click("#session-rename-btn")
                    await pilot.pause()
                    assert isinstance(app.screen, RenameSessionScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    await pilot.click("#session-del-btn")
                    await pilot.pause()
                    assert isinstance(app.screen, ConfirmDeleteScreen)
                    await pilot.press("escape")
                    await pilot.pause()

                    # Clicking #session-bar opens the session list dropdown cleanly
                    await pilot.click("#session-bar")
                    await pilot.pause()
                    assert sidebar._session_list_open is True
                    await pilot.click("#session-bar")
                    await pilot.pause()
                    assert sidebar._session_list_open is False

                    # Narrow sidebar to MIN_WIDTH (30) -> action buttons hide and title fits
                    sidebar.styles.width = 30
                    await _wait_for_resize_settle(pilot, viewer)
                    assert actions.display is False
                    assert sbar.region.right <= sidebar.region.right
                    assert sbar.region.width <= sidebar.region.width

        asyncio.run(_run())

    def test_app_on_resize_refreshes_title_without_syncing_ai_context(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "Resize_Header_Only_Book.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="single"),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(120, 30)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    with (
                        patch.object(app, "_update_sidebar_context") as spy_ctx,
                        patch.object(app, "_update_ai_location") as spy_loc,
                        patch.object(
                            app, "_refresh_header_title", wraps=app._refresh_header_title
                        ) as spy_hdr,
                    ):
                        app.on_resize(Resize(Size(90, 30), Size(90, 30), Size(90, 30)))
                        assert spy_hdr.call_count == 1
                        assert spy_ctx.call_count == 0
                        assert spy_loc.call_count == 0

        asyncio.run(_run())

    def test_toc_and_ai_sidebars_never_squeeze_viewer_to_zero_width(self, isolated_aura_env: Path):
        pdf_path = _create_sample_pdf(isolated_aura_env / "Squeeze_Guard_Book.pdf", pages=4)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="single"),
        )

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=4),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(100, 30)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    toc = app.query_one(TOCPanel)
                    viewer = app.query_one(PDFViewer)
                    sidebar = app.query_one(AISidebar)

                    # Drag AI sidebar wide while TOC is closed: up to 70% (70), viewer keeps 30.
                    app.action_toggle_ai()
                    await pilot.pause()
                    sidebar.on_sidebar_drag_handle_resized(SidebarDragHandle.Resized(70))
                    await pilot.pause()
                    assert sidebar.region.width == 70
                    assert viewer.region.width == 30

                    # Opening TOC (30 cols) automatically clamps AI sidebar so viewer keeps >= 20 cols.
                    app.action_toggle_toc()
                    await pilot.pause()
                    assert not toc.has_class("hidden")
                    assert toc.region.width == 30
                    assert sidebar.region.width == 50
                    assert viewer.region.width >= 20

                    # Further AI drag attempts cannot squeeze viewer below 20 cols.
                    sidebar.on_sidebar_drag_handle_resized(SidebarDragHandle.Resized(68))
                    await pilot.pause()
                    assert viewer.region.width >= 20
                    assert sidebar.region.width <= 50

                    # Dragging TOC handle wider while AI is open respects the 20-col viewer floor.
                    handle = toc.query_one(ResizeHandle)
                    handle._dragging = True
                    try:
                        handle.on_mouse_move(
                            MouseMove(
                                widget=handle,
                                x=0,
                                y=5,
                                delta_x=15,
                                delta_y=0,
                                button=1,
                                shift=False,
                                meta=False,
                                ctrl=False,
                                screen_x=48,
                                screen_y=5,
                            )
                        )
                    finally:
                        handle._dragging = False
                    await pilot.pause()
                    assert viewer.region.width >= 20
                    assert toc.region.width <= 30

        asyncio.run(_run())

    def test_image_single_page_scroll_keys_wheel_arrows_and_transitions(
        self, isolated_aura_env: Path
    ):
        from textual.events import MouseScrollDown, MouseScrollUp

        pdf_path = isolated_aura_env / "img_page_scroll.pdf"
        doc = pymupdf.open()
        for i in range(3):
            p = doc.new_page(width=595, height=842)
            p.insert_text((72, 72), f"Single image scroll page {i + 1}")
        p_pano = doc.new_page(width=1400, height=360)
        p_pano.insert_text((72, 72), "Ultra-wide panorama page 4")
        doc.save(str(pdf_path))
        doc.close()
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="single", image_fit="fit-page"),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(100, 26)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    scroll = viewer.query_one("#pdf-scroll")
                    indicator = viewer.query_one(PageIndicator)

                    with patch.object(viewer.engine, "_render_with_pdf2image", return_value=None):
                        # Enter single-page IMAGE mode -> FIT-P fits viewport cleanly
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.view_mode == ViewMode.IMAGE
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                        assert scroll.max_scroll_y == 0

                        # Toggle 'f' -> FIT-W overflows vertically; test j/k, arrows, Ctrl+d/u, PageDown/Up, Home/End, wheel
                        await pilot.press("f")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_y > 20

                        await pilot.press("j")
                        await pilot.pause()
                        assert scroll.scroll_y == 3
                        await pilot.press("down")
                        await pilot.pause()
                        assert scroll.scroll_y == 6
                        await pilot.press("up")
                        await pilot.pause()
                        assert scroll.scroll_y == 3
                        await pilot.press("k")
                        await pilot.pause()
                        assert scroll.scroll_y == 0

                        await pilot.press("ctrl+d")
                        await pilot.pause()
                        half_y = scroll.scroll_y
                        assert half_y > 8
                        await pilot.press("ctrl+u")
                        await pilot.pause()
                        assert scroll.scroll_y == 0

                        await pilot.press("pagedown")
                        await pilot.pause()
                        assert scroll.scroll_y > half_y
                        await pilot.press("pageup")
                        await pilot.pause()
                        assert scroll.scroll_y == 0

                        await pilot.press("end")
                        await pilot.pause()
                        assert scroll.scroll_y == scroll.max_scroll_y
                        await pilot.press("home")
                        await pilot.pause()
                        assert scroll.scroll_y == 0

                        # Mouse wheel scrolls vertically inside #pdf-scroll
                        scroll.post_message(
                            MouseScrollDown(
                                widget=scroll,
                                x=10,
                                y=10,
                                delta_x=0,
                                delta_y=1,
                                button=0,
                                shift=False,
                                meta=False,
                                ctrl=False,
                                screen_x=10,
                                screen_y=11,
                            )
                        )
                        await pilot.pause()
                        wheel_y = scroll.scroll_y
                        assert wheel_y > 0
                        scroll.post_message(
                            MouseScrollUp(
                                widget=scroll,
                                x=10,
                                y=10,
                                delta_x=0,
                                delta_y=-1,
                                button=0,
                                shift=False,
                                meta=False,
                                ctrl=False,
                                screen_x=10,
                                screen_y=11,
                            )
                        )
                        await pilot.pause()
                        assert scroll.scroll_y < wheel_y

                        # Repeated '+' at FIT-W stays capped cleanly at viewport width (never exceeds screen)
                        avail = viewer._stable_image_cols(scroll.size.width, scroll)
                        for _ in range(8):
                            await pilot.press("plus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one("#pdf-image").region.width <= avail
                        assert scroll.max_scroll_y > 20

                        # Scroll mid-page, then verify Right/Left arrows STILL turn pages and reset scroll!
                        await pilot.press("ctrl+d")
                        await pilot.pause()
                        assert scroll.scroll_y > 0
                        assert viewer.current_page == 0

                        await pilot.press("right")
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 1
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0

                        await pilot.press("j")
                        await pilot.pause()
                        assert scroll.scroll_y > 0

                        await pilot.press("left")
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 0
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0

                        # Opening AI sidebar while scrolled mid-page preserves relative reading position
                        scroll.scroll_to(
                            y=round(scroll.max_scroll_y * 0.5), animate=False, immediate=True
                        )
                        await pilot.pause()
                        assert scroll.scroll_y > 10
                        await pilot.press("a")
                        await _wait_for_resize_settle(pilot, viewer)
                        assert scroll.scroll_y > 0
                        scroll.focus()
                        await pilot.press("a")
                        await _wait_for_resize_settle(pilot, viewer)

                        # TOC jump resets scroll offset cleanly to (0, 0) on target page
                        viewer.go_to_page(2, record_history=True)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 2
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0

                        # Panorama in programmatic FIT-H still pans via L / Shift+Right / H / Shift+Left
                        viewer.go_to_page(3)
                        await _wait_for_page_settle(pilot, viewer)
                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x > 20
                        await pilot.press("L")
                        await pilot.pause()
                        assert scroll.scroll_x == 8
                        await pilot.press("shift+right")
                        await pilot.pause()
                        assert scroll.scroll_x == 16
                        await pilot.press("shift+left")
                        await pilot.pause()
                        assert scroll.scroll_x == 8
                        await pilot.press("H")
                        await pilot.pause()
                        assert scroll.scroll_x == 0

        asyncio.run(_run())

    def test_image_continuous_scroll_mode_transitions_zoom_pan_and_spread_toast(
        self, isolated_aura_env: Path
    ):
        from textual.events import MouseScrollDown

        pdf_path = _create_sample_pdf(isolated_aura_env / "img_continuous_e2e.pdf", pages=6)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(default_layout="single", image_fit="fit-page", spread_min_width=110),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=6
                    ),
                ),
                patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(130, 30)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    scroll = viewer.query_one("#pdf-scroll")
                    indicator = viewer.query_one(PageIndicator)
                    sidebar = app.query_one(AISidebar)

                    with patch.object(viewer.engine, "_render_with_pdf2image", return_value=None):
                        # 1. Switch to IMAGE ('v'), then press 'c' -> enters CONTINUOUS with NO rejection toast
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.view_mode == ViewMode.IMAGE
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED

                        with patch.object(app, "notify") as spy_notify:
                            await pilot.press("c")
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            spy_notify.assert_not_called()

                        assert viewer.scroll_mode == ScrollMode.CONTINUOUS
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert indicator.scroll_mode == ScrollMode.CONTINUOUS
                        assert "[SCROLL]" in indicator.render()
                        assert "[c]scroll" in indicator.render()

                        # 2. Scroll across pages with pagedown / ctrl+d / wheel -> updates current_page & header
                        await pilot.press("pagedown")
                        await _wait_for_scroll_settle(pilot, viewer)
                        assert viewer.current_page >= 1
                        assert f"p.{viewer.current_page + 1}/6" in app.sub_title

                        scroll.post_message(
                            MouseScrollDown(
                                widget=scroll,
                                x=10,
                                y=10,
                                delta_x=0,
                                delta_y=5,
                                button=0,
                                shift=False,
                                meta=False,
                                ctrl=False,
                                screen_x=10,
                                screen_y=11,
                            )
                        )
                        await pilot.press("pagedown")
                        await _wait_for_scroll_settle(pilot, viewer)
                        assert viewer.current_page >= 2
                        mid_page = viewer.current_page
                        assert f"p.{mid_page + 1}" in str(
                            sidebar.query_one("#status-line", Label).content
                        )

                        # 3. Zoom ('f', '+', '-', '0') in IMAGE + CONTINUOUS caps at FIT-W (screen width)
                        await pilot.press("f")
                        await _wait_for_zoom_flush(pilot, viewer)
                        avail = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert viewer.current_page == mid_page
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one(f"#page-{mid_page}").region.width == avail

                        for _ in range(6):
                            await pilot.press("plus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one(f"#page-{mid_page}").region.width <= avail

                        await pilot.press("minus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert indicator.zoom_label == "95%"
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one(f"#page-{mid_page}").region.width <= avail

                        await pilot.press("plus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0

                        await pilot.press("0")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert viewer.current_page == mid_page

                        # 4. 'v' toggles IMAGE CONTINUOUS <-> TEXT CONTINUOUS staying in CONTINUOUS at mid_page
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.view_mode == ViewMode.TEXT
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert viewer.current_page == mid_page

                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.view_mode == ViewMode.IMAGE
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert viewer.current_page == mid_page

                        # 5. 'd' enters SPREAD -> effective_scroll_mode falls back to PAGINATED;
                        # pressing 'c' in SPREAD gives single-page layout hint; 'd' back restores CONTINUOUS!
                        await pilot.press("d")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED

                        with patch.object(app, "notify") as spy_spread_notify:
                            await pilot.press("c")
                            await pilot.pause()
                            spy_spread_notify.assert_called_once()
                            msg = spy_spread_notify.call_args.args[0]
                            assert "single-page layout" in msg
                            assert "text view" not in msg

                        await pilot.press("d")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS

                        # 6. 'c' toggles IMAGE CONTINUOUS -> IMAGE PAGINATED seamlessly at current_page
                        cur_before_paginated = viewer.current_page
                        await pilot.press("c")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.scroll_mode == ScrollMode.PAGINATED
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                        assert viewer.current_page == cur_before_paginated
                        assert viewer.query_one("#pdf-image").display is True

        asyncio.run(_run())

    def test_image_continuous_horizontal_centering_across_zoom_sidebars_resize_and_modes(
        self, isolated_aura_env: Path
    ):
        pdf_path = isolated_aura_env / "mixed_center_e2e.pdf"
        doc = pymupdf.open()
        for idx, (pw, ph) in enumerate([(595, 842), (960, 540), (595, 842)]):
            page = doc.new_page(width=pw, height=ph)
            page.insert_text((72, 72), f"Centered E2E page {idx + 1}")
        doc.save(str(pdf_path))
        doc.close()

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(
                default_layout="single",
                text_width="comfort",
                image_fit="fit-page",
                spread_min_width=110,
            ),
        )

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=3
                    ),
                ),
                patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(120, 36)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    scroll = viewer.query_one("#pdf-scroll")

                    def _assert_all_continuous_pages_centered() -> None:
                        avail = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert scroll.max_scroll_x == 0
                        for p in sorted(viewer._loaded_pages):
                            sep_w = viewer.query_one(f"#sep-{p}")
                            img_w = viewer.query_one(f"#page-{p}")
                            exp_off = (avail - img_w.region.width) // 2
                            assert img_w.region.x - scroll.region.x == exp_off
                            assert sep_w.region.x - scroll.region.x == exp_off
                            assert sep_w.region.width == img_w.region.width

                    with patch.object(viewer.engine, "_render_with_pdf2image", return_value=None):
                        # 1. Open -> 'v' (Paginated FIT_PAGE centered) -> 'c' (Continuous FIT_PAGE centered)
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        pag_img = viewer.query_one("#pdf-image")
                        avail0 = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert pag_img.region.x > scroll.region.x
                        assert (
                            pag_img.region.x - scroll.region.x
                            == (avail0 - pag_img.region.width) // 2
                        )
                        assert scroll.max_scroll_x == 0

                        await pilot.press("c")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.query_one("#page-0").region.x > scroll.region.x
                        assert (
                            viewer.query_one("#page-0").region.width
                            < viewer.query_one("#page-1").region.width
                        )
                        _assert_all_continuous_pages_centered()

                        # 2. Zoom FIT-W ('f'), step down to CUSTOM 70% ('-'), repeated '+' caps at FIT-W, reset ('0')
                        await pilot.press("f")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        _assert_all_continuous_pages_centered()

                        for _ in range(6):
                            await pilot.press("minus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert round(viewer._zoom_scale, 2) == 0.70
                        assert viewer.query_one("#page-0").region.x > scroll.region.x
                        _assert_all_continuous_pages_centered()

                        for _ in range(14):
                            await pilot.press("plus")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert viewer.query_one(PageIndicator).zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0
                        avail_now = viewer._stable_image_cols(scroll.size.width, scroll)
                        for p in sorted(viewer._loaded_pages):
                            img_p = viewer.query_one(f"#page-{p}")
                            assert img_p.region.width == avail_now
                            assert img_p.region.x == scroll.region.x
                        _assert_all_continuous_pages_centered()

                        await pilot.press("0")
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        _assert_all_continuous_pages_centered()

                        # 3. Toggle TOC ('t'), AI sidebar ('a'), and resize terminal (160, 45)
                        await pilot.press("t")
                        await _wait_for_resize_settle(pilot, viewer)
                        assert scroll.region.x > 0
                        _assert_all_continuous_pages_centered()

                        await pilot.press("a")
                        await _wait_for_resize_settle(pilot, viewer)
                        _assert_all_continuous_pages_centered()

                        await pilot.resize_terminal(160, 45)
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.query_one("#page-0").region.x > scroll.region.x
                        _assert_all_continuous_pages_centered()

                        # Close AI & TOC sidebars
                        scroll.focus()
                        await pilot.pause()
                        await pilot.press("a")
                        await pilot.press("t")
                        await _wait_for_resize_settle(pilot, viewer)
                        _assert_all_continuous_pages_centered()

                        # 4. Switch IMAGE CONTINUOUS -> TEXT CONTINUOUS ('v') and verify comfort text centering
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.view_mode == ViewMode.TEXT
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert scroll.styles.align_horizontal == "center"
                        txt_p0 = viewer.query_one("#page-0")
                        txt_sep0 = viewer.query_one("#sep-0")
                        assert txt_p0.region.width == 100
                        assert txt_p0.region.x > scroll.region.x
                        assert txt_sep0.region.x == txt_p0.region.x

                        # 5. Switch TEXT CONTINUOUS -> IMAGE CONTINUOUS ('v') -> IMAGE PAGINATED ('c')
                        await pilot.press("v")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        _assert_all_continuous_pages_centered()

                        await pilot.press("c")
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                        avail_pag = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert (
                            pag_img.region.x - scroll.region.x
                            == (avail_pag - pag_img.region.width) // 2
                        )
                        assert scroll.max_scroll_x == 0

        asyncio.run(_run())

    def test_model_config_screen_live_provider_switching_and_gemini_embedding_sync(
        self, isolated_aura_env: Path, monkeypatch: pytest.MonkeyPatch
    ):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        pdf_path = _create_sample_pdf(isolated_aura_env / "live_switch.pdf", pages=2)

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=2
                    ),
                ),
                patch("aura.rag.RAGService.has_index_async", AsyncMock(return_value=True)),
            ):
                app = AuraApp(file_path=pdf_path)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    await pilot.press("a")
                    await pilot.pause()
                    assert isinstance(app.screen, ModelConfigScreen)

                    prov_in = app.screen.query_one("#cfg-provider", Input)
                    model_in = app.screen.query_one("#cfg-model", Input)
                    base_in = app.screen.query_one("#cfg-api-base", Input)
                    key_in = app.screen.query_one("#cfg-api-key", Input)

                    assert prov_in.value == "openai"
                    assert model_in.value == "gpt-4o-mini"

                    # Live provider switching auto-updates default model & placeholders
                    prov_in.value = "ollama"
                    await pilot.pause()
                    assert model_in.value == "llama3"
                    assert "http://localhost:11434" in base_in.placeholder

                    prov_in.value = "gemini"
                    await pilot.pause()
                    assert model_in.value == "gemini/gemini-2.5-flash"
                    assert base_in.placeholder == "Optional custom endpoint URL"

                    prov_in.value = "anthropic"
                    await pilot.pause()
                    assert model_in.value == "claude-3-haiku-20240307"

                    prov_in.value = "gemini"
                    await pilot.pause()
                    assert model_in.value == "gemini/gemini-2.5-flash"
                    key_in.value = "AIza-gem-test"
                    app.screen.query_one("#cfg-save", Checkbox).value = True
                    await pilot.click("#cfg-apply")
                    await pilot.pause()

                    assert app.config.ai.provider == "gemini"
                    assert app.config.ai.model == "gemini/gemini-2.5-flash"
                    assert app.config.embedding.provider == "gemini"
                    assert app.config.embedding.model == "text-embedding-004"
                    assert app.config.embedding.resolved_model == "gemini/text-embedding-004"
                    assert app.config.embedding.dimension == 768
                    assert app.config.embedding.api_key == "AIza-gem-test"

                    # Custom user-typed model name is preserved across provider switches
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/model"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert isinstance(app.screen, ModelConfigScreen)

                    prov_in2 = app.screen.query_one("#cfg-provider", Input)
                    model_in2 = app.screen.query_one("#cfg-model", Input)
                    model_in2.value = "my-custom-finetune"
                    await pilot.pause()

                    for next_provider in ("openai", "ollama", "anthropic"):
                        prov_in2.value = next_provider
                        await pilot.pause()
                        assert model_in2.value == "my-custom-finetune"

                    app.screen.query_one("#cfg-save", Checkbox).value = False
                    await pilot.click("#cfg-apply")
                    await pilot.pause()
                    assert app.config.ai.provider == "anthropic"
                    assert app.config.ai.model == "my-custom-finetune"

        asyncio.run(_run())

    def test_local_cwd_config_round_trip_preserves_ui_and_persists_theme_across_restart(
        self, isolated_aura_env: Path, monkeypatch: pytest.MonkeyPatch
    ):
        cwd_dir = isolated_aura_env / "workspace"
        cwd_dir.mkdir()
        xdg_toml = isolated_aura_env / "xdg_config" / "aura" / "aura.toml"
        local_toml = cwd_dir / "aura.toml"
        local_toml.write_text(
            '[ai]\nprovider = "openai"\nmodel = "gpt-4o-mini"\napi_key = "sk-local"\n\n'
            '[ui]\ntheme = "textual-dark"\n\n'
            '[ui.colors]\nprimary = "#7AA2F7"\naccent = "#7DCFFF"\n\n'
            '[ui.keybindings]\nnext_page = "space"\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(cwd_dir)
        monkeypatch.setattr("aura.config.USER_CONFIG_PATH", xdg_toml)
        monkeypatch.setattr("aura.config.DEFAULT_CONFIG_PATHS", [local_toml, xdg_toml])

        pdf_path = _create_sample_pdf(cwd_dir / "cwd_cfg.pdf", pages=3)

        async def _run():
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=3),
            ):
                app1 = AuraApp(file_path=pdf_path)
                async with app1.run_test() as pilot:
                    if app1._open_worker:
                        await app1._open_worker.wait()
                    await pilot.pause()

                    assert app1.config.source_path == local_toml
                    assert app1.theme == "custom"
                    await pilot.press("space")
                    await pilot.pause()
                    assert app1.query_one(PDFViewer).current_page == 1

                    # Switch model via /model and save -> must write to ./aura.toml, not XDG
                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app1.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/model"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert isinstance(app1.screen, ModelConfigScreen)
                    save_cb = app1.screen.query_one("#cfg-save", Checkbox)
                    assert str(local_toml) in str(save_cb.label)
                    app1.screen.query_one("#cfg-provider", Input).value = "ollama"
                    await pilot.pause()
                    assert app1.screen.query_one("#cfg-model", Input).value == "llama3"
                    save_cb.value = True
                    await pilot.click("#cfg-apply")
                    await pilot.pause()

                    # Switch theme via /theme nord -> must persist to ./aura.toml
                    ai_input.value = "/theme nord"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert app1.theme == "nord"

                assert not xdg_toml.exists()
                reloaded_cfg = AppConfig.load(local_toml)
                assert reloaded_cfg.ai.provider == "ollama"
                assert reloaded_cfg.ai.model == "llama3"
                assert reloaded_cfg.ui.theme == "nord"
                assert reloaded_cfg.ui.colors == {"primary": "#7AA2F7", "accent": "#7DCFFF"}
                assert reloaded_cfg.ui.keybindings == {"next_page": "space"}

                # Restart app -> /theme nord, ollama model, custom colors, and keybindings all survive
                app2 = AuraApp(file_path=pdf_path)
                async with app2.run_test() as pilot2:
                    if app2._open_worker:
                        await app2._open_worker.wait()
                    await pilot2.pause()

                    assert app2.theme == "nord"
                    assert "custom" in app2.available_themes
                    assert app2.config.ai.provider == "ollama"
                    assert app2.config.ai.model == "llama3"
                    viewer2 = app2.query_one(PDFViewer)
                    start_pg = viewer2.current_page
                    await pilot2.press("space")
                    await pilot2.pause()
                    assert viewer2.current_page == start_pg + 1

        asyncio.run(_run())

    def test_malformed_toml_graceful_fallback_and_startup_toast(
        self, isolated_aura_env: Path, monkeypatch: pytest.MonkeyPatch
    ):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        broken_raw = '[ai\nprovider = "broken"\n'
        bad_toml = isolated_aura_env / "aura.toml"
        bad_toml.write_text(broken_raw, encoding="utf-8")
        pdf_path = _create_sample_pdf(isolated_aura_env / "bad_cfg.pdf", pages=2)

        async def _run():
            notifications: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _record_notify(self: AuraApp, message: str, *args, **kwargs) -> None:
                notifications.append((str(message), str(kwargs.get("severity", "information"))))
                orig_notify(self, message, *args, **kwargs)

            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=2
                    ),
                ),
                patch.object(AuraApp, "notify", _record_notify),
            ):
                app = AuraApp(file_path=pdf_path)
                async with app.run_test() as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    assert app.is_running is True
                    assert app.config.load_error is not None
                    assert "aura.toml" in app.config.load_error
                    assert app.config.ai.provider == "openai"
                    assert any(
                        "aura.toml" in msg and sev in ("warning", "error")
                        for msg, sev in notifications
                    )

                    # Runtime /theme still works in memory without clobbering the user's broken file
                    await pilot.press("a")
                    await pilot.pause()
                    if isinstance(app.screen, ModelConfigScreen):
                        await pilot.press("escape")
                        await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "/theme nord"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    assert app.theme == "nord"
                    assert bad_toml.read_text(encoding="utf-8") == broken_raw

        asyncio.run(_run())

    def test_p1_help_overlay_command_palette_yank_recolor_and_cbz_hygiene(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "p1_book.pdf", pages=4)
        cbz_path = isolated_aura_env / "p1_comic.cbz"
        buf = io.BytesIO()
        Image.new("RGB", (240, 320), (220, 220, 220)).save(buf, format="PNG")
        with zipfile.ZipFile(cbz_path, "w") as zf:
            zf.writestr("001.png", buf.getvalue())

        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
            ui=UIConfig(
                image_recolor="sepia",
                keybindings={"next_page": "space"},
            ),
        )

        async def _run():
            from textual.command import CommandPalette

            from aura.command_palette import AuraCommandProvider

            notifications: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _record_notify(self: AuraApp, message: str, *args, **kwargs) -> None:
                notifications.append((str(message), str(kwargs.get("severity", "information"))))
                orig_notify(self, message, *args, **kwargs)

            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=4
                    ),
                ),
                patch.object(AuraApp, "notify", _record_notify),
            ):
                app = AuraApp(file_path=pdf_path, config=config, initial_page=2)
                async with app.run_test(size=(130, 40)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer = app.query_one(PDFViewer)
                    # initial_page=2 (0-based) overrides saved progress -> page 3
                    assert viewer.current_page == 2

                    # '?' opens HelpScreen showing user keybinding override, filters, and closes
                    await pilot.press("question_mark")
                    await pilot.pause()
                    assert isinstance(app.screen, HelpScreen)
                    assert "Document & Navigation" in app.screen.rendered_text
                    assert "Space" in app.screen.rendered_text
                    assert "(custom)" in app.screen.rendered_text

                    app.screen.query_one("#help-filter", Input).value = "recolor"
                    await pilot.pause()
                    assert "recolor" in app.screen.rendered_text.lower()
                    assert "Quit Aura" not in app.screen.rendered_text

                    await pilot.press("escape")
                    await pilot.pause()
                    assert not isinstance(app.screen, HelpScreen)

                    # Dismissing HelpScreen on 'q' and '?'
                    await pilot.press("question_mark")
                    await pilot.pause()
                    assert isinstance(app.screen, HelpScreen)
                    await pilot.press("q")
                    await pilot.pause()
                    assert not isinstance(app.screen, HelpScreen)

                    await pilot.press("question_mark")
                    await pilot.pause()
                    assert isinstance(app.screen, HelpScreen)
                    await pilot.press("question_mark")
                    await pilot.pause()
                    assert not isinstance(app.screen, HelpScreen)

                    # 'y' selection yank: notifies when empty, copies when text is selected
                    notifications.clear()
                    with patch.object(app.screen, "get_selected_text", return_value=""):
                        await pilot.press("y")
                        await pilot.pause()
                    assert any("No text selected" in msg for msg, _ in notifications)

                    notifications.clear()
                    with (
                        patch.object(
                            app.screen,
                            "get_selected_text",
                            return_value="  Selected passage  ",
                        ),
                        patch.object(app, "copy_to_clipboard") as mock_clip,
                    ):
                        await pilot.press("y")
                        await pilot.pause()
                    mock_clip.assert_called_once_with("Selected passage")
                    assert any("Copied selection to clipboard." in msg for msg, _ in notifications)

                    # 'M' prefills excerpt from active selection when bookmark has no excerpt yet
                    with patch.object(
                        app.screen,
                        "get_selected_text",
                        return_value="Prefilled quote",
                    ):
                        await pilot.press("M")
                        await pilot.pause()
                    assert isinstance(app.screen, EditBookmarkScreen)
                    excerpt_w = app.screen.query_one("#bookmark-excerpt-input")
                    excerpt_val = (
                        excerpt_w.text if isinstance(excerpt_w, TextArea) else excerpt_w.value
                    )
                    assert excerpt_val == "Prefilled quote"
                    await pilot.click("#bookmark-save")
                    await pilot.pause()

                    # 'i' cycles image recolor mode and updates config.ui.image_recolor
                    if hasattr(viewer, "image_recolor"):
                        assert viewer.image_recolor == "sepia"
                    await pilot.press("i")
                    await pilot.pause()
                    assert app.config.ui.image_recolor in ("none", "dark", "sepia")

                    # Ctrl+P Command Palette opens and AuraCommandProvider exposes actions, chapters, bookmarks & AI
                    provider = AuraCommandProvider(app.screen)
                    discovered = [hit async for hit in provider.discover()]
                    titles = [str(hit.text) for hit in discovered]
                    assert "Open file" in titles
                    assert "Keybindings help" in titles
                    assert any(t.startswith("Chapter: Intro [sec] (p.1)") for t in titles)
                    assert any(t.startswith("Bookmark: p.3 —") for t in titles)
                    assert any("/summary" in t for t in titles)

                    matched = [hit async for hit in provider.search("Intro")]
                    assert any("Chapter: Intro [sec] (p.1)" in str(h.text) for h in matched)
                    chapter_hit = next(
                        h for h in discovered if str(h.text).startswith("Chapter: Intro [sec]")
                    )
                    chapter_hit.command()
                    await pilot.pause()
                    assert viewer.current_page == 0

                    await pilot.press("ctrl+p")
                    await pilot.pause()
                    assert isinstance(app.screen, CommandPalette)
                    await pilot.press("escape")
                    await pilot.pause()

                    # .cbz auto-switches TEXT -> IMAGE, and subsequent non-.cbz restores TEXT
                    assert viewer.view_mode == ViewMode.TEXT
                    app._open_pdf(cbz_path)
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.view_mode == ViewMode.IMAGE
                    assert app._auto_switched_image_for_cbz is True

                    app._open_pdf(pdf_path)
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.view_mode == ViewMode.TEXT
                    assert app._auto_switched_image_for_cbz is False

        asyncio.run(_run())

    def test_p1_unblocked_indexing_queries_encrypted_toast_and_live_search(
        self, isolated_aura_env: Path
    ):
        pdf_path = _create_sample_pdf(isolated_aura_env / "p1_indexing.pdf", pages=4)
        enc_path = isolated_aura_env / "secret.pdf"
        enc_path.write_bytes(b"%PDF-1.4")
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        async def _run():
            gate = threading.Event()
            stream_calls: list[dict[str, str]] = []
            notifications: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _record_notify(self: AuraApp, message: str, *args, **kwargs) -> None:
                notifications.append((str(message), str(kwargs.get("severity", "information"))))
                orig_notify(self, message, *args, **kwargs)

            async def _gated_build_index(self, engine, book_path, on_progress=None, cancel_event=None):
                if on_progress:
                    on_progress(1, 4)
                await asyncio.to_thread(gate.wait, 5.0)
                return 4

            def _fake_stream(user_text: str, *, rag_context: str = "", page_context: str = "", **kw):
                stream_calls.append(
                    {
                        "user_text": user_text,
                        "rag_context": rag_context,
                        "page_context": page_context,
                        "label": kw.get("page_context_label", ""),
                    }
                )

                async def _gen():
                    yield "Answer while indexing."

                return _gen()

            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=False, ready=False, stale=False, chunk_count=0
                    ),
                ),
                patch("aura.rag.RAGService.build_index", _gated_build_index),
                patch.object(AuraApp, "_maybe_compress_session", AsyncMock(return_value=None)),
                patch.object(AuraApp, "notify", _record_notify),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                with patch.object(app._ai_service, "stream_response", side_effect=_fake_stream):
                    async with app.run_test(size=(130, 40)) as pilot:
                        if app._open_worker:
                            await app._open_worker.wait()
                        await pilot.pause()

                        # Indexing is still running in the background, yet #ai-input is unblocked!
                        assert app._rag_indexing is True
                        sidebar = app.query_one(AISidebar)
                        ai_input = sidebar.query_one("#ai-input", ChatInput)
                        assert ai_input.disabled is False

                        # /summary runs immediately on current page without fallback warning
                        notifications.clear()
                        app.run_quick_slash_command("/summary")
                        if app._ai_worker:
                            await app._ai_worker.wait()
                        await pilot.pause()
                        assert len(stream_calls) == 1
                        assert "page_1" in stream_calls[0]["page_context"]
                        assert not any("Index still building" in m for m, _ in notifications)

                        # Book-scope free-form question while indexing falls back to current page + toast
                        notifications.clear()
                        app.on_aisidebar_chat_message_sent(
                            AISidebar.ChatMessageSent("What is this book about?", raw_text="What is this book about?")
                        )
                        if app._ai_worker:
                            await app._ai_worker.wait()
                        await pilot.pause()
                        assert len(stream_calls) == 2
                        assert "page_1" in stream_calls[1]["page_context"]
                        assert any(
                            "Index still building — answering from current page context" in m
                            for m, _ in notifications
                        )

                        # Live search dispatch calls set_searching(True) if present & delivers results
                        app.query_one("#pdf-scroll").focus()
                        await pilot.pause()
                        await pilot.press("slash")
                        await pilot.pause()
                        assert isinstance(app.screen, SearchDialog)
                        live_event = SimpleNamespace(
                            query="page_4",
                            case_sensitive=False,
                            regex=False,
                            request_id=None,
                        )
                        app.on_search_dialog_live_query_changed(live_event)
                        if app._search_worker:
                            await app._search_worker.wait()
                        await pilot.pause()
                        results_lv = app.screen.query_one("#search-results", ListView)
                        assert len(results_lv.children) >= 1
                        await pilot.press("escape")
                        await pilot.pause()

                        # Encrypted PDF error shows friendly warning toast instead of generic crash
                        notifications.clear()
                        orig_pdf_engine = PDFEngine

                        def _raise_encrypted(path, *a, **kw):
                            if Path(path).name == "secret.pdf":
                                raise ValueError("Document is password-protected: secret.pdf")
                            return orig_pdf_engine(path, *a, **kw)

                        with patch("aura.app.PDFEngine", side_effect=_raise_encrypted):
                            app._open_pdf(enc_path)
                            if app._open_worker:
                                await app._open_worker.wait()
                            await pilot.pause()
                        assert any(
                            "password-protected" in m and sev == "warning"
                            for m, sev in notifications
                        )

                        gate.set()
                        if app._rag_worker:
                            await app._rag_worker.wait()
                        await pilot.pause()

        asyncio.run(_run())
