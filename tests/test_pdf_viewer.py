"""Tests for PDFViewer stability, bidirectional continuous scroll, highlight escaping, zoom, and jump history."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image as PILImage
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.events import Resize
from textual.geometry import Size
from textual.widgets import Markdown, Static

import aura.widgets.tgp_image as tgp_image_mod
from aura.config import UIConfig
from aura.pdf_engine import PDFEngine
from aura.widgets.pdf_viewer import (
    PageIndicator,
    PageLayout,
    PDFViewer,
    ScrollMode,
    TextWidthMode,
    ViewMode,
    ZoomMode,
    _make_stable_image_class,
    highlight_markdown,
    next_spread_anchor,
    prev_spread_anchor,
    spread_pages_for,
)


def _create_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if "\n" in text:
            rc = page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=9)
            assert rc >= 0, f"Test text overflowed page box (rc={rc})"
        else:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


class _ViewerApp(App):
    def compose(self) -> ComposeResult:
        yield PDFViewer()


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


async def _wait_for_prefetch_settle(pilot, viewer: PDFViewer, timeout: float = 5.0) -> None:
    await _wait_for_resize_settle(pilot, viewer, timeout=timeout)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while (
        viewer._prefetch_timer is not None or viewer._prefetch_in_flight or viewer._prefetch_pending
    ) and loop.time() < deadline:
        await pilot.pause(0.02)
        await viewer.app.workers.wait_for_complete()
        await pilot.pause()


class TestPDFViewerZeroPage:
    def test_zero_page_engine_shows_empty_state_safely(self) -> None:
        calls: list[int] = []

        def _fail_md(page: int) -> str:
            calls.append(page)
            raise AssertionError("Must not index page 0 on 0-page document")

        zero_engine = SimpleNamespace(
            page_count=0,
            _closed=False,
            get_page_markdown=_fail_md,
            is_page_cached=lambda _p: False,
            is_image_cached=lambda _p, _w: False,
            close=lambda: None,
        )

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.load_pdf(zero_engine)  # type: ignore[arg-type]
                await app.workers.wait_for_complete()
                await pilot.pause()

                md_widget = viewer.query_one("#pdf-content", Markdown)
                img_widget = viewer.query_one("#pdf-image")
                indicator = viewer.query_one(PageIndicator)

                assert md_widget.display is True
                assert img_widget.display is False
                assert "Document has no pages" in md_widget._markdown
                assert indicator.total == 0
                assert indicator.page == 0
                assert viewer.get_current_text() == ""

                viewer.scroll_mode = ScrollMode.CONTINUOUS
                await app.workers.wait_for_complete()
                assert "Document has no pages" in md_widget._markdown
                assert viewer._loaded_pages == set()

                viewer.view_mode = ViewMode.IMAGE
                await app.workers.wait_for_complete()
                assert md_widget.display is True
                assert img_widget.display is False
                assert "Document has no pages" in md_widget._markdown

                viewer.zoom_in()
                viewer.first_page()
                viewer.last_page()
                assert viewer.jump_back() is False
                assert viewer.jump_forward() is False
                assert calls == []

        asyncio.run(_run())


class TestPDFViewerContinuousScroll:
    def test_eviction_and_upward_load_ahead_keep_viewport_anchored(self, tmp_path: Path) -> None:
        page_body = "\n\n".join(
            f"Paragraph {n} with enough text to occupy vertical lines in terminal."
            for n in range(4)
        )
        pages = [f"Page {i} header\n\n{page_body}" for i in range(40)]
        pdf_file = _create_pdf(tmp_path / "bidi_scroll.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    if viewer._scroll_timer is not None:
                        viewer._scroll_timer.stop()

                    # Load pages 6..29 so 30 pages total are laid out (below eviction cap).
                    viewer._load_dynamic_pages(6, 30)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert len(viewer._loaded_pages) == 30

                    scroll = viewer.query_one("#pdf-scroll")
                    sep20 = viewer.query_one("#sep-20")
                    scroll.scroll_to(y=sep20.virtual_region.y, animate=False)
                    await pilot.pause()
                    viewer._update_visible_page()
                    assert viewer.current_page == 20

                    sep20_y_before = sep20.region.y
                    scroll_y_before = scroll.scroll_y
                    assert scroll_y_before > 50

                    # Loading 30..34 pushes loaded count to 35 (> 30) -> evicts 0..9 above viewport.
                    viewer._load_dynamic_pages(30, 35)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert min(viewer._loaded_pages) == 10
                    assert max(viewer._loaded_pages) == 34
                    assert not viewer.query("#sep-0")
                    assert scroll.scroll_y < scroll_y_before
                    assert viewer.query_one("#sep-20").region.y == sep20_y_before

                    # Scroll near top of #pdf-scroll -> upward load-ahead loads [5, 10) cleanly.
                    scroll.scroll_to(y=2, animate=False, immediate=True)
                    await pilot.pause()
                    sep10 = viewer.query_one("#sep-10")
                    sep10_y_before = sep10.region.y

                    viewer._check_scroll()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert min(viewer._loaded_pages) == 5
                    assert viewer.current_page == 10
                    assert scroll.scroll_y > 2
                    assert viewer.query_one("#sep-10").region.y == sep10_y_before

                    children_ids = [c.id for c in scroll.children if c.id]
                    assert children_ids.index("sep-5") < children_ids.index("sep-10")

                    # Scroll near top again -> loads [0, 5) back to document start.
                    scroll.scroll_to(y=1, animate=False, immediate=True)
                    await pilot.pause()
                    sep5 = viewer.query_one("#sep-5")
                    sep5_y_before = sep5.region.y

                    viewer._check_scroll()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert min(viewer._loaded_pages) == 0
                    assert scroll.scroll_y > 1
                    assert viewer.query_one("#sep-5").region.y == sep5_y_before
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_upward_load_ahead_after_jump(self, tmp_path: Path) -> None:
        page_body = "\n\n".join(f"Line {k} on page" for k in range(5))
        pages = [f"Header {i}\n\n{page_body}" for i in range(25)]
        pdf_file = _create_pdf(tmp_path / "jump_up.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    if viewer._scroll_timer is not None:
                        viewer._scroll_timer.stop()

                    viewer.go_to_page(15)
                    await _wait_for_page_settle(pilot, viewer)

                    assert min(viewer._loaded_pages) == 14
                    scroll = viewer.query_one("#pdf-scroll")
                    scroll.scroll_to(y=2, animate=False, immediate=True)
                    await pilot.pause()
                    sep14_y = viewer.query_one("#sep-14").region.y

                    viewer._check_scroll()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert min(viewer._loaded_pages) == 9
                    assert scroll.scroll_y > 2
                    assert viewer.query_one("#sep-14").region.y == sep14_y
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_stale_scroll_load_finally_does_not_clear_newer_loading_pages(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_pdf(tmp_path / "stale_seq.pdf", ["P0", "P1", "P2"])

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    started = asyncio.Event()
                    release = asyncio.Event()

                    async def _blocked_to_thread(fn, *args, **kwargs):
                        started.set()
                        await release.wait()
                        return fn(*args, **kwargs)

                    viewer._clear_dynamic_pages()
                    with engine._cache_lock:
                        engine._cache.clear()
                    stale_seq = viewer._scroll_load_seq
                    viewer._loading_pages.update([0, 1])

                    with patch(
                        "aura.widgets.pdf_viewer.asyncio.to_thread",
                        side_effect=_blocked_to_thread,
                    ):
                        stale_task = asyncio.create_task(
                            viewer._load_dynamic_pages_async(engine, [0, 1], stale_seq)
                        )
                        await asyncio.wait_for(started.wait(), timeout=5.0)

                        # Simulate clear + newer load claiming page 0 before stale task finishes.
                        viewer._clear_dynamic_pages()
                        assert viewer._scroll_load_seq != stale_seq
                        viewer._loading_pages.add(0)

                        release.set()
                        await stale_task

                    assert 0 in viewer._loading_pages
                finally:
                    engine.close()

        asyncio.run(_run())


class TestHighlightMarkdownEdgeCases:
    def test_protects_multi_backtick_fences_autolinks_and_block_syntax(self) -> None:
        # Multi-backtick inline code (including nested backticks and 3-backtick inner text)
        multi = "Use ``aura `inner` code`` and `` ```aura``` `` or aura outside."
        assert (
            highlight_markdown(multi, "aura")
            == "Use ``aura `inner` code`` and `` ```aura``` `` or **`aura`** outside."
        )

        # Fenced code blocks (backticks, nested 4-backtick fences, and tildes)
        fenced = "````md\n```\naura\n```\n````\n~~~python\n# aura\n~~~\nPlain aura."
        assert highlight_markdown(fenced, "aura") == (
            "````md\n```\naura\n```\n````\n~~~python\n# aura\n~~~\nPlain **`aura`**."
        )

        # Autolinks (<https://...> and <mailto:...>)
        autolink = (
            "See <https://example.com/aura> or <HTTP://AURA.DEV/x> "
            "and <mailto:aura@example.com> for aura."
        )
        assert highlight_markdown(autolink, "aura") == (
            "See <https://example.com/aura> or <HTTP://AURA.DEV/x> "
            "and <mailto:aura@example.com> for **`aura`**."
        )

        # Link targets with balanced parentheses stay untouched
        wiki = "Read [aura guide](https://en.wikipedia.org/wiki/Aura_(2024)) today."
        assert (
            highlight_markdown(wiki, "aura")
            == "Read [**`aura`** guide](https://en.wikipedia.org/wiki/Aura_(2024)) today."
        )

        # Line-leading headings, blockquotes, and table separator lines stay valid
        blocks = (
            "# aura heading\n"
            "> aura quote\n"
            ">> nested aura\n"
            "| col | aura |\n"
            "| --- | :---: |\n"
            "| x | aura |"
        )
        assert highlight_markdown(blocks, "#") == blocks
        assert highlight_markdown(blocks, ">") == blocks
        assert highlight_markdown(blocks, "-") == blocks
        assert highlight_markdown(blocks, ":") == blocks
        hl_blocks = highlight_markdown(blocks, "aura")
        assert hl_blocks.startswith(
            "# **`aura`** heading\n> **`aura`** quote\n>> nested **`aura`**"
        )
        assert "\n| --- | :---: |\n" in hl_blocks

        # Matches spanning newlines highlight each non-empty line separately
        multiline = "alpha one\ntwo beta"
        assert (
            highlight_markdown(multiline, r"one\ntwo", regex=True)
            == "alpha **`one`**\n**`two`** beta"
        )
        blank_span = "alpha\n\nbeta"
        assert (
            highlight_markdown(blank_span, r"alpha\s+beta", regex=True)
            == "**`alpha`**\n\n**`beta`**"
        )


class TestPDFViewerNarrowZoomAndJumpHistory:
    def test_narrow_viewport_image_zoom_out_shrinks(self, tmp_path: Path) -> None:
        pdf_file = _create_pdf(tmp_path / "narrow_zoom.pdf", ["Page 0", "Page 1"])

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(50, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()

                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        img_widget = viewer.query_one("#pdf-image")
                        assert viewer.query_one("#pdf-scroll").size.width == 50
                        indicator = viewer.query_one(PageIndicator)
                        fit_p_width = img_widget.region.width
                        assert fit_p_width > 0

                        # Zooming out from FIT-P stays at FIT-P (minimum centered page)
                        viewer.zoom_out()
                        await pilot.pause()
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"

                        # Switch to FIT-W and step smoothly down by 5% until snapping back to FIT-P
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH

                        for expected_scale in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65):
                            viewer.zoom_out()
                            await _wait_for_zoom_flush(pilot, viewer)
                            assert viewer._zoom_scale == expected_scale
                            expected_cols = min(48, int(round(50 * expected_scale)))
                            assert img_widget.styles.width.value == expected_cols

                        # Next step falls below FIT-P (~0.64) -> snaps cleanly back to FIT-P
                        viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert img_widget.region.width == fit_p_width

                        # cols == 0 fallback uses 80 columns
                        viewer._zoom_mode = ZoomMode.CUSTOM
                        viewer._zoom_scale = 0.8
                        viewer._apply_image_zoom_styles(0)
                        assert img_widget.styles.width.value == int(80 * 0.8)
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_jump_back_and_forward_skip_current_and_invalid_entries(self, tmp_path: Path) -> None:
        pages = [f"Page {i}" for i in range(6)]
        pdf_file = _create_pdf(tmp_path / "jump_dedup.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()

                    viewer.go_to_page(3)
                    viewer.go_to_page(5)
                    assert viewer._back_stack == [0, 3]

                    # Simulate navigating manually back to 3 so top of _back_stack == current_page.
                    viewer.prev_page()
                    viewer.prev_page()
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 3

                    # Should skip 3 and jump directly to 0.
                    assert viewer.jump_back() is True
                    assert viewer.current_page == 0
                    assert viewer._back_stack == []
                    assert viewer._forward_stack == [3]

                    # Only stale/current/out-of-range entries left -> returns False, no move.
                    viewer._back_stack = [-1, 99, 0]
                    assert viewer.jump_back() is False
                    assert viewer.current_page == 0
                    assert viewer._back_stack == []
                    assert viewer._forward_stack == [3]

                    # Forward stack skips out-of-range and current_page entries too.
                    viewer._forward_stack = [4, 0, -2, 12]
                    assert viewer.jump_forward() is True
                    assert viewer.current_page == 4
                    assert viewer._forward_stack == []
                    assert viewer._back_stack == [0]

                    viewer._forward_stack = [4, 100, -1]
                    assert viewer.jump_forward() is False
                    assert viewer.current_page == 4
                    assert viewer._forward_stack == []
                finally:
                    engine.close()

        asyncio.run(_run())


class TestSpreadPairingMath:
    def test_spread_pairing_cover_on_and_off(self) -> None:
        assert spread_pages_for(0, 0) == ()
        assert next_spread_anchor(0, 0) is None
        assert prev_spread_anchor(0, 0) is None

        # 5 pages with solo cover: (0,), (1, 2), (3, 4)
        assert spread_pages_for(0, 5, cover_page=True) == (0,)
        assert spread_pages_for(1, 5, cover_page=True) == (1, 2)
        assert spread_pages_for(2, 5, cover_page=True) == (1, 2)
        assert spread_pages_for(3, 5, cover_page=True) == (3, 4)
        assert spread_pages_for(4, 5, cover_page=True) == (3, 4)
        assert next_spread_anchor(0, 5, cover_page=True) == 1
        assert next_spread_anchor(1, 5, cover_page=True) == 3
        assert next_spread_anchor(3, 5, cover_page=True) is None
        assert prev_spread_anchor(3, 5, cover_page=True) == 1
        assert prev_spread_anchor(1, 5, cover_page=True) == 0
        assert prev_spread_anchor(0, 5, cover_page=True) is None

        # 4 pages with solo cover ends on solo page (3,)
        assert spread_pages_for(3, 4, cover_page=True) == (3,)

        # 5 pages without cover: (0, 1), (2, 3), (4,)
        assert spread_pages_for(0, 5, cover_page=False) == (0, 1)
        assert spread_pages_for(1, 5, cover_page=False) == (0, 1)
        assert spread_pages_for(2, 5, cover_page=False) == (2, 3)
        assert spread_pages_for(4, 5, cover_page=False) == (4,)
        assert next_spread_anchor(0, 5, cover_page=False) == 2
        assert next_spread_anchor(2, 5, cover_page=False) == 4
        assert next_spread_anchor(4, 5, cover_page=False) is None
        assert prev_spread_anchor(4, 5, cover_page=False) == 2
        assert prev_spread_anchor(2, 5, cover_page=False) == 0
        assert prev_spread_anchor(0, 5, cover_page=False) is None


class TestPhase1ReadableWidthAndImageFit:
    def test_text_mode_comfort_centering_monotonic_zoom_and_continuous(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_pdf(
            tmp_path / "text_width.pdf",
            ["Alpha page zero", "Beta page one", "Gamma page two"],
        )

        async def _run_wide() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    md_widget = viewer.query_one("#pdf-content", Markdown)
                    indicator = viewer.query_one(PageIndicator)
                    # Comfort mode on 140-col screen caps width at 100 and centers it.
                    assert viewer._text_width_mode == TextWidthMode.COMFORT
                    assert md_widget.styles.width.value == 100
                    assert md_widget.region.width == 100
                    assert md_widget.region.x == 20
                    assert indicator.text_width_label == "100col"

                    # Monotonic zoom_out -> narrower than 100
                    viewer.zoom_out()
                    await pilot.pause()
                    narrow_w = md_widget.region.width
                    assert viewer._text_width_mode == TextWidthMode.CUSTOM
                    assert narrow_w < 100
                    assert indicator.text_width_label.endswith("%")

                    # Toggle fit mode switches to 100% full width and back to comfort
                    viewer.toggle_fit_mode()
                    await pilot.pause()
                    assert viewer._text_width_mode == TextWidthMode.FULL
                    assert indicator.text_width_label == "100%"
                    assert md_widget.region.width == 140

                    viewer.toggle_fit_mode()
                    await pilot.pause()
                    assert viewer._text_width_mode == TextWidthMode.COMFORT
                    assert md_widget.region.width == 100

                    # Continuous mode inherits centered readable width and updates on zoom_out
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    page0 = viewer.query_one("#page-0", Markdown)
                    assert page0.region.width == 100
                    assert page0.region.x == 20

                    viewer.zoom_out()
                    await pilot.pause()
                    assert page0.region.width < 100

                    viewer.zoom_reset()
                    await pilot.pause()
                    assert viewer._text_width_mode == TextWidthMode.COMFORT
                    assert page0.region.width == 100
                finally:
                    engine.close()

        async def _run_narrow() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    indicator = viewer.query_one(PageIndicator)
                    md_widget = viewer.query_one("#pdf-content", Markdown)
                    assert indicator.text_width_label == "FIT"
                    assert md_widget.region.width == 80

                    viewer.zoom_out()
                    await pilot.pause()
                    assert viewer._text_width_mode == TextWidthMode.CUSTOM
                    assert indicator.text_width_label == "90%"
                    assert md_widget.region.width == 72
                    assert md_widget.region.x == 4
                finally:
                    engine.close()

        asyncio.run(_run_wide())
        asyncio.run(_run_narrow())

    def test_image_fit_page_cycle_center_and_horizontal_pan(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "aspect_mix.pdf"
        doc = pymupdf.open()
        p0 = doc.new_page(width=600, height=850)
        p0.insert_text((72, 72), "Portrait page")
        p1 = doc.new_page(width=1200, height=400)
        p1.insert_text((72, 72), "Wide panorama page")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        img = viewer.query_one("#pdf-image")
                        indicator = viewer.query_one(PageIndicator)

                        # Portrait fits height cleanly and is centered horizontally
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"
                        assert img.region.height == scroll.size.height
                        assert 0 < img.region.width < scroll.size.width
                        assert scroll.styles.align_horizontal == "center"
                        assert img.region.x > 0
                        portrait_fit_w = img.region.width

                        # Bounded min: zoom_out from FIT-P stays at FIT-P
                        viewer.zoom_out()
                        await pilot.pause()
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE

                        # Drain/stop background page-1 prefetch so spy_render only observes zoom.
                        viewer._stop_timers()
                        await app.workers.wait_for_complete()
                        viewer._stop_timers()

                        # Smooth 5% CSS/TGP zoom_in from portrait FIT-P to FIT-W (zero re-rasterization)
                        with patch.object(
                            engine,
                            "render_page_image",
                            wraps=engine.render_page_image,
                        ) as spy_render:
                            prev_w = portrait_fit_w
                            for expected_scale in (
                                0.45,
                                0.5,
                                0.55,
                                0.6,
                                0.65,
                                0.7,
                                0.75,
                                0.8,
                                0.85,
                                0.9,
                                0.95,
                            ):
                                viewer.zoom_in()
                                await _wait_for_zoom_flush(pilot, viewer)
                                assert viewer._zoom_mode == ZoomMode.CUSTOM
                                assert viewer._zoom_scale == expected_scale
                                assert img.region.width > prev_w
                                prev_w = img.region.width
                            viewer.zoom_in()
                            await _wait_for_zoom_flush(pilot, viewer)
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            assert indicator.zoom_label == "FIT-W"
                            assert spy_render.call_count == 0

                        # Repeated '+' beyond FIT-W stays bounded cleanly at FIT-W (max screen width, never overflows)
                        avail_cols = viewer._stable_image_cols(scroll.size.width, scroll)
                        for _ in range(15):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.styles.align_horizontal == "center"
                        assert img.region.width <= avail_cols
                        assert scroll.max_scroll_x == 0
                        assert scroll.max_scroll_y > 0

                        # TGP 290-cell safety clamp protects oversized viewports vertically & horizontally
                        viewer._apply_image_zoom_styles(cols=400, rows=120, img_w=600, img_h=850)
                        clamped_w = img.styles.width.value
                        assert 20 <= clamped_w <= viewer._MAX_TGP_CELLS
                        assert (clamped_w / viewer._cell_aspect_ratio()) * (
                            850 / 600
                        ) <= viewer._MAX_TGP_CELLS

                        # 'f' cycles cleanly FIT-W -> FIT-H -> FIT-P -> FIT-W
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_HEIGHT
                        assert indicator.zoom_label == "FIT-H"

                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"

                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH

                        # Ultra-wide panorama fits width in FIT-P, stays bounded on '+', and supports FIT-H panning
                        viewer.next_page()
                        await _wait_for_page_settle(pilot, viewer)
                        viewer.zoom_reset()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert img.styles.width.is_fraction
                        assert scroll.styles.align_horizontal == "center"
                        assert scroll.max_scroll_x == 0
                        for _ in range(5):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert scroll.max_scroll_x == 0

                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.styles.align_horizontal == "left"
                        assert scroll.max_scroll_x > 0
                        viewer.scroll_horizontal(8)
                        await pilot.pause()
                        assert scroll.scroll_x > 0
                        viewer.scroll_horizontal(-8)
                        await pilot.pause()
                        assert scroll.scroll_x == 0
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_rapid_image_zoom_coalesces_and_stable_tgp_skips_redundant_uploads(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_pdf(tmp_path / "rapid_zoom.pdf", ["Rapid zoom page"])

        async def _run_debounce() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(120, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        with patch.object(
                            viewer,
                            "_apply_image_zoom_styles",
                            wraps=viewer._apply_image_zoom_styles,
                        ) as spy_styles:
                            for _ in range(35):
                                viewer.zoom_in()
                            # Indicator updates immediately while style flush waits for debounce
                            assert spy_styles.call_count == 0
                            assert viewer._zoom_timer is not None
                            assert viewer.query_one(PageIndicator).zoom_label == "FIT-W"
                            await _wait_for_zoom_flush(pilot, viewer)
                            assert spy_styles.call_count == 1
                            assert viewer.query_one("#pdf-scroll").max_scroll_x == 0
                finally:
                    engine.close()

        async def _run_stable_tgp() -> None:
            tgp_image_mod.ensure_terminal_probed()
            from textual_image.widget import TGPImage

            FastTGP = _make_stable_image_class(TGPImage)
            batches: list[list[str]] = []

            def _spy_write(sequences: list[str], *, immediate: bool = False) -> None:
                batches.append(list(sequences))

            class _TGPApp(App):
                CSS = "#s { width: 1fr; height: 1fr; align-horizontal: center; }"

                def compose(self) -> ComposeResult:
                    with ScrollableContainer(id="s"):
                        yield FastTGP(id="img")

            with patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_spy_write):
                app = _TGPApp()
                async with app.run_test(size=(120, 30)) as pilot:
                    img = app.query_one("#img", FastTGP)
                    img.styles.width = "auto"
                    img.styles.height = "100%"
                    img.image = PILImage.new("RGB", (1200, 1700), (200, 100, 50))
                    await pilot.pause()
                    assert len(batches) == 1
                    assert any("a=t," in seq for seq in batches[0])
                    assert any("a=p," in seq for seq in batches[0])

                    # Same-size repaint must reuse cached renderable (0 TGP writes)
                    batches.clear()
                    img.refresh()
                    await pilot.pause()
                    assert batches == []

                    # Resizing updates GPU virtual placement without re-uploading or deleting texture
                    img.styles.width = 96
                    img.styles.height = "auto"
                    await pilot.pause()
                    assert len(batches) == 1
                    sent = "".join(batches[0])
                    assert "a=t," not in sent
                    assert "d=I," not in sent
                    assert "a=d,d=i," in sent
                    assert f"c={img.region.width},r={img.region.height},U=1" in sent

        asyncio.run(_run_debounce())
        asyncio.run(_run_stable_tgp())


class TestPhase2SpreadLayout:
    def test_text_spread_cover_navigation_highlight_and_continuous_restore(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Unique aura marker page_{i} body." for i in range(5)]
        pdf_file = _create_pdf(tmp_path / "spread_text.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS

                    # Entering spread suspends continuous mode cleanly & shows solo cover 0
                    viewer.toggle_layout()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    indicator = viewer.query_one(PageIndicator)
                    assert viewer.page_layout == PageLayout.SPREAD
                    assert viewer.effective_layout == PageLayout.SPREAD
                    assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                    assert viewer.get_visible_pages() == (0,)
                    assert indicator.layout_label == "2P·C"
                    assert viewer.query_one("#pdf-content", Markdown).display is True
                    assert viewer.query_one("#pdf-spread").display is False

                    # Next spread -> (1, 2) side-by-side
                    viewer.next_page()
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 1
                    assert viewer.get_visible_pages() == (1, 2)
                    assert indicator.end_page == 2
                    assert "Pages 2-3/5" in indicator.render()
                    assert viewer.query_one("#pdf-spread").display is True
                    assert viewer.query_one("#pdf-content", Markdown).display is False
                    left_md = viewer.query_one("#pdf-spread-left", Markdown)
                    right_md = viewer.query_one("#pdf-spread-right", Markdown)
                    assert "page_1" in left_md._markdown
                    assert "page_2" in right_md._markdown
                    assert "Page 2 / 5" in str(viewer.query_one("#spread-left-sep", Static).content)
                    assert "Page 3 / 5" in str(
                        viewer.query_one("#spread-right-sep", Static).content
                    )

                    # Search highlight updates both spread panes
                    viewer.set_search_highlight("aura")
                    await _wait_for_page_settle(pilot, viewer)
                    assert "**`aura`**" in left_md._markdown
                    assert "**`aura`**" in right_md._markdown
                    combined_text = viewer.get_current_text()
                    assert "Page 2" in combined_text and "Page 3" in combined_text

                    # Toggle cover pairing off -> shifts (1, 2) -> (0, 1)
                    assert viewer.toggle_cover_page() is True
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.get_visible_pages() == (0, 1)
                    assert indicator.layout_label == "2P"

                    # Last page with cover off on 5-page doc -> solo page (4,)
                    viewer.last_page()
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.get_visible_pages() == (4,)
                    assert viewer.query_one("#pdf-content", Markdown).display is True
                    assert viewer.query_one("#pdf-spread").display is False

                    # Next at end is no-op; prev goes back to (2, 3)
                    viewer.next_page()
                    assert viewer.current_page == 4
                    viewer.prev_page()
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.get_visible_pages() == (2, 3)

                    # Leaving spread auto-restores continuous scroll
                    viewer.toggle_layout()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.page_layout == PageLayout.SINGLE
                    assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_image_spread_composite_and_responsive_fallback(self, tmp_path: Path) -> None:
        pages = [f"Spread image page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "spread_img.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="single", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()

                        viewer.toggle_layout()
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)

                        # Narrow container below 110 -> falls back to 2P->1P automatically
                        viewer.styles.width = 90
                        await _wait_for_resize_settle(pilot, viewer)
                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert indicator.layout_label == "2P→1P"
                        assert viewer.query_one("#pdf-content", Markdown).display is True
                        assert viewer.query_one("#pdf-spread").display is False

                        # Widen back -> auto-restores spread layout
                        viewer.styles.width = "1fr"
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert indicator.layout_label == "2P·C"

                        # Image spread composes double-wide image cleanly
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        img_widget = viewer.query_one("#pdf-image")
                        assert img_widget.image is not None
                        assert img_widget.image.width > img_widget.image.height
                        assert "Pages 2-3/4" in indicator.render()
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_image_spread_ratio_fallback_and_immediate_resize(self, tmp_path: Path) -> None:
        pages = [f"Spread ratio page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "spread_ratio.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 45)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)

                        scroll = viewer.query_one("#pdf-scroll")
                        img_widget = viewer.query_one("#pdf-image")
                        indicator = viewer.query_one(PageIndicator)

                        # At 44 viewport rows, ideal spread ~124 cols -> 60% ratio = 75 cols
                        assert viewer.effective_spread_min_width == 75
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)
                        natural_ar = img_widget.image.width / img_widget.image.height

                        # Narrow to 95 cols (< TEXT 110, >= IMAGE 75): keeps SPREAD at true natural aspect ratio
                        # and shrinks horizontally immediately without overflow or distortion
                        with patch.object(viewer, "_TGP_RESIZE_THROTTLE", 10.0):
                            viewer.styles.width = 95
                            await pilot.pause()
                            if viewer._resize_timer is None:
                                await pilot.pause()
                            assert viewer._resize_timer is not None
                            assert viewer.effective_layout == PageLayout.SPREAD
                            assert viewer.get_visible_pages() == (1, 2)
                            assert scroll.max_scroll_x == 0
                            assert scroll.max_scroll_y == 0
                            assert img_widget.region.width == 94
                            assert img_widget.region.height < scroll.size.height

                            # Quick widen back before resize throttle fires cancels stale timer & restores width
                            viewer.styles.width = "1fr"
                            await pilot.pause()
                            if viewer._resize_timer is not None:
                                await pilot.pause()
                            assert viewer._resize_timer is None
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer._last_image_width == 140
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - natural_ar)
                            < 0.02
                        )

                        # Settle at 95 cols -> rendered image preserves true undistorted natural aspect ratio
                        viewer.styles.width = 95
                        await _wait_for_resize_settle(pilot, viewer)
                        assert img_widget.region.width == 94
                        assert img_widget.region.height == 33
                        assert scroll.max_scroll_x == 0
                        assert scroll.max_scroll_y == 0
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - natural_ar)
                            < 0.02
                        )

                        # Narrow to 70 cols (< 75 ratio threshold): falls back 2P->1P
                        viewer.styles.width = 70
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert viewer.get_visible_pages() == (1,)
                        assert indicator.layout_label == "2P→1P"

                        # Widen back to 95 cols: auto-restores SPREAD at true natural aspect ratio
                        viewer.styles.width = 95
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)
                        assert indicator.layout_label == "2P·C"
                        assert img_widget.region.width == 94
                        assert img_widget.region.height == 33

                        # Tall viewport is still capped at _spread_min_width (110)
                        assert viewer._effective_spread_min_width(rows=100) == 110
                        # Short viewport respects 65-col floor unless _spread_min_width is lower
                        assert viewer._effective_spread_min_width(rows=25) == 65
                        viewer.configure_defaults(
                            UIConfig(default_layout="spread", spread_min_width=60)
                        )
                        assert viewer._effective_spread_min_width(rows=25) == 60
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_view_mode_toggle_at_intermediate_width_updates_spread_layout(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Toggle view page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "toggle_view_spread.pdf", pages)
        layout_events: list[PDFViewer.LayoutChanged] = []

        class _TrackingViewerApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

            def on_pdfviewer_layout_changed(self, event: PDFViewer.LayoutChanged) -> None:
                layout_events.append(event)

        async def _run() -> None:
            app = _TrackingViewerApp()
            async with app.run_test(size=(95, 35)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine, initial_page=2)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.view_mode == ViewMode.TEXT
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert indicator.layout_label == "2P→1P"
                        assert viewer.get_visible_pages() == (2,)
                        layout_events.clear()

                        # Switching to IMAGE at 95 cols activates SPREAD and normalizes anchor
                        viewer.toggle_view_mode()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.current_page == 1
                        assert viewer.get_visible_pages() == (1, 2)
                        assert indicator.layout_label == "2P·C"
                        assert len(layout_events) == 1

                        # Switching back to TEXT returns to 2P->1P cleanly
                        viewer.toggle_view_mode()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert indicator.layout_label == "2P→1P"
                        assert viewer.get_visible_pages() == (1,)
                        assert len(layout_events) == 2
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_exact_cell_aspect_ratio_full_vertical_resolution_and_drag_throttle(
        self, tmp_path: Path
    ) -> None:
        with (
            patch("sys.__stdout__") as mock_stdout,
            patch(
                "textual_image._terminal.get_tiocgwinsz",
                return_value=(45, 155, 1440, 900),
            ),
        ):
            mock_stdout.isatty.return_value = True
            ratio = PDFViewer._cell_aspect_ratio()
            assert abs(ratio - ((900 / 45) / (1440 / 155))) < 1e-6

        pages = [f"Sharp spread page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "sharp_throttle.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(155, 45)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)

                        # Rapid continuous drag narrowing must not reset/starve throttle timer
                        viewer.on_resize(Resize(Size(120, 45), Size(120, 45), Size(120, 45)))
                        first_timer = viewer._resize_timer
                        assert first_timer is not None
                        viewer.on_resize(Resize(Size(108, 45), Size(108, 45), Size(108, 45)))
                        assert viewer._resize_timer is first_timer
                        if viewer._resize_timer is not None:
                            viewer._resize_timer.stop()
                            viewer._resize_timer = None
                        viewer._pending_resize_width = 0

                        viewer.styles.width = 95
                        await _wait_for_resize_settle(pilot, viewer)

                        img_widget = viewer.query_one("#pdf-image")
                        assert viewer._last_image_width == 95
                        assert img_widget.region.width == 94
                        assert img_widget.region.height == 33
                        # True natural spread aspect ratio preserved without anisotropic distortion
                        assert img_widget.image is not None
                        nat_spread_ar = engine.get_spread_aspect_ratio(
                            1, 2, viewer._get_image_render_width(spread=True, cols=95)
                        )
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - nat_spread_ar)
                            < 0.02
                        )
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_single_page_vertical_fill_on_narrow_column_and_squeeze_floor(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Narrow 1P page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "narrow_1p.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 45)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)

                        scroll = viewer.query_one("#pdf-scroll")
                        img_widget = viewer.query_one("#pdf-image")
                        natural_ar = engine.get_page_aspect_ratio(1)

                        # Narrow to 50 cols (2P->1P fallback): preserves true natural aspect ratio
                        # without horizontal squeeze distortion.
                        viewer.styles.width = 50
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert img_widget.region.width == 49
                        assert img_widget.region.height == 35
                        assert scroll.max_scroll_y == 0
                        assert img_widget.image is not None
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - natural_ar)
                            < 0.02
                        )

                        # Very narrow column (30 cols) still preserves true natural aspect ratio.
                        viewer.styles.width = 30
                        await _wait_for_resize_settle(pilot, viewer)
                        assert img_widget.region.width == 29
                        assert img_widget.region.height < scroll.size.height
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - natural_ar)
                            < 0.02
                        )
                finally:
                    engine.close()

        asyncio.run(_run())


class TestEvictionFrameConsistency:
    def test_frame_painted_before_prune_completes_keeps_viewport_anchored(
        self, tmp_path: Path
    ) -> None:
        page_body = "\n\n".join(
            f"Paragraph {n} with enough text to occupy vertical lines in terminal."
            for n in range(4)
        )
        pages = [f"Page {i} header\n\n{page_body}" for i in range(40)]
        pdf_file = _create_pdf(tmp_path / "evict_frame.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    if viewer._scroll_timer is not None:
                        viewer._scroll_timer.stop()
                    viewer._load_dynamic_pages(6, 30)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    scroll = viewer.query_one("#pdf-scroll")
                    sep20 = viewer.query_one("#sep-20")
                    scroll.scroll_to(y=sep20.virtual_region.y, animate=False)
                    await pilot.pause()
                    viewer._update_visible_page()
                    y_before = sep20.region.y

                    viewer._loaded_pages.update(range(30, 35))
                    viewer._evict_far_pages()
                    # widget.remove() detaches asynchronously; simulate the screen
                    # update timer painting a frame before the prune finishes.
                    assert viewer.query("#sep-0")
                    app.screen._refresh_layout(app.screen.size)
                    assert sep20.region.y == y_before

                    await pilot.pause(0.1)
                    assert not viewer.query("#sep-0")
                    assert sep20.region.y == y_before
                finally:
                    engine.close()

        asyncio.run(_run())


class TestSpreadPrefetchPreencode:
    def test_half_width_spread_pages_are_not_png_preencoded(self, tmp_path: Path) -> None:
        pages = [f"Spread image page {i}" for i in range(8)]
        pdf_file = _create_pdf(tmp_path / "spread_prefetch.pdf", pages)
        encoded: list[tuple[int, int]] = []
        real_encode = tgp_image_mod.encode_pil_png_base64

        def _spy(img: PILImage.Image) -> str:
            encoded.append(img.size)
            return real_encode(img)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch("aura.widgets.pdf_viewer.TIImage.is_fast_tgp", True, create=True),
                        patch("aura.widgets.pdf_viewer.encode_pil_png_base64", side_effect=_spy),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(3)
                        await _wait_for_prefetch_settle(pilot, viewer)
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert len(viewer.get_visible_pages()) == 2

                        half_width = max(
                            200, (viewer._get_image_render_width(spread=True) - 12) // 2
                        )
                        # Prefetch warmed the half-width page cache...
                        assert any(engine.is_image_cached(p, half_width) for p in range(8))
                        # ...but only composited spreads / full-width pages got encoded.
                        assert encoded
                        assert all(w != half_width for w, _h in encoded)
                finally:
                    engine.close()

        asyncio.run(_run())


class TestAuditOptimizationGuardrails:
    def test_v1_batch_dynamic_removal_uses_single_remove_children(self, tmp_path: Path) -> None:
        pages = [f"Batch page {i}" for i in range(8)]
        pdf_file = _create_pdf(tmp_path / "v1_batch.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    scroll = viewer.query_one("#pdf-scroll")
                    assert len(viewer._loaded_pages) == 6
                    assert len(viewer._page_widgets) == 6

                    with patch.object(
                        scroll, "remove_children", wraps=scroll.remove_children
                    ) as spy_remove:
                        # Empty list must early-return without touching DOM.
                        viewer._remove_dynamic_widgets([])
                        assert spy_remove.call_count == 0

                        viewer._clear_dynamic_pages()
                        assert spy_remove.call_count == 1
                        batch_arg = spy_remove.call_args.args[0]
                        assert len(batch_arg) == 12
                        assert len(viewer._pending_removals) == 1
                        assert len(viewer._pending_removals[0][1]) == 12
                        assert viewer._page_widgets == {}

                    await pilot.pause(0.05)
                    assert not viewer.query("#sep-0")
                    assert not viewer.query("#page-0")
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v2_stale_continuous_fetch_aborts_mid_batch(self, tmp_path: Path) -> None:
        pages = [f"Stale abort page {i}" for i in range(8)]
        pdf_file = _create_pdf(tmp_path / "v2_stale.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)):
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    viewer._clear_dynamic_pages()
                    with engine._cache_lock:
                        engine._cache.clear()

                    extracted: list[int] = []
                    real_get = engine.get_page_markdown

                    def _spy_get(page_num: int) -> str:
                        extracted.append(page_num)
                        if page_num == 0:
                            # Simulate jump / mode switch invalidating the batch mid-fetch.
                            viewer._scroll_load_seq += 1
                        return real_get(page_num)

                    stale_seq = viewer._scroll_load_seq
                    viewer._loading_pages.update(range(6))
                    with patch.object(engine, "get_page_markdown", side_effect=_spy_get):
                        await viewer._load_dynamic_pages_async(engine, list(range(6)), stale_seq)

                    assert extracted == [0]
                    assert viewer._loaded_pages == set()
                    assert viewer._page_widgets == {}
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v3_prefetch_serialization_dedup_and_completion_hooks(self, tmp_path: Path) -> None:
        pages = [f"Prefetch page {i}" for i in range(10)]
        pdf_file = _create_pdf(tmp_path / "v3_prefetch.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)):
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()

                    # _prefetch_one schedules an exclusive worker in the pdf-prefetch group.
                    with patch.object(app, "run_worker", wraps=app.run_worker) as spy_worker:
                        viewer._prefetch_one(5)
                        assert spy_worker.call_count == 1
                        kwargs = spy_worker.call_args.kwargs
                        assert kwargs["exclusive"] is True
                        assert kwargs["group"] == "pdf-prefetch"
                    await app.workers.wait_for_complete()

                    # In continuous mode, _prefetch_adjacent skips _loaded_pages & _loading_pages.
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    viewer._stop_timers()
                    with engine._cache_lock:
                        engine._cache.clear()
                    viewer._loaded_pages = {0}
                    viewer._loading_pages = {1, 2}
                    scheduled_pages: list[int] = []

                    def _capture_timer(_delay: float, callback, **_kwargs):
                        callback()
                        return None

                    with (
                        patch.object(viewer, "set_timer", side_effect=_capture_timer),
                        patch.object(
                            viewer,
                            "_prefetch_one",
                            side_effect=lambda p, *_a: scheduled_pages.append(p),
                        ),
                    ):
                        viewer._prefetch_adjacent()
                    assert scheduled_pages == [3]

                    # Already-loaded continuous _scroll_to_loaded_page triggers _prefetch_adjacent.
                    viewer._loading_pages.clear()
                    with patch.object(viewer, "_prefetch_adjacent") as spy_prefetch:
                        viewer._scroll_to_loaded_page(0)
                        spy_prefetch.assert_called_once()
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v3_in_flight_prefetch_serializes_without_cancel_and_stops_timer_on_nav(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Serial prefetch page {i}" for i in range(8)]
        pdf_file = _create_pdf(tmp_path / "v3_serial.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer._stop_timers()
                    with engine._cache_lock:
                        engine._cache.clear()
                    engine.get_page_markdown(0)

                    # _schedule_render and _rebuild must stop any pending _prefetch_timer.
                    viewer._prefetch_adjacent()
                    assert viewer._prefetch_timer is not None
                    viewer._schedule_render()
                    assert viewer._prefetch_timer is None

                    viewer._prefetch_adjacent()
                    old_timer = viewer._prefetch_timer
                    assert old_timer is not None
                    # Clear page 0 so _rebuild() schedules async render and leaves prefetch stopped.
                    with engine._cache_lock:
                        engine._cache.clear()
                    viewer._rebuild()
                    assert old_timer._task is None
                    assert viewer._prefetch_timer is None
                    await app.workers.wait_for_complete()
                    viewer._stop_timers()

                    # Concurrent _prefetch_adjacent/_prefetch_one while in-flight must not
                    # cancel the active worker and must chain cleanly once it finishes.
                    started = asyncio.Event()
                    release = asyncio.Event()
                    real_to_thread = asyncio.to_thread

                    async def _gated_to_thread(fn, *args, **kwargs):
                        started.set()
                        await release.wait()
                        return await real_to_thread(fn, *args, **kwargs)

                    with (
                        patch(
                            "aura.widgets.pdf_viewer.asyncio.to_thread",
                            side_effect=_gated_to_thread,
                        ),
                        patch.object(app, "run_worker", wraps=app.run_worker) as spy_worker,
                    ):
                        viewer._prefetch_one(4)
                        await asyncio.wait_for(started.wait(), timeout=5.0)
                        assert viewer._prefetch_in_flight is True
                        assert spy_worker.call_count == 1

                        # Simulate concurrent prefetch requests while page 4 is in flight.
                        viewer.current_page = 0
                        viewer._prefetch_adjacent()
                        viewer._prefetch_one(1)
                        assert viewer._prefetch_pending is True
                        assert spy_worker.call_count == 1

                        # Release page 4 -> finishes without WorkerCancelled and arms next timer.
                        release.set()
                        await app.workers.wait_for_complete()
                        assert viewer._prefetch_in_flight is False
                        assert viewer._prefetch_pending is False
                        assert engine.is_page_cached(4)
                        assert viewer._prefetch_timer is not None

                    # Let the chained timer warm page 1 cleanly.
                    while (
                        viewer._prefetch_timer is not None
                        or viewer._prefetch_in_flight
                        or viewer._prefetch_pending
                    ):
                        await pilot.pause(0.02)
                        await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert engine.is_page_cached(1)
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v4_search_highlight_noop_short_circuit_and_normalization(self, tmp_path: Path) -> None:
        pages = [f"Search aura page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "v4_search.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    viewer.set_search_status("[1/2]")
                    with (
                        patch.object(viewer, "_clear_dynamic_pages") as spy_clear,
                        patch.object(viewer, "_schedule_render") as spy_render,
                    ):
                        # Clearing when already empty clears badge only without rebuild.
                        viewer.clear_search_highlight()
                        assert viewer.query_one(PageIndicator).search_status == ""
                        spy_clear.assert_not_called()
                        spy_render.assert_not_called()

                        # Empty query with flags normalizes to ("", False, False) -> no-op.
                        viewer.set_search_highlight("", case_sensitive=True, regex=True)
                        spy_clear.assert_not_called()
                        spy_render.assert_not_called()

                        # First real query rebuilds once; identical repeat is a no-op.
                        viewer.set_search_highlight("aura")
                        assert spy_clear.call_count == 1
                        assert spy_render.call_count == 1

                        viewer.set_search_highlight("aura")
                        assert spy_clear.call_count == 1
                        assert spy_render.call_count == 1

                        # Changing flags triggers refresh.
                        viewer.set_search_highlight("aura", case_sensitive=True)
                        assert spy_clear.call_count == 2
                        assert spy_render.call_count == 2

                        # Clearing an active highlight delegates and clears.
                        viewer.clear_search_highlight()
                        assert viewer._search_query == ""
                        assert viewer._search_case_sensitive is False
                        assert viewer._search_regex is False
                        assert spy_clear.call_count == 3
                        assert spy_render.call_count == 3
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v5_cached_paginated_text_fast_path_skips_placeholder_and_thread(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Fast path page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "v5_cached.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    # Pre-warm pages 0, 1, 2; leave page 3 uncached.
                    for p in (0, 1, 2):
                        engine.get_page_markdown(p)

                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    updates: list[str] = []
                    orig_update = Markdown.update

                    def _spy_update(self: Markdown, markdown: str):
                        updates.append(markdown)
                        return orig_update(self, markdown)

                    # Cached single-page flip: no placeholder, no to_thread, bumps seq, triggers prefetch.
                    viewer.current_page = 1
                    seq_before = viewer._text_render_seq
                    with (
                        patch.object(Markdown, "update", _spy_update),
                        patch("aura.widgets.pdf_viewer.asyncio.to_thread") as spy_thread,
                        patch.object(viewer, "_prefetch_adjacent") as spy_prefetch,
                    ):
                        viewer._show_paginated_page()
                        assert viewer._text_render_seq == seq_before + 1
                        assert "Loading page..." not in updates
                        assert any("Fast path page 1" in u for u in updates)
                        spy_thread.assert_not_called()
                        spy_prefetch.assert_called_once()

                    # Cached spread flip (1, 2): also avoids placeholder and thread hop.
                    updates.clear()
                    viewer.page_layout = PageLayout.SPREAD
                    await app.workers.wait_for_complete()
                    updates.clear()
                    seq_before = viewer._text_render_seq
                    with (
                        patch.object(Markdown, "update", _spy_update),
                        patch("aura.widgets.pdf_viewer.asyncio.to_thread") as spy_thread,
                        patch.object(viewer, "_prefetch_adjacent") as spy_prefetch,
                    ):
                        viewer._show_paginated_page()
                        assert viewer._text_render_seq == seq_before + 1
                        assert "Loading page..." not in updates
                        assert any("Fast path page 1" in u for u in updates)
                        assert any("Fast path page 2" in u for u in updates)
                        spy_thread.assert_not_called()
                        spy_prefetch.assert_called_once()

                    # Uncached page 3 still uses placeholder + async worker path.
                    viewer.page_layout = PageLayout.SINGLE
                    await app.workers.wait_for_complete()
                    with engine._cache_lock:
                        engine._cache.pop(3, None)
                    updates.clear()
                    viewer.current_page = 3
                    with patch.object(Markdown, "update", _spy_update):
                        viewer._show_paginated_page()
                        assert updates[0] == "Loading page..."
                        await app.workers.wait_for_complete()
                        assert any("Fast path page 3" in u for u in updates)
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v6_scroll_timer_pause_resume_and_page_widgets_rollback(self, tmp_path: Path) -> None:
        pages = [f"Timer page {i}" for i in range(6)]
        pdf_file = _create_pdf(tmp_path / "v6_timer.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                timer = viewer._scroll_timer
                assert timer is not None
                # Welcome screen: paused.
                assert not timer._active.is_set()

                engine = PDFEngine(pdf_file)
                try:
                    # Paginated TEXT: remains paused.
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    assert not timer._active.is_set()

                    # Continuous TEXT: resumed.
                    viewer.scroll_mode = ScrollMode.CONTINUOUS
                    await app.workers.wait_for_complete()
                    assert timer._active.is_set()
                    assert set(viewer._page_widgets.keys()) == viewer._loaded_pages

                    # Spread layout (effective_scroll_mode == PAGINATED): paused.
                    viewer.page_layout = PageLayout.SPREAD
                    await app.workers.wait_for_complete()
                    assert not timer._active.is_set()

                    # Back to single continuous: resumed.
                    viewer.page_layout = PageLayout.SINGLE
                    await app.workers.wait_for_complete()
                    assert timer._active.is_set()

                    # IMAGE mode in SINGLE + CONTINUOUS: stays active; SPREAD / PAGINATED pauses.
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert timer._active.is_set()
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS

                        viewer.page_layout = PageLayout.SPREAD
                        await app.workers.wait_for_complete()
                        assert not timer._active.is_set()

                        viewer.page_layout = PageLayout.SINGLE
                        await app.workers.wait_for_complete()
                        assert timer._active.is_set()

                        viewer.scroll_mode = ScrollMode.PAGINATED
                        await app.workers.wait_for_complete()
                        assert not timer._active.is_set()

                        viewer.scroll_mode = ScrollMode.CONTINUOUS
                        await app.workers.wait_for_complete()
                        assert timer._active.is_set()

                    # Back to continuous TEXT, then show_loading pauses timer.
                    viewer.view_mode = ViewMode.TEXT
                    await app.workers.wait_for_complete()
                    assert timer._active.is_set()

                    viewer.show_loading("Opening...")
                    assert not timer._active.is_set()
                    assert viewer._page_widgets == {}

                    # restore_state with active engine re-enters continuous -> resumed.
                    viewer.restore_state()
                    await app.workers.wait_for_complete()
                    assert timer._active.is_set()

                    # Stale mount rollback removes rolled-back pages from _page_widgets too.
                    scroll = viewer.query_one("#pdf-scroll")
                    viewer._clear_dynamic_pages()
                    await pilot.pause(0.05)
                    seq = viewer._scroll_load_seq
                    orig_mount_all = scroll.mount_all

                    async def _stale_mount(widgets, *args, **kwargs):
                        res = await orig_mount_all(widgets, *args, **kwargs)
                        viewer._scroll_load_seq += 1
                        return res

                    with patch.object(scroll, "mount_all", side_effect=_stale_mount):
                        await viewer._mount_dynamic_pages_async(
                            engine, [(0, "P0"), (1, "P1")], engine.page_count, seq
                        )
                    assert viewer._loaded_pages == set()
                    assert viewer._page_widgets == {}

                    # Ownership guard: stale rollback must not clobber a newer load's widgets.
                    await pilot.pause(0.05)
                    seq2 = viewer._scroll_load_seq
                    newer_pair = (Static("new-sep"), Markdown("new-md"))

                    async def _stale_mount_replaced(widgets, *args, **kwargs):
                        res = await orig_mount_all(widgets, *args, **kwargs)
                        viewer._scroll_load_seq += 1
                        viewer._loaded_pages.add(0)
                        viewer._page_widgets[0] = newer_pair
                        return res

                    with patch.object(scroll, "mount_all", side_effect=_stale_mount_replaced):
                        await viewer._mount_dynamic_pages_async(
                            engine, [(0, "stale-P0")], engine.page_count, seq2
                        )
                    assert 0 in viewer._loaded_pages
                    assert viewer._page_widgets[0] is newer_pair

                    # restore_state with no engine keeps timer paused.
                    viewer._engine = None
                    viewer.restore_state()
                    assert not timer._active.is_set()
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_v7_regex_anchor_preservation_and_non_regex_fast_path(self) -> None:
        # Regex ^ anchor can match start of an unprotected slice after inline code.
        assert highlight_markdown("`code`bar", "^bar", regex=True) == "`code`**`bar`**"
        # Non-regex miss returns original string object via fast-path.
        doc = "# Heading\n\nSome plain body without target."
        assert highlight_markdown(doc, "absent-term") is doc
        # Invalid regex safely returns original markdown.
        assert highlight_markdown(doc, "[unclosed", regex=True) == doc


class TestReviewP1ViewerFixes:
    def test_h1_compressed_spread_and_single_prefetch_match_render_params(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Compressed prefetch page {i}" for i in range(8)]
        pdf_file = _create_pdf(tmp_path / "h1_prefetch.pdf", pages)
        encoded_sizes: list[tuple[int, int]] = []
        real_encode = tgp_image_mod.encode_pil_png_base64

        def _spy_encode(img: PILImage.Image) -> str:
            encoded_sizes.append(img.size)
            return real_encode(img)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(95, 45)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                        patch("aura.widgets.pdf_viewer.TIImage.is_fast_tgp", True, create=True),
                        patch(
                            "aura.widgets.pdf_viewer.encode_pil_png_base64",
                            side_effect=_spy_encode,
                        ),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(1)
                        await _wait_for_prefetch_settle(pilot, viewer)

                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)
                        rw2, ta2 = viewer._image_render_params((3, 4))
                        assert ta2 is None
                        assert engine.is_spread_image_cached(3, 4, rw2)
                        # Cover page 0 is unpaired and warmed as a single page at natural aspect ratio.
                        rw0, ta0 = viewer._image_render_params((0,))
                        assert ta0 is None
                        assert engine.is_image_cached(0, rw0)
                        # Final composited spread was PNG pre-encoded.
                        next_spread_img = engine.render_spread_image(3, 4, rw2)
                        assert next_spread_img.size in encoded_sizes

                        # 1P fallback prefetches single-page cache entries at natural aspect ratio.
                        viewer.styles.width = 50
                        await _wait_for_prefetch_settle(pilot, viewer)

                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert viewer.get_visible_pages() == (1,)
                        rw_single, ta_single = viewer._image_render_params((2,))
                        assert ta_single is None
                        assert engine.is_image_cached(2, rw_single)
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_h2_inflight_image_render_coalesces_concurrent_resizes(self, tmp_path: Path) -> None:
        pages = [f"Coalesce page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "h2_coalesce.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        first_started = asyncio.Event()
                        release_first = asyncio.Event()
                        thread_calls = 0
                        real_to_thread = asyncio.to_thread

                        async def _gated_to_thread(fn, *args, **kwargs):
                            nonlocal thread_calls
                            thread_calls += 1
                            if thread_calls == 1:
                                first_started.set()
                                await release_first.wait()
                            return await real_to_thread(fn, *args, **kwargs)

                        worker_groups: list[str] = []
                        orig_run_worker = app.run_worker

                        def _spy_run_worker(*args, **kwargs):
                            if kwargs.get("group") == "pdf-image":
                                worker_groups.append("pdf-image")
                            return orig_run_worker(*args, **kwargs)

                        with (
                            patch(
                                "aura.widgets.pdf_viewer.asyncio.to_thread",
                                side_effect=_gated_to_thread,
                            ),
                            patch.object(app, "run_worker", side_effect=_spy_run_worker),
                        ):
                            viewer._schedule_image_render()
                            await asyncio.wait_for(first_started.wait(), timeout=5.0)
                            assert viewer._image_render_in_flight is True
                            assert len(worker_groups) == 1

                            # Rapid drag updates while first render thread is in flight coalesce into pending.
                            for _ in range(5):
                                viewer._schedule_image_render()
                            assert len(worker_groups) == 1
                            assert viewer._image_render_pending is True

                            # Move to page 2 before releasing so the follow-up render draws the latest page.
                            viewer.current_page = 2
                            release_first.set()
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                            assert len(worker_groups) == 2
                            assert viewer._image_render_in_flight is False
                            assert viewer._image_render_pending is False
                            assert viewer._last_rendered_pages == (2,)
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_l6_cell_aspect_ratio_cached_between_resizes(self, tmp_path: Path) -> None:
        pages = [f"Cache AR page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "l6_ar_cache.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 30)):
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                try:
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    viewer.view_mode = ViewMode.IMAGE
                    await app.workers.wait_for_complete()

                    viewer._cached_cell_ar = None
                    with patch.object(
                        PDFViewer, "_cell_aspect_ratio", return_value=2.125
                    ) as spy_ar:
                        for _ in range(8):
                            assert viewer._get_cell_aspect_ratio() == 2.125
                            _ = viewer.effective_layout
                            _ = viewer._compressed_image_target_aspect(100, 28)
                        assert spy_ar.call_count == 1

                        viewer.on_resize(Resize(Size(90, 30), Size(90, 30), Size(90, 30)))
                        assert viewer._get_cell_aspect_ratio() == 2.125
                        assert spy_ar.call_count == 2
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_h3_and_m2_mixed_aspect_spread_alignment_and_stable_layout(
        self, tmp_path: Path
    ) -> None:
        pdf_file = tmp_path / "mixed_aspect.pdf"
        doc = pymupdf.open()
        sizes = [
            (595, 842),  # 0: cover portrait
            (595, 842),  # 1: portrait paired with landscape
            (842, 595),  # 2: landscape
            (842, 595),  # 3: landscape paired with portrait
            (595, 842),  # 4: portrait
            (595, 842),  # 5: trailing portrait
        ]
        for idx, (w, h) in enumerate(sizes):
            page = doc.new_page(width=w, height=h)
            page.insert_text((50, 50), f"Mixed page {idx}")
        doc.save(str(pdf_file))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(112, 35)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        # M2: Threshold stays stable regardless of current page's aspect ratio.
                        cover_min_w = viewer.effective_spread_min_width
                        assert viewer.effective_layout == PageLayout.SPREAD

                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.get_visible_pages() == (1, 2)
                        assert viewer.effective_spread_min_width == cover_min_w
                        assert viewer.effective_layout == PageLayout.SPREAD

                        # H3 (wide box): avail_cols=111, rows=34 -> box_ar=1.632 exceeds composed spread nat_ar (~1.425).
                        # Viewer must NOT request compression (must not fall for ar_l + ar_r = 2.12).
                        scroll = viewer.query_one("#pdf-scroll")
                        img_widget = viewer.query_one("#pdf-image")
                        assert (
                            viewer._compressed_image_target_aspect(
                                scroll.size.width, scroll.size.height
                            )
                            is None
                        )
                        nat_ar = engine.get_spread_aspect_ratio(1, 2, 1600)
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - nat_ar) < 0.02
                        )

                        viewer.go_to_page(3)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.effective_spread_min_width == cover_min_w
                        assert viewer.effective_layout == PageLayout.SPREAD

                        # H3 (narrow box): shrink width to 75 -> preserves true natural spread aspect ratio
                        # while remaining >= effective_spread_min_width (65).
                        viewer.go_to_page(1)
                        viewer.styles.width = 75
                        await _wait_for_resize_settle(pilot, viewer)
                        avail = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert avail == 74
                        assert img_widget.region.width == avail
                        assert img_widget.region.height < scroll.size.height
                        nat_narrow_ar = engine.get_spread_aspect_ratio(
                            1, 2, viewer._get_image_render_width(spread=True, cols=75)
                        )
                        assert (
                            abs((img_widget.image.width / img_widget.image.height) - nat_narrow_ar)
                            < 0.02
                        )
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_m6_oversized_viewport_clamps_cols_in_target_aspect_and_styles(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Giant page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "m6_oversized.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 45)):
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(UIConfig(default_layout="spread", spread_min_width=110))
                engine = PDFEngine(pdf_file)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        viewer.go_to_page(1)
                        await app.workers.wait_for_complete()

                        # Oversized 340x150 exceeds _MAX_TGP_CELLS (290);
                        # target aspect stays None (distortion-free) and widget box clamps to 290x150 cleanly.
                        target_ar = viewer._compressed_image_target_aspect(340, 150, visible=(1, 2))
                        assert target_ar is None

                        viewer._apply_image_zoom_styles(340, 150, 1200, 1241)
                        img_widget = viewer.query_one("#pdf-image")
                        assert int(img_widget.styles.width.value) == 290
                        assert int(img_widget.styles.height.value) == 150
                finally:
                    engine.close()

        asyncio.run(_run())


class TestImageSinglePageScrolling:
    def test_fit_width_and_zoomed_intra_page_scrolling_proportional_zoom_resize_and_resets(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "single_img_scroll.pdf"
        doc = pymupdf.open()
        for i in range(3):
            p = doc.new_page(width=600, height=850)
            p.insert_text((72, 72), f"Portrait single page {i + 1}")
        p_wide = doc.new_page(width=1200, height=400)
        p_wide.insert_text((72, 72), "Wide landscape slide 4")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 26)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                        assert scroll.max_scroll_y == 0
                        assert scroll.max_scroll_x == 0

                        # 1. FIT-W on portrait page overflows vertically & centers horizontally
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_y > 20
                        assert scroll.max_scroll_x == 0
                        assert scroll.styles.align_horizontal == "center"

                        # Line, half-page, and full-page scrolling move cleanly within page 0
                        viewer.scroll_lines(3)
                        await pilot.pause()
                        assert scroll.scroll_y == 3
                        viewer.scroll_half_page(1)
                        await pilot.pause()
                        mid_y = scroll.scroll_y
                        assert mid_y > 10
                        viewer.scroll_page(1)
                        await pilot.pause()
                        assert scroll.scroll_y > mid_y
                        viewer.scroll_page(-1)
                        await pilot.pause()
                        assert scroll.scroll_y == mid_y
                        viewer.scroll_half_page(-1)
                        viewer.scroll_lines(-3)
                        await pilot.pause()
                        assert scroll.scroll_y == 0
                        assert viewer.current_page == 0

                        # 2. Proportional scroll preservation across FIT-W <-> CUSTOM and cap at FIT-W
                        avail_cols = viewer._stable_image_cols(scroll.size.width, scroll)
                        half_target = round(scroll.max_scroll_y * 0.5)
                        scroll.scroll_to(y=half_target, animate=False, immediate=True)
                        await pilot.pause()
                        ratio_before = scroll.scroll_y / scroll.max_scroll_y
                        assert abs(ratio_before - 0.5) < 0.05

                        # Repeated '+' at FIT-W never exceeds viewport width
                        for _ in range(10):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.styles.align_horizontal == "center"
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one("#pdf-image").region.width <= avail_cols

                        # Step '-' down to 80% -> scroll_y ratio preserved, max_scroll_x stays 0
                        for _ in range(4):
                            viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.8
                        assert indicator.zoom_label == "80%"
                        assert scroll.max_scroll_x == 0
                        assert scroll.max_scroll_y > 10
                        assert abs((scroll.scroll_y / scroll.max_scroll_y) - ratio_before) < 0.06

                        # Step '+' back to FIT-W (100%): max_scroll_x stays 0, scroll_y stays ~50%
                        for _ in range(4):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0
                        assert scroll.scroll_x == 0
                        assert abs((scroll.scroll_y / scroll.max_scroll_y) - ratio_before) < 0.06

                        # 3. Terminal resize + debounced re-rasterization on SAME page preserves scroll_y
                        ry_pre_resize = scroll.scroll_y / scroll.max_scroll_y
                        viewer.styles.width = 84
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer._last_image_width == 84
                        assert scroll.scroll_y > 0
                        assert scroll.max_scroll_x == 0
                        assert abs((scroll.scroll_y / scroll.max_scroll_y) - ry_pre_resize) < 0.08
                        viewer.styles.width = "1fr"
                        await _wait_for_resize_settle(pilot, viewer)

                        # 4. Page turns & history jumps reset scroll offset to top-left (0, 0)
                        scroll.scroll_to(y=20, animate=False, immediate=True)
                        await pilot.pause()
                        assert scroll.scroll_y == 20

                        viewer.next_page()
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 1
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0

                        scroll.scroll_to(y=18, animate=False, immediate=True)
                        await pilot.pause()
                        viewer.go_to_page(3)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 3
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0

                        # 5. Width-bound landscape slide in FIT-P stays bounded on '+' (never exceeds screen),
                        # while programmatic FIT-H still supports horizontal panning
                        viewer.zoom_reset()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert viewer._fit_page_width_ratio() == 1.0
                        for _ in range(8):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one("#pdf-image").region.width <= avail_cols

                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x > 0
                        viewer.scroll_horizontal(8)
                        await pilot.pause()
                        assert scroll.scroll_x == 8
                        viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert scroll.scroll_x == 0
                        assert scroll.max_scroll_x == 0

                        # 6. Mode toggles (TEXT continuous <-> IMAGE continuous <-> IMAGE single-page)
                        viewer.view_mode = ViewMode.TEXT
                        await app.workers.wait_for_complete()
                        viewer.scroll_mode = ScrollMode.CONTINUOUS
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS

                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.PAGINATED
                        assert scroll.scroll_x == 0 and scroll.scroll_y == 0
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS

                        viewer.view_mode = ViewMode.TEXT
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_terminal_resize_preserves_scroll_ratios_without_preclamp_loss(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "resize_ratio.pdf"
        doc = pymupdf.open()
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 72), "Resize ratio test page")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(80, 20)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        scroll = viewer.query_one("#pdf-scroll")
                        assert scroll.max_scroll_y == 37

                        # Repro 1a: 80x20 at 18/37 (~48.6%) -> resize_terminal(140, 65) keeps ~50% (~17/34)
                        scroll.scroll_to(y=18, animate=False, immediate=True)
                        await pilot.pause()
                        r1 = scroll.scroll_y / scroll.max_scroll_y
                        await pilot.resize_terminal(140, 65)
                        await _wait_for_resize_settle(pilot, viewer)
                        assert scroll.max_scroll_y == 34
                        assert abs((scroll.scroll_y / scroll.max_scroll_y) - r1) < 0.05

                        # Repro 1b: 80x20 at 30/37 (~81.1%) -> resize_terminal(100, 40) keeps ~81% (not 100%)
                        await pilot.resize_terminal(80, 20)
                        await _wait_for_resize_settle(pilot, viewer)
                        scroll.scroll_to(y=30, animate=False, immediate=True)
                        await pilot.pause()
                        r2 = scroll.scroll_y / scroll.max_scroll_y
                        assert abs(r2 - (30 / 37)) < 0.01

                        await pilot.resize_terminal(100, 40)
                        await _wait_for_resize_settle(pilot, viewer)
                        assert scroll.max_scroll_y > 20
                        assert abs((scroll.scroll_y / scroll.max_scroll_y) - r2) < 0.05
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_end_home_boundary_pan_preservation_and_max_zoom_cap_across_resize(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "end_and_max_cap.pdf"
        doc = pymupdf.open()
        for i in range(2):
            p = doc.new_page(width=1400, height=360)
            p.insert_text((72, 72), f"Panorama page {i + 1}")
        p_port = doc.new_page(width=595, height=842)
        p_port.insert_text((72, 72), "Portrait page 3")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(150, 40)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        indicator = viewer.query_one(PageIndicator)
                        scroll.focus()
                        await pilot.pause()

                        # End/Home and first_page/last_page preserve horizontal pan on 1st press
                        # when 2D overflow is active (FIT-H panoramas in continuous mode).
                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x > 10 and scroll.max_scroll_y > 10
                        scroll.scroll_to(x=8, y=0, animate=False, immediate=True)
                        await pilot.pause()
                        assert scroll.scroll_x == 8 and scroll.scroll_y == 0

                        await pilot.press("end")
                        await pilot.pause()
                        assert scroll.scroll_y == scroll.max_scroll_y
                        assert scroll.scroll_x == 8

                        # 2nd End at vertical bottom resets horizontal axis to x=0
                        await pilot.press("end")
                        await pilot.pause()
                        assert scroll.scroll_x == 0

                        # 1st Home at bottom returns to y=0 preserving scroll_x; 2nd Home resets x=0
                        scroll.scroll_to(x=8, animate=False, immediate=True)
                        await pilot.pause()
                        await pilot.press("home")
                        await pilot.pause()
                        assert scroll.scroll_y == 0
                        assert scroll.scroll_x == 8
                        await pilot.press("home")
                        await pilot.pause()
                        assert scroll.scroll_x == 0

                        # first_page() on p.0 and last_page() on final page follow the same 2-stage x_axis rule
                        scroll.scroll_to(x=8, y=10, animate=False, immediate=True)
                        await pilot.pause()
                        viewer.current_page = 0
                        viewer.first_page()
                        assert scroll.scroll_y == 0 and scroll.scroll_x == 8
                        viewer.first_page()
                        assert scroll.scroll_x == 0

                        viewer.go_to_page(2)
                        await _wait_for_page_settle(pilot, viewer)
                        scroll.scroll_to(
                            x=8, y=max(0, scroll.max_scroll_y - 10), animate=False, immediate=True
                        )
                        await pilot.pause()
                        viewer.current_page = 2
                        viewer.last_page()
                        assert scroll.scroll_y == scroll.max_scroll_y and scroll.scroll_x == 8
                        viewer.last_page()
                        assert scroll.scroll_x == 0

                        # Switch to paginated portrait page 2: repeated '+' caps at FIT-W across resize
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        viewer.zoom_reset()
                        await _wait_for_zoom_flush(pilot, viewer)
                        for _ in range(30):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0

                        await pilot.resize_terminal(180, 40)
                        await _wait_for_resize_settle(pilot, viewer)

                        img = viewer.query_one("#pdf-image")
                        avail_180 = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert scroll.max_scroll_x == 0
                        assert img.region.width == avail_180
                        width_at_max = img.region.width

                        viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.95
                        assert indicator.zoom_label == "95%"
                        assert scroll.max_scroll_x == 0
                        assert img.region.width < width_at_max
                finally:
                    engine.close()

        asyncio.run(_run())


class TestImageContinuousScroll:
    def test_bidirectional_continuous_image_scroll_zero_cls_eviction_and_natural_aspect(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "img_continuous_bidi.pdf"
        doc = pymupdf.open()
        for i in range(20):
            # Mix landscape page at index 2 to verify per-page aspect ratio sizing
            w, h = (960, 540) if i == 2 else (600, 850)
            p = doc.new_page(width=w, height=h)
            p.insert_text((72, 72), f"Continuous image page {i + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(70, 32)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        # Both PAGINATED and CONTINUOUS disable anisotropic squeeze (always None).
                        assert viewer._compressed_image_target_aspect(38, 31) is None
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.scroll_mode == ScrollMode.CONTINUOUS
                        assert viewer.effective_scroll_mode == ScrollMode.CONTINUOUS
                        assert indicator.scroll_mode == ScrollMode.CONTINUOUS
                        assert "[SCROLL]" in indicator.render()
                        assert viewer._compressed_image_target_aspect(38, 31) is None
                        assert viewer.query_one("#pdf-image").display is False
                        assert viewer._loaded_pages == {0, 1, 2, 3}

                        # Natural aspect ratios preserved across portrait & landscape pages
                        img0 = viewer.query_one("#page-0")
                        img2 = viewer.query_one("#page-2")
                        assert img0.image is not None and img2.image is not None
                        assert abs((img0.image.width / img0.image.height) - (600 / 850)) < 0.02
                        assert abs((img2.image.width / img2.image.height) - (960 / 540)) < 0.02
                        assert img2.region.height < img0.region.height

                        # Zero-CLS verification: pre-mounted slot dimensions BEFORE async
                        # rasterization completes match post-arrival dimensions identically.
                        viewer._clear_dynamic_pages()
                        await pilot.pause(0.05)
                        with engine._cache_lock:
                            engine._image_cache.clear()
                            engine._image_cache_bytes = 0
                        gate_started = asyncio.Event()
                        gate_release = asyncio.Event()
                        real_to_thread = asyncio.to_thread

                        async def _gated_render(fn, *args, **kwargs):
                            gate_started.set()
                            await gate_release.wait()
                            return await real_to_thread(fn, *args, **kwargs)

                        with patch(
                            "aura.widgets.pdf_viewer.asyncio.to_thread",
                            side_effect=_gated_render,
                        ):
                            viewer._load_dynamic_pages(0, 4)
                            await asyncio.wait_for(gate_started.wait(), timeout=5.0)
                            await pilot.pause()

                            pre_boxes = {
                                p: (
                                    viewer.query_one(f"#sep-{p}").region.y,
                                    viewer.query_one(f"#page-{p}").region.width,
                                    viewer.query_one(f"#page-{p}").region.height,
                                )
                                for p in range(4)
                            }
                            assert all(w > 0 and h > 0 for _, (_, w, h) in pre_boxes.items())

                            gate_release.set()
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                        post_boxes = {
                            p: (
                                viewer.query_one(f"#sep-{p}").region.y,
                                viewer.query_one(f"#page-{p}").region.width,
                                viewer.query_one(f"#page-{p}").region.height,
                            )
                            for p in range(4)
                        }
                        assert post_boxes == pre_boxes

                        # Continuous downward scroll 0 -> 14: tracks current_page, preloads, and evicts top pages
                        seen_down: list[int] = [viewer.current_page]
                        for _ in range(90):
                            viewer.scroll_half_page(1)
                            await pilot.pause()
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            if viewer.current_page != seen_down[-1]:
                                seen_down.append(viewer.current_page)
                            if viewer.current_page >= 14:
                                break

                        assert viewer.current_page >= 14
                        assert seen_down[:6] == [0, 1, 2, 3, 4, 5]
                        assert len(viewer._loaded_pages) <= viewer._IMAGE_MAX_LOADED_PAGES
                        assert 5 <= min(viewer._loaded_pages) <= viewer.current_page - 4
                        assert not viewer.query("#page-0")

                        # Continuous upward scroll back 14 -> 0: preloads smoothly with zero ceiling & zero jump
                        while viewer.current_page > 0 or scroll.scroll_y > 0:
                            cur_before = viewer.current_page
                            anchor_sep = viewer.query_one(f"#sep-{cur_before}")
                            old_min = min(viewer._loaded_pages)
                            viewer.scroll_half_page(-1)
                            await pilot.pause()
                            y_after_step = anchor_sep.region.y
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            if min(viewer._loaded_pages) < old_min and anchor_sep.parent is scroll:
                                # Prepending pages above must keep anchor_sep at exact same screen row
                                assert anchor_sep.region.y == y_after_step
                            if viewer.current_page == 0 and scroll.scroll_y == 0:
                                break

                        assert viewer.current_page == 0
                        assert 0 in viewer._loaded_pages
                        assert scroll.scroll_y == 0

                        # Jump to near end and scroll to absolute bottom -> current_page reaches final page 19
                        viewer.go_to_page(18)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 18
                        scroll.scroll_end(animate=False, immediate=True)
                        await pilot.pause()
                        viewer._check_scroll()
                        await pilot.pause()
                        assert viewer.current_page == 19
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_continuous_image_zoom_fit_pan_resize_navigation_and_close_race(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "img_continuous_zoom_nav.pdf"
        doc = pymupdf.open()
        for i in range(10):
            p = doc.new_page(width=600, height=850)
            p.insert_text((72, 72), f"Zoom nav page {i + 1}")
        doc.save(str(pdf_path))
        doc.close()

        pdf_path_b = tmp_path / "doc_b.pdf"
        doc_b = pymupdf.open()
        for i in range(3):
            p = doc_b.new_page(width=600, height=850)
            p.insert_text((72, 72), f"Second doc page {i + 1}")
        doc_b.save(str(pdf_path_b))
        doc_b.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                engine_b: PDFEngine | None = None
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine, initial_page=3)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.current_page == 3
                        # Entering continuous mid-document preloads page 2 above so upward scroll works immediately
                        assert 2 in viewer._loaded_pages and 3 in viewer._loaded_pages
                        assert scroll.scroll_y > 0

                        # Toggle 'f' FIT-P -> FIT-W while on page 3 keeps current_page == 3 and fills viewport width
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        avail_100 = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert viewer.current_page == 3
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one("#page-3").region.width == avail_100

                        # Repeated '+' at FIT-W stays capped at FIT-W (never overflows screen horizontally)
                        for _ in range(10):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert viewer.current_page == 3
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one("#page-3").region.width == avail_100

                        # Step '-' to CUSTOM 75%, scroll into page 3, then step '+' back to FIT-W -> preserves page 3
                        for _ in range(5):
                            viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.75
                        assert indicator.zoom_label == "75%"
                        assert scroll.max_scroll_x == 0
                        assert viewer.current_page == 3

                        viewer.scroll_lines(12)
                        await pilot.pause()
                        assert viewer.current_page == 3
                        for _ in range(5):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert viewer.current_page == 3
                        assert scroll.max_scroll_x == 0

                        # Resize terminal wider -> immediate reflow + debounced resolution upgrade preserves page 3
                        await pilot.resize_terminal(130, 34)
                        await _wait_for_resize_settle(pilot, viewer)
                        assert viewer.current_page == 3
                        assert scroll.max_scroll_x == 0
                        assert viewer._last_continuous_render_width == 1300
                        img3 = viewer.query_one("#page-3")
                        assert img3.image is not None and img3.image.width == 1300
                        assert img3.region.width == viewer._stable_image_cols(
                            scroll.size.width, scroll
                        )

                        # 'f' cycles FIT-W -> FIT-H -> FIT-P on page 3, staying centered WITHOUT jumping to page 0!
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_HEIGHT
                        assert indicator.zoom_label == "FIT-H"
                        assert viewer.current_page == 3

                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert scroll.scroll_x == 0
                        assert scroll.max_scroll_x == 0
                        assert viewer.current_page == 3

                        # Navigation: next_page, prev_page, go_to_page, G, gg, jump_back/forward
                        viewer.next_page()
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 4

                        viewer.prev_page()
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 3

                        viewer.last_page()
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 9

                        viewer.first_page()
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 0

                        assert viewer.jump_back() is True
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 9

                        assert viewer.jump_forward() is True
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 0

                        # Race guard: switching document while continuous image worker is in flight
                        engine_b = PDFEngine(pdf_path_b)
                        with patch.object(engine_b, "_render_with_pdf2image", return_value=None):
                            viewer._sync_scroll_timer(active=False)
                            viewer._stop_timers()
                            await app.workers.wait_for_complete()
                            viewer._clear_dynamic_pages()
                            await pilot.pause(0.05)

                            started = asyncio.Event()
                            release = asyncio.Event()
                            real_to_thread = asyncio.to_thread

                            async def _slow_thread(fn, *args, **kwargs):
                                if not started.is_set():
                                    started.set()
                                    await release.wait()
                                return await real_to_thread(fn, *args, **kwargs)

                            with engine._cache_lock:
                                engine._image_cache.clear()
                                engine._image_cache_bytes = 0
                            with patch(
                                "aura.widgets.pdf_viewer.asyncio.to_thread",
                                side_effect=_slow_thread,
                            ):
                                viewer._load_dynamic_pages(4, 8)
                                await asyncio.wait_for(started.wait(), timeout=5.0)
                                # Load new PDF (closes old engine while worker is in flight)
                                viewer.show_loading("Switching...")
                                viewer.load_pdf(engine_b, initial_page=0)
                                release.set()
                                await app.workers.wait_for_complete()
                                await pilot.pause()

                            assert viewer.engine is engine_b
                            assert viewer._loaded_pages == {0, 1, 2}
                            assert all(p < 3 for p in viewer._page_widgets)
                finally:
                    engine.close()
                    if engine_b is not None:
                        engine_b.close()

        asyncio.run(_run())

    def test_resize_during_preload_upgrades_all_mounted_pages_to_target_resolution(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "resize_preload_race.pdf"
        doc = pymupdf.open()
        for i in range(20):
            p = doc.new_page(width=600, height=850)
            p.insert_text((72, 72), f"Race page {i + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(70, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        viewer._stop_timers()
                        await app.workers.wait_for_complete()
                        with engine._cache_lock:
                            for k in list(engine._image_cache.keys()):
                                if k[0] >= 4:
                                    old = engine._image_cache.pop(k)
                                    engine._image_cache_bytes = max(
                                        0, engine._image_cache_bytes - (old.width * old.height * 3)
                                    )

                        p4_started = asyncio.Event()
                        p4_release = asyncio.Event()
                        real_to_thread = asyncio.to_thread

                        async def _gated_p4(fn, *args, **kwargs):
                            if args and args[0] == 4 and not p4_started.is_set():
                                p4_started.set()
                                await p4_release.wait()
                            return await real_to_thread(fn, *args, **kwargs)

                        with patch(
                            "aura.widgets.pdf_viewer.asyncio.to_thread",
                            side_effect=_gated_p4,
                        ):
                            viewer._load_dynamic_pages(4, 7)
                            await asyncio.wait_for(p4_started.wait(), timeout=5.0)
                            # Widen terminal while page 4 is mid-render at 800px; release before 0.15s debounce
                            await pilot.resize_terminal(150, 30)
                            p4_release.set()
                            await _wait_for_resize_settle(pilot, viewer)

                        widths = {
                            p: viewer.query_one(f"#page-{p}").image.width
                            for p in sorted(viewer._loaded_pages)
                        }
                        assert set(widths.keys()) >= {0, 1, 2, 3, 4, 5, 6}
                        assert all(w == 1500 for w in widths.values()), widths
                        assert viewer._last_image_width == 150
                        assert viewer._last_continuous_render_width == 1500
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_idle_upward_preload_near_end_preserves_pinned_current_page(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "landscape_end_pin.pdf"
        doc = pymupdf.open()
        for i in range(20):
            p = doc.new_page(width=960, height=540)
            p.insert_text((72, 72), f"Landscape slide {i + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(70, 55)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine, initial_page=18)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        assert viewer.current_page == 18
                        assert {16, 17, 18, 19}.issubset(viewer._loaded_pages)

                        # Sit idle across multiple 0.2s _scroll_timer ticks + upward preloads:
                        # current_page must NOT spontaneously flip from 18 to 19.
                        await pilot.pause(0.8)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.current_page == 18
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_taller_terminal_resize_and_boundary_zoom_preserve_exact_scroll_anchor(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "reflow_anchor.pdf"
        doc = pymupdf.open()
        for i in range(4):
            p = doc.new_page(width=600, height=850)
            p.insert_text((72, 72), f"Anchor page {i + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run_resize() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(70, 20)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        viewer.toggle_fit_mode()
                        await _wait_for_zoom_flush(pilot, viewer)

                        scroll = viewer.query_one("#pdf-scroll")
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert scroll.max_scroll_y > 100

                        # Scroll right near the bottom (~98.9%) and grow terminal to (150, 55)
                        scroll.scroll_to(y=scroll.max_scroll_y - 2, animate=False, immediate=True)
                        await pilot.pause()
                        ratio_before = scroll.scroll_y / scroll.max_scroll_y
                        assert ratio_before > 0.97

                        await pilot.resize_terminal(150, 55)
                        await _wait_for_resize_settle(pilot, viewer)

                        ratio_after = scroll.scroll_y / scroll.max_scroll_y
                        assert ratio_after > 0.95
                finally:
                    engine.close()

        async def _run_boundary_zoom() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        # Start at CUSTOM 60% so zooming in steps smoothly 60% -> 65% -> ... -> FIT-W
                        viewer._zoom_mode = ZoomMode.CUSTOM
                        viewer._zoom_scale = 0.60
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()

                        # Step 1 row at a time until current_page just flips 0 -> 1
                        while viewer.current_page == 0:
                            viewer.scroll_lines(1)
                            await pilot.pause()
                        assert viewer.current_page == 1
                        sep1 = viewer.query_one("#sep-1")
                        sep1_row_before = sep1.region.y
                        assert sep1_row_before >= 4

                        # Zooming in (60% -> 65% -> FIT-W) at the page 0/1 boundary
                        # preserves #sep-1's exact screen row and never regresses current_page on _check_scroll!
                        viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.65
                        assert sep1.region.y == sep1_row_before
                        viewer._check_scroll()
                        assert viewer.current_page == 1

                        for _ in range(10):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert viewer.query_one("#pdf-scroll").max_scroll_x == 0
                        assert sep1.region.y == sep1_row_before
                        viewer._check_scroll()
                        assert viewer.current_page == 1
                finally:
                    engine.close()

        asyncio.run(_run_resize())
        asyncio.run(_run_boundary_zoom())

    def test_continuous_and_paginated_image_horizontal_centering_mixed_aspect_zoom_and_resize(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "mixed_centering.pdf"
        doc = pymupdf.open()
        page_dims = [
            (600, 850),  # p.0 portrait
            (960, 540),  # p.1 16:9 landscape
            (600, 850),  # p.2 portrait
            (1200, 420),  # p.3 wide panorama
        ]
        for idx, (pw, ph) in enumerate(page_dims):
            page = doc.new_page(width=pw, height=ph)
            page.insert_text((72, 72), f"Mixed page {idx + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(120, 36)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")

                        # 1. Paginated IMAGE mode: FIT_PAGE, FIT_HEIGHT, and CUSTOM 70% center #pdf-image
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        pag_img = viewer.query_one("#pdf-image")
                        avail_cols = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert pag_img.region.width < avail_cols
                        assert pag_img.region.x > scroll.region.x
                        assert (
                            pag_img.region.x - scroll.region.x
                            == (avail_cols - pag_img.region.width) // 2
                        )
                        assert scroll.max_scroll_x == 0

                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert (
                            pag_img.region.x - scroll.region.x
                            == (avail_cols - pag_img.region.width) // 2
                        )
                        assert scroll.max_scroll_x == 0

                        viewer._zoom_mode = ZoomMode.CUSTOM
                        viewer._zoom_scale = 0.70
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert (
                            pag_img.region.x - scroll.region.x
                            == (avail_cols - pag_img.region.width) // 2
                        )
                        assert scroll.max_scroll_x == 0

                        viewer.zoom_reset()
                        await _wait_for_zoom_flush(pilot, viewer)

                        # 2. Switch to IMAGE + CONTINUOUS: every portrait & landscape page individually centered
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        avail_cols = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert scroll.max_scroll_x == 0
                        img0 = viewer.query_one("#page-0")
                        img1 = viewer.query_one("#page-1")
                        assert img0.region.width < img1.region.width
                        assert img0.region.x > scroll.region.x

                        for p in range(4):
                            sep_w = viewer.query_one(f"#sep-{p}")
                            img_w = viewer.query_one(f"#page-{p}")
                            expected_offset = (avail_cols - img_w.region.width) // 2
                            assert img_w.region.x - scroll.region.x == expected_offset
                            assert sep_w.region.x - scroll.region.x == expected_offset
                            assert sep_w.region.width == img_w.region.width
                            if p < 3:
                                next_sep = viewer.query_one(f"#sep-{p + 1}")
                                assert (
                                    next_sep.virtual_region.y - sep_w.virtual_region.y
                                    == 2 + img_w.region.height
                                )

                        # 3. CUSTOM 70% (< 100%) in CONTINUOUS: centered with max_scroll_x == 0
                        viewer._zoom_mode = ZoomMode.CUSTOM
                        viewer._zoom_scale = 0.70
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x == 0
                        for p in range(4):
                            sep_w = viewer.query_one(f"#sep-{p}")
                            img_w = viewer.query_one(f"#page-{p}")
                            expected_offset = (avail_cols - img_w.region.width) // 2
                            assert expected_offset > 0
                            assert img_w.region.x - scroll.region.x == expected_offset
                            assert sep_w.region.x - scroll.region.x == expected_offset

                        # 4. FIT_WIDTH in CONTINUOUS: fills avail_cols flush at x == scroll.region.x, max_scroll_x == 0
                        viewer._zoom_mode = ZoomMode.FIT_WIDTH
                        viewer._zoom_scale = 1.0
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x == 0
                        for p in range(4):
                            img_w = viewer.query_one(f"#page-{p}")
                            sep_w = viewer.query_one(f"#sep-{p}")
                            assert img_w.region.width == avail_cols
                            assert img_w.region.x == scroll.region.x
                            assert sep_w.region.x == scroll.region.x

                        # 5. Repeated '+' at FIT-W (and defensive CUSTOM > 1.0 clamp) never exceed avail_cols
                        for _ in range(10):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert scroll.max_scroll_x == 0
                        for p in range(4):
                            img_w = viewer.query_one(f"#page-{p}")
                            assert img_w.region.width == avail_cols
                            assert img_w.region.x == scroll.region.x

                        viewer._zoom_mode = ZoomMode.CUSTOM
                        viewer._zoom_scale = 1.40
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        assert scroll.max_scroll_x == 0
                        assert viewer.query_one(PageIndicator).zoom_label == "100%"
                        for p in range(4):
                            assert viewer.query_one(f"#page-{p}").region.width <= avail_cols

                        # 6. FIT_HEIGHT on mixed portrait + panorama: narrower portrait centered on canvas_w!
                        viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                        viewer._zoom_scale = 1.0
                        viewer._apply_zoom_change(immediate=True)
                        await pilot.pause()
                        pano_w = viewer.query_one("#page-3").region.width
                        port_w = viewer.query_one("#page-0").region.width
                        assert pano_w > avail_cols > port_w
                        assert scroll.max_scroll_x == pano_w - avail_cols
                        scroll.scroll_to(x=0, animate=False, immediate=True)
                        await pilot.pause()
                        assert viewer.query_one("#page-3").region.x == scroll.region.x
                        assert (
                            viewer.query_one("#page-0").region.x - scroll.region.x
                            == (pano_w - port_w) // 2
                        )

                        # 7. Reset to FIT_PAGE and resize terminal to (160, 45) -> re-centers cleanly
                        viewer.zoom_reset()
                        await _wait_for_zoom_flush(pilot, viewer)
                        await pilot.resize_terminal(160, 45)
                        await _wait_for_resize_settle(pilot, viewer)

                        avail_160 = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert scroll.max_scroll_x == 0
                        for p in range(4):
                            sep_w = viewer.query_one(f"#sep-{p}")
                            img_w = viewer.query_one(f"#page-{p}")
                            expected_offset = (avail_160 - img_w.region.width) // 2
                            assert img_w.region.x - scroll.region.x == expected_offset
                            assert sep_w.region.x - scroll.region.x == expected_offset
                        assert viewer.query_one("#page-0").region.x > scroll.region.x + 20
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_image_max_zoom_never_exceeds_viewport_in_continuous_and_paginated(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "max_zoom_cap_mixed.pdf"
        doc = pymupdf.open()
        # p.0 portrait, p.1 width-bound landscape (AR=2.22), p.2 near-width-bound 16:9, p.3 tall strip
        for idx, (pw, ph) in enumerate([(600, 850), (1200, 540), (960, 540), (300, 1200)]):
            page = doc.new_page(width=pw, height=ph)
            page.insert_text((48, 48), f"Max zoom cap page {idx + 1}")
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(100, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with (
                        patch.object(engine, "_render_with_pdf2image", return_value=None),
                        patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        indicator = viewer.query_one(PageIndicator)
                        pag_img = viewer.query_one("#pdf-image")

                        def _assert_paginated_bounded() -> None:
                            avail = viewer._stable_image_cols(scroll.size.width, scroll)
                            assert scroll.max_scroll_x == 0
                            assert pag_img.region.width <= avail
                            assert (
                                pag_img.region.x - scroll.region.x
                                == (avail - pag_img.region.width) // 2
                            )

                        def _assert_continuous_bounded() -> None:
                            avail = viewer._stable_image_cols(scroll.size.width, scroll)
                            assert scroll.max_scroll_x == 0
                            for p in sorted(viewer._loaded_pages):
                                img_w = viewer.query_one(f"#page-{p}")
                                sep_w = viewer.query_one(f"#sep-{p}")
                                assert img_w.region.width <= avail
                                exp_off = (avail - img_w.region.width) // 2
                                assert img_w.region.x - scroll.region.x == exp_off
                                assert sep_w.region.x - scroll.region.x == exp_off

                        # 1. IMAGE + PAGINATED portrait: '+' steps by 5% to FIT-W and caps cleanly
                        _assert_paginated_bounded()
                        for _ in range(25):
                            viewer.zoom_in()
                            await _wait_for_zoom_flush(pilot, viewer)
                            _assert_paginated_bounded()
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        assert pag_img.region.width == viewer._stable_image_cols(
                            scroll.size.width, scroll
                        )

                        # Step '-' back down FIT-W -> 95% -> ... -> FIT-P, bounded at every step
                        while viewer._zoom_mode != ZoomMode.FIT_PAGE:
                            viewer.zoom_out()
                            await _wait_for_zoom_flush(pilot, viewer)
                            _assert_paginated_bounded()
                        assert indicator.zoom_label == "FIT-P"

                        # 2. IMAGE + PAGINATED landscape (width-bound in FIT-P): '+' stays at FIT-P
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        _assert_paginated_bounded()
                        for _ in range(6):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"
                        assert pag_img.region.width == viewer._stable_image_cols(
                            scroll.size.width, scroll
                        )
                        _assert_paginated_bounded()

                        # 3. IMAGE + CONTINUOUS: width-bound landscape in FIT-P stays at FIT-P on '+'
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.current_page == 1
                        _assert_continuous_bounded()
                        for _ in range(6):
                            viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"
                        _assert_continuous_bounded()

                        # 4. IMAGE + CONTINUOUS portrait: '+' steps 5% to FIT-W, caps cleanly, '-' steps back
                        viewer.go_to_page(0)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 0
                        for _ in range(25):
                            viewer.zoom_in()
                            await _wait_for_zoom_flush(pilot, viewer)
                            _assert_continuous_bounded()
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        avail_100 = viewer._stable_image_cols(scroll.size.width, scroll)
                        assert viewer.query_one("#page-0").region.width == avail_100
                        assert viewer.query_one("#page-1").region.width == avail_100

                        # Step '-' to CUSTOM 95%, move onto landscape page 1, press '+' -> snaps to FIT-W (not 100%/105%)
                        viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.95
                        assert indicator.zoom_label == "95%"
                        _assert_continuous_bounded()

                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.current_page == 1
                        viewer.zoom_in()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                        assert indicator.zoom_label == "FIT-W"
                        _assert_continuous_bounded()

                        # 5. Terminal resizes in FIT-W and CUSTOM 95% never exceed avail_cols
                        for term_w, term_h in ((72, 24), (140, 36), (100, 28)):
                            await pilot.resize_terminal(term_w, term_h)
                            await _wait_for_resize_settle(pilot, viewer)
                            _assert_continuous_bounded()

                        viewer.go_to_page(0)
                        await _wait_for_page_settle(pilot, viewer)
                        viewer.zoom_out()
                        await _wait_for_zoom_flush(pilot, viewer)
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.95
                        for term_w, term_h in ((72, 24), (140, 36)):
                            await pilot.resize_terminal(term_w, term_h)
                            await _wait_for_resize_settle(pilot, viewer)
                            _assert_continuous_bounded()
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_interleaved_scroll_during_screen_refresh_rearms_scroll_check(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_pdf(
            tmp_path / "interleaved_scroll_race.pdf",
            [f"Scroll race page {i + 1}" for i in range(6)],
        )

        async def _run() -> None:
            app = _ViewerApp()
            with patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0):
                async with app.run_test(size=(130, 28)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    engine = PDFEngine(pdf_path)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            viewer.scroll_mode = ScrollMode.CONTINUOUS
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                            # Pause the 0.2s periodic fallback timer so only event-driven
                            # _on_container_scrolled / _run_scheduled_scroll_check can update current_page.
                            assert viewer._scroll_timer is not None
                            viewer._scroll_timer.pause()
                            assert not viewer._scroll_timer._active.is_set()

                            scroll = viewer.query_one("#pdf-scroll")
                            # Scroll #1 (still on page 1) schedules call_after_refresh; allow InvokeLater
                            # to register on app.screen._callbacks before 60fps _on_timer_update fires.
                            scroll.scroll_to(y=29, animate=False, immediate=True)
                            await asyncio.sleep(0)
                            assert len(app.screen._callbacks) >= 1
                            app.screen._scroll_required = True
                            app.screen._on_timer_update()
                            # Populate compositor _full_map at y=29 (matching any off-screen .region query).
                            assert viewer._page_widgets[2][0].region.y == 30

                            # Scroll #2 arrives before _invoke_and_clear_callbacks runs, while widget
                            # regions in the compositor still reflect y=29 rather than y=56.
                            scroll.scroll_to(y=56, animate=False, immediate=True)
                            assert viewer._page_widgets[2][0].region.y == 30

                            await pilot.pause()
                            await pilot.pause()
                            assert viewer.current_page == 2
                            assert not viewer._scroll_check_scheduled
                    finally:
                        engine.close()

        asyncio.run(_run())


class TestColdBootAndLiveViewSwitch:
    def test_text_mode_keeps_textual_image_unloaded_and_preserves_pdf_image_identity(
        self, tmp_path: Path
    ) -> None:
        import subprocess
        import sys

        pdf_file = _create_pdf(
            tmp_path / "cold_text_to_img.pdf",
            ["Cold boot page one", "Cold boot page two"],
        )
        script = (
            "import asyncio, sys\n"
            "from unittest.mock import patch\n"
            "from textual.app import App, ComposeResult\n"
            "from aura.pdf_engine import PDFEngine\n"
            "from aura.widgets.pdf_viewer import PDFViewer, ScrollMode, ViewMode\n"
            "assert not any(m.startswith('textual_image') for m in sys.modules)\n"
            "class Host(App):\n"
            "    def compose(self) -> ComposeResult:\n"
            "        yield PDFViewer()\n"
            "async def main() -> None:\n"
            "    app = Host()\n"
            "    async with app.run_test(size=(90, 26)) as pilot:\n"
            "        viewer = app.query_one(PDFViewer)\n"
            "        img_before = viewer.query_one('#pdf-image')\n"
            f"        eng = PDFEngine({str(pdf_file)!r})\n"
            "        try:\n"
            "            with patch.object(eng, '_render_with_pdf2image', return_value=None):\n"
            "                viewer.load_pdf(eng)\n"
            "                await app.workers.wait_for_complete()\n"
            "                await pilot.pause()\n"
            "                viewer.scroll_mode = ScrollMode.CONTINUOUS\n"
            "                await app.workers.wait_for_complete()\n"
            "                await pilot.pause()\n"
            "                viewer.scroll_mode = ScrollMode.PAGINATED\n"
            "                await app.workers.wait_for_complete()\n"
            "                await pilot.pause()\n"
            "                assert not any(m.startswith('textual_image') for m in sys.modules)\n"
            "                viewer.view_mode = ViewMode.IMAGE\n"
            "                await app.workers.wait_for_complete()\n"
            "                await pilot.pause()\n"
            "                assert 'textual_image' in sys.modules\n"
            "                img_after = viewer.query_one('#pdf-image')\n"
            "                assert img_after is img_before\n"
            "                assert img_before.image is not None\n"
            "        finally:\n"
            "            eng.close()\n"
            "asyncio.run(main())\n"
        )
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

    def test_live_pty_app_switches_text_to_image_across_tgp_sixel_and_halfcell(
        self, tmp_path: Path
    ) -> None:
        import os
        import select
        import subprocess
        import sys
        import time

        import pytest

        if sys.platform == "win32":
            pytest.skip("POSIX pty test")
        import pty

        pdf_file = _create_pdf(tmp_path / "live_pty.pdf", ["Live PTY page"])
        stripped_keys = {
            "AURA_RENDERER",
            "TMUX",
            "STY",
            "KITTY_WINDOW_ID",
            "GHOSTTY_RESOURCES_DIR",
            "WEZTERM_EXECUTABLE",
            "WEZTERM_PANE",
            "ITERM_SESSION_ID",
            "WT_SESSION",
            "KONSOLE_VERSION",
            "KONSOLE_DBUS_SESSION",
            "ALACRITTY_WINDOW_ID",
            "VSCODE_PID",
            "TERM_PROGRAM",
        }
        cases = [
            ("tgp", {"KITTY_WINDOW_ID": "1", "TERM": "xterm-kitty"}, "FastTGP", "TGP"),
            (
                "sixel",
                {"WEZTERM_EXECUTABLE": "/usr/bin/wezterm", "TERM": "xterm-256color"},
                "OptimizedSixel",
                "SIXEL",
            ),
            ("halfcell", {"TERM": "xterm-256color"}, "StableHalfcell", "HALFCELL"),
            (
                "unicode",
                {"TERM": "xterm-256color", "AURA_RENDERER": "unicode"},
                "StableUnicode",
                "UNICODE",
            ),
        ]
        for tag, extra_env, expected_cls_prefix, expected_badge in cases:
            out_path = tmp_path / f"live_result_{tag}.txt"
            script = (
                "import asyncio, sys, threading, time\n"
                "from pathlib import Path\n"
                "from unittest.mock import patch\n"
                "from textual.app import App, ComposeResult\n"
                "import aura.widgets.pdf_viewer as pv\n"
                "from aura.pdf_engine import PDFEngine\n"
                "from aura.widgets.pdf_viewer import PageIndicator, PDFViewer\n"
                "class LiveApp(App):\n"
                "    def compose(self) -> ComposeResult:\n"
                "        yield PDFViewer()\n"
                "    async def on_mount(self) -> None:\n"
                "        assert not self.is_headless\n"
                "        assert any(t.name == 'textual-input' and t.is_alive() for t in threading.enumerate())\n"
                "        assert 'textual_image' not in sys.modules\n"
                f"        eng = PDFEngine({str(pdf_file)!r})\n"
                "        viewer = self.query_one(PDFViewer)\n"
                "        try:\n"
                "            with patch.object(eng, '_render_with_pdf2image', return_value=None):\n"
                "                viewer.load_pdf(eng)\n"
                "                await asyncio.sleep(0.05)\n"
                "                assert 'textual_image' not in sys.modules\n"
                "                t0 = time.perf_counter()\n"
                "                viewer.toggle_view_mode()\n"
                "                for _ in range(80):\n"
                "                    await asyncio.sleep(0.02)\n"
                "                    if viewer.query_one('#pdf-image').image is not None:\n"
                "                        break\n"
                "                elapsed_ms = (time.perf_counter() - t0) * 1000\n"
                "                cls_name = pv._get_ti_image_class().__name__\n"
                "                bar = viewer.query_one(PageIndicator).render()\n"
                "                has_img = viewer.query_one('#pdf-image').image is not None\n"
                f"                Path({str(out_path)!r}).write_text(f'{{cls_name}}|{{has_img}}|{{elapsed_ms:.1f}}|{{bar}}')\n"
                "        finally:\n"
                "            eng.close()\n"
                "            self.exit()\n"
                "LiveApp().run()\n"
            )
            env = {k: v for k, v in os.environ.items() if k not in stripped_keys}
            env.update(extra_env)
            master_fd, slave_fd = pty.openpty()
            proc = subprocess.Popen(
                [sys.executable, "-c", script],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=subprocess.PIPE,
                env=env,
                close_fds=True,
            )
            os.close(slave_fd)
            try:
                deadline = time.monotonic() + 10.0
                while proc.poll() is None and time.monotonic() < deadline:
                    readable, _, _ = select.select([master_fd], [], [], 0.05)
                    if readable:
                        try:
                            os.read(master_fd, 65536)
                        except OSError:
                            break
                _, stderr_bytes = proc.communicate(timeout=5.0)
                assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
                cls_name, has_img, elapsed_str, bar_text = out_path.read_text().split("|", 3)
                assert cls_name.startswith(expected_cls_prefix), (tag, cls_name)
                assert has_img == "True", tag
                assert float(elapsed_str) < 1500.0, (tag, elapsed_str)
                assert f"[{expected_badge} " in bar_text, (tag, bar_text)
            finally:
                os.close(master_fd)


class TestP1ViewerPolish:
    def test_scanned_page_hint_paragraphs_and_internal_markdown_links(
        self, tmp_path: Path
    ) -> None:
        from textual.widgets._markdown import MarkdownBlock

        pdf_path = tmp_path / "scanned_and_links.pdf"
        doc = pymupdf.open()
        doc.new_page()  # Page 0: blank/scanned (no extractable text)
        for body in (
            "First paragraph on page two.\n\nSecond paragraph on page two.",
            "Page three content paragraph.",
            "Page four final paragraph.",
        ):
            pg = doc.new_page()
            pg.insert_textbox(pymupdf.Rect(50, 50, 545, 790), body, fontsize=12)
        doc.save(str(pdf_path))
        doc.close()

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(120, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    viewer.load_pdf(engine, initial_page=0)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    # Blank/scanned page 0 shows muted blockquote hint in UI while raw text/paragraphs stay empty.
                    md_widget = viewer.query_one("#pdf-content", Markdown)
                    rendered_plain = " ".join(
                        getattr(getattr(b, "_content", None), "plain", "")
                        for b in md_widget.query(MarkdownBlock)
                    )
                    assert "No extractable text on this page" in rendered_plain
                    assert "/vision" in rendered_plain
                    assert viewer.get_current_text().strip() == ""
                    assert viewer.get_current_page_paragraphs() == []

                    # Continuous TEXT mode also renders the scanned-page hint without search-highlight pollution.
                    viewer.set_search_highlight("vision")
                    assert viewer.toggle_scroll_mode() is True
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    p0_md = viewer.query_one("#page-0", Markdown)
                    p0_plain = " ".join(
                        getattr(getattr(b, "_content", None), "plain", "")
                        for b in p0_md.query(MarkdownBlock)
                    )
                    assert "No extractable text on this page" in p0_plain
                    viewer.clear_search_highlight()
                    assert viewer.toggle_scroll_mode() is True
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    # Paragraph splitter handles single page & 2P spread (filtering '--- Page N ---' separators).
                    viewer.go_to_page(1)
                    await _wait_for_page_settle(pilot, viewer)
                    paras_single = viewer.get_current_page_paragraphs()
                    assert paras_single == [
                        "First paragraph on page two.",
                        "Second paragraph on page two.",
                    ]

                    viewer.toggle_layout()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.get_visible_pages() == (1, 2)
                    paras_spread = viewer.get_current_page_paragraphs()
                    assert paras_spread == [
                        "First paragraph on page two.",
                        "Second paragraph on page two.",
                        "Page three content paragraph.",
                    ]
                    assert all("--- Page" not in p for p in paras_spread)
                    viewer.toggle_layout()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    # Internal Markdown link clicks (#page=4, #p3, page:2, #1) navigate & record history.
                    viewer.on_markdown_link_clicked(Markdown.LinkClicked(md_widget, "#page=4"))
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 3

                    viewer.on_markdown_link_clicked(Markdown.LinkClicked(md_widget, "#p3"))
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 2

                    viewer.on_markdown_link_clicked(Markdown.LinkClicked(md_widget, "page:2"))
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 1

                    viewer.on_markdown_link_clicked(Markdown.LinkClicked(md_widget, "#1"))
                    await _wait_for_page_settle(pilot, viewer)
                    assert viewer.current_page == 0

                    # Invalid / out-of-bounds / external hrefs do not jump.
                    for ignored in ("#page=0", "#page=99", "https://example.com/#page=2"):
                        viewer.on_markdown_link_clicked(Markdown.LinkClicked(md_widget, ignored))
                    assert viewer.current_page == 0
                    assert viewer.jump_back() is True
                    assert viewer.current_page == 1
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_search_highlight_list_safety_and_autoscroll_below_fold(
        self, tmp_path: Path
    ) -> None:
        from textual.widgets._markdown import MarkdownBulletList

        long_page = "\n\n".join(
            [
                "- alpha-one\n- beta-two",
                *[f"Filler paragraph {i} with enough padding text." for i in range(32)],
                "Deep bottom_needle_token located far below the initial viewport fold.",
            ]
        )
        pdf_path = _create_pdf(tmp_path / "autoscroll_search.pdf", ["Short page 0", "Long page 1"])

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(70, 14)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with patch.object(
                        engine,
                        "get_page_markdown",
                        side_effect=lambda p: "Short page 0" if p == 0 else long_page,
                    ):
                        viewer.load_pdf(engine, initial_page=1)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        scroll = viewer.query_one("#pdf-scroll")
                        md_widget = viewer.query_one("#pdf-content", Markdown)
                        assert scroll.scroll_y == 0

                        # Searching '-' keeps bullet list structure intact.
                        viewer.set_search_highlight("-")
                        await _wait_for_page_settle(pilot, viewer)
                        assert len(list(md_widget.query(MarkdownBulletList))) == 1

                        # Searching a token near the bottom auto-scrolls paginated TEXT into view.
                        viewer.set_search_highlight("bottom_needle_token")
                        await _wait_for_page_settle(pilot, viewer)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert scroll.scroll_y > 10

                        # Jumping via go_to_page while _search_query is active also scrolls to the match.
                        viewer.go_to_page(0)
                        await _wait_for_page_settle(pilot, viewer)
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert scroll.scroll_y > 10

                        # Continuous TEXT mode also scrolls cleanly to the match on the target page.
                        viewer.go_to_page(0)
                        await _wait_for_page_settle(pilot, viewer)
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        viewer.go_to_page(1)
                        await _wait_for_page_settle(pilot, viewer)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert scroll.scroll_y > 10
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_image_recolor_paginated_and_continuous_plus_enriched_page_indicator(
        self, tmp_path: Path
    ) -> None:
        from rich.text import Text
        from textual_image.widget import HalfcellImage, TGPImage, UnicodeImage
        from textual_image.widget.sixel import Image as SixelWidget

        from aura.widgets.pdf_viewer import _renderer_label
        from aura.widgets.tgp_image import make_optimized_image_class

        assert _renderer_label(make_optimized_image_class(TGPImage)) == "TGP"
        assert _renderer_label(make_optimized_image_class(SixelWidget)) == "SIXEL"
        assert _renderer_label(make_optimized_image_class(HalfcellImage)) == "HALFCELL"
        assert _renderer_label(make_optimized_image_class(UnicodeImage)) == "UNICODE"

        pdf_path = _create_pdf(
            tmp_path / "recolor_indicator.pdf",
            ["Page one", "Page two", "Page three", "Page four"],
        )

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(120, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine, initial_page=0)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        indicator = viewer.query_one(PageIndicator)
                        assert "Page 1/4 (25%)" in indicator.render()

                        # Chapter title supports markup-safe display and clean <= 28 char truncation.
                        viewer.set_chapter_title("Chapter [i] 1: Very Long Section Heading Beyond Limit")
                        assert len(indicator.chapter_title) <= 28
                        assert indicator.chapter_title.endswith("…")
                        plain_bar = Text.from_markup(indicator.render()).plain
                        assert "Chapter [i] 1:" in plain_bar

                        # Paginated IMAGE mode recolor cycling: none -> dark -> sepia -> none.
                        viewer.view_mode = ViewMode.IMAGE
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        img_widget = viewer.query_one("#pdf-image")
                        assert img_widget.image.getpixel((0, 0)) == (255, 255, 255)
                        assert "[DARK]" not in indicator.render()

                        assert viewer.cycle_image_recolor() == "dark"
                        assert viewer.image_recolor == "dark"
                        assert "[DARK]" in indicator.render()
                        assert img_widget.image.getpixel((0, 0)) == (0x1A, 0x1B, 0x26)

                        assert viewer.cycle_image_recolor() == "sepia"
                        assert viewer.image_recolor == "sepia"
                        assert "[SEPIA]" in indicator.render()
                        assert img_widget.image.getpixel((0, 0)) == (0xF4, 0xEC, 0xD8)

                        assert viewer.cycle_image_recolor() == "none"
                        assert viewer.image_recolor == "none"
                        assert "[DARK]" not in indicator.render()
                        assert "[SEPIA]" not in indicator.render()
                        assert img_widget.image.getpixel((0, 0)) == (255, 255, 255)

                        # Continuous IMAGE mode recolor applies across all mounted #page-* widgets.
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        viewer.set_image_recolor("dark")
                        for p in sorted(viewer._loaded_pages):
                            p_img = viewer.query_one(f"#page-{p}").image
                            assert p_img is not None
                            assert p_img.getpixel((0, 0)) == (0x1A, 0x1B, 0x26)

                        viewer.set_image_recolor("invalid-mode")
                        assert viewer.image_recolor == "none"
                        for p in sorted(viewer._loaded_pages):
                            p_img = viewer.query_one(f"#page-{p}").image
                            assert p_img is not None
                            assert p_img.getpixel((0, 0)) == (255, 255, 255)
                finally:
                    engine.close()

        asyncio.run(_run())
