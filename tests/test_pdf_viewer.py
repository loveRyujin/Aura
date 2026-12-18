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
from textual.widgets import Markdown, Static
from textual_image.widget import TGPImage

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
    def test_eviction_and_upward_load_ahead_keep_viewport_anchored(
        self, tmp_path: Path
    ) -> None:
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
                    await pilot.pause(0.1)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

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
                            viewer._load_dynamic_pages_async(
                                engine, [0, 1], stale_seq
                            )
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
        fenced = (
            "````md\n```\naura\n```\n````\n"
            "~~~python\n# aura\n~~~\n"
            "Plain aura."
        )
        assert highlight_markdown(fenced, "aura") == (
            "````md\n```\naura\n```\n````\n"
            "~~~python\n# aura\n~~~\n"
            "Plain **`aura`**."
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
        assert hl_blocks.startswith("# **`aura`** heading\n> **`aura`** quote\n>> nested **`aura`**")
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
                    with patch.object(
                        engine, "_render_with_pdf2image", return_value=None
                    ):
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
                        await pilot.pause(0.1)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH

                        for expected_scale in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65):
                            viewer.zoom_out()
                            await pilot.pause(0.1)
                            assert viewer._zoom_scale == expected_scale
                            expected_cols = min(48, int(round(50 * expected_scale)))
                            assert img_widget.styles.width.value == expected_cols

                        # Next step falls below FIT-P (~0.64) -> snaps cleanly back to FIT-P
                        viewer.zoom_out()
                        await pilot.pause(0.1)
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

    def test_jump_back_and_forward_skip_current_and_invalid_entries(
        self, tmp_path: Path
    ) -> None:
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
                    await pilot.pause(0.08)
                    await app.workers.wait_for_complete()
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

    def test_image_fit_page_cycle_center_and_horizontal_pan(
        self, tmp_path: Path
    ) -> None:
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
                    with patch.object(
                        engine, "_render_with_pdf2image", return_value=None
                    ):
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
                                await pilot.pause(0.1)
                                assert viewer._zoom_mode == ZoomMode.CUSTOM
                                assert viewer._zoom_scale == expected_scale
                                assert img.region.width > prev_w
                                prev_w = img.region.width
                            viewer.zoom_in()
                            await pilot.pause(0.1)
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            assert indicator.zoom_label == "FIT-W"
                            assert spy_render.call_count == 0

                        # Repeated '+' beyond FIT-W stays bounded cleanly with zero crash
                        for _ in range(15):
                            viewer.zoom_in()
                        await pilot.pause(0.1)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH

                        # TGP 290-cell safety clamp protects oversized viewports vertically & horizontally
                        viewer._apply_image_zoom_styles(
                            cols=400, rows=120, img_w=600, img_h=850
                        )
                        clamped_w = img.styles.width.value
                        assert 20 <= clamped_w <= viewer._MAX_TGP_CELLS
                        assert (clamped_w / viewer._cell_aspect_ratio()) * (850 / 600) <= viewer._MAX_TGP_CELLS

                        # 'f' toggles cleanly between FIT-W and FIT-P
                        viewer.toggle_fit_mode()
                        await pilot.pause(0.1)
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert indicator.zoom_label == "FIT-P"

                        viewer.toggle_fit_mode()
                        await pilot.pause(0.1)
                        assert viewer._zoom_mode == ZoomMode.FIT_WIDTH

                        # Ultra-wide panorama fits width in FIT-P and supports FIT-H panning
                        viewer.next_page()
                        await pilot.pause(0.08)
                        viewer.zoom_reset()
                        await pilot.pause(0.1)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                        assert img.styles.width.is_fraction
                        assert scroll.styles.align_horizontal == "center"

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
                    with patch.object(
                        engine, "_render_with_pdf2image", return_value=None
                    ):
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
                            for _ in range(14):
                                viewer.zoom_in()
                                await pilot.pause(0.001)
                            # Indicator updates immediately while style flush waits for debounce
                            assert viewer.query_one(PageIndicator).zoom_label == "FIT-W"
                            await pilot.pause(0.12)
                            assert spy_styles.call_count == 1
                finally:
                    engine.close()

        async def _run_stable_tgp() -> None:
            FastTGP = _make_stable_image_class(TGPImage)
            batches: list[list[str]] = []

            def _spy_write(sequences: list[str], *, immediate: bool = False) -> None:
                batches.append(list(sequences))

            class _TGPApp(App):
                CSS = "#s { width: 1fr; height: 1fr; align-horizontal: center; }"

                def compose(self) -> ComposeResult:
                    with ScrollableContainer(id="s"):
                        yield FastTGP(id="img")

            with patch.object(
                tgp_image_mod, "_write_tgp_sequences", side_effect=_spy_write
            ):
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
                    await pilot.pause(0.08)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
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
                    assert "Page 2 / 5" in str(
                        viewer.query_one("#spread-left-sep", Static).content
                    )
                    assert "Page 3 / 5" in str(
                        viewer.query_one("#spread-right-sep", Static).content
                    )

                    # Search highlight updates both spread panes
                    viewer.set_search_highlight("aura")
                    await pilot.pause(0.08)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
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
                    await pilot.pause(0.08)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer.get_visible_pages() == (4,)
                    assert viewer.query_one("#pdf-content", Markdown).display is True
                    assert viewer.query_one("#pdf-spread").display is False

                    # Next at end is no-op; prev goes back to (2, 3)
                    viewer.next_page()
                    assert viewer.current_page == 4
                    viewer.prev_page()
                    await pilot.pause(0.08)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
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

    def test_image_spread_composite_and_responsive_fallback(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Spread image page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "spread_img.pdf", pages)

        async def _run() -> None:
            app = _ViewerApp()
            async with app.run_test(size=(140, 30)) as pilot:
                viewer = app.query_one(PDFViewer)
                viewer.configure_defaults(
                    UIConfig(default_layout="single", spread_min_width=110)
                )
                engine = PDFEngine(pdf_file)
                try:
                    with patch.object(
                        engine, "_render_with_pdf2image", return_value=None
                    ):
                        viewer.load_pdf(engine)
                        await app.workers.wait_for_complete()

                        viewer.toggle_layout()
                        viewer.go_to_page(1)
                        await pilot.pause(0.08)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert viewer.get_visible_pages() == (1, 2)

                        # Narrow container below 110 -> falls back to 2P->1P automatically
                        viewer.styles.width = 90
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        indicator = viewer.query_one(PageIndicator)
                        assert viewer.effective_layout == PageLayout.SINGLE
                        assert indicator.layout_label == "2P→1P"
                        assert viewer.query_one("#pdf-content", Markdown).display is True
                        assert viewer.query_one("#pdf-spread").display is False

                        # Widen back -> auto-restores spread layout
                        viewer.styles.width = "1fr"
                        await pilot.pause()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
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
    def test_half_width_spread_pages_are_not_png_preencoded(
        self, tmp_path: Path
    ) -> None:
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
                viewer.configure_defaults(
                    UIConfig(default_layout="spread", spread_min_width=110)
                )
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
                        for _ in range(12):
                            await pilot.pause(0.08)
                            await app.workers.wait_for_complete()
                        assert viewer.effective_layout == PageLayout.SPREAD
                        assert len(viewer.get_visible_pages()) == 2

                        half_width = max(
                            200, (viewer._get_image_render_width(spread=True) - 12) // 2
                        )
                        # Prefetch warmed the half-width page cache...
                        assert any(
                            engine.is_image_cached(p, half_width) for p in range(8)
                        )
                        # ...but only composited spreads / full-width pages got encoded.
                        assert encoded
                        assert all(w != half_width for w, _h in encoded)
                finally:
                    engine.close()

        asyncio.run(_run())
