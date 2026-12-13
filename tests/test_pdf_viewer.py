"""Tests for PDFViewer stability, bidirectional continuous scroll, highlight escaping, zoom, and jump history."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from textual.app import App, ComposeResult
from textual.widgets import Markdown

from aura.pdf_engine import PDFEngine
from aura.widgets.pdf_viewer import (
    PageIndicator,
    PDFViewer,
    ScrollMode,
    ViewMode,
    ZoomMode,
    highlight_markdown,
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

                        viewer.zoom_out()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer._zoom_mode == ZoomMode.CUSTOM
                        assert viewer._zoom_scale == 0.75
                        assert img_widget.styles.width.value == int(50 * 0.75)
                        assert img_widget.styles.width.value < 50

                        viewer.zoom_out()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert viewer._zoom_scale == 0.5
                        assert img_widget.styles.width.value == int(50 * 0.5)

                        # cols == 0 fallback uses 80 columns
                        viewer._zoom_scale = 0.75
                        viewer._apply_image_zoom_styles(0)
                        assert img_widget.styles.width.value == int(80 * 0.75)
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
