"""Tests for aura.pdf_engine and aura.widgets.pdf_viewer."""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from textual.app import App, ComposeResult
from textual.events import Resize
from textual.geometry import Size
from textual.widgets import Tree

from aura.chunker import chunk_document
from aura.pdf_engine import PDFEngine, TOCEntry
from aura.widgets.pdf_viewer import PDFViewer, ScrollMode, ViewMode
from aura.widgets.toc_panel import TOCPanel


def _create_pdf(
    path: Path,
    page_texts: list[str],
    toc: list[list] | None = None,
) -> Path:
    """Create a multi-page PDF with optional TOC at *path*."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    if toc is not None:
        doc.set_toc(toc)
    doc.save(str(path))
    doc.close()
    return path


class TestPDFEnginePathAndLifecycle:
    def test_path_normalization_relative_and_expanduser(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_file = _create_pdf(tmp_path / "sample.pdf", ["Page 1"])
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))

        eng_rel = PDFEngine(Path("./sample.pdf"))
        try:
            assert eng_rel.path == Path(os.path.abspath(str(pdf_file)))
            assert eng_rel.path.is_absolute()
            assert eng_rel.filename == "sample.pdf"
        finally:
            eng_rel.close()

        eng_tilde = PDFEngine("~/sample.pdf")
        try:
            assert eng_tilde.path == Path(os.path.abspath(str(pdf_file)))
            assert eng_tilde.path.is_absolute()
        finally:
            eng_tilde.close()

    def test_close_clears_caches_and_is_idempotent(self, tmp_path: Path) -> None:
        pdf_file = _create_pdf(
            tmp_path / "close_test.pdf",
            ["First page", "Second page"],
            toc=[[1, "Intro", 1]],
        )
        engine = PDFEngine(pdf_file)
        with patch.object(engine, "_render_with_pdf2image", return_value=None):
            engine.get_page_markdown(0)
            engine.render_page_image(0, 400)
            engine.get_toc()

        assert engine.is_page_cached(0)
        assert engine.is_image_cached(0, 400)
        assert engine._toc_cache is not None

        engine.close()
        assert len(engine._cache) == 0
        assert len(engine._image_cache) == 0
        assert engine._toc_cache is None
        assert engine._doc.is_closed

        # Second close and __del__ must not raise.
        engine.close()
        engine.__del__()


class TestPDFEngineTOCAndSections:
    def test_toc_caching_and_section_lookup(self, tmp_path: Path) -> None:
        pages = [f"Content for page {i}" for i in range(25)]
        # PyMuPDF TOC is 1-based page numbers.
        toc = [
            [1, "Chapter 1", 3],    # 0-based page 2
            [1, "Chapter 2", 8],    # 0-based page 7
            [2, "Section 2.1", 8],  # same page as Chapter 2
            [2, "Section 2.2", 10], # 0-based page 9
            [1, "Chapter 3", 12],   # 0-based page 11..24 (14 pages)
        ]
        pdf_file = _create_pdf(tmp_path / "toc.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file)
        try:
            toc_first = engine.get_toc()
            assert toc_first == [
                TOCEntry(level=1, title="Chapter 1", page=2),
                TOCEntry(level=1, title="Chapter 2", page=7),
                TOCEntry(level=2, title="Section 2.1", page=7),
                TOCEntry(level=2, title="Section 2.2", page=9),
                TOCEntry(level=1, title="Chapter 3", page=11),
            ]
            assert engine._toc_cache is not None

            # Mutating returned list does not corrupt internal cache.
            toc_first.append(TOCEntry(level=1, title="Mutated", page=99))
            assert len(engine.get_toc()) == 5

            # Cached TOC avoids hitting PyMuPDF get_toc() again.
            with patch.object(engine, "_doc") as mock_doc:
                assert len(engine.get_toc()) == 5
                assert engine.get_section_for_page(0) == ""
                assert engine.get_section_for_page(2) == "Chapter 1"
                assert engine.get_section_for_page(6) == "Chapter 1"
                assert engine.get_section_for_page(7) == "Section 2.1"
                assert engine.get_section_for_page(9) == "Section 2.2"
                assert engine.get_section_for_page(20) == "Chapter 3"
                mock_doc.get_toc.assert_not_called()

            # Section page ranges [start, end)
            assert engine.get_section_page_range(0, max_pages=10) == (0, 2)
            assert engine.get_section_page_range(3, max_pages=10) == (2, 7)
            # Shared page 7 should span until Section 2.2 at page 9, not (7, 7)
            assert engine.get_section_page_range(7, max_pages=10) == (7, 9)
            assert engine.get_section_page_range(9, max_pages=10) == (9, 11)
            # Long Chapter 3 [11, 25) capped at max_pages=10
            assert engine.get_section_page_range(11, max_pages=10) == (11, 21)
            start, end = engine.get_section_page_range(23, max_pages=10)
            assert 11 <= start <= 23 < end <= 25
            assert end - start == 10

            # Out-of-range page numbers & non-positive max_pages
            assert engine.get_section_page_range(-1) == (0, 0)
            assert engine.get_section_page_range(25) == (0, 0)
            assert engine.get_section_page_range(0, max_pages=0) == (0, 0)
        finally:
            engine.close()

    def test_section_page_range_without_toc(self, tmp_path: Path) -> None:
        pages = [f"Page {i}" for i in range(15)]
        pdf_file = _create_pdf(tmp_path / "no_toc.pdf", pages, toc=None)
        engine = PDFEngine(pdf_file)
        try:
            assert engine.get_toc() == []
            assert engine.get_section_for_page(3) == ""
            assert engine.get_section_page_range(0, max_pages=10) == (0, 10)
            start, end = engine.get_section_page_range(13, max_pages=10)
            assert 0 <= start <= 13 < end <= 15
            assert end - start == 10
        finally:
            engine.close()


class TestPDFEngineLRUCaches:
    def test_text_cache_lru_eviction(self, tmp_path: Path) -> None:
        pages = [f"Markdown page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "lru_text.pdf", pages)
        engine = PDFEngine(pdf_file, max_text_cache=2)
        try:
            engine.get_page_markdown(0)
            engine.get_page_markdown(1)
            assert engine.is_page_cached(0)
            assert engine.is_page_cached(1)

            # Hit page 0 to make page 1 the least recently used.
            engine.get_page_markdown(0)

            # Loading page 2 evicts page 1, keeping 0 and 2.
            engine.get_page_markdown(2)
            assert engine.is_page_cached(0)
            assert not engine.is_page_cached(1)
            assert engine.is_page_cached(2)
            assert len(engine._cache) == 2
        finally:
            engine.close()

    def test_image_cache_lru_eviction(self, tmp_path: Path) -> None:
        pages = [f"Image page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "lru_image.pdf", pages)
        engine = PDFEngine(pdf_file, max_image_cache=2)
        try:
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                img0 = engine.render_page_image(0, 400)
                engine.render_page_image(1, 400)
                assert engine.is_image_cached(0, 400)
                assert engine.is_image_cached(1, 400)

                # Hit (0, 400) so (1, 400) becomes LRU.
                assert engine.render_page_image(0, 400) is img0

                # Loading (2, 400) evicts (1, 400).
                engine.render_page_image(2, 400)
                assert engine.is_image_cached(0, 400)
                assert not engine.is_image_cached(1, 400)
                assert engine.is_image_cached(2, 400)
                assert len(engine._image_cache) == 2
        finally:
            engine.close()


class TestPDFEngineSearchAndConcurrency:
    def test_search_text_normal_and_fallback_when_find_misses(
        self, tmp_path: Path
    ) -> None:
        long_prefix = "Prefixwords " * 8  # > 80 chars
        pages = [
            "Introductory text discussing quantum entanglement in detail.",
            # search_for('delta epsilon') matches across '\n', while str.find misses.
            f"alpha beta gamma delta\nepsilon zeta {long_prefix}",
        ]
        pdf_file = _create_pdf(tmp_path / "search.pdf", pages)
        engine = PDFEngine(pdf_file)
        try:
            normal = engine.search_text("quantum entanglement")
            assert len(normal) == 1
            assert normal[0][0] == 0
            assert "quantum entanglement" in normal[0][1]

            fallback = engine.search_text("delta epsilon")
            assert len(fallback) == 1
            page_idx, snippet = fallback[0]
            assert page_idx == 1
            expected_head = engine.get_page_text(1)[:80].replace("\n", " ")
            assert snippet == f"...{expected_head}..."
        finally:
            engine.close()

    def test_concurrent_reads_thread_safe(self, tmp_path: Path) -> None:
        pages = [f"Thread test page {i} keyword_{i}" for i in range(10)]
        toc = [[1, "Part A", 1], [1, "Part B", 6]]
        pdf_file = _create_pdf(tmp_path / "concurrent.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file, max_text_cache=4, max_image_cache=4)

        def _worker(idx: int) -> tuple[int, str, str, tuple[int, int]]:
            p = idx % 10
            md = engine.get_page_markdown(p)
            txt = engine.get_page_text(p)
            sec = engine.get_section_for_page(p)
            rng = engine.get_section_page_range(p, max_pages=5)
            hits = engine.search_text(f"keyword_{p}")
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                img = engine.render_page_image(p, 300)
            assert f"keyword_{p}" in md
            assert f"keyword_{p}" in txt
            assert any(h[0] == p for h in hits)
            assert img.width == 300
            return p, sec, md, rng

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_worker, range(40)))
            assert len(results) == 40
            for p, sec, _md, rng in results:
                expected_sec = "Part A" if p < 5 else "Part B"
                assert sec == expected_sec
                assert rng[0] <= p < rng[1]
        finally:
            engine.close()


class _ViewerHostApp(App):
    def compose(self) -> ComposeResult:
        yield PDFViewer()


class TestPDFViewerAsyncAndEviction:
    def test_unmounted_prefetch_and_render_do_not_crash(self, tmp_path: Path) -> None:
        pdf_file = _create_pdf(tmp_path / "unmounted.pdf", ["P0", "P1"])
        engine = PDFEngine(pdf_file)
        viewer = PDFViewer()
        viewer._engine = engine
        try:
            viewer._prefetch_adjacent()
            viewer._prefetch_one(1)
            viewer._schedule_render()
            viewer._load_dynamic_pages(0, 2)
        finally:
            engine.close()

    def test_stale_image_render_guard_and_prefetch_modes(self, tmp_path: Path) -> None:
        pages = [f"Viewer page {i}" for i in range(6)]
        pdf_file = _create_pdf(tmp_path / "viewer_img.pdf", pages)

        async def _run() -> None:
            app = _ViewerHostApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                with patch.object(engine, "_render_with_pdf2image", return_value=None):
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()

                    # Text mode prefetch runs off UI thread via run_worker(..., exclusive=False).
                    viewer._prefetch_one(1)
                    await app.workers.wait_for_complete()
                    assert engine.is_page_cached(1)

                    # Image mode: stale render guard skips setting image when seq/page/mode changes.
                    viewer.view_mode = ViewMode.IMAGE
                    await app.workers.wait_for_complete()
                    img_widget = viewer.query_one("#pdf-image")
                    first_img = img_widget.image
                    assert first_img is not None

                    async def _fake_to_thread(fn, *args, **kwargs):
                        # Bump seq mid-flight to simulate rapid page flip.
                        viewer._image_render_seq += 1
                        return fn(*args, **kwargs)

                    viewer.current_page = 2
                    stale_seq = viewer._image_render_seq
                    with patch("aura.widgets.pdf_viewer.asyncio.to_thread", side_effect=_fake_to_thread):
                        await viewer._render_image_async(stale_seq)
                    assert img_widget.image is first_img

                    # Image mode prefetch caches rendered images rather than markdown.
                    render_width = viewer._get_image_render_width()
                    assert not engine.is_image_cached(3, render_width)
                    viewer._prefetch_one(3)
                    await app.workers.wait_for_complete()
                    assert engine.is_image_cached(3, render_width)

                    # Debounced on_resize skips unchanged width, re-renders on width change.
                    viewer._last_image_width = 80
                    with patch.object(viewer, "_schedule_image_render") as mock_sched:
                        viewer.on_resize(Resize(Size(80, 30), Size(80, 30), Size(80, 30)))
                        await pilot.pause(0.2)
                        mock_sched.assert_not_called()

                        viewer.on_resize(Resize(Size(100, 30), Size(100, 30), Size(100, 30)))
                        viewer.on_resize(Resize(Size(120, 30), Size(120, 30), Size(120, 30)))
                        await pilot.pause(0.25)
                        mock_sched.assert_called_once()
                    engine.close()

        asyncio.run(_run())

    def test_continuous_scroll_async_load_and_eviction(self, tmp_path: Path) -> None:
        pages = [f"Continuous page {i}" for i in range(40)]
        pdf_file = _create_pdf(tmp_path / "continuous.pdf", pages)

        async def _run() -> None:
            app = _ViewerHostApp()
            async with app.run_test(size=(80, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                viewer.load_pdf(engine)
                await app.workers.wait_for_complete()

                viewer.scroll_mode = ScrollMode.CONTINUOUS
                await app.workers.wait_for_complete()
                assert viewer._loaded_pages == {0, 1, 2, 3, 4, 5}

                # Load pages up to 34 while current_page moves to 22 -> triggers eviction.
                viewer.current_page = 22
                viewer._load_dynamic_pages(6, 35)
                await app.workers.wait_for_complete()
                await pilot.pause()

                # Window kept is [22 - 10, 22 + 15] = [12, 37]; 0..11 evicted.
                assert len(viewer._loaded_pages) <= 30
                assert min(viewer._loaded_pages) == 12
                assert max(viewer._loaded_pages) == 34
                assert not viewer.query("#sep-0")
                assert not viewer.query("#page-0")
                assert viewer.query("#sep-12")
                assert viewer.query("#page-12")

                # go_to_page to an uncached far page (e.g. 0, which was evicted) reloads cleanly.
                viewer.go_to_page(0)
                await pilot.pause(0.1)
                await app.workers.wait_for_complete()
                assert 0 in viewer._loaded_pages
                assert viewer.query("#sep-0")

                # _check_scroll near bottom loads next chunk asynchronously.
                scroll = viewer.query_one("#pdf-scroll")
                await pilot.pause()
                scroll.scroll_y = max(1, scroll.max_scroll_y)
                viewer._check_scroll()
                await app.workers.wait_for_complete()
                assert max(viewer._loaded_pages) > 5

                # Closing engine prevents subsequent prefetch errors.
                engine.close()
                viewer._prefetch_one(10)
                await app.workers.wait_for_complete()

        asyncio.run(_run())


class TestLockFreeMetadataAndChunkerIsolation:
    def test_metadata_and_cache_checks_do_not_block_on_doc_lock(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Page {i} content" for i in range(4)]
        toc = [[1, "Intro", 1], [1, "Chapter 2", 3]]
        pdf_file = _create_pdf(tmp_path / "lockfree.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file)
        try:
            engine.get_page_markdown(0)

            ready = threading.Event()
            release = threading.Event()

            def _hold_doc_lock() -> None:
                with engine._doc_lock:
                    ready.set()
                    release.wait(timeout=2.0)

            holder = threading.Thread(target=_hold_doc_lock)
            holder.start()
            assert ready.wait(timeout=1.0)

            try:
                assert engine.page_count == 4
                assert len(engine.get_toc()) == 2
                assert engine.get_section_for_page(2) == "Chapter 2"
                assert engine.is_page_cached(0) is True
                assert engine.is_page_cached(1) is False
                assert engine.is_image_cached(0, 400) is False
            finally:
                release.set()
                holder.join(timeout=2.0)
        finally:
            engine.close()

    def test_chunk_document_isolated_from_engine_cache_and_supports_cancel(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Chunk page {i}\n\nBody text {i}" for i in range(6)]
        toc = [[1, "Part 1", 1], [1, "Part 2", 4]]
        pdf_file = _create_pdf(tmp_path / "chunk_iso.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file, max_text_cache=2)
        try:
            engine.get_page_markdown(0)
            assert engine.is_page_cached(0)

            ready = threading.Event()
            release = threading.Event()

            def _hold_doc_lock() -> None:
                with engine._doc_lock:
                    ready.set()
                    release.wait(timeout=2.0)

            holder = threading.Thread(target=_hold_doc_lock)
            holder.start()
            assert ready.wait(timeout=1.0)

            try:
                chunks = chunk_document(engine, chunk_size=500, chunk_overlap=50)
                assert len(chunks) == 6
                assert chunks[0].section == "Part 1"
                assert chunks[3].section == "Part 2"
                # Must not pollute or evict PDFEngine's viewer markdown cache.
                assert list(engine._cache.keys()) == [0]
            finally:
                release.set()
                holder.join(timeout=2.0)

            cancel = threading.Event()
            cancel.set()
            assert chunk_document(engine, cancel_event=cancel) == []
        finally:
            engine.close()


class _TOCHostApp(App):
    def compose(self) -> ComposeResult:
        yield TOCPanel()


class TestTOCPanelLazyAndBounded:
    def test_lazy_load_while_hidden_and_bounded_expand_for_large_toc(self) -> None:
        entries = [TOCEntry(level=1, title=f"Chapter {i}", page=i) for i in range(5)]
        entries.append(TOCEntry(level=2, title="Nested", page=4))

        large_entries: list[TOCEntry] = []
        for i in range(90):
            large_entries.append(TOCEntry(level=1, title=f"Top {i}", page=i))
            large_entries.append(TOCEntry(level=2, title=f"Sub {i}", page=i))

        async def _run() -> None:
            app = _TOCHostApp()
            async with app.run_test() as pilot:
                panel = app.query_one(TOCPanel)
                tree = panel.query_one(Tree)
                panel.add_class("hidden")

                # Loading while hidden defers populating the tree.
                panel.load_toc(entries)
                await pilot.pause()
                assert len(tree.root.children) == 0
                assert panel._pending_entries is not None

                # Toggling visible populates pending entries.
                panel.toggle()
                await pilot.pause()
                assert not panel.has_class("hidden")
                assert panel._pending_entries is None
                assert len(tree.root.children) == 5

                # Large TOC (>80 entries) only expands root, not nested branches.
                panel.load_toc(large_entries)
                await pilot.pause()
                assert len(tree.root.children) == 90
                assert tree.root.is_expanded is True
                assert tree.root.children[0].is_expanded is False

        asyncio.run(_run())
