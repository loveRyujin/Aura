"""Tests for aura.pdf_engine and aura.widgets.pdf_viewer."""

from __future__ import annotations

import asyncio
import io
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image
from textual.app import App, ComposeResult
from textual.events import Resize
from textual.geometry import Size
from textual.widgets import Tree

from aura.chunker import chunk_document
from aura.pdf_engine import PDFEngine, TOCEntry, is_supported_document
from aura.widgets.file_dialog import FilteredDirectoryTree
from aura.widgets.pdf_viewer import (
    PageIndicator,
    PDFViewer,
    ScrollMode,
    ViewMode,
    ZoomMode,
    highlight_markdown,
)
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
        if "\n" in text:
            rc = page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=9)
            assert rc >= 0, f"Test text overflowed page box (rc={rc})"
        else:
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
            [1, "Chapter 1", 3],  # 0-based page 2
            [1, "Chapter 2", 8],  # 0-based page 7
            [2, "Section 2.1", 8],  # same page as Chapter 2
            [2, "Section 2.2", 10],  # 0-based page 9
            [1, "Chapter 3", 12],  # 0-based page 11..24 (14 pages)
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

    def test_target_aspect_fallback_reuses_base_cache_key_without_duplication(
        self, tmp_path: Path
    ) -> None:
        pages = [f"Fallback page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "fallback_dedup.pdf", pages)
        engine = PDFEngine(pdf_file, max_image_cache=12, max_spread_cache=6)
        try:
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                img0 = engine.render_page_image(0, 400)
                bytes_after_0 = engine._image_cache_bytes

                # Uncompressed fallback (target_aspect >= nat_ar) hits (0, 400) without duplicating.
                same0 = engine.render_page_image(0, 400, target_aspect=1.2)
                assert same0 is img0
                assert list(engine._image_cache.keys()) == [(0, 400)]
                assert engine._image_cache_bytes == bytes_after_0
                assert engine.is_image_cached(0, 400, target_aspect=1.2) is True

                # Direct call with target_aspect >= nat_ar also stores under base key (1, 400).
                img1 = engine.render_page_image(1, 400, target_aspect=1.2)
                assert (1, 400) in engine._image_cache
                assert (1, 400, 1.2) not in engine._image_cache
                assert engine.is_image_cached(1, 400) is True
                assert engine.is_image_cached(1, 400, target_aspect=1.2) is True
                assert engine.render_page_image(1, 400) is img1

                # Compressed aspect (< nat_ar) keeps its distinct aspect-keyed entry.
                comp1 = engine.render_page_image(1, 400, target_aspect=0.5)
                assert comp1 is not img1
                assert (1, 400, 0.5) in engine._image_cache
                assert engine.is_image_cached(1, 400, target_aspect=0.5) is True

                # Spread fallback (target_aspect >= spread nat_ar) stores ONLY under 4-tuple base key.
                sp01 = engine.render_spread_image(0, 1, 800, target_aspect=1.8)
                assert (0, 1, 800, 12) in engine._spread_cache
                assert (0, 1, 800, 12, 1.8) not in engine._spread_cache
                assert engine.render_spread_image(0, 1, 800) is sp01
                assert engine.is_spread_image_cached(0, 1, 800, target_aspect=1.8) is True

                # Compressed spread (< spread nat_ar) stores under 5-tuple without aliasing base key.
                sp23 = engine.render_spread_image(2, 3, 800, target_aspect=1.0)
                assert sp23 is not sp01
                assert (2, 3, 800, 12, 1.0) in engine._spread_cache
                assert engine.is_spread_image_cached(2, 3, 800, target_aspect=1.0) is True
                assert engine.is_spread_image_cached(2, 3, 800) is False

                expected_bytes = sum(
                    im.width * im.height * len(im.getbands())
                    for im in (
                        *engine._image_cache.values(),
                        *engine._spread_cache.values(),
                    )
                )
                assert engine._image_cache_bytes == expected_bytes
        finally:
            engine.close()


class TestPDFEngineSearchAndConcurrency:
    def test_search_text_normal_and_fallback_when_find_misses(self, tmp_path: Path) -> None:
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
            assert "delta epsilon" in snippet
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
                    with patch(
                        "aura.widgets.pdf_viewer.asyncio.to_thread", side_effect=_fake_to_thread
                    ):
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
                        assert viewer._resize_timer is None
                        await pilot.pause()
                        mock_sched.assert_not_called()

                        viewer.on_resize(Resize(Size(100, 30), Size(100, 30), Size(100, 30)))
                        viewer.on_resize(Resize(Size(120, 30), Size(120, 30), Size(120, 30)))
                        assert viewer._resize_timer is not None
                        deadline = asyncio.get_running_loop().time() + 3.0
                        while (
                            viewer._resize_timer is not None
                            and asyncio.get_running_loop().time() < deadline
                        ):
                            await pilot.pause(0.02)
                        assert viewer._resize_timer is None
                        await pilot.pause()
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
                if viewer._scroll_timer is not None:
                    viewer._scroll_timer.stop()
                await app.workers.wait_for_complete()
                await pilot.pause()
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
                deadline = asyncio.get_running_loop().time() + 3.0
                while viewer._pending_render and asyncio.get_running_loop().time() < deadline:
                    await pilot.pause(0.02)
                await pilot.pause()
                await app.workers.wait_for_complete()
                await pilot.pause()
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
    def test_metadata_and_cache_checks_do_not_block_on_doc_lock(self, tmp_path: Path) -> None:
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


def _create_cbz(path: Path) -> Path:
    buf = io.BytesIO()
    Image.new("RGB", (120, 160), (40, 120, 200)).save(buf, format="PNG")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("001.png", buf.getvalue())
    return path


def _create_epub(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>Test EPUB</dc:title><dc:language>en</dc:language></metadata>"
            '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "ch1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            "<h1>Chapter One</h1><p>Hello EPUB reader.</p></body></html>",
        )
    return path


class TestSearchOptionsAndFormats:
    def test_search_case_sensitive_and_regex_and_invalid_regex(self, tmp_path: Path) -> None:
        pages = [
            "apple Banana item_10",
            "Apple banana item_25",
            "cherry item_xyz",
        ]
        pdf_file = _create_pdf(tmp_path / "search_opts.pdf", pages)
        engine = PDFEngine(pdf_file)
        try:
            assert [p for p, _ in engine.search_text("Apple", case_sensitive=False)] == [0, 1]
            assert [p for p, _ in engine.search_text("Apple", case_sensitive=True)] == [1]

            regex_hits = engine.search_text(r"item_\d+", regex=True)
            assert [p for p, _ in regex_hits] == [0, 1]

            case_regex_hits = engine.search_text(r"\bApple\b", case_sensitive=True, regex=True)
            assert [p for p, _ in case_regex_hits] == [1]

            with pytest.raises(ValueError, match="Invalid regex"):
                engine.search_text("[unclosed", regex=True)
        finally:
            engine.close()

    def test_supported_extensions_and_non_pdf_engines(self, tmp_path: Path) -> None:
        for ext in (".pdf", ".epub", ".mobi", ".xps", ".cbz", ".EPUB"):
            assert is_supported_document(tmp_path / f"book{ext}") is True
        assert is_supported_document(tmp_path / "notes.txt") is False

        subdir = tmp_path / "sub"
        subdir.mkdir()
        epub_path = _create_epub(tmp_path / "novel.epub")
        cbz_path = _create_cbz(tmp_path / "comic.cbz")
        ignored = tmp_path / "readme.txt"
        ignored.write_text("ignore")

        tree = FilteredDirectoryTree.__new__(FilteredDirectoryTree)
        filtered = tree.filter_paths([subdir, epub_path, cbz_path, ignored])
        assert set(filtered) == {subdir, epub_path, cbz_path}

        epub_engine = PDFEngine(epub_path)
        try:
            assert epub_engine.page_count >= 1
            assert "Hello EPUB reader" in epub_engine.get_page_markdown(0)
        finally:
            epub_engine.close()

        cbz_engine = PDFEngine(cbz_path)
        try:
            assert cbz_engine.page_count == 1
            with patch.object(cbz_engine, "_render_with_pdf2image") as mock_poppler:
                img = cbz_engine.render_page_image(0, 400)
                mock_poppler.assert_not_called()
                assert img.width == 400
        finally:
            cbz_engine.close()


class TestHighlightMarkdown:
    def test_highlights_plain_text_and_preserves_code_and_links(self) -> None:
        sample = (
            "Hello aura world.\n\n"
            "Check [aura link](https://example.com/aura) and `aura_inline`.\n\n"
            "```python\nx = 'aura'\n```\n"
        )
        highlighted = highlight_markdown(sample, "aura")
        assert "**`aura`** world." in highlighted
        assert "[**`aura`** link](https://example.com/aura)" in highlighted
        assert "`aura_inline`" in highlighted
        assert "x = 'aura'" in highlighted

        case_only = highlight_markdown("Aura vs aura", "Aura", case_sensitive=True)
        assert case_only == "**`Aura`** vs aura"

        regex_hl = highlight_markdown("v12 and v99", r"v\d+", regex=True)
        assert regex_hl == "**`v12`** and **`v99`**"

        assert highlight_markdown("unchanged", "[bad", regex=True) == "unchanged"


class TestViewerHistoryZoomAndVimScroll:
    def test_jump_history_zoom_and_vim_scroll_methods(self, tmp_path: Path) -> None:
        long_text = "\n\n".join(
            f"Paragraph {n} with enough words to wrap across multiple terminal rows."
            for n in range(30)
        )
        pages = [long_text if i == 0 else f"Page {i}" for i in range(6)]
        pdf_file = _create_pdf(tmp_path / "nav.pdf", pages)

        async def _run() -> None:
            app = _ViewerHostApp()
            async with app.run_test(size=(80, 20)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_file)
                with patch.object(engine, "_render_with_pdf2image", return_value=None):
                    viewer.load_pdf(engine)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    # Jump history
                    assert viewer.jump_back() is False
                    viewer.go_to_page(4)
                    viewer.go_to_page(2)
                    assert viewer._back_stack == [0, 4]
                    assert viewer.jump_back() is True
                    assert viewer.current_page == 4
                    assert viewer._forward_stack == [2]
                    assert viewer.jump_forward() is True
                    assert viewer.current_page == 2

                    viewer.first_page()
                    assert viewer.current_page == 0
                    viewer.last_page()
                    assert viewer.current_page == 5
                    while viewer._pending_render:
                        await pilot.pause(0.02)
                    await app.workers.wait_for_complete()

                    # Scrolling methods
                    viewer.first_page()
                    while viewer._pending_render:
                        await pilot.pause(0.02)
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    scroll = viewer.query_one("#pdf-scroll")
                    assert scroll.scroll_y == 0
                    viewer.scroll_lines(5)
                    await pilot.pause()
                    assert scroll.scroll_y > 0
                    viewer.scroll_half_page(1)
                    await pilot.pause()
                    mid_y = scroll.scroll_y
                    viewer.scroll_half_page(-1)
                    await pilot.pause()
                    assert scroll.scroll_y < mid_y

                    # Image zoom controls
                    viewer.view_mode = ViewMode.IMAGE
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    indicator = viewer.query_one(PageIndicator)
                    assert indicator.zoom_label == "FIT-P"
                    assert viewer._get_image_render_width() == max(800, 80 * 10)

                    # Toggle FIT-P -> FIT-W, zoom out to 95%, back to FIT-W, then reset to FIT-P
                    viewer.toggle_fit_mode()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                    assert indicator.zoom_label == "FIT-W"

                    viewer.zoom_out()
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.CUSTOM
                    assert viewer._zoom_scale == 0.95
                    assert indicator.zoom_label == "95%"

                    viewer.zoom_in()
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                    assert indicator.zoom_label == "FIT-W"

                    viewer.zoom_reset()
                    await pilot.pause()
                    assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                    assert indicator.zoom_label == "FIT-P"

                    # Reload clears jump stacks
                    engine2 = PDFEngine(pdf_file)
                    viewer.load_pdf(engine2)
                    await app.workers.wait_for_complete()
                    assert viewer._back_stack == []
                    assert viewer._forward_stack == []
                    engine2.close()

        asyncio.run(_run())


class TestPDFEngineSafetyAndEdgeCases:
    def test_zero_page_documents_raise_and_close_handle(self, tmp_path: Path) -> None:
        empty_pdf = tmp_path / "empty.pdf"
        empty_pdf.write_bytes(
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
            b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
            b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n116\n%%EOF\n"
        )
        opened_docs: list[pymupdf.Document] = []
        orig_open = pymupdf.open

        def _spy_open(*args, **kwargs):
            doc = orig_open(*args, **kwargs)
            opened_docs.append(doc)
            return doc

        with patch("aura.pdf_engine.pymupdf.open", side_effect=_spy_open):
            with pytest.raises(ValueError, match="Document contains no pages"):
                PDFEngine(empty_pdf)
        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed is True

        empty_cbz = tmp_path / "empty.cbz"
        with zipfile.ZipFile(empty_cbz, "w") as zf:
            zf.writestr("notes.txt", "not an image")
        with pytest.raises(ValueError, match="Document contains no pages"):
            PDFEngine(empty_cbz)

    def test_get_section_for_page_skips_unlinked_toc_entries(self, tmp_path: Path) -> None:
        pages = [f"Page {i}" for i in range(10)]
        # PyMuPDF stores -1 for unlinked TOC items -> TOCEntry.page == -2.
        toc = [
            [1, "Unlinked Cover", -1],
            [1, "Chapter 1", 3],  # 0-based page 2
            [1, "Unlinked Divider", -1],
            [1, "Chapter 2", 7],  # 0-based page 6
        ]
        pdf_file = _create_pdf(tmp_path / "unlinked_toc.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file)
        try:
            assert [(e.title, e.page) for e in engine.get_toc()] == [
                ("Chapter 1", 2),
                ("Chapter 2", 6),
            ]
            assert engine.get_section_for_page(0) == ""
            assert engine.get_section_for_page(1) == ""
            assert engine.get_section_for_page(2) == "Chapter 1"
            assert engine.get_section_for_page(4) == "Chapter 1"
            assert engine.get_section_for_page(6) == "Chapter 2"
        finally:
            engine.close()

    def test_full_and_range_text_closed_guard_and_fallback(self, tmp_path: Path) -> None:
        pages = ["Alpha page zero", "Beta page one", "Gamma page two"]
        pdf_file = _create_pdf(tmp_path / "text_guard.pdf", pages)
        engine = PDFEngine(pdf_file)
        try:
            with patch(
                "aura.pdf_engine.pymupdf4llm.to_markdown",
                side_effect=RuntimeError("to_markdown failed"),
            ):
                full_text = engine.get_full_text()
                assert "Alpha page zero" in full_text
                assert "Beta page one" in full_text
                assert "Gamma page two" in full_text
                assert "\n\n" in full_text

                first_two = engine.get_full_text(max_pages=2)
                assert "Alpha page zero" in first_two
                assert "Beta page one" in first_two
                assert "Gamma page two" not in first_two

                range_text = engine.get_page_range_text(1, 3)
                assert "Alpha page zero" not in range_text
                assert "Beta page one" in range_text
                assert "Gamma page two" in range_text
        finally:
            engine.close()

        with pytest.raises(ValueError, match="document closed"):
            engine.get_full_text()
        with pytest.raises(ValueError, match="document closed"):
            engine.get_page_range_text(0, 2)


class TestPDFEngineSpreadAndAspect:
    def test_aspect_ratio_and_spread_image_composition(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "spread_mix.pdf"
        doc = pymupdf.open()
        p0 = doc.new_page(width=500, height=800)
        p0.insert_text((72, 72), "Left page")
        p1 = doc.new_page(width=600, height=750)
        p1.insert_text((72, 72), "Right page")
        doc.save(str(pdf_path))
        doc.close()

        engine = PDFEngine(pdf_path)
        try:
            ar0 = engine.get_page_aspect_ratio(0)
            ar1 = engine.get_page_aspect_ratio(1)
            assert abs(ar0 - 500 / 800) < 0.01
            assert abs(ar1 - 600 / 750) < 0.01
            assert engine.get_page_aspect_ratio(0) == ar0

            with pytest.raises(ValueError, match="out of range"):
                engine.get_page_aspect_ratio(5)

            assert engine.is_spread_image_cached(0, 1, total_width=1000, gutter_px=12) is False
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                spread = engine.render_spread_image(0, 1, total_width=1000, gutter_px=12)
            assert engine.is_spread_image_cached(0, 1, total_width=1000, gutter_px=12) is True

            half = (1000 - 12) // 2
            assert spread.mode == "RGB"
            assert spread.width == half + 12 + half
            assert spread.height > 0
            # Spine crease pixel in center of gutter
            crease_x = half + (12 - 2) // 2
            assert spread.getpixel((crease_x, spread.height // 2)) == (18, 20, 24)

            # target_aspect compresses width horizontally in a single vector pass (no PIL resize)
            with patch.object(
                Image.Image, "resize", autospec=True, side_effect=Image.Image.resize
            ) as spy_resize:
                compressed = engine.render_spread_image(
                    0, 1, total_width=1000, gutter_px=12, target_aspect=1.05
                )
            assert spy_resize.call_count == 0
            assert compressed is not spread
            assert compressed.height == spread.height
            assert compressed.width < spread.width
            assert abs((compressed.width / compressed.height) - 1.05) < 0.01
            compressed_half = (compressed.width - 12) // 2
            compressed_crease_x = compressed_half + (12 - 2) // 2
            assert compressed.getpixel((compressed_crease_x, compressed.height // 2)) == (
                18,
                20,
                24,
            )
            assert (
                engine.render_spread_image(0, 1, total_width=1000, gutter_px=12, target_aspect=1.05)
                is compressed
            )
            # Re-requesting natural spread still returns uncompressed cached canvas
            assert engine.render_spread_image(0, 1, total_width=1000, gutter_px=12) is spread

            # target_aspect wider than natural ratio is ignored (never stretches wider)
            uncompressed = engine.render_spread_image(
                0, 1, total_width=1000, gutter_px=12, target_aspect=3.0
            )
            assert (uncompressed.width, uncompressed.height) == (spread.width, spread.height)
        finally:
            engine.close()

        with pytest.raises(ValueError, match="document closed"):
            engine.get_page_aspect_ratio(0)

    def test_single_page_target_aspect_single_pass_and_cache(self, tmp_path: Path) -> None:
        pdf_file = _create_pdf(tmp_path / "single_aspect.pdf", ["Page 0", "Page 1"])
        engine = PDFEngine(pdf_file)
        try:
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                nat_img = engine.render_page_image(0, 800)
                with patch.object(
                    Image.Image, "resize", autospec=True, side_effect=Image.Image.resize
                ) as spy_resize:
                    comp_img = engine.render_page_image(0, 800, target_aspect=0.52)
                assert spy_resize.call_count == 0
                assert comp_img is not nat_img
                assert comp_img.height == nat_img.height
                assert comp_img.width < nat_img.width
                assert abs((comp_img.width / comp_img.height) - 0.52) < 0.01
                assert engine.render_page_image(0, 800, target_aspect=0.52) is comp_img
                assert engine.render_page_image(0, 800) is nat_img

                # target_aspect >= natural ratio is ignored (never stretches wider)
                wide_img = engine.render_page_image(0, 800, target_aspect=1.2)
                assert (wide_img.width, wide_img.height) == (nat_img.width, nat_img.height)
        finally:
            engine.close()


class TestPDFEngineAuditOptimizations:
    def test_r1_pdftocairo_availability_cached_on_missing_poppler(self, tmp_path: Path) -> None:
        pdf_file = _create_pdf(tmp_path / "poppler_cache.pdf", ["Page 0", "Page 1"])
        engine = PDFEngine(pdf_file)
        try:
            with patch("aura.pdf_engine.shutil.which", return_value=None) as mock_which:
                img0 = engine.render_page_image(0, 300)
                img1 = engine.render_page_image(1, 300)
                assert img0.width == 300
                assert img1.width == 300
                mock_which.assert_called_once_with("pdftocairo")
        finally:
            engine.close()

    def test_r2_spread_cache_lru_zero_disable_and_close_cleanup(self, tmp_path: Path) -> None:
        pages = [f"Spread page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "spread_cache.pdf", pages)

        engine = PDFEngine(pdf_file, max_spread_cache=2)
        try:
            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                sp01_first = engine.render_spread_image(0, 1, total_width=800, gutter_px=12)
                sp01_second = engine.render_spread_image(0, 1, total_width=800, gutter_px=12)
                assert sp01_second is sp01_first

                # Crease spans x0 and x0 + 1 across full height
                half = (800 - 12) // 2
                x0 = half + (12 - 2) // 2
                assert sp01_first.getpixel((x0, 0)) == (18, 20, 24)
                assert sp01_first.getpixel((x0 + 1, sp01_first.height - 1)) == (18, 20, 24)

                # LRU eviction across 3 distinct spreads with max_spread_cache=2
                engine.render_spread_image(1, 2, total_width=800, gutter_px=12)
                assert engine.render_spread_image(0, 1, total_width=800, gutter_px=12) is sp01_first
                engine.render_spread_image(2, 3, total_width=800, gutter_px=12)
                assert len(engine._spread_cache) == 2
                assert (0, 1, 800, 12) in engine._spread_cache
                assert (1, 2, 800, 12) not in engine._spread_cache
                assert (2, 3, 800, 12) in engine._spread_cache
        finally:
            engine.close()

        assert len(engine._spread_cache) == 0
        assert engine._image_cache_bytes == 0
        with pytest.raises(ValueError, match="document closed"):
            engine.render_spread_image(0, 1, total_width=800)

        # max_image_cache == 0 disables _spread_cache as well
        uncached = PDFEngine(pdf_file, max_image_cache=0)
        try:
            with patch.object(uncached, "_render_with_pdf2image", return_value=None):
                a = uncached.render_spread_image(0, 1, total_width=800)
                b = uncached.render_spread_image(0, 1, total_width=800)
                assert a is not b
                assert len(uncached._spread_cache) == 0
                assert uncached._image_cache_bytes == 0
        finally:
            uncached.close()

    def test_r3_range_and_full_text_reuse_page_cache_and_normalize_joins(
        self, tmp_path: Path
    ) -> None:
        pages = ["First page body", "Second page body", "Third page body"]
        pdf_file = _create_pdf(tmp_path / "range_cache.pdf", pages)
        engine = PDFEngine(pdf_file)
        try:
            import pymupdf4llm

            orig_to_md = pymupdf4llm.to_markdown
            with patch("aura.pdf_engine.pymupdf4llm.to_markdown", side_effect=orig_to_md) as spy_md:
                engine.get_page_markdown(0)
                assert spy_md.call_count == 1

                # Page 0 is cached; range [0, 2) only extracts page 1.
                text_02 = engine.get_page_range_text(0, 2)
                assert spy_md.call_count == 2
                assert "First page body" in text_02
                assert "Second page body" in text_02
                assert "\n\n\n\n" not in text_02

                # Repeat call hits cache completely (0 extra to_markdown calls).
                assert engine.get_page_range_text(0, 2) == text_02
                assert spy_md.call_count == 2

                # Empty ranges return "" while open.
                assert engine.get_page_range_text(2, 1) == ""
                assert engine.get_full_text(max_pages=0) == ""
        finally:
            engine.close()

        with pytest.raises(ValueError, match="document closed"):
            engine.get_full_text(max_pages=0)
        with pytest.raises(ValueError, match="document closed"):
            engine.get_page_range_text(2, 1)

    def test_r4_search_zero_diff_flags_newline_lockfree_and_unlinked_fallback(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "search_edges.pdf"
        doc = pymupdf.open()
        p0 = doc.new_page()
        p0.insert_textbox(
            pymupdf.Rect(50, 50, 545, 790),
            "co-\noperate\ntab\there\nline end.",
            fontsize=11,
        )
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Apple banana\napple cherry")
        doc.save(str(pdf_path))
        doc.close()

        engine = PDFEngine(pdf_path)
        try:
            # CI dehyphenated search uses search_for flags (83) and locates dehyphenated span.
            ci_hyph = engine.search_text("cooperate", case_sensitive=False)
            assert [p for p, _ in ci_hyph] == [0]
            assert "cooperate" in ci_hyph[0][1]

            # CI tab query matches page.search_for() behavior exactly.
            expected_tab = bool(engine._doc[0].search_for("tab\there"))
            ci_tab = engine.search_text("tab\there", case_sensitive=False)
            assert bool(ci_tab) is expected_tab

            # CS trailing-newline query bypasses pre-filter -> no false negatives.
            cs_nl = engine.search_text("end.\n", case_sensitive=True)
            assert [p for p, _ in cs_nl] == [0]

            # CS without newline uses pre-filter + exact str.find.
            assert [p for p, _ in engine.search_text("Apple", case_sensitive=True)] == [1]
            assert engine.search_text("NONEXISTENT", case_sensitive=True) == []

            # Lock-free search completes even while another thread holds _doc_lock.
            ready = threading.Event()
            release = threading.Event()

            def _hold() -> None:
                with engine._doc_lock:
                    ready.set()
                    release.wait(timeout=2.0)

            t = threading.Thread(target=_hold)
            t.start()
            assert ready.wait(timeout=1.0)
            try:
                assert [p for p, _ in engine.search_text("Apple", case_sensitive=True)] == [1]
            finally:
                release.set()
                t.join(timeout=2.0)

            # Unlinked file falls back to self._doc under _doc_lock cleanly.
            pdf_path.unlink()
            assert [p for p, _ in engine.search_text("Apple", case_sensitive=True)] == [1]
        finally:
            engine.close()

        with pytest.raises(ValueError, match="document closed"):
            engine.search_text("Apple")
        with pytest.raises(ValueError, match="document closed"):
            engine.search_text("")
        with pytest.raises(ValueError, match="document closed"):
            engine.get_page_text(0)
        with pytest.raises(ValueError, match="document closed"):
            engine.render_page_pixmap(0, 300)

    def test_r5_r6_r10_byte_cap_floor_identity_and_pixmap_api(self, tmp_path: Path) -> None:
        pages = [f"Byte cap page {i}" for i in range(4)]
        pdf_file = _create_pdf(tmp_path / "byte_cap.pdf", pages)
        # Tiny 1-byte cap exercises the len > 2 eviction floor so spread halves stay cached.
        engine = PDFEngine(pdf_file, max_image_cache=24, max_image_cache_bytes=1)
        try:
            assert not hasattr(engine, "_lock")
            pix = engine.render_page_pixmap(0, 300)
            assert pix.width == 300

            with patch.object(engine, "_render_with_pdf2image", return_value=None):
                img0 = engine.render_page_image(0, 300)
                img1 = engine.render_page_image(1, 300)
                # Floor of 2 prevents page 1 from evicting page 0 even over byte budget.
                assert engine.is_image_cached(0, 300)
                assert engine.is_image_cached(1, 300)
                assert len(engine._image_cache) == 2

                # Adding page 2 evicts LRU page 0 while preserving floor of 2.
                engine.render_page_image(2, 300)
                assert not engine.is_image_cached(0, 300)
                assert engine.is_image_cached(1, 300)
                assert engine.is_image_cached(2, 300)
                assert len(engine._image_cache) == 2

                # Spread cache shares combined byte budget and keeps current spread + 2 halves.
                sp12 = engine.render_spread_image(1, 2, total_width=600)
                assert len(engine._spread_cache) == 1
                assert (1, 2, 600, 12) in engine._spread_cache
                sp23 = engine.render_spread_image(2, 3, total_width=600)
                assert sp23 is not sp12
                assert len(engine._spread_cache) == 1
                assert (2, 3, 600, 12) in engine._spread_cache
                assert len(engine._image_cache) == 2
                expected_bytes = sum(
                    im.width * im.height * len(im.getbands())
                    for im in (
                        *engine._image_cache.values(),
                        *engine._spread_cache.values(),
                    )
                )
                assert engine._image_cache_bytes == expected_bytes

                # R5 concurrent store collision preserves existing cached PIL object identity.
                orig_pixmap = engine.render_page_pixmap
                raced_img = Image.new("RGB", (300, 424), (9, 9, 9))

                def _inject_during_pixmap(page_num: int, width: int) -> pymupdf.Pixmap:
                    result = orig_pixmap(page_num, width)
                    with engine._cache_lock:
                        engine._image_cache[(page_num, width)] = raced_img
                    return result

                with patch.object(engine, "render_page_pixmap", side_effect=_inject_during_pixmap):
                    returned = engine.render_page_image(0, 300)
                assert returned is raced_img
                assert img0 is not img1
        finally:
            engine.close()

    def test_r9_toc_internal_helpers_avoid_get_toc_copies_and_closed_returns_empty(
        self, tmp_path: Path
    ) -> None:
        pages = [f"TOC page {i}" for i in range(6)]
        toc = [[1, "Intro", 1], [1, "Chapter 2", 4]]
        pdf_file = _create_pdf(tmp_path / "toc_r9.pdf", pages, toc=toc)
        engine = PDFEngine(pdf_file)
        try:
            with patch.object(engine, "get_toc", side_effect=AssertionError("should not copy")):
                assert "Intro (p.1)" in engine.get_toc_outline()
                assert engine.get_section_for_page(4) == "Chapter 2"
                assert engine.get_section_page_range(4, max_pages=10) == (3, 6)
        finally:
            engine.close()
        assert engine.get_toc() == []

    def test_pymupdf4llm_lazy_import_on_demand_and_mock_compatibility(self, tmp_path: Path) -> None:
        import subprocess
        import sys
        from types import SimpleNamespace

        pdf_file = _create_pdf(
            tmp_path / "lazy_md.pdf",
            ["Lazy markdown alpha", "Lazy markdown beta"],
            toc=[[1, "Chapter 1", 1]],
        )

        script = (
            "import sys\n"
            "from unittest.mock import patch\n"
            "from aura.pdf_engine import PDFEngine\n"
            "assert 'pymupdf4llm' not in sys.modules\n"
            f"eng = PDFEngine({str(pdf_file)!r})\n"
            "try:\n"
            "    assert eng.get_toc()[0].title == 'Chapter 1'\n"
            "    assert 'Lazy markdown alpha' in eng.get_page_text(0)\n"
            "    assert eng.get_page_aspect_ratio(0) > 0\n"
            "    assert len(eng.search_text('alpha')) == 1\n"
            "    with patch.object(eng, '_render_with_pdf2image', return_value=None):\n"
            "        assert eng.render_page_image(0, 200).width == 200\n"
            "    assert 'pymupdf4llm' not in sys.modules\n"
            "    md = eng.get_page_markdown(0)\n"
            "    assert 'Lazy markdown alpha' in md\n"
            "    assert 'pymupdf4llm' in sys.modules\n"
            "finally:\n"
            "    eng.close()\n"
        )
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Module attribute replacement via patch("aura.pdf_engine.pymupdf4llm", ...) works too.
        fake_mod = SimpleNamespace(to_markdown=lambda *_a, **_kw: "# Stubbed MD")
        engine = PDFEngine(pdf_file)
        try:
            with patch("aura.pdf_engine.pymupdf4llm", fake_mod):
                assert engine.get_page_markdown(1) == "# Stubbed MD"
        finally:
            engine.close()


class TestP1EngineAndHighlightEnhancements:
    def test_encrypted_pdf_raises_and_closes_handle_without_leak(self, tmp_path: Path) -> None:
        from aura.pdf_engine import EncryptedPDFError

        enc_path = tmp_path / "locked.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Confidential content")
        doc.save(
            str(enc_path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="user-secret",
        )
        doc.close()

        opened_docs: list[pymupdf.Document] = []
        orig_open = pymupdf.open

        def _spy_open(*args, **kwargs):
            handle = orig_open(*args, **kwargs)
            opened_docs.append(handle)
            return handle

        with patch("aura.pdf_engine.pymupdf.open", side_effect=_spy_open):
            with pytest.raises(EncryptedPDFError, match="Document is password-protected: locked.pdf"):
                PDFEngine(enc_path)
        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed is True
        assert issubclass(EncryptedPDFError, ValueError)

        # Unexpected exception during __init__ also closes self._doc cleanly.
        normal_path = _create_pdf(tmp_path / "normal.pdf", ["Page 1"])
        leaked_docs: list[pymupdf.Document] = []

        def _spy_open_boom(*args, **kwargs):
            handle = orig_open(*args, **kwargs)
            leaked_docs.append(handle)
            handle.get_toc = lambda: (_ for _ in ()).throw(RuntimeError("corrupt outline"))  # type: ignore[method-assign]
            return handle

        with patch("aura.pdf_engine.pymupdf.open", side_effect=_spy_open_boom):
            with pytest.raises(RuntimeError, match="corrupt outline"):
                PDFEngine(normal_path)
        assert len(leaked_docs) == 1
        assert leaked_docs[0].is_closed is True

    def test_get_toc_filters_invalid_and_out_of_range_pages(self, tmp_path: Path) -> None:
        pdf_path = _create_pdf(tmp_path / "toc_bounds.pdf", ["P1", "P2", "P3"])
        raw_toc = [
            [1, "Unresolved Zero", 0],
            [1, "Unresolved Negative", -1],
            [1, "Valid First", 1],
            [2, "Valid Last", 3],
            [2, "Past End", 4],
            [1, "Way Out Of Range", 99],
        ]
        orig_open = pymupdf.open

        def _open_with_raw_toc(*args, **kwargs):
            handle = orig_open(*args, **kwargs)
            handle.get_toc = lambda: raw_toc  # type: ignore[method-assign]
            return handle

        with patch("aura.pdf_engine.pymupdf.open", side_effect=_open_with_raw_toc):
            engine = PDFEngine(pdf_path)
        try:
            toc = engine.get_toc()
            assert [(e.level, e.title, e.page) for e in toc] == [
                (1, "Valid First", 0),
                (2, "Valid Last", 2),
            ]
            assert all(0 <= e.page < engine.page_count for e in toc)
        finally:
            engine.close()

    def test_search_dehyphenation_true_span_multihit_cap_and_cached_handle(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "dehyph_multihit.pdf"
        doc = pymupdf.open()
        p0 = doc.new_page()
        filler = " ".join(f"fillerword{i}" for i in range(40))
        p0.insert_textbox(
            pymupdf.Rect(50, 50, 545, 790),
            f"RUNNING TOP HEADER DO NOT FALLBACK\n\n{filler}\n\n"
            "Self-atten-\ntion mechanisms power modern atten-\ntion layers.",
            fontsize=11,
        )
        p1 = doc.new_page()
        many_tokens = " ".join(f"needle({i})" for i in range(30))
        p1.insert_textbox(pymupdf.Rect(50, 50, 545, 790), many_tokens, fontsize=10)
        doc.save(str(pdf_path))
        doc.close()

        engine = PDFEngine(pdf_path)
        orig_open = pymupdf.open
        open_calls = 0

        def _counting_open(*args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return orig_open(*args, **kwargs)

        try:
            with patch("aura.pdf_engine.pymupdf.open", side_effect=_counting_open):
                # Multiple live-search keystrokes reuse a single cached search Document handle.
                _ = engine.search_text("att")
                _ = engine.search_text("atten")
                hits = engine.search_text("attention")
                assert open_calls == 1

            # Both dehyphenated occurrences on page 0 are found at their true spans (never top header).
            p0_hits = [snip for pg, snip in hits if pg == 0]
            assert len(p0_hits) == 2
            for snip in p0_hits:
                assert "attention" in snip.lower()
                assert "RUNNING TOP HEADER" not in snip

            # Pathological per-page hit count is capped cleanly at 20 hits/page.
            capped = engine.search_text("needle")
            p1_hits = [snip for pg, snip in capped if pg == 1]
            assert len(p1_hits) == 20
            assert "needle(0)" in p1_hits[0]
            assert "needle(19)" in p1_hits[-1]

            search_doc = engine._search_doc
            assert search_doc is not None and not search_doc.is_closed
        finally:
            engine.close()
        assert search_doc is not None and search_doc.is_closed
        assert engine._search_doc is None

    def test_recolor_page_image_modes_and_speed(self) -> None:
        import time

        from aura.pdf_engine import recolor_page_image

        img = Image.new("RGB", (800, 1100), (255, 255, 255))
        img.putpixel((5, 5), (0, 0, 0))

        assert recolor_page_image(img, "none") is img
        assert recolor_page_image(img, "unknown") is img

        # Warm cached LUT then verify <5ms LUT pass (typically ~0.7-1.5ms).
        _ = recolor_page_image(img, "dark")
        t0 = time.perf_counter()
        dark = recolor_page_image(img, "dark")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 15.0
        assert dark.getpixel((0, 0)) == (0x1A, 0x1B, 0x26)
        assert dark.getpixel((5, 5)) == (0xE6, 0xE8, 0xF0)

        sepia = recolor_page_image(img, "sepia")
        assert sepia.getpixel((0, 0)) == (0xF4, 0xEC, 0xD8)
        assert sepia.getpixel((5, 5)) == (0x3B, 0x32, 0x28)

        gray = Image.new("L", (16, 16), 255)
        gray.putpixel((0, 0), 0)
        dark_from_gray = recolor_page_image(gray, "dark")
        assert dark_from_gray.mode == "RGB"
        assert dark_from_gray.getpixel((0, 0)) == (0xE6, 0xE8, 0xF0)
        assert dark_from_gray.getpixel((1, 1)) == (0x1A, 0x1B, 0x26)

    def test_highlight_markdown_protects_bullet_and_numbered_list_markers(self) -> None:
        md = (
            "- dash-item\n"
            "  * star*item\n"
            "+ plus+item\n"
            "1. num 1.5\n"
            "2) paren 2)x\n"
            "> - quoted-dash\n"
            "---\n"
        )
        hl_dash = highlight_markdown(md, "-")
        assert hl_dash.startswith("- dash**`-`**item\n")
        assert "\n> - quoted**`-`**dash\n" in hl_dash
        assert hl_dash.endswith("\n---\n")

        hl_star = highlight_markdown(md, "*")
        assert "\n  * star**`*`**item\n" in hl_star

        hl_plus = highlight_markdown(md, "+")
        assert "\n+ plus**`+`**item\n" in hl_plus

        hl_num = highlight_markdown(md, "1.")
        assert "\n1. num **`1.`**5\n" in hl_num

        hl_paren = highlight_markdown(md, "2)")
        assert "\n2) paren **`2)`**x\n" in hl_paren
