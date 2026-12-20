"""Tests for GPU-native TGP zoom scaling, batched uploads, weak PNG caching, and scrollbar reservation."""

from __future__ import annotations

import asyncio
import gc
import os
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image as PILImage
from rich.console import Console
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.scrollbar import ScrollTo

import aura.widgets.pdf_viewer as pdf_viewer_mod
import aura.widgets.tgp_image as tgp_image_mod
from aura.app import AuraApp, _CleanScrollBarRender
from aura.config import AppConfig
from aura.pdf_engine import PDFEngine
from aura.widgets.pdf_viewer import (
    PDFViewer,
    ViewMode,
    ZoomMode,
    _ReaderScrollContainer,
)
from aura.widgets.tgp_image import (
    FastTGPRenderable,
    detect_terminal_graphics_from_env,
    drain_tgp_sequences,
    encode_pil_png_base64,
    ensure_terminal_probed,
    is_tgp_image_class,
    is_tgp_sync_mode,
    make_optimized_image_class,
    set_tgp_sync_mode,
)

ensure_terminal_probed()

from textual_image.renderable.tgp import Image as TGPRenderable  # noqa: E402
from textual_image.widget import HalfcellImage, TGPImage, UnicodeImage  # noqa: E402
from textual_image.widget._base import Image as BaseImageWidget  # noqa: E402


def _parse_tgp_cmd(sequence: str) -> tuple[dict[str, str], str]:
    start = sequence.index("\x1b_G") + 3
    end = sequence.rindex("\x1b\\")
    body = sequence[start:end]
    header, _, payload = body.partition(";")
    params: dict[str, str] = {}
    for item in header.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            params[k] = v
    return params, payload


def _noisy_rgb_image(width: int = 240, height: int = 340) -> PILImage.Image:
    raw = os.urandom(width * height * 3)
    return PILImage.frombytes("RGB", (width, height), raw)


def _create_portrait_pdf(path: Path, pages: int = 2) -> Path:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), f"Portrait page {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


class TestFastTGPImage:
    def test_single_batched_upload_preencoded_cache_and_zero_reupload_zoom(self) -> None:
        FastTGP = make_optimized_image_class(TGPImage)
        assert FastTGP.is_fast_tgp is True  # type: ignore[attr-defined]
        assert is_tgp_image_class(FastTGP) is True

        batches: list[list[str]] = []

        def _capture(sequences: list[str], *, immediate: bool = False) -> None:
            batches.append(list(sequences))

        class _TGPApp(App):
            CSS = "#s { width: 1fr; height: 1fr; align-horizontal: center; }"

            def compose(self) -> ComposeResult:
                with ScrollableContainer(id="s"):
                    yield FastTGP(id="img")

        async def _run() -> None:
            pil1 = _noisy_rgb_image(240, 340)
            pil2 = _noisy_rgb_image(240, 340)
            # Pre-encode in advance (simulating background worker thread)
            preencoded = encode_pil_png_base64(pil1)
            assert len(preencoded) > 4096

            orig_save = PILImage.Image.save
            with (
                patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_capture),
                patch.object(
                    PILImage.Image, "save", autospec=True, side_effect=orig_save
                ) as spy_save,
            ):
                app = _TGPApp()
                async with app.run_test(size=(120, 30)) as pilot:
                    img = app.query_one("#img", FastTGP)
                    img.styles.width = "auto"
                    img.styles.height = "100%"
                    img.image = pil1
                    await pilot.pause()

                    # 1. Pre-encoded cache hit: 0 PIL saves on UI thread, 1 single batched write
                    assert spy_save.call_count == 0
                    assert len(batches) == 1
                    first_cmds = [_parse_tgp_cmd(s) for s in batches[0]]
                    assert len(first_cmds) >= 3  # >=2 chunks + initial placement
                    assert first_cmds[0][0]["a"] == "t"
                    assert first_cmds[0][0]["m"] == "1"
                    assert first_cmds[-2][0]["m"] == "0"
                    assert first_cmds[-1][0]["a"] == "p"
                    assert first_cmds[-1][0]["U"] == "1"
                    img_id = first_cmds[0][0]["i"]

                    # 2. Same-size repaint emits 0 TGP writes and reuses cached segments
                    batches.clear()
                    img.refresh()
                    await pilot.pause()
                    assert batches == []

                    # Assigning the identical PIL object preserves the uploaded GPU texture
                    img.image = pil1
                    await pilot.pause()
                    assert batches == []

                    # 3. Repeated zooms across 4 sizes emit 0 a=t uploads, 0 d=I deletes, 0 PIL saves
                    for target_w in (50, 64, 80, 96):
                        batches.clear()
                        img.styles.width = target_w
                        img.styles.height = "auto"
                        await pilot.pause()
                        assert spy_save.call_count == 0
                        assert len(batches) == 1
                        cmds = [_parse_tgp_cmd(s) for s in batches[0]]
                        assert len(cmds) == 2
                        del_p, _ = cmds[0]
                        place_p, _ = cmds[1]
                        assert del_p == {"a": "d", "d": "i", "i": img_id, "q": "2"}
                        assert place_p["a"] == "p"
                        assert place_p["i"] == img_id
                        assert place_p["U"] == "1"
                        assert int(place_p["c"]) == target_w

                    # 4. Page switch uploads pil2 + places + deletes old GPU data (d=I) in ONE atomic batch
                    batches.clear()
                    img.image = pil2
                    await pilot.pause()
                    assert spy_save.call_count == 1
                    assert len(batches) == 1
                    swap_cmds = [_parse_tgp_cmd(s) for s in batches[0]]
                    assert swap_cmds[0][0]["a"] == "t"
                    new_id = swap_cmds[0][0]["i"]
                    assert new_id != img_id
                    place_idx = next(idx for idx, (p, _) in enumerate(swap_cmds) if p.get("a") == "p")
                    assert swap_cmds[place_idx][0]["i"] == new_id
                    assert swap_cmds[-1][0] == {"a": "d", "d": "I", "i": img_id, "q": "2"}
                    assert place_idx < len(swap_cmds) - 1

                    # 5. Unmount frees active GPU texture cleanly
                    batches.clear()

                assert len(batches) == 1
                unmount_p, _ = _parse_tgp_cmd(batches[0][0])
                assert unmount_p == {"a": "d", "d": "I", "i": new_id, "q": "2"}

        asyncio.run(_run())

    def test_rapid_double_image_replacement_deletes_old_id_once_with_zero_leaks(self) -> None:
        FastTGP = make_optimized_image_class(TGPImage)
        batches: list[list[str]] = []

        def _capture(sequences: list[str], *, immediate: bool = False) -> None:
            batches.append(list(sequences))

        class _TGPApp(App):
            CSS = "#s { width: 1fr; height: 1fr; }"

            def compose(self) -> ComposeResult:
                with ScrollableContainer(id="s"):
                    yield FastTGP(id="img")

        async def _run() -> None:
            pil1 = _noisy_rgb_image(120, 170)
            pil2 = _noisy_rgb_image(120, 170)
            pil3 = _noisy_rgb_image(120, 170)

            with patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_capture):
                app = _TGPApp()
                async with app.run_test(size=(100, 30)) as pilot:
                    img = app.query_one("#img", FastTGP)
                    img.styles.width = "auto"
                    img.styles.height = "100%"
                    img.image = pil1
                    await pilot.pause()
                    id1 = _parse_tgp_cmd(batches[0][0])[0]["i"]

                    # Double swap before paint only uploads pil3 and deletes id1 once in same batch
                    batches.clear()
                    img.image = pil2
                    img.image = pil3
                    await pilot.pause()
                    assert len(batches) == 1
                    cmds = [_parse_tgp_cmd(s) for s in batches[0]]
                    assert cmds[0][0]["a"] == "t"
                    id3 = cmds[0][0]["i"]
                    assert id3 != id1
                    del_cmds = [p for p, _ in cmds if p.get("a") == "d" and p.get("d") == "I"]
                    assert del_cmds == [{"a": "d", "d": "I", "i": id1, "q": "2"}]
                    batches.clear()

                assert len(batches) == 1
                assert _parse_tgp_cmd(batches[0][0])[0] == {"a": "d", "d": "I", "i": id3, "q": "2"}

        asyncio.run(_run())

    def test_weak_png_cache_hits_and_evicts_on_gc(self) -> None:
        pil = PILImage.new("CMYK", (40, 40), (10, 20, 30, 40))
        img_id = id(pil)

        orig_save = PILImage.Image.save
        with patch.object(PILImage.Image, "save", autospec=True, side_effect=orig_save) as spy_save:
            first = encode_pil_png_base64(pil)
            second = encode_pil_png_base64(pil)
            assert first == second
            assert spy_save.call_count == 1

        assert img_id in tgp_image_mod._PNG_B64_CACHE
        del pil
        gc.collect()
        assert img_id not in tgp_image_mod._PNG_B64_CACHE

    def test_is_tgp_image_class_and_factory_detection(self) -> None:
        class _AutoLikeTGP(BaseImageWidget, Renderable=TGPRenderable):
            pass

        assert is_tgp_image_class(TGPImage) is True
        assert is_tgp_image_class(_AutoLikeTGP) is True
        assert is_tgp_image_class(HalfcellImage) is False
        assert is_tgp_image_class(UnicodeImage) is False

        fast_auto = make_optimized_image_class(_AutoLikeTGP)
        assert fast_auto._Renderable is FastTGPRenderable
        assert fast_auto.is_fast_tgp is True  # type: ignore[attr-defined]
        assert is_tgp_image_class(fast_auto) is True

        stable_half = make_optimized_image_class(HalfcellImage)
        assert stable_half.is_fast_tgp is False  # type: ignore[attr-defined]
        assert is_tgp_image_class(stable_half) is False

    def test_pdf_viewer_fit_width_scrollbar_reservation_and_tgp_debounce(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_portrait_pdf(tmp_path / "portrait_tgp.pdf", pages=2)
        FastTGP = make_optimized_image_class(TGPImage)
        NonTGP = make_optimized_image_class(HalfcellImage)

        class _SingleViewerApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

        batches: list[list[str]] = []

        def _capture(sequences: list[str], *, immediate: bool = False) -> None:
            batches.append(list(sequences))

        async def _run() -> None:
            with patch.object(pdf_viewer_mod, "TIImage", NonTGP):
                assert PDFViewer()._zoom_debounce_seconds() == pytest.approx(0.08)

            with (
                patch.object(pdf_viewer_mod, "TIImage", FastTGP),
                patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_capture),
            ):
                app = _SingleViewerApp()
                async with app.run_test(size=(120, 30)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    assert viewer._zoom_debounce_seconds() == pytest.approx(0.016)
                    engine = PDFEngine(pdf_file)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()

                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            assert len(batches) == 1

                            async def _wait_zoom_flush(timeout: float = 2.0) -> None:
                                deadline = asyncio.get_running_loop().time() + timeout
                                while (
                                    viewer._zoom_timer is not None
                                    and asyncio.get_running_loop().time() < deadline
                                ):
                                    await pilot.pause(0.01)
                                await pilot.pause()

                            # FIT-P -> FIT-W settles in 1 placement update with scrollbar reserved (119 cols, max_scroll_x == 0)
                            batches.clear()
                            viewer.toggle_fit_mode()
                            await _wait_zoom_flush()
                            scroll = viewer.query_one("#pdf-scroll")
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            assert scroll.max_scroll_x == 0
                            assert len(batches) == 1
                            cmds = [_parse_tgp_cmd(s) for s in batches[0]]
                            assert [p["a"] for p, _ in cmds] == ["d", "p"]
                            assert cmds[0][0]["d"] == "i"
                            assert int(cmds[1][0]["c"]) == 119

                            # Multi-step zoom back down sends 0 a=t re-uploads and 0 d=I deletes
                            batches.clear()
                            for _ in range(4):
                                viewer.zoom_out()
                                await _wait_zoom_flush()
                            all_cmds = [_parse_tgp_cmd(s) for batch in batches for s in batch]
                            assert all_cmds
                            assert all(p.get("a") != "t" for p, _ in all_cmds)
                            assert all(p.get("d") != "I" for p, _ in all_cmds)
                    finally:
                        engine.close()

        asyncio.run(_run())

    def test_tgp_sync_mode_flushes_inside_app_begin_end_update(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))

        class _FakeDriver:
            is_headless = False
            is_inline = False

            def __init__(self) -> None:
                self.written: list[str] = []
                self.flushes = 0

            def write(self, data: str) -> None:
                self.written.append(data)

            def flush(self) -> None:
                self.flushes += 1

        driver = _FakeDriver()
        app = AuraApp(config=AppConfig())
        app._driver = driver  # type: ignore[assignment]
        app._sync_available = True
        pil = _noisy_rgb_image(120, 170)
        renderable = FastTGPRenderable(pil, width=42, height=30)
        console = Console(width=120, height=30, force_terminal=True)

        try:
            set_tgp_sync_mode(True)
            assert is_tgp_sync_mode() is True
            with patch.object(sys.__stdout__, "write") as spy_stdout:
                list(console.render(renderable, console.options))
                assert spy_stdout.call_count == 0

                app._begin_update()
                driver.write("initial_frame")
                app._end_update()
                assert driver.written[0] == "\x1b[?2026h"
                assert "a=t," in driver.written[1]
                assert "a=p," in driver.written[1]
                assert driver.written[2] == "initial_frame"
                assert driver.written[3] == "\x1b[?2026l"

                # Zoom queues a=d,d=i + a=p without touching sys.__stdout__, then flushes inside SYNC frame
                driver.written.clear()
                renderable.set_size(80, 56)
                list(console.render(renderable, console.options))
                assert spy_stdout.call_count == 0

                app._begin_update()
                driver.write("terminal_sequence")
                app._end_update()
                assert len(driver.written) == 4
                assert driver.written[0] == "\x1b[?2026h"
                assert "a=d,d=i," in driver.written[1]
                assert "a=p," in driver.written[1]
                assert "U=1" in driver.written[1]
                assert driver.written[2] == "terminal_sequence"
                assert driver.written[3] == "\x1b[?2026l"

                # Cleanup queued before unmount drains cleanly via driver on app.on_unmount()
                driver.written.clear()
                renderable.cleanup()
                assert len(driver.written) == 0
                app.on_unmount()
                assert is_tgp_sync_mode() is False
                assert driver.flushes == 1
                assert any("a=d,d=I," in chunk for chunk in driver.written)
        finally:
            set_tgp_sync_mode(False)
            drain_tgp_sequences()
            app._rag_service.close()
            app._db.close()

    def test_pdf_viewer_zoom_has_no_stale_frames_and_uses_stable_gutter(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_portrait_pdf(tmp_path / "no_jitter.pdf", pages=1)
        FastTGP = make_optimized_image_class(TGPImage)
        frames: list[tuple[str, int, int, int, bool]] = []

        class _FrameSpyApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

            def _display(self, screen, renderable) -> None:
                try:
                    img = self.query_one("#pdf-image")
                    scroll = self.query_one("#pdf-scroll")
                    if img.display:
                        frames.append(
                            (
                                type(renderable).__name__,
                                img.region.x,
                                img.region.width,
                                img.region.height,
                                scroll.show_vertical_scrollbar,
                            )
                        )
                except Exception:
                    pass
                super()._display(screen, renderable)

        async def _run() -> None:
            with (
                patch.object(pdf_viewer_mod, "TIImage", FastTGP),
                patch.object(tgp_image_mod, "_write_tgp_sequences"),
            ):
                app = _FrameSpyApp()
                async with app.run_test(size=(120, 30)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    engine = PDFEngine(pdf_file)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()
                            scroll = viewer.query_one("#pdf-scroll")
                            assert scroll.styles.scrollbar_gutter == "auto"

                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            assert scroll.styles.scrollbar_gutter == "stable"
                            img = viewer.query_one("#pdf-image")

                            async def _verify_step(action) -> None:
                                prev_state = (img.region.x, img.region.width, img.region.height)
                                frames.clear()
                                action()
                                deadline = asyncio.get_running_loop().time() + 2.0
                                while (
                                    viewer._zoom_timer is not None
                                    and asyncio.get_running_loop().time() < deadline
                                ):
                                    await pilot.pause(0.01)
                                await pilot.pause()
                                target_state = (img.region.x, img.region.width, img.region.height)
                                assert target_state != prev_state
                                changed = [
                                    (x, w, h) for _, x, w, h, _ in frames if (x, w, h) != prev_state
                                ]
                                # Every frame showing the zoom update must already match the settled (x, w, h)
                                assert all(state == target_state for state in changed)

                            # FIT-P -> 55% -> 65% -> FIT-P -> FIT-W -> FIT-H -> FIT-P
                            def _set_custom(scale: float) -> None:
                                viewer._zoom_mode = ZoomMode.CUSTOM
                                viewer._zoom_scale = scale
                                viewer._apply_zoom_change(immediate=True)

                            await _verify_step(lambda: _set_custom(0.55))
                            await _verify_step(lambda: _set_custom(0.65))
                            await _verify_step(viewer.toggle_fit_mode)
                            assert viewer._zoom_mode == ZoomMode.FIT_PAGE
                            await _verify_step(viewer.toggle_fit_mode)
                            assert viewer._zoom_mode == ZoomMode.FIT_WIDTH
                            await _verify_step(viewer.toggle_fit_mode)
                            assert viewer._zoom_mode == ZoomMode.FIT_HEIGHT
                            viewer.toggle_fit_mode()
                            deadline = asyncio.get_running_loop().time() + 2.0
                            while (
                                viewer._zoom_timer is not None
                                and asyncio.get_running_loop().time() < deadline
                            ):
                                await pilot.pause(0.01)
                            await pilot.pause()
                            assert viewer._zoom_mode == ZoomMode.FIT_PAGE

                            # Switching back to TEXT restores automatic scrollbar gutter
                            viewer.view_mode = ViewMode.TEXT
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            assert scroll.styles.scrollbar_gutter == "auto"
                    finally:
                        engine.close()

        asyncio.run(_run())

    def test_clean_scrollbar_single_column_no_ambiguous_glyphs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))

        for vertical in (True, False):
            rendered = _CleanScrollBarRender.render_bar(
                size=25,
                virtual_size=120,
                window_size=25,
                position=17.3,
                thickness=1,
                vertical=vertical,
            )
            texts = [seg.text for seg in rendered.segments if seg.text != "\n"]
            assert texts
            assert all(
                unicodedata.east_asian_width(ch) in ("N", "Na") for text in texts for ch in text
            )
            if vertical:
                assert any("▐" in seg.text for seg in rendered.segments)
            else:
                assert any(seg.style and seg.style.reverse for seg in rendered.segments)

        # Fractional positions keep constant integer thumb height and monotonic start row
        thumb_counts: list[int] = []
        thumb_starts: list[int] = []
        max_pos = 120.0 - 25.0
        for step in range(20):
            pos = max_pos * (step / 19.0)
            rendered = _CleanScrollBarRender.render_bar(
                size=25,
                virtual_size=120,
                window_size=25,
                position=pos,
                thickness=1,
                vertical=True,
            )
            rows = [seg.text for seg in rendered.segments if seg.text != "\n"]
            thumb_indices = [idx for idx, text in enumerate(rows) if "▐" in text]
            assert thumb_indices
            thumb_counts.append(len(thumb_indices))
            thumb_starts.append(thumb_indices[0])
        assert len(set(thumb_counts)) == 1
        assert thumb_starts == sorted(thumb_starts)

        pdf_file = _create_portrait_pdf(tmp_path / "scrollbar.pdf", pages=1)

        async def _run() -> None:
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=1),
            ):
                app = AuraApp(file_path=pdf_file, config=AppConfig())
                async with app.run_test(size=(120, 25)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert app.screen.styles.overflow_y == "hidden"
                    assert app.screen.styles.overflow_x == "hidden"
                    scroll = app.query_one("#pdf-scroll")
                    assert isinstance(scroll, _ReaderScrollContainer)
                    assert scroll.styles.scrollbar_size_vertical == 1
                    assert scroll.styles.scrollbar_size_horizontal == 1

                    md = app.query_one("#pdf-content")
                    long_md = "\n\n".join(
                        f"Paragraph {i} overflowing vertically." for i in range(40)
                    )
                    await md.update(long_md)
                    await pilot.pause()
                    assert scroll.show_vertical_scrollbar is True
                    assert scroll.vertical_scrollbar.region.width == 1
                    assert app.screen.show_vertical_scrollbar is False

                    # ScrollTo tracks instantaneously without 0.1s easing animation fighting
                    with patch.object(scroll, "scroll_to", wraps=scroll.scroll_to) as spy_scroll_to:
                        scroll.post_message(ScrollTo(y=12, animate=True))
                        await pilot.pause()
                        assert scroll.scroll_y == pytest.approx(12.0)
                        assert spy_scroll_to.call_count == 1
                        _, kwargs = spy_scroll_to.call_args
                        assert kwargs.get("animate") is False
                        assert kwargs.get("immediate") is True

        asyncio.run(_run())


class TestTGPResourceSafety:
    def test_png_cache_finalizer_reentry_does_not_deadlock(self) -> None:
        import threading

        done = threading.Event()

        def _worker() -> None:
            img = PILImage.new("RGB", (16, 16), (1, 2, 3))
            encode_pil_png_base64(img)
            img_id = id(img)
            # A GC pass triggered while this thread holds the cache lock runs
            # the weakref.finalize eviction callback, which re-acquires it.
            with tgp_image_mod._PNG_B64_LOCK:
                del img
                gc.collect()
            assert img_id not in tgp_image_mod._PNG_B64_CACHE
            done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=5)
        assert done.is_set(), "PNG cache finalizer deadlocked on non-reentrant lock"

    def test_terminal_image_ids_wrap_into_32bit_range(self) -> None:
        import itertools

        import textual_image.renderable.tgp as tgp_mod

        with patch.object(tgp_mod.Image, "_image_id_counter", itertools.count(2**32 - 1)):
            ids = [tgp_image_mod._next_terminal_image_id() for _ in range(3)]
        assert ids == [2**32 - 1, 1, 2]
        assert all(1 <= i <= 0xFFFFFFFF for i in ids)

    def test_r8_png_cache_uses_single_weakref_without_finalize_registry(self) -> None:
        import weakref

        assert isinstance(tgp_image_mod._PNG_SUPPORTED_MODES, frozenset)
        registry_before = len(weakref.finalize._registry)
        img = PILImage.new("RGB", (32, 32), (10, 20, 30))
        img_id = id(img)

        encoded = encode_pil_png_base64(img)
        assert encoded
        assert img_id in tgp_image_mod._PNG_B64_CACHE
        assert len(weakref.finalize._registry) == registry_before

        del img
        gc.collect()
        assert img_id not in tgp_image_mod._PNG_B64_CACHE

    def test_r7_stable_image_reuses_and_releases_without_custom_setter(self) -> None:
        import weakref

        StableHalf = make_optimized_image_class(HalfcellImage)

        class _StableApp(App):
            def compose(self) -> ComposeResult:
                yield StableHalf(id="img")

        async def _run() -> None:
            pil1 = PILImage.new("RGB", (80, 100), (10, 20, 30))
            pil2 = PILImage.new("RGB", (80, 100), (40, 50, 60))
            pil2_ref = weakref.ref(pil2)

            app = _StableApp()
            async with app.run_test(size=(60, 20)) as pilot:
                widget = app.query_one("#img", StableHalf)
                widget.styles.width = 20
                widget.styles.height = 10
                widget.image = pil1
                await pilot.pause()
                r1 = widget.render()
                assert r1 is not None
                # Same size & image reuses cached renderable
                assert widget.render() is r1

                # Size change rebuilds renderable
                widget.styles.width = 30
                await pilot.pause()
                r2 = widget.render()
                assert r2 is not r1

                # Image swap invalidates via BaseImageWidget.image.setter
                widget.image = pil2
                await pilot.pause()
                r3 = widget.render()
                assert r3 is not r2

                # Clearing image releases references cleanly
                widget.image = None
                assert widget.render() == ""
                del r3, pil2
                gc.collect()
                assert pil2_ref() is None

        asyncio.run(_run())

    def test_r7_fast_tgp_render_delegates_oserror_to_on_error(self) -> None:
        from textual.widgets import Static

        FastTGP = make_optimized_image_class(TGPImage)
        seen_errors: list[Exception] = []

        def _on_error(exc: Exception) -> Static:
            seen_errors.append(exc)
            return Static("error")

        class _ErrApp(App):
            def compose(self) -> ComposeResult:
                yield FastTGP(id="img", on_error=_on_error)

        async def _run() -> None:
            app = _ErrApp()
            async with app.run_test(size=(60, 20)):
                widget = app.query_one("#img", FastTGP)
                widget._image = PILImage.new("RGB", (20, 20), (1, 2, 3))
                with patch.object(FastTGP, "_Renderable", side_effect=OSError("boom")):
                    assert widget.render() == ""
                assert len(seen_errors) == 1
                assert str(seen_errors[0]) == "boom"

        asyncio.run(_run())

    def test_m4_retired_ids_survive_write_error_and_flush_on_hide_zero_and_unmount(self) -> None:
        FastTGP = make_optimized_image_class(TGPImage)
        batches: list[tuple[list[str], bool]] = []
        fail_next = False

        def _write(sequences: list[str], *, immediate: bool = False) -> None:
            if fail_next:
                raise OSError("transient stdout error")
            batches.append((list(sequences), immediate))

        class _HideableApp(App):
            def compose(self) -> ComposeResult:
                yield FastTGP(id="img")

        async def _run() -> None:
            nonlocal fail_next
            pil1 = _noisy_rgb_image(80, 100)
            pil2 = _noisy_rgb_image(80, 100)
            pil3 = _noisy_rgb_image(80, 100)
            pil4 = _noisy_rgb_image(80, 100)

            with patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_write):
                app = _HideableApp()
                async with app.run_test(size=(80, 24)) as pilot:
                    widget = app.query_one("#img", FastTGP)
                    widget.styles.width = 40
                    widget.styles.height = 20
                    widget.image = pil1
                    await pilot.pause()
                    id1 = _parse_tgp_cmd(batches[0][0][0])[0]["i"]

                    # 1. Failed upload write keeps retired id1 pending until next flush/upload.
                    batches.clear()
                    fail_next = True
                    widget.image = pil2
                    renderable2 = widget.render()
                    console = Console(width=40, height=20, force_terminal=True)
                    with pytest.raises(OSError, match="transient stdout error"):
                        list(console.render(renderable2, console.options))
                    assert int(id1) in widget._retired_ids()

                    fail_next = False
                    list(console.render(renderable2, console.options))
                    cmds = [_parse_tgp_cmd(s)[0] for batch, _ in batches for s in batch]
                    assert {"a": "d", "d": "I", "i": id1, "q": "2"} in cmds
                    assert widget._retired_ids() == []
                    id2 = next(p["i"] for p in cmds if p.get("a") == "t")

                    # 2. Hiding the widget flushes newly retired IDs immediately without waiting for repaint.
                    batches.clear()
                    widget._renderable.terminal_image_id = int(id2)
                    widget.image = pil3
                    assert int(id2) in widget._retired_ids()
                    widget.display = False
                    await pilot.pause()
                    hide_cmds = [_parse_tgp_cmd(s)[0] for batch, _ in batches for s in batch]
                    assert hide_cmds == [{"a": "d", "d": "I", "i": id2, "q": "2"}]
                    assert widget._retired_ids() == []

                    # 3. Zero-width console render flushes retired IDs before early return.
                    widget.display = True
                    await pilot.pause()
                    id3 = _parse_tgp_cmd(batches[-1][0][0])[0]["i"]
                    batches.clear()
                    widget.image = pil4
                    renderable4 = widget.render()
                    renderable4.set_size(0, 10)
                    list(console.render(renderable4, console.options))
                    zero_cmds = [_parse_tgp_cmd(s)[0] for batch, _ in batches for s in batch]
                    assert zero_cmds == [{"a": "d", "d": "I", "i": id3, "q": "2"}]
                    assert widget._retired_ids() == []

                    # 4. Unmount flushes with immediate=True when sync mode is off (e.g. after App shutdown).
                    widget.flush_retired()
                    widget.image = pil1
                    await pilot.pause()
                    id4 = _parse_tgp_cmd(batches[-1][0][0])[0]["i"]
                    batches.clear()
                    widget._retired_ids().append(int(id4) + 77)
                    set_tgp_sync_mode(False)

                assert batches
                unmount_cmds = [_parse_tgp_cmd(s)[0] for batch, imm in batches for s in batch if imm]
                assert {"a": "d", "d": "I", "i": str(int(id4) + 77), "q": "2"} in unmount_cmds
                assert drain_tgp_sequences() == ""

        asyncio.run(_run())


class TestOptimizedProtocolSinglePageScroll:
    def test_sixel_scroll_caches_scaled_image_and_clips_to_viewport(self) -> None:
        from textual.geometry import Region
        from textual_image.widget.sixel import Image as SixelWidget

        from aura.widgets.tgp_image import is_sixel_image_class

        assert is_sixel_image_class(SixelWidget) is True
        assert is_sixel_image_class(TGPImage) is False
        assert is_sixel_image_class(HalfcellImage) is False

        OptSixel = make_optimized_image_class(SixelWidget)
        assert OptSixel.is_fast_tgp is False  # type: ignore[attr-defined]
        assert OptSixel.is_optimized_sixel is True  # type: ignore[attr-defined]

        class _SixelScrollApp(App):
            CSS = "#s { width: 1fr; height: 1fr; scrollbar-gutter: stable; scrollbar-size: 1 1; }"

            def compose(self) -> ComposeResult:
                with _ReaderScrollContainer(id="s"):
                    yield OptSixel(id="img")

        async def _run() -> None:
            pil1 = PILImage.new("RGB", (600, 850), (120, 90, 210))
            pil2 = PILImage.new("RGB", (600, 850), (40, 160, 90))
            orig_resize = PILImage.Image.resize

            with patch.object(
                PILImage.Image, "resize", autospec=True, side_effect=orig_resize
            ) as spy_resize:
                app = _SixelScrollApp()
                async with app.run_test(size=(100, 30)) as pilot:
                    scroll = app.query_one("#s", _ReaderScrollContainer)
                    img = app.query_one("#img", OptSixel)
                    img.styles.width = 140
                    img.styles.height = 80
                    img.image = pil1
                    await pilot.pause()

                    assert scroll.max_scroll_y > 0
                    assert scroll.max_scroll_x > 0
                    impl = img.children[0]
                    assert impl.render_lines(Region(0, 0, 0, 10)) == []  # type: ignore[attr-defined]
                    assert impl.render_lines(Region(0, 0, 10, 0)) == []  # type: ignore[attr-defined]

                    # Scrolling vertically and horizontally reuses cached scaled PIL image (0 resizes)
                    spy_resize.reset_mock()
                    for dy, dx in ((6, 0), (12, 0), (0, 8), (-6, 8), (15, -16)):
                        scroll.scroll_relative(y=dy, x=dx, animate=False, immediate=True)
                        await pilot.pause()
                    assert scroll.scroll_y > 0
                    assert spy_resize.call_count == 0

                    # Mouse hover / 1-row Screen.get_style_at probes must not encode Sixels or thrash cache
                    scroll.scroll_to(x=10, y=15, animate=False, immediate=True)
                    await pilot.pause()
                    with patch.object(
                        impl,
                        "_image_to_sixels",
                        wraps=impl._image_to_sixels,  # type: ignore[attr-defined]
                    ) as spy_sixel_enc:
                        await pilot.hover("#s", offset=(20, 10))
                        img.refresh()
                        await pilot.pause()
                        assert spy_sixel_enc.call_count == 0

                    # Horizontal trackpad swipe, scrollbar track click, and page_left/right are non-animated
                    from textual.events import MouseScrollLeft, MouseScrollRight
                    from textual.scrollbar import ScrollLeft, ScrollRight

                    x0 = scroll.scroll_x
                    scroll.post_message(
                        MouseScrollRight(
                            widget=scroll,
                            x=10,
                            y=10,
                            delta_x=1,
                            delta_y=0,
                            button=0,
                            shift=False,
                            meta=False,
                            ctrl=False,
                            screen_x=10,
                            screen_y=10,
                        )
                    )
                    await pilot.pause()
                    assert scroll.scroll_x > x0
                    assert not app.animator.is_being_animated(scroll, "scroll_x")

                    x1 = scroll.scroll_x
                    scroll.post_message(
                        MouseScrollLeft(
                            widget=scroll,
                            x=10,
                            y=10,
                            delta_x=-1,
                            delta_y=0,
                            button=0,
                            shift=False,
                            meta=False,
                            ctrl=False,
                            screen_x=10,
                            screen_y=10,
                        )
                    )
                    await pilot.pause()
                    assert scroll.scroll_x < x1
                    assert not app.animator.is_being_animated(scroll, "scroll_x")

                    scroll.action_page_right()
                    assert scroll.scroll_x == scroll.max_scroll_x
                    scroll.action_page_left()
                    assert scroll.scroll_x == 0
                    scroll.post_message(ScrollRight())
                    await pilot.pause()
                    assert scroll.scroll_x == scroll.max_scroll_x
                    scroll.post_message(ScrollLeft())
                    await pilot.pause()
                    assert scroll.scroll_x == 0

                    # Swapping page image updates mounted impl child in-place without recompose teardown
                    img.image = pil2
                    await pilot.pause()
                    assert img.children[0] is impl
                    assert impl.image is pil2  # type: ignore[attr-defined]
                    assert spy_resize.call_count == 1

        asyncio.run(_run())

    def test_tgp_single_page_scroll_and_pan_emit_zero_escape_writes(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "tgp_scroll.pdf"
        doc = pymupdf.open()
        p0 = doc.new_page(width=600, height=850)
        p0.insert_text((72, 72), "Portrait page 1")
        p1 = doc.new_page(width=1400, height=360)
        p1.insert_text((72, 72), "Wide panorama page 2")
        doc.save(str(pdf_file))
        doc.close()

        FastTGP = make_optimized_image_class(TGPImage)
        batches: list[list[str]] = []

        def _capture(sequences: list[str], *, immediate: bool = False) -> None:
            batches.append(list(sequences))

        class _SingleViewerApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

        async def _run() -> None:
            with (
                patch.object(pdf_viewer_mod, "TIImage", FastTGP),
                patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_capture),
                patch.object(PDFViewer, "_cell_aspect_ratio", return_value=2.0),
            ):
                app = _SingleViewerApp()
                async with app.run_test(size=(100, 28)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    engine = PDFEngine(pdf_file)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()
                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                            # FIT-W on portrait overflows vertically (never horizontally) -> 0 uploads on scroll
                            viewer._zoom_mode = ZoomMode.FIT_WIDTH
                            viewer._apply_zoom_change(immediate=True)
                            await pilot.pause()

                            scroll = viewer.query_one("#pdf-scroll")
                            assert scroll.max_scroll_y > 0
                            assert scroll.max_scroll_x == 0

                            batches.clear()
                            viewer.scroll_lines(3)
                            viewer.scroll_half_page(1)
                            viewer.scroll_lines(-3)
                            await pilot.pause()
                            assert scroll.scroll_y > 0
                            assert batches == []

                            # FIT-H on panorama in continuous mode overflows 2D -> scroll + pan emit 0 TGP writes
                            assert viewer.toggle_scroll_mode() is True
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            viewer._zoom_mode = ZoomMode.FIT_HEIGHT
                            viewer._apply_zoom_change(immediate=True)
                            await pilot.pause()
                            assert scroll.max_scroll_y > 0
                            assert scroll.max_scroll_x > 0

                            batches.clear()
                            viewer.scroll_lines(4)
                            viewer.scroll_horizontal(8)
                            viewer.scroll_lines(-2)
                            viewer.scroll_horizontal(-8)
                            await pilot.pause()
                            assert scroll.scroll_y > 0
                            assert batches == []
                    finally:
                        engine.close()

        asyncio.run(_run())

    def test_tgp_continuous_multi_page_virtual_placements_and_eviction_vram_cleanup(
        self, tmp_path: Path
    ) -> None:
        pdf_file = _create_portrait_pdf(tmp_path / "tgp_cont.pdf", pages=18)
        FastTGP = make_optimized_image_class(TGPImage)
        batches: list[list[str]] = []

        def _capture(sequences: list[str], *, immediate: bool = False) -> None:
            batches.append(list(sequences))

        class _ContTGPApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

        async def _run() -> None:
            with (
                patch.object(pdf_viewer_mod, "TIImage", FastTGP),
                patch.object(tgp_image_mod, "_write_tgp_sequences", side_effect=_capture),
            ):
                app = _ContTGPApp()
                async with app.run_test(size=(100, 28)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    engine = PDFEngine(pdf_file)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()
                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            batches.clear()

                            assert viewer.toggle_scroll_mode() is True
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                            scroll = viewer.query_one("#pdf-scroll")
                            # Scroll onto boundary between page 0 and page 1 so both are visible
                            sep1 = viewer.query_one("#sep-1")
                            scroll.scroll_to(
                                y=max(1, sep1.virtual_region.y - 10),
                                animate=False,
                                immediate=True,
                            )
                            await pilot.pause()

                            p0_widget = viewer.query_one("#page-0", FastTGP)
                            p1_widget = viewer.query_one("#page-1", FastTGP)
                            assert p0_widget._renderable is not None
                            assert p1_widget._renderable is not None
                            id0 = p0_widget._renderable.terminal_image_id
                            id1 = p1_widget._renderable.terminal_image_id
                            assert id0 is not None and id1 is not None and id0 != id1

                            # Scrolling across already-uploaded pages emits 0 new TGP writes
                            batches.clear()
                            viewer.scroll_lines(4)
                            await pilot.pause()
                            assert batches == []

                            # Zooming in continuous mode updates placements (a=d,d=i + a=p) with 0 a=t re-uploads
                            viewer.toggle_fit_mode()
                            deadline = asyncio.get_running_loop().time() + 2.0
                            while (
                                viewer._zoom_timer is not None
                                and asyncio.get_running_loop().time() < deadline
                            ):
                                await pilot.pause(0.01)
                            await pilot.pause()
                            zoom_cmds = [_parse_tgp_cmd(s)[0] for b in batches for s in b]
                            assert zoom_cmds
                            assert all(c.get("a") != "t" for c in zoom_cmds)

                            # Scroll down to preload next batch -> total virtual_size.height > _MAX_TGP_CELLS (290)
                            # while each page's U=1 virtual placement stays <= 290!
                            batches.clear()
                            for _ in range(15):
                                viewer.scroll_half_page(1)
                                await pilot.pause()
                                await app.workers.wait_for_complete()
                                await pilot.pause()
                                if scroll.virtual_size.height > viewer._MAX_TGP_CELLS:
                                    break
                            assert scroll.virtual_size.height > viewer._MAX_TGP_CELLS

                            # Scroll down far enough to evict page 0 & page 1 -> verify a=d,d=I retired both IDs!
                            for _ in range(85):
                                viewer.scroll_half_page(1)
                                await pilot.pause()
                                await app.workers.wait_for_complete()
                                await pilot.pause()
                                if 0 not in viewer._loaded_pages and 1 not in viewer._loaded_pages:
                                    break

                            assert 0 not in viewer._loaded_pages
                            assert 1 not in viewer._loaded_pages
                            evict_deletes = {
                                int(p["i"])
                                for b in batches
                                for s in b
                                if (p := _parse_tgp_cmd(s)[0]).get("a") == "d"
                                and p.get("d") == "I"
                            }
                            assert id0 in evict_deletes
                            assert id1 in evict_deletes

                            # Toggling back to TEXT retires all remaining mounted TGP textures immediately
                            active_ids = {
                                w._renderable.terminal_image_id
                                for _, w in viewer._page_widgets.values()
                                if isinstance(w, FastTGP)
                                and w._renderable is not None
                                and w._renderable.terminal_image_id is not None
                            }
                            assert active_ids
                            batches.clear()
                            viewer.view_mode = ViewMode.TEXT
                            await app.workers.wait_for_complete()
                            await pilot.pause()
                            clear_deletes = {
                                int(p["i"])
                                for b in batches
                                for s in b
                                if (p := _parse_tgp_cmd(s)[0]).get("a") == "d"
                                and p.get("d") == "I"
                            }
                            assert active_ids.issubset(clear_deletes)
                    finally:
                        engine.close()

        asyncio.run(_run())

    def test_sixel_continuous_dual_page_viewport_clipping_hover_and_eviction_cleanup(
        self, tmp_path: Path
    ) -> None:
        from textual_image.widget.sixel import Image as SixelWidget

        pdf_file = _create_portrait_pdf(tmp_path / "sixel_cont.pdf", pages=16)
        OptSixel = make_optimized_image_class(SixelWidget)

        class _ContSixelApp(App):
            def compose(self) -> ComposeResult:
                yield PDFViewer()

        async def _run() -> None:
            with patch.object(pdf_viewer_mod, "TIImage", OptSixel):
                app = _ContSixelApp()
                async with app.run_test(size=(100, 28)) as pilot:
                    viewer = app.query_one(PDFViewer)
                    engine = PDFEngine(pdf_file)
                    try:
                        with patch.object(engine, "_render_with_pdf2image", return_value=None):
                            viewer.load_pdf(engine)
                            await app.workers.wait_for_complete()
                            viewer.view_mode = ViewMode.IMAGE
                            await app.workers.wait_for_complete()
                            assert viewer.toggle_scroll_mode() is True
                            await app.workers.wait_for_complete()
                            await pilot.pause()

                            scroll = viewer.query_one("#pdf-scroll")
                            sep1 = viewer.query_one("#sep-1")
                            # Position viewport so bottom of page 0, sep-1, and top of page 1 are all visible
                            scroll.scroll_to(
                                y=max(1, sep1.virtual_region.y - 8),
                                animate=False,
                                immediate=True,
                            )
                            await pilot.pause()

                            p0 = viewer.query_one("#page-0", OptSixel)
                            p1 = viewer.query_one("#page-1", OptSixel)
                            impl0 = p0.children[0]
                            impl1 = p1.children[0]
                            vis0 = app.screen.find_widget(impl0).visible_region
                            vis1 = app.screen.find_widget(impl1).visible_region
                            sep1_reg = app.screen.find_widget(sep1).visible_region

                            assert vis0.height > 0 and vis1.height > 0
                            assert vis0.bottom <= sep1_reg.y
                            assert sep1_reg.bottom <= vis1.y
                            assert vis1.bottom <= scroll.region.bottom

                            cached0 = impl0._cached_sixels  # type: ignore[attr-defined]
                            cached1 = impl1._cached_sixels  # type: ignore[attr-defined]
                            assert cached0 is not None and cached1 is not None
                            assert cached0.content_crop.height == vis0.height
                            assert cached1.content_crop.height == vis1.height

                            # Hovering over page 0, sep-1, and page 1 triggers 0 Sixel re-encodes
                            with (
                                patch.object(
                                    impl0,
                                    "_image_to_sixels",
                                    wraps=impl0._image_to_sixels,  # type: ignore[attr-defined]
                                ) as spy0,
                                patch.object(
                                    impl1,
                                    "_image_to_sixels",
                                    wraps=impl1._image_to_sixels,  # type: ignore[attr-defined]
                                ) as spy1,
                            ):
                                await pilot.hover("#pdf-scroll", offset=(50, 2))
                                await pilot.hover("#pdf-scroll", offset=(50, 8))
                                await pilot.hover("#pdf-scroll", offset=(50, 15))
                                p0.refresh()
                                p1.refresh()
                                await pilot.pause()
                                assert spy0.call_count == 0
                                assert spy1.call_count == 0

                            # Evicting page 0 frees _cached_scaled and _cached_sixels buffers immediately
                            assert impl0._cached_scaled is not None  # type: ignore[attr-defined]
                            for _ in range(70):
                                viewer.scroll_half_page(1)
                                await pilot.pause()
                                await app.workers.wait_for_complete()
                                await pilot.pause()
                                if 0 not in viewer._loaded_pages:
                                    break
                            assert 0 not in viewer._loaded_pages
                            assert impl0._cached_scaled is None  # type: ignore[attr-defined]
                            assert impl0._cached_sixels is None  # type: ignore[attr-defined]
                            assert impl0.image is None  # type: ignore[attr-defined]
                    finally:
                        engine.close()

        asyncio.run(_run())


class TestLazyTerminalProbeSafety:
    def test_pty_stdout_with_devnull_and_pipe_stdin_never_raises_termios_error(self) -> None:
        import select
        import subprocess

        if sys.platform == "win32":
            pytest.skip("POSIX pty test")
        import pty

        script = (
            "import sys, time\n"
            "import aura.app\n"
            "import aura.widgets.pdf_viewer as pv\n"
            "assert 'textual_image' not in sys.modules\n"
            "t0 = time.perf_counter()\n"
            "cls = pv._get_ti_image_class()\n"
            "elapsed_ms = (time.perf_counter() - t0) * 1000\n"
            "assert elapsed_ms < 1000.0, elapsed_ms\n"
            "print(f'RESOLVED:{cls.__name__}', file=sys.stderr)\n"
        )

        # 1. stdin = /dev/null, stdout = real PTY slave (termios.error errno 19 on macOS)
        m1, s1 = pty.openpty()
        try:
            with open(os.devnull, "rb") as devnull:
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    stdin=devnull,
                    stdout=s1,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=5.0,
                )
            assert proc.returncode == 0, proc.stderr
            assert "RESOLVED:StableHalfcellImage" in proc.stderr
            readable, _, _ = select.select([m1], [], [], 0.05)
            pty_bytes = os.read(m1, 4096) if readable else b""
            assert pty_bytes == b""
        finally:
            os.close(s1)
            os.close(m1)

        # 2. stdin = pipe, stdout = real PTY slave (termios.error errno 25 ENOTTY)
        m2, s2 = pty.openpty()
        r_pipe, w_pipe = os.pipe()
        os.close(w_pipe)
        try:
            proc2 = subprocess.run(
                [sys.executable, "-c", script],
                stdin=r_pipe,
                stdout=s2,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5.0,
            )
            assert proc2.returncode == 0, proc2.stderr
            assert "RESOLVED:StableHalfcellImage" in proc2.stderr
        finally:
            os.close(r_pipe)
            os.close(s2)
            os.close(m2)

    def test_explicit_aura_renderer_overrides_skip_escape_probe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import textual_image._terminal as ti_terminal

        saved = getattr(ti_terminal.probe_terminal, "_result", None)
        try:
            with (
                patch.object(
                    ti_terminal,
                    "capture_until_primary_da",
                    side_effect=AssertionError("Must not probe stdin on explicit AURA_RENDERER"),
                ),
                patch.object(ti_terminal, "get_tiocgwinsz", side_effect=OSError("no ioctl")),
            ):
                monkeypatch.setenv("TEXTUAL_CELL_WIDTH", "9")
                monkeypatch.setenv("TEXTUAL_CELL_HEIGHT", "19")

                for mode, exp_sixel, exp_tgp in (
                    ("halfcell", False, False),
                    ("unicode", False, False),
                    ("tgp", False, True),
                    ("sixel", True, False),
                ):
                    if hasattr(ti_terminal.probe_terminal, "_result"):
                        delattr(ti_terminal.probe_terminal, "_result")
                    caps = ensure_terminal_probed(mode)
                    assert (caps.cell_size.width, caps.cell_size.height) == (9, 19)
                    assert (caps.sixel, caps.tgp) == (exp_sixel, exp_tgp)
        finally:
            if saved is not None:
                ti_terminal.probe_terminal._result = saved  # type: ignore[attr-defined]
            elif hasattr(ti_terminal.probe_terminal, "_result"):
                delattr(ti_terminal.probe_terminal, "_result")
                ensure_terminal_probed()

    def test_detect_terminal_graphics_from_env_matrix(self) -> None:
        assert detect_terminal_graphics_from_env({"KITTY_WINDOW_ID": "3"}) == (False, True)
        assert detect_terminal_graphics_from_env({"TERM": "xterm-kitty"}) == (False, True)
        assert detect_terminal_graphics_from_env({"GHOSTTY_RESOURCES_DIR": "/app"}) == (
            False,
            True,
        )
        assert detect_terminal_graphics_from_env({"TERM": "xterm-ghostty"}) == (False, True)
        assert detect_terminal_graphics_from_env({"WEZTERM_EXECUTABLE": "/bin/wezterm"}) == (
            True,
            False,
        )
        assert detect_terminal_graphics_from_env({"TERM_PROGRAM": "iTerm.app"}) == (True, False)
        assert detect_terminal_graphics_from_env({"ITERM_SESSION_ID": "w0t0p0"}) == (True, False)
        assert detect_terminal_graphics_from_env({"WT_SESSION": "guid"}) == (True, False)
        assert detect_terminal_graphics_from_env({"KONSOLE_VERSION": "240200"}) == (True, False)
        assert detect_terminal_graphics_from_env({"TERM": "foot-extra"}) == (True, False)
        assert detect_terminal_graphics_from_env({"TERM_PROGRAM": "Apple_Terminal"}) == (
            False,
            False,
        )
        assert detect_terminal_graphics_from_env({"TERM_PROGRAM": "Alacritty"}) == (False, False)
        assert detect_terminal_graphics_from_env({"VSCODE_PID": "1234"}) == (False, False)
        assert detect_terminal_graphics_from_env({"TERM_PROGRAM": "WarpTerminal"}) is None
        assert detect_terminal_graphics_from_env(
            {"KITTY_WINDOW_ID": "1", "TMUX": "/tmp/tmux-501/default,1,0"}
        ) == (False, False)
        assert detect_terminal_graphics_from_env({"TERM": "xterm-256color"}) is None

    def test_real_pty_probe_detects_tgp_sixel_cell_size_and_tmux_passthrough(self) -> None:
        import json
        import select
        import subprocess
        import threading

        if sys.platform == "win32":
            pytest.skip("POSIX pty test")
        import pty

        stripped_keys = {
            "AURA_RENDERER",
            "TERM_PROGRAM",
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
            "TMUX",
            "STY",
            "TEXTUAL_CELL_WIDTH",
            "TEXTUAL_CELL_HEIGHT",
        }

        probe_script = (
            "import json, sys, time\n"
            "import aura.app\n"
            "import aura.widgets.pdf_viewer as pv\n"
            "from aura.widgets.tgp_image import ensure_terminal_probed\n"
            "assert 'textual_image' not in sys.modules\n"
            "t0 = time.perf_counter()\n"
            "caps = ensure_terminal_probed()\n"
            "cls = pv._get_ti_image_class()\n"
            "ms = (time.perf_counter() - t0) * 1000.0\n"
            "payload = {\n"
            "    'cls': cls.__name__,\n"
            "    'is_fast_tgp': bool(getattr(cls, 'is_fast_tgp', False)),\n"
            "    'is_optimized_sixel': bool(getattr(cls, 'is_optimized_sixel', False)),\n"
            "    'sixel': bool(caps.sixel),\n"
            "    'tgp': bool(caps.tgp),\n"
            "    'cell_w': int(caps.cell_size.width),\n"
            "    'cell_h': int(caps.cell_size.height),\n"
            "    'ms': ms,\n"
            "}\n"
            "print('JSON:' + json.dumps(payload), file=sys.stderr)\n"
        )

        def _run_pty_probe(
            env_overrides: dict[str, str], reply_bytes: bytes
        ) -> tuple[dict[str, object], bytes, str]:
            master, slave = pty.openpty()
            received = bytearray()
            stop = threading.Event()

            def _responder() -> None:
                replied = False
                while not stop.is_set():
                    ready, _, _ = select.select([master], [], [], 0.01)
                    if not ready:
                        continue
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    received.extend(chunk)
                    if not replied and b"\x1b[c" in received:
                        replied = True
                        if reply_bytes:
                            os.write(master, reply_bytes)

            worker = threading.Thread(target=_responder, daemon=True)
            worker.start()

            env = {k: v for k, v in os.environ.items() if k not in stripped_keys}
            env["TERM"] = "xterm-256color"
            env["TERM_PROGRAM"] = ""
            env.update(env_overrides)

            try:
                proc = subprocess.run(
                    [sys.executable, "-c", probe_script],
                    stdin=slave,
                    stdout=slave,
                    stderr=subprocess.PIPE,
                    env=env,
                    text=True,
                    timeout=5.0,
                )
            finally:
                stop.set()
                os.close(slave)
                worker.join(timeout=1.0)
                os.close(master)

            assert proc.returncode == 0, proc.stderr
            lines = [ln for ln in proc.stderr.splitlines() if ln.startswith("JSON:")]
            assert len(lines) == 1, proc.stderr
            non_json_stderr = "\n".join(
                ln for ln in proc.stderr.splitlines() if not ln.startswith("JSON:")
            ).strip()
            return json.loads(lines[0][len("JSON:") :]), bytes(received), non_json_stderr

        # 1. Generic PTY (e.g. Herdr / SSH with TERM=xterm-256color, TERM_PROGRAM="") answering TGP + 16t + DA1
        res_tgp, raw_tgp, err_tgp = _run_pty_probe(
            {}, b"\x1b_Gi=1;OK\x1b\\\x1b[6;22;11t\x1b[?62c"
        )
        assert err_tgp == ""
        assert b"\x1b_G" in raw_tgp and b"\x1b[c" in raw_tgp
        assert res_tgp["tgp"] is True
        assert res_tgp["sixel"] is False
        assert res_tgp["is_fast_tgp"] is True
        assert (res_tgp["cell_w"], res_tgp["cell_h"]) == (11, 22)

        # 2. Inside TMUX with passthrough enabled answering TGP OK + DA1 -> FastTGP (never forced to Halfcell!)
        res_tmux, raw_tmux, err_tmux = _run_pty_probe(
            {"TMUX": "/tmp/tmux-1000/default,123,0"},
            b"\x1b_Gi=1;OK\x1b\\\x1b[6;20;10t\x1b[?62c",
        )
        assert err_tmux == ""
        assert b"\x1bPtmux;" in raw_tmux
        assert res_tmux["tgp"] is True
        assert res_tmux["sixel"] is False
        assert res_tmux["is_fast_tgp"] is True

        # 3. Generic / Warp PTY answering Sixel DA1 (\x1b[?62;4c) -> OptimizedSixelImage (never Halfcell!)
        res_sixel, _, err_sixel = _run_pty_probe(
            {"TERM_PROGRAM": "WarpTerminal"},
            b"\x1b[6;18;9t\x1b[?62;4c",
        )
        assert err_sixel == ""
        assert res_sixel["sixel"] is True
        assert res_sixel["tgp"] is False
        assert res_sixel["is_optimized_sixel"] is True
        assert (res_sixel["cell_w"], res_sixel["cell_h"]) == (9, 18)

        # 4. Non-responding PTY times out cleanly via 0.25s cap with zero stderr traceback noise
        res_timeout, _, err_timeout = _run_pty_probe({}, b"")
        assert err_timeout == ""
        assert res_timeout["sixel"] is False
        assert res_timeout["tgp"] is False
        assert res_timeout["cls"] == "StableHalfcellImage"
        assert float(res_timeout["ms"]) < 1500.0  # type: ignore[arg-type]

    def test_already_running_external_app_uses_nonblocking_env_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import textual_image._terminal as ti_terminal

        saved = getattr(ti_terminal.probe_terminal, "_result", None)
        try:
            monkeypatch.delenv("AURA_RENDERER", raising=False)
            with (
                patch.object(tgp_image_mod, "_stdin_supports_cbreak", return_value=True),
                patch.object(
                    tgp_image_mod, "_is_textual_app_running", return_value=(True, False)
                ),
                patch.object(
                    ti_terminal,
                    "probe_terminal",
                    side_effect=AssertionError("Must not touch stdin while Textual owns it"),
                ) as mock_probe,
            ):
                for env_map, expected in (
                    ({"KITTY_WINDOW_ID": "7"}, (False, True)),
                    ({"WEZTERM_PANE": "1"}, (True, False)),
                    ({"TERM": "xterm-256color"}, (False, False)),
                ):
                    if hasattr(mock_probe, "_result"):
                        delattr(mock_probe, "_result")
                    with patch.dict(os.environ, env_map, clear=True):
                        caps = ensure_terminal_probed()
                    assert (caps.sixel, caps.tgp) == expected
        finally:
            if saved is not None:
                ti_terminal.probe_terminal._result = saved  # type: ignore[attr-defined]
            elif hasattr(ti_terminal.probe_terminal, "_result"):
                delattr(ti_terminal.probe_terminal, "_result")
                ensure_terminal_probed()

    def test_aura_app_run_probes_before_textual_starts_while_headless_skips_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import aura.app as app_mod

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

        events: list[tuple[str, bool]] = []
        app = AuraApp(config=AppConfig())
        try:
            with (
                patch.object(
                    app_mod,
                    "ensure_terminal_probed",
                    side_effect=lambda: events.append(("probe", app.is_running)),
                ),
                patch.object(
                    App,
                    "run",
                    autospec=True,
                    side_effect=lambda self_app, *a, **kw: (
                        events.append(("super_run", bool(kw.get("headless", False)))),
                        "RUN_OK",
                    )[1],
                ),
            ):
                # 1. Interactive AuraApp.run() probes BEFORE super().run() starts Textual
                assert app.run() == "RUN_OK"
                assert events == [("probe", False), ("super_run", False)]

                # 2. Explicit headless=True skips TTY probing
                events.clear()
                assert app.run(headless=True) == "RUN_OK"
                assert events == [("super_run", True)]
        finally:
            app._rag_service.close()
            app._db.close()

        # 3. Headless AuraApp.run_test() never invokes AuraApp.run() TTY probing
        probe_calls: list[str] = []

        async def _run_headless() -> None:
            headless_app = AuraApp(config=AppConfig())
            with patch.object(
                app_mod,
                "ensure_terminal_probed",
                side_effect=lambda: probe_calls.append("called"),
            ):
                async with headless_app.run_test(size=(80, 24)) as pilot:
                    await pilot.pause()
            assert probe_calls == []

        asyncio.run(_run_headless())

        # 4. End-to-end PTY test: pre-run probe in AuraApp.run() enables FastTGP on pressing `v`
        if sys.platform != "win32":
            import pty
            import select
            import subprocess
            import threading

            pdf_path = _create_portrait_pdf(tmp_path / "pty_view_toggle.pdf", pages=1)
            master, slave = pty.openpty()
            rx = bytearray()
            stop = threading.Event()

            def _responder() -> None:
                replied = False
                while not stop.is_set():
                    ready, _, _ = select.select([master], [], [], 0.01)
                    if not ready:
                        continue
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    rx.extend(chunk)
                    if not replied and b"\x1b[c" in rx:
                        replied = True
                        os.write(master, b"\x1b_Gi=1;OK\x1b\\\x1b[6;20;10t\x1b[?62c")

            t = threading.Thread(target=_responder, daemon=True)
            t.start()

            e2e_script = (
                "import asyncio, os, sys\n"
                "from pathlib import Path\n"
                "from types import SimpleNamespace\n"
                "from unittest.mock import patch\n"
                "from textual.app import App\n"
                "from aura.app import AuraApp\n"
                "from aura.config import AIConfig, AppConfig\n"
                "from aura.pdf_engine import PDFEngine\n"
                "from aura.widgets.pdf_viewer import PDFViewer, ViewMode\n"
                "import aura.widgets.tgp_image as tgp_mod\n"
                "pdf = Path(sys.argv[1])\n"
                "app = AuraApp(file_path=pdf, config=AppConfig(ai=AIConfig(provider='ollama')))\n"
                "# Trigger AuraApp.run() pre-Textual probe before Textual owns stdin\n"
                "with patch.object(App, 'run', return_value=None):\n"
                "    app.run()\n"
                "async def _drive():\n"
                "    with (\n"
                "        patch.object(tgp_mod, '_write_tgp_sequences'),\n"
                "        patch.object(PDFEngine, '_render_with_pdf2image', return_value=None),\n"
                "        patch(\n"
                "            'aura.rag.RAGService.get_index_status',\n"
                "            return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=1),\n"
                "        ),\n"
                "    ):\n"
                "        async with app.run_test(size=(100, 28)) as pilot:\n"
                "            if app._open_worker:\n"
                "                await app._open_worker.wait()\n"
                "            await app.workers.wait_for_complete()\n"
                "            await pilot.press('v')\n"
                "            await app.workers.wait_for_complete()\n"
                "            await pilot.pause()\n"
                "            viewer = app.query_one(PDFViewer)\n"
                "            assert viewer.view_mode == ViewMode.IMAGE\n"
                "            img = viewer.query_one('#pdf-image')\n"
                "            inner = getattr(img, '_inner', img)\n"
                "            print(f'WIDGET:{type(inner).__name__}:{getattr(inner, \"is_fast_tgp\", False)}', file=sys.stderr)\n"
                "asyncio.run(_drive())\n"
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if k
                not in {
                    "AURA_RENDERER",
                    "TERM_PROGRAM",
                    "KITTY_WINDOW_ID",
                    "GHOSTTY_RESOURCES_DIR",
                    "WEZTERM_EXECUTABLE",
                    "WEZTERM_PANE",
                    "ITERM_SESSION_ID",
                }
            }
            env["HOME"] = str(tmp_path)
            env["XDG_CONFIG_HOME"] = str(tmp_path / "cfg_e2e")
            env["XDG_DATA_HOME"] = str(tmp_path / "data_e2e")
            env["XDG_CACHE_HOME"] = str(tmp_path / "cache_e2e")
            env["TERM"] = "xterm-256color"
            env["TERM_PROGRAM"] = ""
            env["TMUX"] = "/tmp/tmux-1000/default,7,0"

            try:
                proc = subprocess.run(
                    [sys.executable, "-c", e2e_script, str(pdf_path)],
                    stdin=slave,
                    stdout=slave,
                    stderr=subprocess.PIPE,
                    env=env,
                    text=True,
                    timeout=10.0,
                )
            finally:
                stop.set()
                os.close(slave)
                t.join(timeout=1.0)
                os.close(master)

            assert proc.returncode == 0, proc.stderr
            assert "WIDGET:FastTGPTGPImage:True" in proc.stderr
