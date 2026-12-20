"""PDF parsing engine using PyMuPDF and PyMuPDF4LLM."""

from __future__ import annotations

import importlib
import math
import os
import re
import shutil
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf
from PIL import Image as PILImage

_PYMUPDF4LLM_LOCK = threading.Lock()


def _get_pymupdf4llm() -> Any:
    """Lazily import pymupdf4llm on first Markdown extraction."""
    existing = globals().get("pymupdf4llm")
    if existing is not None:
        return existing
    with _PYMUPDF4LLM_LOCK:
        existing = globals().get("pymupdf4llm")
        if existing is not None:
            return existing
        mod = importlib.import_module("pymupdf4llm")
        globals()["pymupdf4llm"] = mod
        return mod


def __getattr__(name: str) -> Any:
    if name == "pymupdf4llm":
        return _get_pymupdf4llm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".epub", ".mobi", ".xps", ".cbz"})
_DEFAULT_IMAGE_CACHE_BYTES = 128 * 1024 * 1024
_DEFAULT_MAX_SPREAD_CACHE = 6
# Exact flags used by pymupdf.Page.search_for() (value 83).
_SEARCH_FOR_FLAGS = (
    pymupdf.TEXT_DEHYPHENATE
    | pymupdf.TEXT_PRESERVE_WHITESPACE
    | pymupdf.TEXT_PRESERVE_LIGATURES
    | pymupdf.TEXT_MEDIABOX_CLIP
)


def _image_nbytes(image: Any) -> int:
    """Estimate uncompressed pixel memory for a PIL-like image."""
    width = getattr(image, "width", 0)
    height = getattr(image, "height", 0)
    if width <= 0 or height <= 0:
        return 0
    getbands = getattr(image, "getbands", None)
    bands = len(getbands()) if callable(getbands) else 3
    return int(width) * int(height) * max(1, bands)


def is_supported_document(path: Path | str) -> bool:
    """Return True if *path* has a supported document extension."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def _snippet_for_span(text: str, start: int, end: int) -> str:
    ctx_start = max(0, start - 40)
    ctx_end = min(len(text), end + 40)
    snippet = text[ctx_start:ctx_end].replace("\n", " ")
    return f"...{snippet}..."


@dataclass
class TOCEntry:
    level: int
    title: str
    page: int


class PDFEngine:
    """Handles PDF file loading, text extraction, and TOC parsing."""

    def __init__(
        self,
        path: Path | str,
        max_text_cache: int = 128,
        max_image_cache: int = 24,
        max_image_cache_bytes: int = _DEFAULT_IMAGE_CACHE_BYTES,
        max_spread_cache: int = _DEFAULT_MAX_SPREAD_CACHE,
    ) -> None:
        self._path = Path(os.path.abspath(os.path.expanduser(str(path))))
        self._doc_lock = threading.RLock()
        self._cache_lock = threading.Lock()
        self._closed = False
        self._max_text_cache = max(0, max_text_cache)
        self._max_image_cache = max(0, max_image_cache)
        self._max_image_cache_bytes = max(0, max_image_cache_bytes)
        self._max_spread_cache = 0 if self._max_image_cache == 0 else max(0, max_spread_cache)
        self._cache: OrderedDict[int, str] = OrderedDict()
        self._image_cache: OrderedDict[tuple[int, int] | tuple[int, int, float], Any] = (
            OrderedDict()
        )
        self._spread_cache: OrderedDict[
            tuple[int, int, int, int] | tuple[int, int, int, int, float], Any
        ] = OrderedDict()
        self._image_cache_bytes: int = 0
        self._aspect_cache: dict[int, float] = {}
        self._toc_cache: tuple[TOCEntry, ...] | None = None
        self._pdftocairo_available: bool | None = None
        self._doc = pymupdf.open(str(self._path))
        self._page_count: int = len(self._doc)
        if self._page_count <= 0:
            self._closed = True
            if not self._doc.is_closed:
                self._doc.close()
            raise ValueError("Document contains no pages")
        self._toc_cache = tuple(
            TOCEntry(level=level, title=title, page=page - 1)
            for level, title, page in self._doc.get_toc()
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def filename(self) -> str:
        return self._path.name

    @property
    def page_count(self) -> int:
        return self._page_count

    def _ensure_open(self) -> None:
        if self._closed or self._doc.is_closed:
            raise ValueError("document closed")

    @staticmethod
    def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, max_size: int) -> list[Any]:
        """Insert *key*/*value* as MRU and return any overwritten or evicted values."""
        evicted: list[Any] = []
        if key in cache:
            evicted.append(cache[key])
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            _, old = cache.popitem(last=False)
            evicted.append(old)
        return evicted

    def _evict_image_bytes(self, *, keep_spread_floor: int = 0) -> None:
        """Enforce combined byte cap across _image_cache and _spread_cache.

        Must be called with ``self._cache_lock`` held. Keeps at least 2 entries
        in ``_image_cache`` so two spread halves never evict each other.
        """
        if self._max_image_cache_bytes <= 0:
            return
        while self._image_cache_bytes > self._max_image_cache_bytes and len(self._image_cache) > 2:
            _, old = self._image_cache.popitem(last=False)
            self._image_cache_bytes = max(0, self._image_cache_bytes - _image_nbytes(old))
        while (
            self._image_cache_bytes > self._max_image_cache_bytes
            and len(self._spread_cache) > keep_spread_floor
        ):
            _, old = self._spread_cache.popitem(last=False)
            self._image_cache_bytes = max(0, self._image_cache_bytes - _image_nbytes(old))

    def is_page_cached(self, page_num: int) -> bool:
        with self._cache_lock:
            return page_num in self._cache

    def is_image_cached(
        self,
        page_num: int,
        width: int,
        *,
        target_aspect: float | None = None,
    ) -> bool:
        aspect_key = (
            round(target_aspect, 4)
            if (target_aspect is not None and target_aspect > 0)
            else None
        )
        with self._cache_lock:
            if aspect_key is None:
                return (page_num, width) in self._image_cache
            if (page_num, width, aspect_key) in self._image_cache:
                return True
            nat_ar = self._aspect_cache.get(page_num)
            if nat_ar is not None and aspect_key >= nat_ar:
                return (page_num, width) in self._image_cache
            return False

    @staticmethod
    def _spread_natural_metrics(
        half_width: int, gutter_px: int, ar_l: float, ar_r: float
    ) -> tuple[int, int, int, float]:
        """Return (h_l, h_r, canvas_h, nat_ar) for a two-page spread."""
        h_l = max(1, math.ceil(half_width / ar_l))
        h_r = max(1, math.ceil(half_width / ar_r))
        canvas_h = max(h_l, h_r)
        nat_w = half_width + gutter_px + half_width
        nat_ar = nat_w / canvas_h if canvas_h > 0 else 0.0
        return h_l, h_r, canvas_h, nat_ar

    def get_spread_aspect_ratio(
        self,
        left_page: int,
        right_page: int,
        total_width: int = 1600,
        gutter_px: int = 12,
    ) -> float:
        """Return exact natural width/height aspect ratio of composed spread canvas."""
        half_width = max(200, (total_width - gutter_px) // 2)
        ar_l = self.get_page_aspect_ratio(left_page)
        ar_r = self.get_page_aspect_ratio(right_page)
        _, _, canvas_h, nat_ar = self._spread_natural_metrics(
            half_width, gutter_px, ar_l, ar_r
        )
        return nat_ar if canvas_h > 0 else 2.0 * min(ar_l, ar_r)

    def is_spread_image_cached(
        self,
        left_page: int,
        right_page: int,
        total_width: int,
        gutter_px: int = 12,
        *,
        target_aspect: float | None = None,
    ) -> bool:
        aspect_key = (
            round(target_aspect, 4)
            if (target_aspect is not None and target_aspect > 0)
            else None
        )
        half_width = max(200, (total_width - gutter_px) // 2)
        base_key = (left_page, right_page, total_width, gutter_px)
        with self._cache_lock:
            if aspect_key is not None:
                if (
                    left_page,
                    right_page,
                    total_width,
                    gutter_px,
                    aspect_key,
                ) in self._spread_cache:
                    return True
                ar_l = self._aspect_cache.get(left_page)
                ar_r = self._aspect_cache.get(right_page)
                if ar_l is None or ar_r is None:
                    return False
                _, _, canvas_h, nat_ar = self._spread_natural_metrics(
                    half_width, gutter_px, ar_l, ar_r
                )
                if canvas_h > 0 and aspect_key < nat_ar:
                    return False
            if base_key in self._spread_cache:
                return True
            return (left_page, half_width) in self._image_cache and (
                right_page,
                half_width,
            ) in self._image_cache

    def get_page_aspect_ratio(self, page_num: int) -> float:
        """Return width / height aspect ratio for *page_num* (cached)."""
        with self._cache_lock:
            if page_num in self._aspect_cache:
                return self._aspect_cache[page_num]

        with self._doc_lock:
            self._ensure_open()
            if not (0 <= page_num < self._page_count):
                raise ValueError(f"Page index {page_num} out of range")
            with self._cache_lock:
                if page_num in self._aspect_cache:
                    return self._aspect_cache[page_num]
            rect = self._doc[page_num].rect
            ratio = rect.width / rect.height if rect.height > 0 else 0.707

        with self._cache_lock:
            if not self._closed:
                self._aspect_cache[page_num] = ratio
        return ratio

    def _extract_page_markdown(self, page_num: int) -> str:
        """Extract Markdown for *page_num*, falling back to plain text on error."""
        try:
            return cast(
                str,
                _get_pymupdf4llm().to_markdown(self._doc, pages=[page_num], use_ocr=False),
            )
        except Exception:
            return cast(str, self._doc[page_num].get_text("text"))

    def get_page_markdown(self, page_num: int) -> str:
        """Return Markdown text for a single page (0-indexed)."""
        with self._cache_lock:
            if page_num in self._cache:
                self._cache.move_to_end(page_num)
                return self._cache[page_num]

        with self._doc_lock:
            self._ensure_open()
            with self._cache_lock:
                if page_num in self._cache:
                    self._cache.move_to_end(page_num)
                    return self._cache[page_num]
            md = self._extract_page_markdown(page_num)

        with self._cache_lock:
            if not self._closed and self._max_text_cache > 0:
                self._lru_put(self._cache, page_num, md, self._max_text_cache)
        return md

    def get_toc(self) -> list[TOCEntry]:
        """Extract the document's table of contents."""
        toc_cache = self._toc_cache
        return list(toc_cache) if toc_cache is not None else []

    def get_toc_outline(self, max_depth: int = 2) -> str:
        """Return a compact text outline of the TOC (for system prompt)."""
        entries = self._toc_cache or ()
        lines: list[str] = []
        for e in entries:
            if e.level <= max_depth:
                indent = "  " * (e.level - 1)
                lines.append(f"{indent}- {e.title} (p.{e.page + 1})")
        return "\n".join(lines) if lines else "(no table of contents)"

    def get_section_for_page(self, page_num: int) -> str:
        """Return the chapter/section title that contains *page_num*."""
        entries = self._toc_cache or ()
        current_section = ""
        for e in entries:
            if e.page < 0:
                continue
            if e.page <= page_num:
                current_section = e.title
            else:
                break
        return current_section

    def get_section_page_range(self, page_num: int, max_pages: int = 10) -> tuple[int, int]:
        """Return [start, end) (0-indexed half-open) for the section containing *page_num*.

        The returned range is capped at *max_pages* and handles empty TOC or
        out-of-range page numbers cleanly.
        """
        total = self._page_count
        if total <= 0 or max_pages <= 0 or page_num < 0 or page_num >= total:
            return (0, 0)
        entries = self._toc_cache or ()

        sec_start = 0
        sec_end = total
        for e in entries:
            if e.page < 0:
                continue
            entry_page = min(e.page, total)
            if entry_page <= page_num:
                sec_start = entry_page
            else:
                sec_end = entry_page
                break

        if sec_end - sec_start <= max_pages:
            return (sec_start, sec_end)

        if page_num < sec_start + max_pages:
            return (sec_start, sec_start + max_pages)

        win_start = max(sec_start, min(page_num - max_pages // 2, sec_end - max_pages))
        win_end = min(sec_end, win_start + max_pages)
        return (win_start, win_end)

    def get_page_text(self, page_num: int) -> str:
        """Return plain text for a page (for AI context, fallback)."""
        with self._doc_lock:
            self._ensure_open()
            return self._doc[page_num].get_text()

    def get_full_text(self, max_pages: int | None = None) -> str:
        """Return Markdown text for the entire document (or first N pages)."""
        end = self._page_count if max_pages is None else max(0, max_pages)
        return self.get_page_range_text(0, end)

    def get_page_range_text(self, start: int, end: int) -> str:
        """Return Markdown for a range of pages [start, end) (0-indexed)."""
        with self._cache_lock:
            if self._closed:
                raise ValueError("document closed")
        start = max(0, start)
        end = min(end, self._page_count)
        if start >= end:
            return ""
        parts = [self.get_page_markdown(p) for p in range(start, end)]
        return "\n\n".join(md.rstrip("\n") for md in parts)

    def render_page_pixmap(self, page_num: int, width: int) -> pymupdf.Pixmap:
        """Rasterize a page to a Pixmap scaled to fit the given width in pixels."""
        with self._doc_lock:
            self._ensure_open()
            page = self._doc[page_num]
            page_rect = page.rect
            zoom = width / page_rect.width if page_rect.width > 0 else 1.0
            mat = pymupdf.Matrix(zoom, zoom)
            return page.get_pixmap(matrix=mat, alpha=False)

    def _render_page_pixmap_sized(self, page_num: int, width: int, height: int) -> pymupdf.Pixmap:
        """Rasterize a page directly to exact pixel dimensions (supports anisotropic scaling)."""
        with self._doc_lock:
            self._ensure_open()
            page = self._doc[page_num]
            page_rect = page.rect
            zoom_x = width / page_rect.width if page_rect.width > 0 else 1.0
            zoom_y = height / page_rect.height if page_rect.height > 0 else 1.0
            mat = pymupdf.Matrix(zoom_x, zoom_y)
            return page.get_pixmap(matrix=mat, alpha=False)

    @staticmethod
    def _compose_spread_canvas(
        left_img: Any,
        right_img: Any,
        gutter_px: int,
    ) -> PILImage.Image:
        """Composite left and right page images onto a spread canvas with book spine crease."""
        left_rgb = left_img if left_img.mode == "RGB" else left_img.convert("RGB")
        right_rgb = right_img if right_img.mode == "RGB" else right_img.convert("RGB")
        canvas_w = left_rgb.width + gutter_px + right_rgb.width
        canvas_h = max(left_rgb.height, right_rgb.height)
        canvas = PILImage.new("RGB", (canvas_w, canvas_h), (30, 32, 38))
        canvas.paste(left_rgb, (0, (canvas_h - left_rgb.height) // 2))
        canvas.paste(
            right_rgb,
            (left_rgb.width + gutter_px, (canvas_h - right_rgb.height) // 2),
        )
        if gutter_px >= 4 and canvas_h > 0:
            x0 = left_rgb.width + (gutter_px - 2) // 2
            canvas.paste((18, 20, 24), (x0, 0, x0 + 2, canvas_h))
        return canvas

    def render_page_image(
        self,
        page_num: int,
        width: int,
        *,
        target_aspect: float | None = None,
    ) -> Any:
        """Rasterize a page to a PIL image (pdf2image first, PyMuPDF fallback)."""
        raw_aspect_key = (
            round(target_aspect, 4)
            if (target_aspect is not None and target_aspect > 0)
            else None
        )
        base_key = (page_num, width)
        cache_key: tuple[int, int] | tuple[int, int, float] = (
            base_key if raw_aspect_key is None else (page_num, width, raw_aspect_key)
        )
        with self._cache_lock:
            if self._closed:
                raise ValueError("document closed")
            if raw_aspect_key is not None:
                nat_ar_cached = self._aspect_cache.get(page_num)
                if nat_ar_cached is not None and raw_aspect_key >= nat_ar_cached:
                    cache_key = base_key
            if cache_key in self._image_cache:
                self._image_cache.move_to_end(cache_key)
                return self._image_cache[cache_key]

        image: Any = None
        if raw_aspect_key is not None and cache_key != base_key:
            nat_ar = self.get_page_aspect_ratio(page_num)
            if raw_aspect_key < nat_ar:
                target_h = max(1, math.ceil(width / nat_ar))
                target_w = max(2, round(target_h * raw_aspect_key))
                with self._doc_lock:
                    self._ensure_open()
                    with self._cache_lock:
                        cached = self._image_cache.get(cache_key)
                        if cached is not None:
                            self._image_cache.move_to_end(cache_key)
                            return cached
                    pix = self._render_page_pixmap_sized(page_num, target_w, target_h)
                image = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples_mv)
            else:
                cache_key = base_key
                with self._cache_lock:
                    if self._closed:
                        raise ValueError("document closed")
                    cached = self._image_cache.get(cache_key)
                    if cached is not None:
                        self._image_cache.move_to_end(cache_key)
                        return cached

        if image is None:
            image = (
                self._render_with_pdf2image(page_num, width)
                if self._path.suffix.lower() == ".pdf"
                else None
            )
            if image is None:
                with self._doc_lock:
                    self._ensure_open()
                    with self._cache_lock:
                        cached = self._image_cache.get(cache_key)
                        if cached is not None:
                            self._image_cache.move_to_end(cache_key)
                            return cached
                    pix = self.render_page_pixmap(page_num, width)
                image = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples_mv)

        with self._cache_lock:
            if not self._closed and self._max_image_cache > 0:
                existing = self._image_cache.get(cache_key)
                if existing is not None:
                    self._image_cache.move_to_end(cache_key)
                    return existing
                evicted = self._lru_put(self._image_cache, cache_key, image, self._max_image_cache)
                self._image_cache_bytes = max(
                    0,
                    self._image_cache_bytes
                    + _image_nbytes(image)
                    - sum(_image_nbytes(e) for e in evicted),
                )
                self._evict_image_bytes(keep_spread_floor=0)
        return image

    def render_spread_image(
        self,
        left_page: int,
        right_page: int,
        total_width: int,
        gutter_px: int = 12,
        *,
        target_aspect: float | None = None,
    ) -> Any:
        """Compose two adjacent pages side by side with a book spine gutter."""
        raw_aspect_key = (
            round(target_aspect, 4)
            if (target_aspect is not None and target_aspect > 0)
            else None
        )
        base_key = (left_page, right_page, total_width, gutter_px)
        spread_key: tuple[int, int, int, int] | tuple[int, int, int, int, float] = (
            base_key
            if raw_aspect_key is None
            else (left_page, right_page, total_width, gutter_px, raw_aspect_key)
        )
        half_width = max(200, (total_width - gutter_px) // 2)
        with self._cache_lock:
            if self._closed:
                raise ValueError("document closed")
            if raw_aspect_key is not None:
                ar_l_cached = self._aspect_cache.get(left_page)
                ar_r_cached = self._aspect_cache.get(right_page)
                if ar_l_cached is not None and ar_r_cached is not None:
                    _, _, c_h, n_ar = self._spread_natural_metrics(
                        half_width, gutter_px, ar_l_cached, ar_r_cached
                    )
                    if c_h <= 0 or raw_aspect_key >= n_ar:
                        spread_key = base_key
            cached = self._spread_cache.get(spread_key)
            if cached is not None:
                self._spread_cache.move_to_end(spread_key)
                return cached

        canvas: Any = None
        if raw_aspect_key is not None and spread_key != base_key:
            ar_l = self.get_page_aspect_ratio(left_page)
            ar_r = self.get_page_aspect_ratio(right_page)
            h_l, h_r, canvas_h, nat_ar = self._spread_natural_metrics(
                half_width, gutter_px, ar_l, ar_r
            )
            if canvas_h > 0 and raw_aspect_key < nat_ar:
                target_canvas_w = max(2 + gutter_px, round(canvas_h * raw_aspect_key))
                pages_w = max(2, target_canvas_w - gutter_px)
                left_w = max(1, pages_w // 2)
                right_w = max(1, pages_w - left_w)
                with self._doc_lock:
                    self._ensure_open()
                    with self._cache_lock:
                        cached = self._spread_cache.get(spread_key)
                        if cached is not None:
                            self._spread_cache.move_to_end(spread_key)
                            return cached
                    pix_l = self._render_page_pixmap_sized(left_page, left_w, h_l)
                    pix_r = self._render_page_pixmap_sized(right_page, right_w, h_r)
                left_img = PILImage.frombytes("RGB", (pix_l.width, pix_l.height), pix_l.samples_mv)
                right_img = PILImage.frombytes(
                    "RGB", (pix_r.width, pix_r.height), pix_r.samples_mv
                )
                canvas = self._compose_spread_canvas(left_img, right_img, gutter_px)
            else:
                spread_key = base_key
                with self._cache_lock:
                    if self._closed:
                        raise ValueError("document closed")
                    cached = self._spread_cache.get(spread_key)
                    if cached is not None:
                        self._spread_cache.move_to_end(spread_key)
                        return cached

        if canvas is None:
            left_img = self.render_page_image(left_page, half_width)
            right_img = self.render_page_image(right_page, half_width)
            canvas = self._compose_spread_canvas(left_img, right_img, gutter_px)

        with self._cache_lock:
            if not self._closed and self._max_spread_cache > 0:
                existing = self._spread_cache.get(spread_key)
                if existing is not None:
                    self._spread_cache.move_to_end(spread_key)
                    return existing
                evicted = self._lru_put(
                    self._spread_cache, spread_key, canvas, self._max_spread_cache
                )
                self._image_cache_bytes = max(
                    0,
                    self._image_cache_bytes
                    + _image_nbytes(canvas)
                    - sum(_image_nbytes(e) for e in evicted),
                )
                self._evict_image_bytes(keep_spread_floor=1)
        return canvas

    def _render_with_pdf2image(self, page_num: int, width: int) -> Any | None:
        """Try Poppler-backed rendering via pdf2image for a single page."""
        if self._pdftocairo_available is None:
            self._pdftocairo_available = shutil.which("pdftocairo") is not None
        if not self._pdftocairo_available:
            return None
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(
                str(self._path),
                first_page=page_num + 1,
                last_page=page_num + 1,
                fmt="png",
                size=(width, None),
                single_file=True,
                use_pdftocairo=True,
                thread_count=1,
            )
        except Exception:
            return None

        return images[0] if images else None

    def search_text(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        regex: bool = False,
    ) -> list[tuple[int, str]]:
        """Search all pages for query, return list of (page_num, snippet)."""
        with self._cache_lock:
            if self._closed:
                raise ValueError("document closed")
        if not query:
            return []

        pattern: re.Pattern[str] | None = None
        if regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                raise ValueError(f"Invalid regex: {exc}") from exc

        query_lower = query.lower()
        use_cs_prefilter = case_sensitive and ("\n" not in query)

        def _scan_doc(doc: pymupdf.Document) -> list[tuple[int, str]]:
            results: list[tuple[int, str]] = []
            for i in range(len(doc)):
                page = doc[i]
                if pattern is not None:
                    text = page.get_text()
                    match = pattern.search(text)
                    if match:
                        results.append((i, _snippet_for_span(text, match.start(), match.end())))
                elif case_sensitive:
                    if use_cs_prefilter:
                        tp = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
                        if not tp.search(query, hit_max=1, quads=0):
                            continue
                        text = tp.extractText()
                    else:
                        text = page.get_text()
                    idx = text.find(query)
                    if idx != -1:
                        results.append((i, _snippet_for_span(text, idx, idx + len(query))))
                else:
                    tp = page.get_textpage(flags=_SEARCH_FOR_FLAGS)
                    if tp.search(query, hit_max=1, quads=0):
                        text = page.get_text()
                        idx = text.lower().find(query_lower)
                        if idx == -1:
                            snippet = text[:80].replace("\n", " ")
                            results.append((i, f"...{snippet}..."))
                        else:
                            results.append((i, _snippet_for_span(text, idx, idx + len(query))))
            return results

        try:
            standalone_doc = pymupdf.open(str(self._path))
        except Exception:
            with self._doc_lock:
                self._ensure_open()
                return _scan_doc(self._doc)
        try:
            return _scan_doc(standalone_doc)
        finally:
            standalone_doc.close()

    def close(self) -> None:
        with self._doc_lock:
            with self._cache_lock:
                if self._closed:
                    return
                self._closed = True
                self._cache.clear()
                self._image_cache.clear()
                self._spread_cache.clear()
                self._image_cache_bytes = 0
                self._aspect_cache.clear()
                self._toc_cache = None
            if not self._doc.is_closed:
                self._doc.close()

    def __del__(self) -> None:
        try:
            if hasattr(self, "_doc") and not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass
