"""PDF parsing engine using PyMuPDF and PyMuPDF4LLM."""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import pymupdf4llm

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".epub", ".mobi", ".xps", ".cbz"}
)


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
    ) -> None:
        self._path = Path(os.path.abspath(os.path.expanduser(str(path))))
        self._doc_lock = threading.RLock()
        self._lock = self._doc_lock
        self._cache_lock = threading.Lock()
        self._closed = False
        self._max_text_cache = max(0, max_text_cache)
        self._max_image_cache = max(0, max_image_cache)
        self._cache: OrderedDict[int, str] = OrderedDict()
        self._image_cache: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._aspect_cache: dict[int, float] = {}
        self._toc_cache: tuple[TOCEntry, ...] | None = None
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

    def is_page_cached(self, page_num: int) -> bool:
        with self._cache_lock:
            return page_num in self._cache

    def is_image_cached(self, page_num: int, width: int) -> bool:
        with self._cache_lock:
            return (page_num, width) in self._image_cache

    def is_spread_image_cached(
        self,
        left_page: int,
        right_page: int,
        total_width: int,
        gutter_px: int = 12,
    ) -> bool:
        half_width = max(200, (total_width - gutter_px) // 2)
        return self.is_image_cached(left_page, half_width) and self.is_image_cached(
            right_page, half_width
        )

    def get_page_aspect_ratio(self, page_num: int) -> float:
        """Return width / height aspect ratio for *page_num* (cached)."""
        with self._cache_lock:
            if page_num in self._aspect_cache:
                return self._aspect_cache[page_num]

        with self._doc_lock:
            if self._closed or self._doc.is_closed:
                raise ValueError("document closed")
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

    def _extract_markdown_pages(self, pages: list[int]) -> str:
        """Extract Markdown for *pages*, falling back to plain text on error."""
        try:
            return pymupdf4llm.to_markdown(
                self._doc, pages=pages, use_ocr=False
            )
        except Exception:
            return "\n\n".join(self._doc[p].get_text("text") for p in pages)

    def get_page_markdown(self, page_num: int) -> str:
        """Return Markdown text for a single page (0-indexed)."""
        with self._cache_lock:
            if page_num in self._cache:
                self._cache.move_to_end(page_num)
                return self._cache[page_num]

        with self._doc_lock:
            if self._closed or self._doc.is_closed:
                raise ValueError("document closed")
            with self._cache_lock:
                if page_num in self._cache:
                    self._cache.move_to_end(page_num)
                    return self._cache[page_num]
            md = self._extract_markdown_pages([page_num])

        with self._cache_lock:
            if not self._closed and self._max_text_cache > 0:
                self._cache[page_num] = md
                self._cache.move_to_end(page_num)
                while len(self._cache) > self._max_text_cache:
                    self._cache.popitem(last=False)
        return md

    def get_toc(self) -> list[TOCEntry]:
        """Extract the document's table of contents."""
        toc_cache = self._toc_cache
        if toc_cache is not None:
            return list(toc_cache)
        with self._doc_lock:
            if self._closed or self._doc.is_closed:
                return []
            if self._toc_cache is None:
                raw_toc = self._doc.get_toc()
                self._toc_cache = tuple(
                    TOCEntry(level=level, title=title, page=page - 1)
                    for level, title, page in raw_toc
                )
            return list(self._toc_cache)

    def get_toc_outline(self, max_depth: int = 2) -> str:
        """Return a compact text outline of the TOC (for system prompt)."""
        entries = self.get_toc()
        lines: list[str] = []
        for e in entries:
            if e.level <= max_depth:
                indent = "  " * (e.level - 1)
                lines.append(f"{indent}- {e.title} (p.{e.page + 1})")
        return "\n".join(lines) if lines else "(no table of contents)"

    def get_section_for_page(self, page_num: int) -> str:
        """Return the chapter/section title that contains *page_num*."""
        entries = self.get_toc()
        current_section = ""
        for e in entries:
            if e.page < 0:
                continue
            if e.page <= page_num:
                current_section = e.title
            else:
                break
        return current_section

    def get_section_page_range(
        self, page_num: int, max_pages: int = 10
    ) -> tuple[int, int]:
        """Return [start, end) (0-indexed half-open) for the section containing *page_num*.

        The returned range is capped at *max_pages* and handles empty TOC or
        out-of-range page numbers cleanly.
        """
        total = self._page_count
        if total <= 0 or max_pages <= 0 or page_num < 0 or page_num >= total:
            return (0, 0)
        entries = self.get_toc()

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
        with self._lock:
            return self._doc[page_num].get_text()

    def get_full_text(self, max_pages: int | None = None) -> str:
        """Return Markdown text for the entire document (or first N pages)."""
        with self._doc_lock:
            if self._closed or self._doc.is_closed:
                raise ValueError("document closed")
            total = (
                min(max(0, max_pages), len(self._doc))
                if max_pages is not None
                else len(self._doc)
            )
            if total == 0:
                return ""
            return self._extract_markdown_pages(list(range(total)))

    def get_page_range_text(self, start: int, end: int) -> str:
        """Return Markdown for a range of pages [start, end) (0-indexed)."""
        with self._doc_lock:
            if self._closed or self._doc.is_closed:
                raise ValueError("document closed")
            start = max(0, start)
            end = min(end, len(self._doc))
            if start >= end:
                return ""
            return self._extract_markdown_pages(list(range(start, end)))

    def render_page_pixmap(self, page_num: int, width: int) -> pymupdf.Pixmap:
        """Rasterize a page to a Pixmap scaled to fit the given width in pixels."""
        with self._lock:
            page = self._doc[page_num]
            page_rect = page.rect
            zoom = width / page_rect.width if page_rect.width > 0 else 1.0
            mat = pymupdf.Matrix(zoom, zoom)
            return page.get_pixmap(matrix=mat, alpha=False)

    def render_page_image(self, page_num: int, width: int) -> Any:
        """Rasterize a page to a PIL image (pdf2image first, PyMuPDF fallback)."""
        cache_key = (page_num, width)
        with self._cache_lock:
            if self._closed:
                raise ValueError("document closed")
            if cache_key in self._image_cache:
                self._image_cache.move_to_end(cache_key)
                return self._image_cache[cache_key]

        image = (
            self._render_with_pdf2image(page_num, width)
            if self._path.suffix.lower() == ".pdf"
            else None
        )
        if image is None:
            from PIL import Image as PILImage

            with self._doc_lock:
                if self._closed or self._doc.is_closed:
                    raise ValueError("document closed")
                pix = self.render_page_pixmap(page_num, width)
                image = PILImage.frombytes(
                    "RGB", (pix.width, pix.height), bytes(pix.samples)
                )

        with self._cache_lock:
            if not self._closed and self._max_image_cache > 0:
                self._image_cache[cache_key] = image
                self._image_cache.move_to_end(cache_key)
                while len(self._image_cache) > self._max_image_cache:
                    self._image_cache.popitem(last=False)
        return image

    def render_spread_image(
        self,
        left_page: int,
        right_page: int,
        total_width: int,
        gutter_px: int = 12,
    ) -> Any:
        """Compose two adjacent pages side by side with a book spine gutter."""
        from PIL import Image as PILImage
        from PIL import ImageDraw

        half_width = max(200, (total_width - gutter_px) // 2)
        left_img = self.render_page_image(left_page, half_width)
        right_img = self.render_page_image(right_page, half_width)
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
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([x0, 0, x0 + 1, canvas_h - 1], fill=(18, 20, 24))
        return canvas

    def _render_with_pdf2image(self, page_num: int, width: int) -> Any | None:
        """Try Poppler-backed rendering via pdf2image for a single page."""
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
        if not query:
            return []

        pattern: re.Pattern[str] | None = None
        if regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                raise ValueError(f"Invalid regex: {exc}") from exc

        results: list[tuple[int, str]] = []
        with self._doc_lock:
            for i in range(len(self._doc)):
                page = self._doc[i]
                if pattern is not None:
                    text = page.get_text()
                    match = pattern.search(text)
                    if match:
                        results.append((i, _snippet_for_span(text, match.start(), match.end())))
                elif case_sensitive:
                    text = page.get_text()
                    idx = text.find(query)
                    if idx != -1:
                        results.append((i, _snippet_for_span(text, idx, idx + len(query))))
                else:
                    hits = page.search_for(query)
                    if hits:
                        text = page.get_text()
                        idx = text.lower().find(query.lower())
                        if idx == -1:
                            snippet = text[:80].replace("\n", " ")
                            results.append((i, f"...{snippet}..."))
                        else:
                            results.append((i, _snippet_for_span(text, idx, idx + len(query))))
        return results

    def close(self) -> None:
        with self._doc_lock:
            with self._cache_lock:
                if self._closed:
                    return
                self._closed = True
                self._cache.clear()
                self._image_cache.clear()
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
