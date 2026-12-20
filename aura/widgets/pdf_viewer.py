"""PDF content viewer widget with text and image rendering modes.

Supports AURA_RENDERER env var to force a specific graphics protocol:
    sixel   - Sixel (WezTerm, Windows Terminal 1.22+, iTerm2, xterm)
    tgp     - Kitty Terminal Graphics Protocol (Kitty)
    halfcell - Colored half-cell characters (any terminal)
    unicode - Unicode block characters (any terminal)
    auto    - Auto-detect best available (default)
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext, suppress
from enum import Enum
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, cast

from PIL import Image as PILImage
from rich.markup import escape as escape_markup
from textual.actions import SkipAction
from textual.app import App, ComposeResult
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.css.query import NoMatches
from textual.dom import NoActiveAppError
from textual.events import MouseScrollLeft, MouseScrollRight, Resize
from textual.geometry import Size
from textual.message import Message
from textual.reactive import reactive
from textual.scrollbar import ScrollDown, ScrollLeft, ScrollRight, ScrollTo, ScrollUp
from textual.widget import Widget
from textual.widgets import Label, Markdown, Static
from textual.widgets._markdown import MarkdownBlock

from aura.i18n import get_catalog, is_zh, t
from aura.pdf_engine import RECOLOR_MODES, PDFEngine, recolor_page_image
from aura.widgets.tgp_image import (
    encode_pil_png_base64,
    ensure_terminal_probed,
    is_sixel_image_class,
    is_tgp_image_class,
    make_optimized_image_class,
)

if TYPE_CHECKING:
    from textual.app import AwaitRemove
    from textual.timer import Timer
    from textual_image.widget._base import Image as _BaseImageWidget

    from aura.config import UIConfig

_RENDERER_OVERRIDE = os.environ.get("AURA_RENDERER", "auto").lower()
_INITIAL_RENDERER_OVERRIDE = _RENDERER_OVERRIDE
_make_stable_image_class = make_optimized_image_class
_RESOLVED_RAW_TI_IMAGE: type[_BaseImageWidget] | None = None
_RESOLVED_TI_IMAGE: type[_BaseImageWidget] | None = None


def _effective_renderer_override() -> str:
    if _RENDERER_OVERRIDE != _INITIAL_RENDERER_OVERRIDE:
        return _RENDERER_OVERRIDE.strip().lower()
    return os.environ.get("AURA_RENDERER", "auto").strip().lower()


def _select_image_widget(renderer_override: str | None = None) -> type[_BaseImageWidget]:
    """Select the textual-image widget class lazily with safe terminal probing.

    Explicit AURA_RENDERER override takes priority; otherwise safely detected
    terminal capabilities decide without blocking or crashing on non-TTY stdin.
    """
    override = (
        renderer_override.strip().lower()
        if renderer_override is not None
        else _effective_renderer_override()
    )
    caps = ensure_terminal_probed(override)
    if override == "sixel":
        from textual_image.widget.sixel import Image as SixelWidget

        return SixelWidget
    if override == "tgp":
        from textual_image.widget import TGPImage

        return TGPImage
    if override == "halfcell":
        from textual_image.widget import HalfcellImage

        return HalfcellImage
    if override == "unicode":
        from textual_image.widget import UnicodeImage

        return UnicodeImage

    is_tty = bool(sys.__stdout__ and sys.__stdout__.isatty())
    if is_tty and caps.sixel:
        from textual_image.widget.sixel import Image as SixelWidget

        return SixelWidget
    if is_tty and caps.tgp:
        from textual_image.widget import TGPImage

        return TGPImage
    if is_tty:
        from textual_image.widget import HalfcellImage

        return HalfcellImage
    from textual_image.widget import UnicodeImage

    return UnicodeImage


def _get_ti_image_class() -> type[_BaseImageWidget]:
    """Resolve and cache the optimized textual-image widget class on demand."""
    global _RESOLVED_RAW_TI_IMAGE, _RESOLVED_TI_IMAGE
    patched = globals().get("TIImage")
    if isinstance(patched, type):
        return patched
    if _RESOLVED_TI_IMAGE is None:
        _RESOLVED_RAW_TI_IMAGE = _select_image_widget()
        _RESOLVED_TI_IMAGE = make_optimized_image_class(_RESOLVED_RAW_TI_IMAGE)
        globals()["_RAW_TI_IMAGE"] = _RESOLVED_RAW_TI_IMAGE
        globals()["TIImage"] = _RESOLVED_TI_IMAGE
    return _RESOLVED_TI_IMAGE


def __getattr__(name: str) -> Any:
    if name == "TIImage":
        return _get_ti_image_class()
    if name == "_RAW_TI_IMAGE":
        _get_ti_image_class()
        return _RESOLVED_RAW_TI_IMAGE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _renderer_label(ti_cls: type[Any] | None = None) -> str:
    cls = _get_ti_image_class() if ti_cls is None else ti_cls
    if getattr(cls, "is_fast_tgp", False) or is_tgp_image_class(cls):
        return "TGP"
    if (
        getattr(cls, "is_optimized_sixel", False)
        or is_sixel_image_class(cls)
        or "sixel" in getattr(cls, "__module__", "").lower()
    ):
        return "SIXEL"
    renderable_mod = getattr(getattr(cls, "_Renderable", None), "__module__", "").lower()
    mro_names = " ".join(
        f"{getattr(base, '__module__', '')}.{getattr(base, '__name__', '')}".lower()
        for base in getattr(cls, "__mro__", (cls,))
    )
    if "halfcell" in renderable_mod or "halfcell" in mro_names:
        return "HALFCELL"
    if "unicode" in renderable_mod or "unicode" in mro_names:
        return "UNICODE"
    return "UNICODE"


class _LazyPDFImage(Widget):
    """Lightweight placeholder for ``#pdf-image`` that defers ``textual_image`` until IMAGE mode."""

    DEFAULT_CSS = """
    _LazyPDFImage {
        padding: 0;
        border: none;
    }
    _LazyPDFImage > Widget {
        width: 100%;
        height: 100%;
    }
    """

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._inner: Widget | None = None
        self._image: Any = None

    def compose(self) -> ComposeResult:
        if self._inner is not None:
            yield self._inner

    def ensure_delegate(self, ti_cls: type[Any] | None = None) -> Widget:
        cls: type[Any] = _get_ti_image_class() if ti_cls is None else ti_cls
        if self._inner is not None and type(self._inner) is cls:
            return self._inner
        if self._inner is not None:
            old = self._inner
            self._inner = None
            release = getattr(old, "release_resources", None)
            if callable(release):
                with suppress(Exception):
                    release()
            if old.parent is self:
                old.remove()
        self._inner = cls(self._image)
        if self.is_mounted:
            self.mount(self._inner)
        return self._inner

    @property
    def image(self) -> Any:
        if self._inner is not None:
            return getattr(self._inner, "image", self._image)
        return self._image

    @image.setter
    def image(self, value: Any) -> None:
        self._image = value
        if self._inner is None:
            if value is not None:
                self.ensure_delegate()
        else:
            cast(Any, self._inner).image = value
        self.refresh(layout=True)

    def _get_styled_size(self) -> tuple[str | int | None, str | int | None]:
        def _dim(dimension: str) -> str | int | None:
            style = getattr(self.styles, dimension)
            if style is None:
                return None
            if style.is_auto:
                return "auto"
            return int(getattr(self.content_size, dimension))

        return _dim("width"), _dim("height")

    def get_content_width(self, container: Size, viewport: Size) -> int:
        inner = self._inner
        if inner is None:
            return 0
        img_w = int(getattr(inner, "_image_width", 0))
        img_h = int(getattr(inner, "_image_height", 0))
        if img_w <= 0 or img_h <= 0:
            return 0
        ensure_terminal_probed()
        from textual_image._geometry import ImageSize
        from textual_image._terminal import get_cell_size

        styled_w, styled_h = self._get_styled_size()
        width, _ = ImageSize(img_w, img_h, width=styled_w, height=styled_h).get_cell_size(
            container.width, container.height or 2**32, get_cell_size()
        )
        return width

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        inner = self._inner
        if inner is None:
            return 0
        img_w = int(getattr(inner, "_image_width", 0))
        img_h = int(getattr(inner, "_image_height", 0))
        if img_w <= 0 or img_h <= 0:
            return 0
        ensure_terminal_probed()
        from textual_image._geometry import ImageSize
        from textual_image._terminal import get_cell_size

        styled_w, styled_h = self._get_styled_size()
        _, height = ImageSize(img_w, img_h, width=styled_w, height=styled_h).get_cell_size(
            width, container.height or 2**32, get_cell_size()
        )
        return height

    def flush_retired(self, *, immediate: bool = False) -> None:
        if self._inner is not None:
            flush = getattr(self._inner, "flush_retired", None)
            if callable(flush):
                with suppress(Exception):
                    flush(immediate=immediate)

    def on_hide(self) -> None:
        self.flush_retired()

    def release_resources(self) -> None:
        if self._inner is not None:
            release = getattr(self._inner, "release_resources", None)
            if callable(release):
                with suppress(Exception):
                    release()
        self._image = None

    def on_unmount(self) -> None:
        self.release_resources()


class ViewMode(Enum):
    TEXT = "text"
    IMAGE = "image"


class ScrollMode(Enum):
    PAGINATED = "paginated"
    CONTINUOUS = "continuous"


class PageLayout(Enum):
    SINGLE = "single"
    SPREAD = "spread"


class TextWidthMode(Enum):
    COMFORT = "comfort"
    FULL = "full"
    CUSTOM = "custom"


class ZoomMode(Enum):
    FIT_PAGE = "fit-page"
    FIT_WIDTH = "fit-width"
    FIT_HEIGHT = "fit-height"
    CUSTOM = "custom"


def spread_pages_for(page: int, total_pages: int, *, cover_page: bool = True) -> tuple[int, ...]:
    """Return 1 or 2 visible 0-indexed page numbers for the spread containing *page*."""
    if total_pages <= 0:
        return ()
    clamped = min(max(0, page), total_pages - 1)
    if cover_page:
        if clamped == 0:
            return (0,)
        left = clamped if clamped % 2 == 1 else clamped - 1
    else:
        left = clamped if clamped % 2 == 0 else clamped - 1
    if left + 1 < total_pages:
        return (left, left + 1)
    return (left,)


def next_spread_anchor(
    current_page: int, total_pages: int, *, cover_page: bool = True
) -> int | None:
    """Return the left-page anchor of the next spread, or None if at the end."""
    cur = spread_pages_for(current_page, total_pages, cover_page=cover_page)
    if not cur:
        return None
    nxt = cur[-1] + 1
    if nxt >= total_pages:
        return None
    nxt_spread = spread_pages_for(nxt, total_pages, cover_page=cover_page)
    return nxt_spread[0] if nxt_spread else None


def prev_spread_anchor(
    current_page: int, total_pages: int, *, cover_page: bool = True
) -> int | None:
    """Return the left-page anchor of the previous spread, or None if at the start."""
    cur = spread_pages_for(current_page, total_pages, cover_page=cover_page)
    if not cur or cur[0] <= 0:
        return None
    prv_spread = spread_pages_for(cur[0] - 1, total_pages, cover_page=cover_page)
    return prv_spread[0] if prv_spread else None


_MD_PROTECT_RE = re.compile(
    r"^[ \t]*(?P<fence_bt>`{3,})[^\n]*\n(?:[\s\S]*?\n)?[ \t]*(?P=fence_bt)`*[ \t]*(?=\n|$)"
    r"|^[ \t]*(?P<fence_tilde>~{3,})[^\n]*\n(?:[\s\S]*?\n)?[ \t]*(?P=fence_tilde)~*[ \t]*(?=\n|$)"
    r"|(?<!`)(?P<inline>`+)(?!`)[\s\S]*?(?<!`)(?P=inline)(?!`)"
    r"|<(?i:https?://|mailto:)[^>\n]+>"
    r"|\]\((?:[^()\n]|\([^)\n]*\))*\)"
    r"|^[ \t]*#{1,6}(?:[ \t]+|$)"
    r"|^[ \t]*(?:>[ \t]*)+(?:(?:[-*+]|\d+[.)])[ \t]+)?"
    r"|^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$"
    r"|^[ \t]*(?:[-*+]|\d+[.)])[ \t]+"
    r"|^(?=[ \t|:-]*\|)(?=[ \t|:-]*-)[ \t|:-]+$",
    re.MULTILINE,
)

_SCANNED_PAGE_HINT = (
    "> *No extractable text on this page — press `v` for Image Mode or ask AI with `/vision`.*"
)


def _all_scanned_page_hints() -> set[str]:
    pair = get_catalog().get("viewer.scanned_page_hint", ("", ""))
    return {s for s in (_SCANNED_PAGE_HINT, pair[0], pair[1], t("viewer.scanned_page_hint")) if s}


def _all_loading_page_texts() -> set[str]:
    pair = get_catalog().get("viewer.loading_page", ("", ""))
    return {s for s in ("Loading page...", pair[0], pair[1], t("viewer.loading_page")) if s}
_INTERNAL_PAGE_HREF_RE = re.compile(
    r"^(?:#(?:page[=:_.-]?|p[=:_.-]?)?|page:(?://)?)(\d+)(?:[&#?].*)?$",
    re.IGNORECASE,
)
_PAGE_SEP_LINE_RE = re.compile(r"^[ \t]*---[ \t]*Page[ \t]+\d+(?:[ \t]*/[ \t]*\d+)?[ \t]*---[ \t]*$")
_HR_LINE_RE = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$")
_CHAPTER_TITLE_MAX_LEN = 28


def _truncate_chapter_title(title: str, max_len: int = _CHAPTER_TITLE_MAX_LEN) -> str:
    clean = " ".join(title.split())
    if not clean or len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 1)].rstrip() + "…"


def _wrap_highlight_segment(text: str) -> str:
    if not text:
        return text
    if "`" in text:
        return f"**{text}**"
    return f"**`{text}`**"


@lru_cache(maxsize=32)
def _compile_search_pattern(
    query: str,
    case_sensitive: bool,
    regex: bool,
) -> re.Pattern[str] | None:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        return re.compile(query if regex else re.escape(query), flags)
    except re.error:
        return None


def highlight_markdown(
    markdown: str,
    query: str,
    *,
    case_sensitive: bool = False,
    regex: bool = False,
) -> str:
    """Highlight search matches in plain Markdown text without touching code or links."""
    if not markdown or not query:
        return markdown

    pattern = _compile_search_pattern(query, case_sensitive, regex)
    if pattern is None:
        return markdown
    # Fast-path non-regex queries only: regex anchors such as ^ can match the
    # start of an unprotected slice even when they do not match the full string.
    if not regex and not pattern.search(markdown):
        return markdown

    def _wrap(match: re.Match[str]) -> str:
        text = match.group(0)
        if not text:
            return text
        if "\n" not in text:
            return _wrap_highlight_segment(text)
        return "\n".join(
            _wrap_highlight_segment(line) if line.strip() else line for line in text.split("\n")
        )

    out: list[str] = []
    pos = 0
    for protected in _MD_PROTECT_RE.finditer(markdown):
        if protected.start() > pos:
            out.append(pattern.sub(_wrap, markdown[pos : protected.start()]))
        out.append(protected.group(0))
        pos = protected.end()
    if pos < len(markdown):
        out.append(pattern.sub(_wrap, markdown[pos:]))
    return "".join(out)


class PageIndicator(Static):
    _LAYOUT_LABEL_KEYS: dict[str, str] = {
        "1P": "viewer.layout_1p",
        "2P": "viewer.layout_2p",
        "2P·C": "viewer.layout_2p_cover",
        "2P→1P": "viewer.layout_2p_fallback",
    }
    _ZOOM_LABEL_KEYS: dict[str, str] = {
        "FIT-P": "viewer.fit_page",
        "FIT-W": "viewer.fit_width",
        "FIT-H": "viewer.fit_height",
    }

    page = reactive(0)
    end_page = reactive(-1)
    total = reactive(0)
    mode = reactive(ViewMode.TEXT)
    scroll_mode = reactive(ScrollMode.PAGINATED)
    layout_label = reactive("1P")
    bookmarked = reactive(False)
    zoom_label = reactive("FIT-P")
    text_width_label = reactive("FIT")
    search_status = reactive("")
    chapter_title: reactive[str] = reactive("")
    recolor_mode: reactive[str] = reactive("none")

    def _localized_layout_label(self) -> str:
        key = self._LAYOUT_LABEL_KEYS.get(self.layout_label)
        return t(key) if key else self.layout_label

    def _localized_zoom_label(self) -> str:
        key = self._ZOOM_LABEL_KEYS.get(self.zoom_label)
        return t(key) if key else self.zoom_label

    def _localized_text_width_label(self) -> str:
        raw = self.text_width_label
        if raw == "FIT":
            return t("viewer.fit_text")
        if is_zh() and raw.endswith("col") and raw[:-3].isdigit():
            return f"{raw[:-3]}列"
        return raw

    def refresh_language(self) -> None:
        """Refresh the indicator immediately using the active UI language."""
        self.refresh()

    def render(self) -> str:
        if self.total == 0:
            return t("viewer.no_file_loaded")
        eff_end = self.end_page if self.end_page > self.page else self.page
        pct = min(100, max(0, round(((eff_end + 1) / self.total) * 100)))
        if self.end_page > self.page:
            page_part = t(
                "viewer.page_range",
                start=self.page + 1,
                end=self.end_page + 1,
                total=self.total,
                pct=pct,
            )
        else:
            page_part = t(
                "viewer.page_single",
                page=self.page + 1,
                total=self.total,
                pct=pct,
            )
        chapter = _truncate_chapter_title(self.chapter_title)
        chapter_part = f"  {escape_markup(chapter)}" if chapter else ""
        if self.mode == ViewMode.TEXT:
            txt_tag = t("viewer.mode_txt")
            tw_label = self._localized_text_width_label()
            mode_label = f"{txt_tag} {tw_label}" if tw_label else txt_tag
            hint = t("viewer.hint_text")
        else:
            zm_label = self._localized_zoom_label()
            zoom = f" {zm_label}" if zm_label else ""
            mode_label = f"{_renderer_label()}{zoom}"
            hint = t("viewer.hint_image")
        if self.recolor_mode == "dark":
            recolor_part = f"  [{t('viewer.recolor_badge.dark')}]"
        elif self.recolor_mode == "sepia":
            recolor_part = f"  [{t('viewer.recolor_badge.sepia')}]"
        else:
            recolor_part = ""
        scroll_label = (
            t("viewer.scroll_continuous")
            if self.scroll_mode == ScrollMode.CONTINUOUS
            else t("viewer.scroll_page")
        )
        loc_layout = self._localized_layout_label()
        layout_part = f"  [{loc_layout}]" if loc_layout else ""
        bookmark_label = f"  {t('viewer.bookmark_badge')}" if self.bookmarked else ""
        search_label = f"  {self.search_status}" if self.search_status else ""
        return (
            f" {page_part}{chapter_part}"
            f"  [{mode_label}]{recolor_part}{layout_part}  [{scroll_label}]"
            f"{bookmark_label}{search_label}"
            f"  {hint} "
        )


class _ReaderScrollContainer(ScrollableContainer):
    """Scroll container with instant non-animated keyboard, wheel, and scrollbar tracking."""

    _SCROLL_LINE_STEP = 3

    def __init__(self, *children: Widget, **kwargs: Any) -> None:
        super().__init__(*children, **kwargs)
        self._pre_resize_scroll_ratios: tuple[float, float] | None = None
        self._pre_resize_scroll_y: float | None = None

    def _size_updated(
        self, size: Size, virtual_size: Size, container_size: Size, layout: bool = True
    ) -> bool:
        if (
            self._size.width > 0
            and self._size.height > 0
            and size != self._size
            and self._pre_resize_scroll_ratios is None
        ):
            max_x = self.max_scroll_x
            max_y = self.max_scroll_y
            rx = min(1.0, max(0.0, self.scroll_x / max_x)) if max_x > 0 else 0.0
            ry = min(1.0, max(0.0, self.scroll_y / max_y)) if max_y > 0 else 0.0
            self._pre_resize_scroll_ratios = (rx, ry)
            self._pre_resize_scroll_y = float(self.scroll_y)
        return super()._size_updated(size, virtual_size, container_size, layout=layout)

    def consume_pre_resize_ratios(self) -> tuple[float, float] | None:
        ratios = self._pre_resize_scroll_ratios
        self._pre_resize_scroll_ratios = None
        return ratios

    def consume_pre_resize_scroll_y(self) -> float | None:
        scroll_y = self._pre_resize_scroll_y
        self._pre_resize_scroll_y = None
        return scroll_y

    def clear_pre_resize_ratios(self) -> None:
        self._pre_resize_scroll_ratios = None
        self._pre_resize_scroll_y = None

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if round(old_value) != round(new_value):
            parent = self.parent
            if isinstance(parent, PDFViewer):
                parent._on_container_scrolled()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Keep Left/Right arrow keys bound to reader page-turning (use H/L or Shift+Left/Right to pan).
        if action in ("scroll_left", "scroll_right"):
            return False
        return True

    def action_scroll_up(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        self.scroll_relative(y=-self._SCROLL_LINE_STEP, animate=False, immediate=True)

    def action_scroll_down(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        self.scroll_relative(y=self._SCROLL_LINE_STEP, animate=False, immediate=True)

    def action_page_up(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        step = max(1, self.scrollable_content_region.height)
        self.scroll_relative(y=-step, animate=False, immediate=True)

    def action_page_down(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        step = max(1, self.scrollable_content_region.height)
        self.scroll_relative(y=step, animate=False, immediate=True)

    def action_page_left(self) -> None:
        if not self.allow_horizontal_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        step = max(1, self.scrollable_content_region.width)
        self.scroll_relative(x=-step, animate=False, immediate=True)

    def action_page_right(self) -> None:
        if not self.allow_horizontal_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        step = max(1, self.scrollable_content_region.width)
        self.scroll_relative(x=step, animate=False, immediate=True)

    def action_scroll_home(self) -> None:
        if not self._allow_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        self.scroll_home(animate=False, immediate=True, x_axis=self.scroll_y == 0)

    def action_scroll_end(self) -> None:
        if not self._allow_scroll:
            raise SkipAction()
        self.clear_pre_resize_ratios()
        self.scroll_end(
            animate=False,
            immediate=True,
            x_axis=self.is_vertical_scroll_end,
        )

    def _on_scroll_to(self, message: ScrollTo) -> None:
        if self._allow_scroll:
            self.clear_pre_resize_ratios()
            self.scroll_to(message.x, message.y, animate=False, immediate=True)
            message.prevent_default()
            message.stop()

    def _on_scroll_up(self, event: ScrollUp) -> None:
        if self.allow_vertical_scroll:
            self.clear_pre_resize_ratios()
            step = max(1, self.scrollable_content_region.height)
            self.scroll_relative(y=-step, animate=False, immediate=True)
            event.prevent_default()
            event.stop()

    def _on_scroll_down(self, event: ScrollDown) -> None:
        if self.allow_vertical_scroll:
            self.clear_pre_resize_ratios()
            step = max(1, self.scrollable_content_region.height)
            self.scroll_relative(y=step, animate=False, immediate=True)
            event.prevent_default()
            event.stop()

    def _on_scroll_left(self, event: ScrollLeft) -> None:
        if self.allow_horizontal_scroll:
            self.clear_pre_resize_ratios()
            step = max(1, self.scrollable_content_region.width)
            self.scroll_relative(x=-step, animate=False, immediate=True)
            event.prevent_default()
            event.stop()

    def _on_scroll_right(self, event: ScrollRight) -> None:
        if self.allow_horizontal_scroll:
            self.clear_pre_resize_ratios()
            step = max(1, self.scrollable_content_region.width)
            self.scroll_relative(x=step, animate=False, immediate=True)
            event.prevent_default()
            event.stop()

    def _on_mouse_scroll_left(self, event: MouseScrollLeft) -> None:
        if self.allow_horizontal_scroll:
            self.clear_pre_resize_ratios()
            if self._scroll_left_for_pointer(animate=False):
                event.prevent_default()
                event.stop()

    def _on_mouse_scroll_right(self, event: MouseScrollRight) -> None:
        if self.allow_horizontal_scroll:
            self.clear_pre_resize_ratios()
            if self._scroll_right_for_pointer(animate=False):
                event.prevent_default()
                event.stop()


class PDFViewer(Widget):
    """Main PDF content display with text/image, zoom, and single/spread modes.

    Supports single-page and book-spread layouts (toggled with ``d``),
    readable centered TEXT column widths / IMAGE fit & zoom controls
    (``+``/``-``/``0``/``f``), intra-page vertical & horizontal scrolling
    in single-page IMAGE mode, and continuous scroll for single-page TEXT & IMAGE (``c``).
    """

    _LOAD_AHEAD = 5
    _IMAGE_LOAD_AHEAD = 3
    _IMAGE_MAX_LOADED_PAGES = 12
    _MAX_JUMP_HISTORY = 100
    _MIN_ZOOM = 0.2
    _MAX_ZOOM = 1.0
    _ZOOM_STEP = 0.05
    _ZOOM_DEBOUNCE = 0.08
    _TGP_ZOOM_DEBOUNCE = 0.016
    _TGP_RESIZE_THROTTLE = 0.05
    _MAX_TGP_CELLS = 290
    _TEXT_WIDTH_MIN_RATIO = 0.5
    _TEXT_WIDTH_MAX_RATIO = 1.0
    _TEXT_WIDTH_STEP = 0.1
    _TEXT_COMFORT_MAX_COLS = 100
    _TEXT_COMFORT_RATIO = 0.8
    _TEXT_MIN_COLS = 40
    _SPREAD_TEXT_MIN_RATIO = 0.7
    _SPREAD_COMFORT_MAX_COLS = 180
    _SPREAD_COMFORT_RATIO = 0.9
    _IMAGE_SPREAD_MIN_RATIO = 0.60
    _IMAGE_SPREAD_MIN_COLS = 65
    _SINGLE_IMAGE_MIN_SQUEEZE = 0.65
    _PAN_STEP = 8

    DEFAULT_CSS = """
    PDFViewer {
        width: 1fr;
        height: 1fr;
    }
    PDFViewer #pdf-scroll {
        height: 1fr;
        align-horizontal: center;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 1;
        scrollbar-background: $background;
        scrollbar-background-hover: $background;
        scrollbar-background-active: $background;
    }
    PDFViewer #pdf-content,
    PDFViewer .page-markdown,
    PDFViewer .page-image {
        background: $surface;
    }
    PDFViewer #pdf-spread {
        width: 1fr;
        height: auto;
        background: $surface;
        display: none;
    }
    PDFViewer .spread-col {
        width: 1fr;
        height: auto;
    }
    PDFViewer #spread-gutter {
        width: 1;
        height: 100%;
        background: $panel;
        color: $text-muted;
        content-align: center middle;
    }
    PDFViewer #page-bar {
        dock: bottom;
        height: 1;
        background: $primary-background;
        color: $text;
        text-align: center;
    }
    PDFViewer #welcome-label {
        width: 100%;
        height: 100%;
        content-align: center middle;
        color: $text-muted;
    }
    PDFViewer .page-sep {
        text-align: center;
        color: $text-muted;
        margin: 1 0 0 0;
    }
    PDFViewer #pdf-image {
        width: auto;
        height: 100%;
    }
    """

    class PageChanged(Message):
        def __init__(self, page: int, total: int) -> None:
            super().__init__()
            self.page = page
            self.total = total

    class LayoutChanged(Message):
        """Posted when spread layout, cover pairing, or responsive fallback changes."""

    current_page: reactive[int] = reactive(0)
    view_mode: reactive[ViewMode] = reactive(ViewMode.TEXT)
    scroll_mode: reactive[ScrollMode] = reactive(ScrollMode.PAGINATED)
    page_layout: reactive[PageLayout] = reactive(PageLayout.SINGLE)

    def __init__(self) -> None:
        super().__init__()
        self._engine: PDFEngine | None = None
        self._loaded_pages: set[int] = set()
        self._loading_pages: set[int] = set()
        self._page_widgets: dict[int, tuple[Static, Widget]] = {}
        self._page_raw_images: dict[int, Any] = {}
        self._page_cell_sizes: dict[int, tuple[int, int]] = {}
        self._pending_removals: list[tuple[AwaitRemove, tuple[Widget, ...]]] = []
        self._pending_refresh_events: list[asyncio.Event] = []
        self._pending_scroll_target: int | None = None
        self._pinned_scroll_target: tuple[int, int] | None = None
        self._compensating_scroll: bool = False
        self._scroll_tracking_active: bool = False
        self._scroll_check_scheduled: bool = False
        self._scroll_event_seq: int = 0
        self._scheduled_scroll_seq: int = 0
        self._scroll_check_rearms: int = 0
        self._pending_render: bool = False
        self._render_seq: int = 0
        self._text_render_seq: int = 0
        self._image_render_seq: int = 0
        self._image_render_in_flight: bool = False
        self._image_render_pending: bool = False
        self._image_render_worker_token: int = 0
        self._scroll_load_seq: int = 0
        self._continuous_res_seq: int = 0
        self._last_continuous_render_width: int = 0
        self._resize_timer: Timer | None = None
        self._prefetch_timer: Timer | None = None
        self._prefetch_in_flight: bool = False
        self._prefetch_pending: bool = False
        self._scroll_timer: Timer | None = None
        self._zoom_timer: Timer | None = None
        self._last_image_width: int = 0
        self._pending_resize_width: int = 0
        self._last_viewport_height: int = 0
        self._last_image_size: tuple[int, int] = (0, 0)
        self._last_raw_image: Any = None
        self._last_image_aspect: float | None = None
        self._last_rendered_pages: tuple[int, ...] = ()
        self._reset_scroll_on_image_render: bool = True
        self._cached_cell_ar: float | None = None
        self._cached_cell_ar_fn: Any = None
        self._doc_spread_aspect_ratio: float | None = None
        self._doc_spread_ar_engine: PDFEngine | None = None
        self._cover_page: bool = True
        self._spread_min_width: int = 110
        self._default_page_layout: PageLayout = PageLayout.SINGLE
        self._default_text_width_mode: TextWidthMode = TextWidthMode.COMFORT
        self._default_text_width_ratio: float = 0.8
        self._default_zoom_mode: ZoomMode = ZoomMode.FIT_PAGE
        self._text_width_mode: TextWidthMode = TextWidthMode.COMFORT
        self._text_width_ratio: float = 0.8
        self._zoom_mode: ZoomMode = ZoomMode.FIT_PAGE
        self._zoom_scale: float = 1.0
        self._image_recolor: str = "none"
        self._chapter_title: str = ""
        self._last_effective_layout: PageLayout = PageLayout.SINGLE
        self._back_stack: list[int] = []
        self._forward_stack: list[int] = []
        self._search_query: str = ""
        self._search_case_sensitive: bool = False
        self._search_regex: bool = False
        self._loading_active: bool = False
        self._loading_custom_message: str | None = None

    @staticmethod
    def _format_page_sep(page_idx: int, total: int) -> str:
        return t("viewer.page_sep", page=page_idx + 1, total=total)

    def compose(self) -> ComposeResult:
        yield Label(t("viewer.welcome"), id="welcome-label")
        with _ReaderScrollContainer(id="pdf-scroll"):
            yield Markdown("", id="pdf-content")
            with Horizontal(id="pdf-spread"):
                with Vertical(id="spread-left-col", classes="spread-col"):
                    yield Static("", id="spread-left-sep", classes="page-sep")
                    yield Markdown("", id="pdf-spread-left")
                yield Static("│", id="spread-gutter")
                with Vertical(id="spread-right-col", classes="spread-col"):
                    yield Static("", id="spread-right-sep", classes="page-sep")
                    yield Markdown("", id="pdf-spread-right")
            yield _LazyPDFImage(id="pdf-image")
        yield PageIndicator(id="page-bar")

    def on_mount(self) -> None:
        self.query_one("#pdf-scroll").display = False
        self.query_one("#page-bar").display = False
        self.query_one("#pdf-image").display = False
        self.query_one("#pdf-content").display = False
        self.query_one("#pdf-spread").display = False
        self._scroll_timer = self.set_interval(0.2, self._check_scroll, pause=True)

    def _sync_scroll_timer(self, *, active: bool) -> None:
        self._scroll_tracking_active = active
        if not active:
            self._scroll_check_scheduled = False
            self._scroll_check_rearms = 0
        if self._scroll_timer is None:
            return
        if active:
            self._scroll_timer.resume()
        else:
            self._scroll_timer.pause()

    def on_unmount(self) -> None:
        self._scroll_tracking_active = False
        self._scroll_check_scheduled = False
        self._scroll_check_rearms = 0
        self._image_render_worker_token += 1
        self._image_render_in_flight = False
        self._image_render_pending = False
        self._scroll_load_seq += 1
        self._continuous_res_seq += 1
        for pair in list(self._page_widgets.values()):
            self._release_dynamic_widget(pair[1])
        self._page_raw_images.clear()
        self._last_raw_image = None
        if self._scroll_timer is not None:
            self._scroll_timer.stop()
            self._scroll_timer = None
        self._stop_timers()
        self._wake_refresh_waiters()

    def _wake_refresh_waiters(self) -> None:
        for event in self._pending_refresh_events:
            event.set()
        self._pending_refresh_events.clear()

    def _stop_timers(self) -> None:
        if self._resize_timer is not None:
            self._resize_timer.stop()
            self._resize_timer = None
        self._pending_resize_width = 0
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
            self._prefetch_timer = None
        self._prefetch_pending = False
        if self._zoom_timer is not None:
            self._zoom_timer.stop()
            self._zoom_timer = None

    def _get_app(self) -> App | None:
        try:
            app = self.app
        except NoActiveAppError:
            return None
        if isinstance(app, App) and not self.is_mounted:
            return None
        return app

    def _viewport_dimensions(self) -> tuple[int, int]:
        """Return (cols, rows) of #pdf-scroll, falling back to self.size."""
        try:
            scroll = self.query_one("#pdf-scroll")
            w = scroll.size.width
            h = scroll.size.height
            if w > 0:
                return (w, h)
        except Exception:
            pass
        w, h = self.size.width, self.size.height
        if h > 1:
            with suppress(Exception):
                if self.query_one("#page-bar").display:
                    h -= 1
        return (w, h)

    def _natural_visible_aspect_ratio(
        self,
        visible: tuple[int, ...] | None = None,
        *,
        total_width: int | None = None,
    ) -> float:
        """Return unscaled natural width/height aspect ratio of visible page(s)."""
        vis = self.get_visible_pages() if visible is None else visible
        if self._engine and self._engine.page_count > 0 and vis:
            try:
                if len(vis) == 2:
                    if total_width is not None and hasattr(self._engine, "get_spread_aspect_ratio"):
                        return float(
                            self._engine.get_spread_aspect_ratio(vis[0], vis[1], total_width)
                        )
                    return 2.0 * min(
                        self._engine.get_page_aspect_ratio(vis[0]),
                        self._engine.get_page_aspect_ratio(vis[1]),
                    )
                return self._engine.get_page_aspect_ratio(vis[0])
            except Exception:
                pass
        return 2.0 * 0.707 if len(vis) == 2 else 0.707

    def _ideal_spread_aspect_ratio(self) -> float:
        """Return document-stable spread width/height ratio from page metadata."""
        if self._doc_spread_aspect_ratio is not None and self._doc_spread_ar_engine is self._engine:
            return self._doc_spread_aspect_ratio
        if self._engine and self._engine.page_count > 0:
            try:
                sample_count = min(5, self._engine.page_count)
                ratios = sorted(self._engine.get_page_aspect_ratio(i) for i in range(sample_count))
                value = 2.0 * ratios[len(ratios) // 2]
                self._doc_spread_aspect_ratio = value
                self._doc_spread_ar_engine = self._engine
                return value
            except Exception:
                pass
        return 2.0 * 0.707

    def _effective_spread_min_width(self, rows: int = 0) -> int:
        """Return minimum columns before SPREAD falls back to 2P→1P."""
        if self.view_mode != ViewMode.IMAGE:
            return self._spread_min_width
        if rows <= 0:
            _, rows = self._viewport_dimensions()
        if rows > 0:
            ratio_min = math.ceil(
                rows
                * self._ideal_spread_aspect_ratio()
                * self._get_cell_aspect_ratio()
                * self._IMAGE_SPREAD_MIN_RATIO
            )
            image_min = max(self._IMAGE_SPREAD_MIN_COLS, ratio_min)
        else:
            image_min = self._IMAGE_SPREAD_MIN_COLS
        return min(self._spread_min_width, image_min)

    @property
    def effective_spread_min_width(self) -> int:
        """Minimum columns required for SPREAD in the active view mode."""
        return self._effective_spread_min_width()

    @property
    def effective_layout(self) -> PageLayout:
        """Actual layout after responsive narrow-screen fallback."""
        if self.page_layout != PageLayout.SPREAD:
            return PageLayout.SINGLE
        cols, rows = self._viewport_dimensions()
        if cols > 0 and cols < self._effective_spread_min_width(rows):
            return PageLayout.SINGLE
        return PageLayout.SPREAD

    @property
    def effective_scroll_mode(self) -> ScrollMode:
        """Actual scroll mode (continuous scrolling applies to single-page TEXT and IMAGE)."""
        if self.scroll_mode == ScrollMode.CONTINUOUS and self.effective_layout == PageLayout.SINGLE:
            return ScrollMode.CONTINUOUS
        return ScrollMode.PAGINATED

    @property
    def cover_page(self) -> bool:
        return self._cover_page

    def _spread_anchor(self, page: int, *, layout: PageLayout | None = None) -> int:
        """Normalize *page* to the left-page anchor when in SPREAD layout."""
        if not self._engine or self._engine.page_count <= 0:
            return page
        eff = self.effective_layout if layout is None else layout
        if eff == PageLayout.SPREAD:
            spread = spread_pages_for(page, self._engine.page_count, cover_page=self._cover_page)
            if spread:
                return spread[0]
        return page

    def _apply_search_highlight(self, markdown: str) -> str:
        """Apply active search highlight (if any) to *markdown*."""
        if not self._search_query:
            return markdown
        return highlight_markdown(
            markdown,
            self._search_query,
            case_sensitive=self._search_case_sensitive,
            regex=self._search_regex,
        )

    def _format_display_markdown(self, markdown: str) -> str:
        """Return Markdown for display, showing a scanned-page hint when blank."""
        if not markdown.strip() and self._engine is not None and self._engine.page_count > 0:
            return t("viewer.scanned_page_hint")
        return self._apply_search_highlight(markdown)

    @staticmethod
    def _prepare_display_image(raw_img: Any, recolor_mode: str, *, preencode: bool = False) -> Any:
        """Apply active LUT recolor mode (and optional fast-TGP PNG pre-encode) to *raw_img*."""
        img = (
            recolor_page_image(raw_img, recolor_mode)
            if isinstance(raw_img, PILImage.Image)
            else raw_img
        )
        if preencode and isinstance(img, PILImage.Image):
            encode_pil_png_base64(img)
        return img

    @property
    def image_recolor(self) -> str:
        return self._image_recolor

    @image_recolor.setter
    def image_recolor(self, mode: str) -> None:
        self.set_image_recolor(mode)

    def set_image_recolor(self, mode: str) -> None:
        """Set active image recolor mode ('none' | 'dark' | 'sepia') and refresh active images."""
        normalized = str(mode).strip().lower()
        if normalized not in RECOLOR_MODES:
            normalized = "none"
        if normalized == self._image_recolor:
            self._sync_indicators()
            return
        self._image_recolor = normalized
        self._sync_indicators()
        if (
            not self.is_mounted
            or not self._engine
            or self._engine.page_count <= 0
            or self.view_mode != ViewMode.IMAGE
        ):
            return
        preencode = bool(getattr(_get_ti_image_class(), "is_fast_tgp", False))
        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            for p, (_, widget) in list(self._page_widgets.items()):
                raw_img = self._page_raw_images.get(p)
                if raw_img is not None and widget.parent is not None:
                    cast(Any, widget).image = self._prepare_display_image(
                        raw_img, normalized, preencode=preencode
                    )
            return
        try:
            img_widget = self.query_one("#pdf-image", _LazyPDFImage)
        except NoMatches:
            return
        if self._last_raw_image is not None and self._last_rendered_pages == self.get_visible_pages():
            img_widget.image = self._prepare_display_image(
                self._last_raw_image, normalized, preencode=preencode
            )
        elif img_widget.display:
            self._schedule_image_render()

    def cycle_image_recolor(self) -> str:
        """Cycle image recolor mode ('none' -> 'dark' -> 'sepia' -> 'none') and return new mode."""
        idx = RECOLOR_MODES.index(self._image_recolor) if self._image_recolor in RECOLOR_MODES else 0
        next_mode = RECOLOR_MODES[(idx + 1) % len(RECOLOR_MODES)]
        self.set_image_recolor(next_mode)
        return self._image_recolor

    def set_chapter_title(self, title: str) -> None:
        """Update active TOC chapter title shown in PageIndicator (truncated cleanly)."""
        self._chapter_title = _truncate_chapter_title(title)
        if self.is_mounted:
            with suppress(NoMatches):
                self.query_one(PageIndicator).chapter_title = self._chapter_title

    def get_visible_pages(self) -> tuple[int, ...]:
        """Return 0-indexed page numbers currently shown in the viewport."""
        if not self._engine or self._engine.page_count <= 0:
            return ()
        total = self._engine.page_count
        if self.effective_layout == PageLayout.SPREAD:
            return spread_pages_for(self.current_page, total, cover_page=self._cover_page)
        return (min(max(0, self.current_page), total - 1),)

    def get_visible_page_label(self) -> str:
        """Return compact label like 'p.1' or 'p.2-3' for headers and sidebars."""
        visible = self.get_visible_pages()
        if not visible:
            return ""
        if len(visible) == 2:
            return f"p.{visible[0] + 1}-{visible[1] + 1}"
        return f"p.{visible[0] + 1}"

    def configure_defaults(self, ui_config: UIConfig) -> None:
        """Apply default reader layout and zoom preferences from UIConfig."""
        self._cover_page = bool(ui_config.spread_cover_page)
        self._spread_min_width = max(60, min(300, int(ui_config.spread_min_width)))
        self._default_page_layout = (
            PageLayout.SPREAD if ui_config.default_layout == "spread" else PageLayout.SINGLE
        )

        raw_tw = str(ui_config.text_width).strip().lower()
        if raw_tw == "full":
            self._default_text_width_mode = TextWidthMode.FULL
            self._default_text_width_ratio = 1.0
        elif raw_tw == "comfort":
            self._default_text_width_mode = TextWidthMode.COMFORT
            self._default_text_width_ratio = self._TEXT_COMFORT_RATIO
        elif raw_tw.isdigit():
            pct = max(50, min(100, int(raw_tw)))
            self._default_text_width_mode = TextWidthMode.CUSTOM
            self._default_text_width_ratio = round(pct / 100.0, 2)
        else:
            self._default_text_width_mode = TextWidthMode.COMFORT
            self._default_text_width_ratio = self._TEXT_COMFORT_RATIO

        fit_map = {
            "fit-page": ZoomMode.FIT_PAGE,
            "fit-width": ZoomMode.FIT_WIDTH,
            "fit-height": ZoomMode.FIT_HEIGHT,
        }
        self._default_zoom_mode = fit_map.get(ui_config.image_fit, ZoomMode.FIT_PAGE)
        raw_recolor = str(getattr(ui_config, "image_recolor", self._image_recolor)).strip().lower()
        self._image_recolor = raw_recolor if raw_recolor in RECOLOR_MODES else "none"

        self._text_width_mode = self._default_text_width_mode
        self._text_width_ratio = self._default_text_width_ratio
        self._zoom_mode = self._default_zoom_mode
        self._zoom_scale = 1.0
        self.page_layout = self._default_page_layout
        self._last_effective_layout = self.effective_layout
        if self.is_mounted:
            if self.view_mode == ViewMode.TEXT:
                self._apply_text_width_styles()
            self._sync_indicators()

    def _compute_text_width(self, cols: int, *, spread: bool = False) -> int | str:
        """Return Textual width value ('1fr' or integer columns) for TEXT mode."""
        if cols <= 0 or self._text_width_mode == TextWidthMode.FULL:
            return "1fr"
        if self._text_width_mode == TextWidthMode.COMFORT:
            if spread:
                if cols <= 120:
                    return "1fr"
                target = round(cols * self._SPREAD_COMFORT_RATIO)
                return min(cols, max(100, min(self._SPREAD_COMFORT_MAX_COLS, target)))
            if cols <= 90:
                return "1fr"
            target = round(cols * self._TEXT_COMFORT_RATIO)
            return min(cols, max(self._TEXT_MIN_COLS, min(self._TEXT_COMFORT_MAX_COLS, target)))

        min_r = self._SPREAD_TEXT_MIN_RATIO if spread else self._TEXT_WIDTH_MIN_RATIO
        ratio = max(min_r, min(self._TEXT_WIDTH_MAX_RATIO, self._text_width_ratio))
        if ratio >= 1.0:
            return "1fr"
        min_cols = 80 if spread else self._TEXT_MIN_COLS
        return min(cols, max(min_cols, int(round(cols * ratio))))

    def _apply_text_width_styles(self) -> None:
        """Apply readable page width and centering to TEXT widgets."""
        if not self.is_mounted:
            return
        cols, _ = self._viewport_dimensions()
        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        scroll.styles.align_horizontal = "center"

        single_width = self._compute_text_width(cols, spread=False)
        spread_width = self._compute_text_width(cols, spread=True)
        self.query_one("#pdf-content", Markdown).styles.width = single_width
        self.query_one("#pdf-spread").styles.width = spread_width
        for child in scroll.children:
            if child.has_class("page-markdown") or child.has_class("page-sep"):
                child.styles.width = single_width

    def _get_image_render_width(
        self, *, spread: bool | None = None, cols: int | None = None
    ) -> int:
        if cols is None:
            cols, _ = self._viewport_dimensions()
        if spread is None:
            spread = (
                len(self.get_visible_pages()) == 2
                if self._engine
                else self.effective_layout == PageLayout.SPREAD
            )
        return max(1200, cols * 12) if spread else max(800, cols * 10)

    def _compressed_boosted_render_width(
        self,
        visible: tuple[int, ...],
        rows: int,
        base_ar: float,
        *,
        cols: int | None = None,
    ) -> int:
        is_spread = len(visible) == 2
        render_width = self._get_image_render_width(spread=is_spread, cols=cols)
        if rows > 0:
            ideal_cols = round(rows * base_ar * self._get_cell_aspect_ratio())
            cap = 2400 if is_spread else 1600
            render_width = max(render_width, min(cap, ideal_cols * 16))
        return render_width

    def _resolve_image_dimensions(self, img_w: int = 0, img_h: int = 0) -> tuple[int, int]:
        if img_w > 0 and img_h > 0:
            return (img_w, img_h)
        if self.effective_scroll_mode != ScrollMode.CONTINUOUS:
            last_w, last_h = self._last_image_size
            if last_w > 0 and last_h > 0:
                return (last_w, last_h)
        if self._engine and self._engine.page_count > 0:
            visible = self.get_visible_pages()
            if visible:
                try:
                    ar = self._natural_visible_aspect_ratio(visible)
                    return (max(1, int(round(ar * 1000))), 1000)
                except Exception:
                    pass
        return (0, 0)

    def _get_active_image_widget(self) -> Widget | None:
        if self.view_mode == ViewMode.IMAGE and self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            pair = self._page_widgets.get(self.current_page)
            if pair is not None and pair[1].parent is not None:
                return pair[1]
            return None
        try:
            return self.query_one("#pdf-image", _LazyPDFImage)
        except Exception:
            return None

    @staticmethod
    def _cell_aspect_ratio() -> float:
        """Return exact terminal cell height / width ratio (fallback 2.0)."""
        try:
            if sys.__stdout__ and sys.__stdout__.isatty():
                from textual_image._terminal import get_tiocgwinsz

                rows, cols, px_w, px_h = get_tiocgwinsz()
                if rows > 0 and cols > 0 and px_w > 0 and px_h > 0:
                    return (px_h / rows) / (px_w / cols)
        except Exception:
            pass
        try:
            cs = ensure_terminal_probed().cell_size
            if cs.width > 0 and cs.height > 0:
                return float(cs.height) / float(cs.width)
        except Exception:
            pass
        return 2.0

    def _get_cell_aspect_ratio(self) -> float:
        """Return cached terminal cell height / width ratio (invalidated on resize)."""
        fn = self._cell_aspect_ratio
        if self._cached_cell_ar is None or self._cached_cell_ar_fn is not fn:
            self._cached_cell_ar = fn()
            self._cached_cell_ar_fn = fn
        return self._cached_cell_ar

    def _image_fit_page_binds_width(
        self,
        cols: int = 0,
        rows: int = 0,
        img_w: int = 0,
        img_h: int = 0,
    ) -> bool:
        if cols <= 0 or rows <= 0:
            vp_cols, vp_rows = self._viewport_dimensions()
            if cols <= 0:
                cols = vp_cols
            if rows <= 0:
                rows = vp_rows
        rw, rh = self._resolve_image_dimensions(img_w, img_h)
        if rw <= 0 or rh <= 0 or cols <= 0 or rows <= 0:
            return False
        return (rows * (rw / rh) * self._get_cell_aspect_ratio()) > cols

    def _fit_page_width_ratio(self) -> float:
        cols, rows = self._viewport_dimensions()
        try:
            avail_cols = self._stable_image_cols(cols, self.query_one("#pdf-scroll"))
        except Exception:
            avail_cols = cols
        if cols <= 0 or self._image_fit_page_binds_width(avail_cols or cols, rows):
            return 1.0
        if self._zoom_mode == ZoomMode.FIT_PAGE:
            active_img = self._get_active_image_widget()
            if active_img is not None:
                rendered_w = active_img.region.width
                if avail_cols > 0 and rendered_w >= avail_cols:
                    return 1.0
                if rendered_w > 0:
                    return min(1.0, max(0.05, rendered_w / cols))
        rw, rh = self._resolve_image_dimensions()
        if rw > 0 and rh > 0 and rows > 0:
            est_w = rows * (rw / rh) * self._get_cell_aspect_ratio()
            if avail_cols > 0 and est_w >= avail_cols - 1e-6:
                return 1.0
            return min(1.0, max(0.05, est_w / cols))
        return 1.0

    def _clamp_image_cols(self, target_cols: int, rw: int, rh: int) -> int:
        clamped = min(target_cols, self._MAX_TGP_CELLS)
        if rw > 0 and rh > 0:
            max_w_from_h = max(
                20, int(self._MAX_TGP_CELLS * (rw / rh) * self._get_cell_aspect_ratio())
            )
            clamped = min(clamped, max_w_from_h)
        return max(1, clamped)

    def _estimate_image_rows(self, target_cols: int, rw: int, rh: int) -> int | str:
        if target_cols <= 0 or rw <= 0 or rh <= 0:
            return "auto"
        est_rows = max(1, round((target_cols / self._get_cell_aspect_ratio()) * (rh / rw)))
        return min(est_rows, self._MAX_TGP_CELLS)

    @staticmethod
    def _stable_image_cols(cols: int, scroll: Widget) -> int:
        if cols <= 20:
            return cols
        sb_v = int(getattr(scroll.styles, "scrollbar_size_vertical", 2) or 0)
        if sb_v <= 0:
            return cols
        return max(20, cols - sb_v)

    def _compressed_image_target_aspect(
        self,
        cols: int,
        rows: int,
        *,
        visible: tuple[int, ...] | None = None,
    ) -> float | None:
        """Return None so rendered pages always preserve their true natural aspect ratio."""
        return None

    def _effective_image_zoom_scale(self) -> float:
        if self._zoom_mode == ZoomMode.CUSTOM:
            return self._zoom_scale
        if self._zoom_mode == ZoomMode.FIT_WIDTH:
            return 1.0
        cols, rows = self._viewport_dimensions()
        if cols <= 0:
            return 1.0
        if self._zoom_mode == ZoomMode.FIT_PAGE:
            return self._fit_page_width_ratio()
        active_img = self._get_active_image_widget()
        if active_img is not None and active_img.region.width > 0:
            return active_img.region.width / cols
        rw, rh = self._resolve_image_dimensions()
        if rw > 0 and rh > 0 and rows > 0:
            return (rows * (rw / rh) * self._get_cell_aspect_ratio()) / cols
        return 1.0

    @staticmethod
    def _capture_scroll_ratios(scroll: Widget) -> tuple[float, float]:
        max_x = scroll.max_scroll_x
        max_y = scroll.max_scroll_y
        ratio_x = min(1.0, max(0.0, scroll.scroll_x / max_x)) if max_x > 0 else 0.0
        ratio_y = min(1.0, max(0.0, scroll.scroll_y / max_y)) if max_y > 0 else 0.0
        return (ratio_x, ratio_y)

    def _sync_image_scroll_position(
        self,
        scroll: Widget,
        cols: int,
        rows: int,
        target_w: int,
        target_h: int,
        *,
        ratio_x: float = 0.0,
        ratio_y: float = 0.0,
        reset: bool = False,
    ) -> None:
        if reset or self._zoom_mode == ZoomMode.FIT_PAGE:
            if isinstance(scroll, _ReaderScrollContainer):
                scroll.clear_pre_resize_ratios()
            if scroll.scroll_x != 0 or scroll.scroll_y != 0:
                scroll.scroll_to(x=0, y=0, animate=False, force=True, immediate=True)
            return
        if ratio_x <= 0.0 and ratio_y <= 0.0 and scroll.scroll_x == 0 and scroll.scroll_y == 0:
            return
        vp_cols = cols if cols > 0 else scroll.size.width
        vp_rows = rows if rows > 0 else scroll.size.height
        avail_w = self._stable_image_cols(vp_cols, scroll) if vp_cols > 0 else 0
        has_h_scroll = avail_w > 0 and target_w > avail_w
        sb_h = (
            int(getattr(scroll.styles, "scrollbar_size_horizontal", 1) or 0) if has_h_scroll else 0
        )
        avail_h = max(1, vp_rows - sb_h) if vp_rows > 0 else 0
        if target_w > 0 and target_h > 0 and avail_w > 0 and avail_h > 0:
            new_max_x = max(0, target_w - avail_w)
            new_max_y = max(0, target_h - avail_h)
            target_x = round(ratio_x * new_max_x)
            target_y = round(ratio_y * new_max_y)
            cur_region = scroll.scrollable_content_region
            scroll.virtual_size = Size(
                max(avail_w, target_w, cur_region.width + target_x),
                max(avail_h, target_h, cur_region.height + target_y),
            )
            scroll._refresh_scrollbars()
            scroll.scroll_to(
                x=target_x,
                y=target_y,
                animate=False,
                force=True,
                immediate=True,
            )

    def _apply_image_zoom_styles(
        self,
        cols: int,
        rows: int = 0,
        img_w: int = 0,
        img_h: int = 0,
    ) -> tuple[int, int]:
        try:
            img_widget = self.query_one("#pdf-image", _LazyPDFImage)
            scroll = self.query_one("#pdf-scroll")
        except Exception:
            return (0, 0)

        rw, rh = self._resolve_image_dimensions(img_w, img_h)
        if rows <= 0:
            rows = scroll.size.height

        scroll.styles.scrollbar_gutter = "stable"
        content_cols = self._stable_image_cols(cols, scroll) if cols > 0 else 0

        compressed_ar = self._compressed_image_target_aspect(cols, rows)
        if compressed_ar is not None:
            avail = content_cols or cols
            avail_rows = min(rows, self._MAX_TGP_CELLS)
            clamped_cols = min(avail, self._MAX_TGP_CELLS)
            box_ar = (
                clamped_cols / (avail_rows * self._get_cell_aspect_ratio())
                if avail_rows > 0
                else compressed_ar
            )
            img_widget.styles.width = clamped_cols if clamped_cols < avail else "1fr"
            if compressed_ar <= box_ar + 1e-3:
                est_h: int | str = avail_rows
            else:
                est_h = self._estimate_image_rows(
                    clamped_cols, max(1, round(compressed_ar * 10000)), 10000
                )
            img_widget.styles.height = est_h
            scroll.styles.align_horizontal = "center"
            return (clamped_cols, est_h if isinstance(est_h, int) else 0)

        resolved_w = 0
        resolved_h = 0
        if self._zoom_mode == ZoomMode.FIT_PAGE:
            if self._image_fit_page_binds_width(content_cols or cols, rows, rw, rh):
                avail = content_cols or cols
                if avail > 0:
                    clamped = self._clamp_image_cols(avail, rw, rh)
                    est_h = self._estimate_image_rows(clamped, rw, rh)
                    img_widget.styles.width = clamped if clamped < avail else "1fr"
                    img_widget.styles.height = est_h
                    resolved_w = clamped
                    resolved_h = est_h if isinstance(est_h, int) else 0
                else:
                    img_widget.styles.width = "1fr"
                    img_widget.styles.height = "auto"
            else:
                avail_rows = min(rows, self._MAX_TGP_CELLS) if rows > 0 else 0
                if avail_rows > 0 and rw > 0 and rh > 0:
                    raw_cols = max(
                        1,
                        round(avail_rows * (rw / rh) * self._get_cell_aspect_ratio()),
                    )
                    if content_cols > 0:
                        raw_cols = min(content_cols, raw_cols)
                    target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                    img_widget.styles.width = target_cols
                    img_widget.styles.height = avail_rows
                    resolved_w = target_cols
                    resolved_h = avail_rows
                elif rows > self._MAX_TGP_CELLS:
                    img_widget.styles.width = "auto"
                    img_widget.styles.height = self._MAX_TGP_CELLS
                    resolved_h = self._MAX_TGP_CELLS
                else:
                    img_widget.styles.width = "auto"
                    img_widget.styles.height = "100%"
                    resolved_h = max(0, rows)
            scroll.styles.align_horizontal = "center"
        elif self._zoom_mode == ZoomMode.FIT_HEIGHT:
            if (
                cols > 0
                and rows > 0
                and rw > 0
                and rh > 0
                and self._image_fit_page_binds_width(content_cols or cols, rows, rw, rh)
            ):
                avail_rows = max(1, min(rows - 1, self._MAX_TGP_CELLS))
                raw_cols = max(
                    cols + 1,
                    int(round(avail_rows * (rw / rh) * self._get_cell_aspect_ratio())),
                )
                target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                est_h = self._estimate_image_rows(target_cols, rw, rh)
                img_widget.styles.width = target_cols
                img_widget.styles.height = est_h
                avail_for_align = content_cols if content_cols > 0 else cols
                scroll.styles.align_horizontal = (
                    "left" if target_cols > avail_for_align else "center"
                )
                resolved_w = target_cols
                resolved_h = est_h if isinstance(est_h, int) else 0
            else:
                avail_rows = min(rows, self._MAX_TGP_CELLS) if rows > 0 else 0
                if avail_rows > 0 and rw > 0 and rh > 0:
                    raw_cols = max(
                        1,
                        round(avail_rows * (rw / rh) * self._get_cell_aspect_ratio()),
                    )
                    if content_cols > 0:
                        raw_cols = min(content_cols, raw_cols)
                    target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                    img_widget.styles.width = target_cols
                    img_widget.styles.height = avail_rows
                    resolved_w = target_cols
                    resolved_h = avail_rows
                elif rows > self._MAX_TGP_CELLS:
                    img_widget.styles.width = "auto"
                    img_widget.styles.height = self._MAX_TGP_CELLS
                    resolved_h = self._MAX_TGP_CELLS
                else:
                    img_widget.styles.width = "auto"
                    img_widget.styles.height = "100%"
                    resolved_h = max(0, rows)
                scroll.styles.align_horizontal = "center"
        elif self._zoom_mode == ZoomMode.CUSTOM:
            base_cols = cols if cols > 0 else 80
            clamped_scale = max(self._MIN_ZOOM, min(self._MAX_ZOOM, self._zoom_scale))
            raw_cols = max(20, int(round(base_cols * clamped_scale)))
            if content_cols > 0:
                raw_cols = min(content_cols, raw_cols)
            target_cols = self._clamp_image_cols(raw_cols, rw, rh)
            est_h = self._estimate_image_rows(target_cols, rw, rh)
            img_widget.styles.width = target_cols
            img_widget.styles.height = est_h
            scroll.styles.align_horizontal = "center"
            resolved_w = target_cols
            resolved_h = est_h if isinstance(est_h, int) else 0
        else:
            if cols > 0:
                avail = content_cols if content_cols > 0 else cols
                clamped = self._clamp_image_cols(avail, rw, rh)
                est_h = self._estimate_image_rows(clamped, rw, rh)
                img_widget.styles.width = clamped if clamped < cols else "1fr"
                img_widget.styles.height = est_h
                resolved_w = clamped
                resolved_h = est_h if isinstance(est_h, int) else 0
            else:
                img_widget.styles.width = "1fr"
                img_widget.styles.height = "auto"
            scroll.styles.align_horizontal = "center"
        return (resolved_w, resolved_h)

    def _continuous_load_ahead(self) -> int:
        return self._IMAGE_LOAD_AHEAD if self.view_mode == ViewMode.IMAGE else self._LOAD_AHEAD

    def _compute_continuous_page_cell_size(
        self,
        page_num: int,
        cols: int,
        rows: int,
        content_cols: int,
    ) -> tuple[int, int]:
        """Compute deterministic (width, height) cell box for *page_num* in IMAGE+CONTINUOUS."""
        nat_ar = 0.707
        if self._engine and 0 <= page_num < self._engine.page_count:
            with suppress(Exception):
                nat_ar = max(0.05, float(self._engine.get_page_aspect_ratio(page_num)))
        rw = max(1, round(nat_ar * 10000))
        rh = 10000
        avail_cols = content_cols if content_cols > 0 else (cols if cols > 0 else 80)
        avail_rows = max(1, min(rows if rows > 0 else 24, self._MAX_TGP_CELLS))

        if self._zoom_mode == ZoomMode.FIT_PAGE:
            if self._image_fit_page_binds_width(avail_cols, avail_rows, rw, rh):
                target_cols = self._clamp_image_cols(avail_cols, rw, rh)
                est_h = self._estimate_image_rows(target_cols, rw, rh)
                target_rows = est_h if isinstance(est_h, int) else avail_rows
            else:
                raw_cols = max(
                    1,
                    round(avail_rows * (rw / rh) * self._get_cell_aspect_ratio()),
                )
                if content_cols > 0:
                    raw_cols = min(content_cols, raw_cols)
                target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                target_rows = avail_rows
        elif self._zoom_mode == ZoomMode.FIT_HEIGHT:
            if cols > 0 and rows > 0 and self._image_fit_page_binds_width(avail_cols, rows, rw, rh):
                h_rows = max(1, min(rows - 1, self._MAX_TGP_CELLS))
                raw_cols = max(
                    cols + 1,
                    int(round(h_rows * (rw / rh) * self._get_cell_aspect_ratio())),
                )
                target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                est_h = self._estimate_image_rows(target_cols, rw, rh)
                target_rows = est_h if isinstance(est_h, int) else h_rows
            else:
                raw_cols = max(
                    1,
                    round(avail_rows * (rw / rh) * self._get_cell_aspect_ratio()),
                )
                if content_cols > 0:
                    raw_cols = min(content_cols, raw_cols)
                target_cols = self._clamp_image_cols(raw_cols, rw, rh)
                target_rows = avail_rows
        elif self._zoom_mode == ZoomMode.CUSTOM:
            base_cols = cols if cols > 0 else 80
            clamped_scale = max(self._MIN_ZOOM, min(self._MAX_ZOOM, self._zoom_scale))
            raw_cols = max(20, int(round(base_cols * clamped_scale)))
            if content_cols > 0:
                raw_cols = min(content_cols, raw_cols)
            target_cols = self._clamp_image_cols(raw_cols, rw, rh)
            est_h = self._estimate_image_rows(target_cols, rw, rh)
            target_rows = est_h if isinstance(est_h, int) else avail_rows
        else:
            target_cols = self._clamp_image_cols(avail_cols, rw, rh)
            est_h = self._estimate_image_rows(target_cols, rw, rh)
            target_rows = est_h if isinstance(est_h, int) else avail_rows
        return (max(1, target_cols), max(1, target_rows))

    def _sync_continuous_image_alignment(self, scroll: Widget, cols: int) -> None:
        content_cols = self._stable_image_cols(cols, scroll) if cols > 0 else 0
        avail_for_align = content_cols if content_cols > 0 else cols
        max_w = max((size[0] for size in self._page_cell_sizes.values()), default=0)
        if avail_for_align > 0:
            canvas_w = max(avail_for_align, max_w)
            scroll.styles.align_horizontal = "left"
            for p, (sep_widget, img_widget) in self._page_widgets.items():
                w_p = self._page_cell_sizes.get(p, (avail_for_align, 1))[0]
                left_pad = max(0, (canvas_w - w_p) // 2)
                sep_widget.styles.width = w_p
                sep_widget.styles.margin = (1, 0, 0, left_pad)
                img_widget.styles.margin = (0, 0, 0, left_pad)
        else:
            scroll.styles.align_horizontal = "center"
            for p, (sep_widget, img_widget) in self._page_widgets.items():
                size = self._page_cell_sizes.get(p)
                if size is not None and max_w > 0:
                    w_p = size[0]
                    left_pad = max(0, (max_w - w_p) // 2)
                    sep_widget.styles.width = w_p
                    sep_widget.styles.margin = (1, 0, 0, left_pad)
                    img_widget.styles.margin = (0, 0, 0, left_pad)
                else:
                    sep_widget.styles.width = "1fr"
                    sep_widget.styles.margin = (1, 0, 0, 0)
                    img_widget.styles.margin = (0, 0, 0, 0)

    def _all_continuous_images_match_width(self, render_width: int) -> bool:
        if not self._loaded_pages or render_width <= 0:
            return False
        for p in self._loaded_pages:
            pair = self._page_widgets.get(p)
            if pair is None:
                return False
            img = getattr(pair[1], "image", None)
            if img is None or getattr(img, "width", 0) != render_width:
                return False
        return True

    def _reflow_continuous_images(
        self,
        cols: int,
        rows: int = 0,
        *,
        ratio_x: float | None = None,
        old_scroll_y: float | None = None,
    ) -> None:
        """Resize all mounted continuous image widgets while preserving continuous scroll anchor."""
        if not self._loaded_pages:
            return
        try:
            scroll = self.query_one("#pdf-scroll")
        except Exception:
            return
        if rows <= 0:
            rows = scroll.size.height
        scroll.styles.scrollbar_gutter = "stable"
        content_cols = self._stable_image_cols(cols, scroll) if cols > 0 else 0
        if ratio_x is None:
            ratio_x, _ = self._capture_scroll_ratios(scroll)

        ordered = sorted(self._loaded_pages)
        old_heights: dict[int, int] = {}
        for p in ordered:
            if p in self._page_cell_sizes:
                old_heights[p] = self._page_cell_sizes[p][1]
            elif p in self._page_widgets:
                old_heights[p] = max(1, self._page_widgets[p][1].outer_size.height)
            else:
                old_heights[p] = 24

        effective_old_y = scroll.scroll_y if old_scroll_y is None else old_scroll_y
        cur_in_loaded = self.current_page in self._loaded_pages
        old_cur_top = (
            sum(2 + old_heights[p] for p in ordered if p < self.current_page)
            if cur_in_loaded
            else 0
        )
        map_page = ordered[0]
        old_map_top = 0
        acc_top = 0
        for p in ordered:
            bh = 2 + old_heights[p]
            map_page = p
            old_map_top = acc_top
            if effective_old_y < acc_top + bh:
                break
            acc_top += bh
        old_map_img_h = max(1, old_heights[map_page])
        old_offset_in_block = max(0.0, effective_old_y - old_map_top)

        for p in ordered:
            w_p, h_p = self._compute_continuous_page_cell_size(p, cols, rows, content_cols)
            self._page_cell_sizes[p] = (w_p, h_p)
            pair = self._page_widgets.get(p)
            if pair is not None:
                pair[1].styles.width = w_p
                pair[1].styles.height = h_p

        self._sync_continuous_image_alignment(scroll, cols)

        max_new_w = max(
            (self._page_cell_sizes[p][0] for p in ordered if p in self._page_cell_sizes),
            default=0,
        )
        total_new_h = sum(
            2 + self._page_cell_sizes[p][1] for p in ordered if p in self._page_cell_sizes
        )
        new_cur_top = (
            sum(
                2 + self._page_cell_sizes[p][1]
                for p in ordered
                if p < self.current_page and p in self._page_cell_sizes
            )
            if cur_in_loaded
            else 0
        )
        new_map_top = sum(
            2 + self._page_cell_sizes[p][1]
            for p in ordered
            if p < map_page and p in self._page_cell_sizes
        )
        new_map_img_h = max(1, self._page_cell_sizes.get(map_page, (0, 24))[1])
        if effective_old_y <= 0:
            raw_target_y = 0.0
        elif cur_in_loaded and effective_old_y < old_cur_top:
            raw_target_y = max(0.0, new_cur_top - (old_cur_top - effective_old_y))
        elif old_offset_in_block <= 2.0:
            raw_target_y = new_map_top + old_offset_in_block
        else:
            img_frac = min(1.0, max(0.0, (old_offset_in_block - 2.0) / old_map_img_h))
            raw_target_y = new_map_top + 2.0 + img_frac * new_map_img_h

        vp_cols = cols if cols > 0 else scroll.size.width
        vp_rows = rows if rows > 0 else scroll.size.height
        avail_w = self._stable_image_cols(vp_cols, scroll) if vp_cols > 0 else 0
        has_h_scroll = avail_w > 0 and max_new_w > avail_w
        sb_h = (
            int(getattr(scroll.styles, "scrollbar_size_horizontal", 1) or 0) if has_h_scroll else 0
        )
        avail_h = max(1, vp_rows - sb_h) if vp_rows > 0 else 0
        new_max_x = max(0, max_new_w - avail_w) if avail_w > 0 else 0
        new_max_y = max(0, total_new_h - avail_h) if avail_h > 0 else 0
        target_x = 0 if self._zoom_mode == ZoomMode.FIT_PAGE else round(ratio_x * new_max_x)
        target_y = min(new_max_y, max(0, round(raw_target_y)))

        self._compensating_scroll = True
        try:
            if isinstance(scroll, _ReaderScrollContainer):
                scroll.clear_pre_resize_ratios()
            cur_region = scroll.scrollable_content_region
            scroll.virtual_size = Size(
                max(avail_w, max_new_w, cur_region.width + target_x),
                max(avail_h, total_new_h, cur_region.height + target_y),
            )
            scroll._refresh_scrollbars()
            scroll.scroll_to(
                x=target_x,
                y=target_y,
                animate=False,
                force=True,
                immediate=True,
            )
            if self._pinned_scroll_target is not None:
                self._pinned_scroll_target = (
                    self._pinned_scroll_target[0],
                    round(scroll.scroll_y),
                )
        finally:
            self._compensating_scroll = False

    def _refresh_continuous_image_resolutions(self, cols: int) -> None:
        """Re-rasterize mounted continuous image pages when viewport pixel width changes."""
        engine = self._engine
        if (
            not engine
            or getattr(engine, "_closed", False)
            or engine.page_count <= 0
            or self.view_mode != ViewMode.IMAGE
            or self.effective_scroll_mode != ScrollMode.CONTINUOUS
            or not self._loaded_pages
        ):
            return
        app = self._get_app()
        if app is None:
            return
        render_width = self._get_image_render_width(spread=False, cols=cols)
        if (
            render_width == self._last_continuous_render_width
            and self._all_continuous_images_match_width(render_width)
        ):
            self._last_image_width = cols
            return
        self._continuous_res_seq += 1
        res_seq = self._continuous_res_seq
        load_seq = self._scroll_load_seq
        anchor = self.current_page
        pages = sorted(self._loaded_pages, key=lambda p: (abs(p - anchor), p))
        app.run_worker(
            cast(
                Any,
                partial(
                    self._refresh_continuous_image_resolutions_async,
                    engine,
                    pages,
                    render_width,
                    cols,
                    load_seq,
                    res_seq,
                ),
            ),
            exclusive=True,
            group="pdf-continuous-res",
        )

    async def _refresh_continuous_image_resolutions_async(
        self,
        engine: PDFEngine,
        pages: list[int],
        render_width: int,
        cols: int,
        load_seq: int,
        res_seq: int,
    ) -> None:
        preencode = bool(getattr(_get_ti_image_class(), "is_fast_tgp", False))

        def _render_one(page_num: int, mode: str) -> tuple[Any, str, Any]:
            raw_img = engine.render_page_image(page_num, render_width)
            disp_img = self._prepare_display_image(raw_img, mode, preencode=preencode)
            return raw_img, mode, disp_img

        visited: set[int] = set()
        queue = list(pages)
        while queue:
            p = queue.pop(0)
            if p in visited:
                continue
            visited.add(p)
            if res_seq != self._continuous_res_seq or self._is_continuous_load_stale(
                engine, load_seq, ViewMode.IMAGE
            ):
                return
            pair = self._page_widgets.get(p)
            if pair is None or pair[1].parent is None:
                continue
            existing = getattr(pair[1], "image", None)
            if existing is not None and getattr(existing, "width", 0) == render_width:
                continue
            req_mode = self._image_recolor
            try:
                if engine.is_image_cached(p, render_width):
                    raw_img, used_mode, pil_img = _render_one(p, req_mode)
                else:
                    raw_img, used_mode, pil_img = await asyncio.to_thread(_render_one, p, req_mode)
            except Exception:
                if self._engine is not engine or getattr(engine, "_closed", False):
                    return
                raise
            if res_seq != self._continuous_res_seq or self._is_continuous_load_stale(
                engine, load_seq, ViewMode.IMAGE
            ):
                return
            pair = self._page_widgets.get(p)
            if pair is not None and pair[1].parent is not None:
                if used_mode != self._image_recolor:
                    pil_img = self._prepare_display_image(
                        raw_img, self._image_recolor, preencode=preencode
                    )
                self._page_raw_images[p] = raw_img
                cast(Any, pair[1]).image = pil_img
            if not queue:
                anchor = self.current_page
                for extra in sorted(self._loaded_pages, key=lambda ep: (abs(ep - anchor), ep)):
                    if extra not in visited:
                        ep_pair = self._page_widgets.get(extra)
                        ep_img = getattr(ep_pair[1], "image", None) if ep_pair else None
                        if ep_img is not None and getattr(ep_img, "width", 0) != render_width:
                            queue.append(extra)
        if res_seq == self._continuous_res_seq and not self._is_continuous_load_stale(
            engine, load_seq, ViewMode.IMAGE
        ):
            if self._all_continuous_images_match_width(render_width):
                self._last_image_width = cols
                self._last_continuous_render_width = render_width
            self._prefetch_adjacent()

    def _sync_indicators(self) -> None:
        if not self.is_mounted:
            return
        try:
            indicator = self.query_one(PageIndicator)
        except NoMatches:
            return

        cols, _ = self._viewport_dimensions()
        eff_layout = self.effective_layout
        is_spread = eff_layout == PageLayout.SPREAD
        total = self._engine.page_count if self._engine else 0
        if self._engine and total > 0:
            visible = (
                spread_pages_for(self.current_page, total, cover_page=self._cover_page)
                if is_spread
                else (min(max(0, self.current_page), total - 1),)
            )
        else:
            visible = ()

        if len(visible) == 2:
            indicator.page = visible[0]
            indicator.end_page = visible[1]
        else:
            indicator.page = visible[0] if visible else max(0, self.current_page)
            indicator.end_page = -1
        indicator.total = total
        indicator.mode = self.view_mode
        indicator.scroll_mode = self.effective_scroll_mode
        indicator.chapter_title = self._chapter_title
        indicator.recolor_mode = self._image_recolor

        if self.page_layout == PageLayout.SINGLE:
            indicator.layout_label = "1P"
        elif eff_layout == PageLayout.SINGLE:
            indicator.layout_label = "2P→1P"
        elif self._cover_page:
            indicator.layout_label = "2P·C"
        else:
            indicator.layout_label = "2P"

        if self._text_width_mode == TextWidthMode.FULL:
            indicator.text_width_label = "100%"
        elif self._text_width_mode == TextWidthMode.CUSTOM:
            min_r = self._SPREAD_TEXT_MIN_RATIO if is_spread else self._TEXT_WIDTH_MIN_RATIO
            pct = int(round(max(min_r, self._text_width_ratio) * 100))
            indicator.text_width_label = f"{pct}%"
        else:
            computed = self._compute_text_width(cols, spread=is_spread)
            indicator.text_width_label = "FIT" if computed == "1fr" else f"{computed}col"

        if self._zoom_mode == ZoomMode.FIT_PAGE:
            indicator.zoom_label = "FIT-P"
        elif self._zoom_mode == ZoomMode.FIT_HEIGHT:
            indicator.zoom_label = "FIT-H"
        elif self._zoom_mode == ZoomMode.CUSTOM:
            pct = int(round(max(self._MIN_ZOOM, min(self._MAX_ZOOM, self._zoom_scale)) * 100))
            indicator.zoom_label = f"{pct}%"
        else:
            indicator.zoom_label = "FIT-W"

    def on_resize(self, event: Resize) -> None:
        """Handle responsive spread fallback, text reflow, and image re-render."""
        self._cached_cell_ar = None
        pre_ratios: tuple[float, float] | None = None
        pre_scroll_y: float | None = None
        try:
            scroll = self.query_one("#pdf-scroll")
            if isinstance(scroll, _ReaderScrollContainer):
                pre_ratios = scroll.consume_pre_resize_ratios()
                pre_scroll_y = scroll.consume_pre_resize_scroll_y()
        except Exception:
            scroll = None
        if not self._engine or self._engine.page_count <= 0:
            return
        if self._get_app() is None:
            return

        new_eff = self.effective_layout
        if new_eff != self._last_effective_layout:
            self._last_effective_layout = new_eff
            if self._resize_timer is not None:
                self._resize_timer.stop()
                self._resize_timer = None
            anchor = self._spread_anchor(self.current_page, layout=new_eff)
            if anchor != self.current_page:
                self.current_page = anchor
            self._rebuild()
            self.post_message(self.LayoutChanged())
            return

        if self.view_mode == ViewMode.TEXT:
            self._apply_text_width_styles()
            self._sync_indicators()
            return

        new_width = event.size.width
        new_height = event.size.height
        if new_width <= 0 or scroll is None:
            return
        vp_cols, vp_rows = self._viewport_dimensions()
        target_cols = vp_cols if vp_cols == new_width else new_width
        target_rows = vp_rows if (vp_cols == new_width and vp_rows > 0) else max(1, new_height - 1)
        desired_aspect = self._compressed_image_target_aspect(target_cols, target_rows)
        ratio_x, ratio_y = (
            pre_ratios if pre_ratios is not None else self._capture_scroll_ratios(scroll)
        )
        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            desired_rw = self._get_image_render_width(spread=False, cols=target_cols)
            if new_width == self._last_image_width and self._all_continuous_images_match_width(
                desired_rw
            ):
                self._pending_resize_width = 0
                stale_timer = self._resize_timer is not None
                if stale_timer and self._resize_timer is not None:
                    self._resize_timer.stop()
                    self._resize_timer = None
                height_changed = target_rows > 0 and target_rows != self._last_viewport_height
                if height_changed:
                    self._last_viewport_height = target_rows
                if stale_timer or height_changed:
                    self._reflow_continuous_images(
                        target_cols,
                        target_rows,
                        ratio_x=ratio_x,
                        old_scroll_y=pre_scroll_y,
                    )
                return

            self._last_viewport_height = target_rows
            self._pending_resize_width = target_cols
            self._reflow_continuous_images(
                target_cols,
                target_rows,
                ratio_x=ratio_x,
                old_scroll_y=pre_scroll_y,
            )
            if self._resize_timer is None:
                delay = (
                    self._TGP_RESIZE_THROTTLE
                    if getattr(_get_ti_image_class(), "is_fast_tgp", False)
                    else 0.15
                )
                self._resize_timer = self.set_timer(delay, self._on_resize_debounced)
            return

        if new_width == self._last_image_width and desired_aspect == self._last_image_aspect:
            self._pending_resize_width = 0
            stale_timer = self._resize_timer is not None
            if stale_timer and self._resize_timer is not None:
                self._resize_timer.stop()
                self._resize_timer = None
            height_changed = target_rows > 0 and target_rows != self._last_viewport_height
            if height_changed:
                self._last_viewport_height = target_rows
            if stale_timer or height_changed:
                tw, th = self._apply_image_zoom_styles(target_cols, target_rows)
                self._sync_image_scroll_position(
                    scroll,
                    target_cols,
                    target_rows,
                    tw,
                    th,
                    ratio_x=ratio_x,
                    ratio_y=ratio_y,
                    reset=False,
                )
            return

        self._last_viewport_height = target_rows
        self._pending_resize_width = target_cols
        tw, th = self._apply_image_zoom_styles(target_cols, target_rows)
        self._sync_image_scroll_position(
            scroll,
            target_cols,
            target_rows,
            tw,
            th,
            ratio_x=ratio_x,
            ratio_y=ratio_y,
            reset=False,
        )
        if self._resize_timer is None:
            delay = (
                self._TGP_RESIZE_THROTTLE
                if (
                    getattr(_get_ti_image_class(), "is_fast_tgp", False)
                    or desired_aspect is not None
                )
                else 0.15
            )
            self._resize_timer = self.set_timer(delay, self._on_resize_debounced)

    def _on_resize_debounced(self) -> None:
        self._resize_timer = None
        pending_width = self._pending_resize_width
        self._pending_resize_width = 0
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        if self._get_app() is None:
            return
        vp_cols, vp_rows = self._viewport_dimensions()
        cols = pending_width or vp_cols
        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            if cols <= 0:
                return
            desired_rw = self._get_image_render_width(spread=False, cols=cols)
            if cols == self._last_image_width and self._all_continuous_images_match_width(
                desired_rw
            ):
                return
            self._refresh_continuous_image_resolutions(cols)
            return
        cur_aspect = self._compressed_image_target_aspect(cols, vp_rows)
        if cols <= 0 or (cols == self._last_image_width and cur_aspect == self._last_image_aspect):
            return
        self._last_image_width = cols
        self._schedule_image_render()

    @property
    def engine(self) -> PDFEngine | None:
        return self._engine

    # ── Lifecycle ────────────────────────────────────────────────

    def _hide_image_widget(self) -> None:
        img_widget = self.query_one("#pdf-image", _LazyPDFImage)
        img_widget.display = False
        img_widget.flush_retired()
        self._last_raw_image = None

    def show_loading(self, message: str | None = None) -> None:
        """Show immediate loading state while a PDF opens off the UI thread."""
        self._loading_active = True
        self._loading_custom_message = message
        resolved_message = t("viewer.loading_pdf") if message is None else message
        self._sync_scroll_timer(active=False)
        self._stop_timers()
        self._pending_render = False
        self._render_seq += 1
        self._text_render_seq += 1
        self._image_render_seq += 1
        self._image_render_worker_token += 1
        self._image_render_in_flight = False
        self._image_render_pending = False
        self._clear_dynamic_pages()

        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        scroll.styles.align_horizontal = "center"
        scroll.styles.scrollbar_gutter = "auto"
        self.query_one("#welcome-label").display = False
        scroll.display = True
        self.query_one("#pdf-spread").display = False
        self._hide_image_widget()
        md_widget = self.query_one("#pdf-content", Markdown)
        md_widget.styles.width = "1fr"
        md_widget.display = True
        md_widget.update(resolved_message)

    def restore_state(self) -> None:
        """Restore the active PDF view or welcome label if an open fails."""
        self._loading_active = False
        self._loading_custom_message = None
        if self._engine:
            self.query_one("#welcome-label").display = False
            self.query_one("#pdf-scroll").display = True
            self.query_one("#page-bar").display = True
            self._rebuild()
        else:
            self._sync_scroll_timer(active=False)
            self.query_one("#pdf-scroll").display = False
            self.query_one("#page-bar").display = False
            self.query_one("#pdf-spread").display = False
            self._hide_image_widget()
            self.query_one("#pdf-content").display = False
            self.query_one("#welcome-label").display = True

    def refresh_language(self) -> None:
        """Update mounted viewer labels, separators, and scanned-page hints in-place."""
        if not self.is_mounted:
            return
        with suppress(NoMatches):
            self.query_one("#welcome-label", Label).update(t("viewer.welcome"))

        self._sync_indicators()
        with suppress(NoMatches):
            self.query_one(PageIndicator).refresh_language()

        if self._loading_active:
            if self._loading_custom_message is None:
                with suppress(NoMatches):
                    self.query_one("#pdf-content", Markdown).update(t("viewer.loading_pdf"))
            return

        engine = self._engine
        if engine is None or getattr(engine, "_closed", False):
            return
        total = engine.page_count
        if total <= 0:
            with suppress(NoMatches):
                self.query_one("#pdf-content", Markdown).update(t("viewer.empty_document"))
            return

        for p, (sep_w, _) in list(self._page_widgets.items()):
            if sep_w.parent is not None:
                sep_w.update(self._format_page_sep(p, total))
        for sep_node in self.query(".page-sep"):
            if isinstance(sep_node, Static) and sep_node.id and sep_node.id.startswith("sep-"):
                suffix = sep_node.id[4:]
                if suffix.isdigit():
                    p_idx = int(suffix)
                    if 0 <= p_idx < total and p_idx not in self._page_widgets:
                        sep_node.update(self._format_page_sep(p_idx, total))

        visible = self.get_visible_pages()
        if len(visible) == 2:
            with suppress(NoMatches):
                self.query_one("#spread-left-sep", Static).update(
                    self._format_page_sep(visible[0], total)
                )
            with suppress(NoMatches):
                self.query_one("#spread-right-sep", Static).update(
                    self._format_page_sep(visible[1], total)
                )

        if self.view_mode != ViewMode.TEXT:
            return

        scanned_hints = _all_scanned_page_hints()
        loading_texts = _all_loading_page_texts()
        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            for p, (_sep, page_w) in list(self._page_widgets.items()):
                if isinstance(page_w, Markdown) and page_w.parent is not None:
                    cur_md = str(getattr(page_w, "_markdown", "") or "")
                    if cur_md in scanned_hints or (
                        engine.is_page_cached(p) and not engine.get_page_markdown(p).strip()
                    ):
                        page_w.update(t("viewer.scanned_page_hint"))
        else:
            targets: list[tuple[int, str]] = []
            if len(visible) == 2:
                targets = [
                    (visible[0], "#pdf-spread-left"),
                    (visible[1], "#pdf-spread-right"),
                ]
            elif len(visible) == 1:
                targets = [(visible[0], "#pdf-content")]
            for p, selector in targets:
                with suppress(NoMatches):
                    md_w = self.query_one(selector, Markdown)
                    cur_md = str(getattr(md_w, "_markdown", "") or "")
                    if cur_md in loading_texts:
                        md_w.update(t("viewer.loading_page"))
                    elif cur_md in scanned_hints or (
                        engine.is_page_cached(p) and not engine.get_page_markdown(p).strip()
                    ):
                        md_w.update(t("viewer.scanned_page_hint"))

    def load_pdf(self, engine: PDFEngine, initial_page: int = 0) -> None:
        self._loading_active = False
        self._loading_custom_message = None
        self._stop_timers()
        self._image_render_worker_token += 1
        self._image_render_in_flight = False
        self._image_render_pending = False
        self._cached_cell_ar = None
        self._doc_spread_aspect_ratio = None
        self._doc_spread_ar_engine = None
        self._last_image_width = 0
        self._last_continuous_render_width = 0
        self._last_viewport_height = 0
        self._last_image_size = (0, 0)
        self._last_raw_image = None
        self._last_image_aspect = None
        self._last_rendered_pages = ()
        self._pinned_scroll_target = None
        self._reset_scroll_on_image_render = True
        self._back_stack.clear()
        self._forward_stack.clear()
        self._text_width_mode = self._default_text_width_mode
        self._text_width_ratio = self._default_text_width_ratio
        self._zoom_mode = self._default_zoom_mode
        self._zoom_scale = 1.0
        self._chapter_title = ""
        self._search_query = ""
        self._search_case_sensitive = False
        self._search_regex = False
        if self._engine:
            self._engine.close()
        self._engine = engine

        self.query_one("#welcome-label").display = False
        self.query_one("#pdf-scroll").display = True
        self.query_one("#page-bar").display = True

        total = max(0, engine.page_count)
        target = min(max(0, initial_page), max(0, total - 1))
        self._last_effective_layout = self.effective_layout
        target = self._spread_anchor(target, layout=self._last_effective_layout)

        indicator = self.query_one(PageIndicator)
        indicator.search_status = ""
        indicator.chapter_title = ""
        indicator.recolor_mode = self._image_recolor
        self.current_page = target
        self._rebuild()

    # ── Reactive watchers ────────────────────────────────────────

    def watch_current_page(self, value: int) -> None:
        self._sync_indicators()
        if self._engine:
            total = max(0, self._engine.page_count)
            self.post_message(self.PageChanged(value, total))

    def watch_view_mode(self, _value: ViewMode) -> None:
        new_eff = self.effective_layout
        layout_changed = new_eff != self._last_effective_layout
        self._last_effective_layout = new_eff
        if layout_changed:
            anchor = self._spread_anchor(self.current_page, layout=new_eff)
            if anchor != self.current_page:
                self.current_page = anchor
        if self._engine:
            self._rebuild()
            if layout_changed:
                self.post_message(self.LayoutChanged())
        else:
            self._sync_indicators()

    def watch_scroll_mode(self, _value: ScrollMode) -> None:
        if self._engine:
            self._rebuild()
        else:
            self._sync_indicators()

    def watch_page_layout(self, _value: PageLayout) -> None:
        self._last_effective_layout = self.effective_layout
        anchor = self._spread_anchor(self.current_page, layout=self._last_effective_layout)
        if anchor != self.current_page:
            self.current_page = anchor
        if self._engine:
            self._rebuild()
            self.post_message(self.LayoutChanged())
        else:
            self._sync_indicators()

    def set_bookmarked(self, bookmarked: bool) -> None:
        self.query_one(PageIndicator).bookmarked = bookmarked

    # ── Mode toggles ─────────────────────────────────────────────

    def toggle_view_mode(self) -> None:
        if self.view_mode == ViewMode.TEXT:
            self.view_mode = ViewMode.IMAGE
        else:
            self.view_mode = ViewMode.TEXT

    def toggle_scroll_mode(self) -> bool:
        """Toggle paginated vs continuous scroll when in single-page layout."""
        if self.effective_layout == PageLayout.SPREAD:
            return False
        if self.scroll_mode == ScrollMode.PAGINATED:
            self.scroll_mode = ScrollMode.CONTINUOUS
        else:
            self.scroll_mode = ScrollMode.PAGINATED
        return True

    def toggle_layout(self) -> None:
        """Toggle between SINGLE page and two-page SPREAD layout."""
        if self.page_layout == PageLayout.SINGLE:
            self.page_layout = PageLayout.SPREAD
        else:
            self.page_layout = PageLayout.SINGLE

    def toggle_cover_page(self) -> bool:
        """Toggle solo cover page pairing in SPREAD mode.

        Returns True when spread layout is active, False otherwise.
        """
        if self.page_layout != PageLayout.SPREAD:
            return False
        self._cover_page = not self._cover_page
        if (
            self._engine
            and self._engine.page_count > 0
            and self.effective_layout == PageLayout.SPREAD
        ):
            anchor = self._spread_anchor(self.current_page, layout=PageLayout.SPREAD)
            if anchor != self.current_page:
                self.current_page = anchor
            self._rebuild()
            self.post_message(self.LayoutChanged())
        else:
            self._sync_indicators()
        return True

    # ── Rendering ────────────────────────────────────────────────

    def _rebuild(self) -> None:
        """Rebuild content for the current view + layout + scroll combination."""
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
            self._prefetch_timer = None
        self._prefetch_pending = False
        if not self._engine:
            self._sync_scroll_timer(active=False)
            return

        self._loading_active = False
        self._loading_custom_message = None
        self._pending_render = False
        self._render_seq += 1
        if self.view_mode != ViewMode.IMAGE or self.effective_scroll_mode != ScrollMode.PAGINATED:
            self._image_render_seq += 1
            self._image_render_pending = False
        if self.view_mode != ViewMode.TEXT or self.effective_scroll_mode != ScrollMode.PAGINATED:
            self._text_render_seq += 1

        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        scroll.styles.align_horizontal = "center"
        scroll.styles.scrollbar_gutter = (
            "stable" if self.view_mode == ViewMode.IMAGE and self._engine.page_count > 0 else "auto"
        )
        md_widget = self.query_one("#pdf-content", Markdown)
        spread_widget = self.query_one("#pdf-spread")
        img_widget = self.query_one("#pdf-image", _LazyPDFImage)

        self._clear_dynamic_pages()
        self._last_effective_layout = self.effective_layout
        self._sync_indicators()

        if self._engine.page_count <= 0:
            self._sync_scroll_timer(active=False)
            self._hide_image_widget()
            spread_widget.display = False
            md_widget.styles.width = "1fr"
            md_widget.display = True
            md_widget.update(t("viewer.empty_document"))
            scroll.scroll_home(animate=False)
            return

        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            self._sync_scroll_timer(active=True)
            self._hide_image_widget()
            spread_widget.display = False
            md_widget.display = False
            ahead = self._continuous_load_ahead()
            end = min(self.current_page + ahead + 1, self._engine.page_count)
            if self.current_page > 0:
                back_pad = 2 if self.view_mode == ViewMode.IMAGE else 1
                start = max(0, self.current_page - back_pad)
                self._load_dynamic_pages(start, end, scroll_to=self.current_page)
            else:
                self._load_dynamic_pages(0, end)
                scroll.scroll_home(animate=False, force=True, immediate=True)
        elif self.view_mode == ViewMode.IMAGE:
            self._sync_scroll_timer(active=False)
            self._reset_scroll_on_image_render = True
            md_widget.display = False
            spread_widget.display = False
            img_widget.ensure_delegate()
            img_widget.display = True
            self._schedule_image_render()
            scroll.scroll_home(animate=False, force=True, immediate=True)
        else:
            self._sync_scroll_timer(active=False)
            self._show_paginated_page()

    # ── Paginated helpers ────────────────────────────────────────

    def _scroll_markdown_to_first_match(self, md_widgets: Sequence[Widget]) -> bool:
        """Scroll to the first leaf MarkdownBlock matching the active search query."""
        if not self._search_query or not self.is_mounted:
            return False
        pattern = _compile_search_pattern(
            self._search_query,
            self._search_case_sensitive,
            self._search_regex,
        )
        if pattern is None:
            return False
        try:
            scroll = self.query_one("#pdf-scroll")
        except Exception:
            return False
        for md_w in md_widgets:
            if not isinstance(md_w, Markdown) or not md_w.is_mounted or not md_w.display:
                continue
            for block in md_w.query(MarkdownBlock):
                if any(isinstance(child, MarkdownBlock) for child in block.children):
                    continue
                content = getattr(block, "_content", None)
                plain = getattr(content, "plain", "") if content is not None else ""
                if not plain:
                    plain = str(getattr(block, "source", "") or "")
                if plain and pattern.search(plain):
                    self._compensating_scroll = True
                    try:
                        scroll.scroll_to_widget(
                            block,
                            top=False,
                            animate=False,
                            immediate=True,
                        )
                    finally:
                        self._compensating_scroll = False
                    return True
        return False

    async def _scroll_paginated_search_after_update(
        self,
        awaitables: list[Any],
        targets: tuple[Markdown, ...],
        seq: int,
        query: str,
    ) -> None:
        for aw in awaitables:
            with suppress(Exception):
                await aw
        if (
            seq != self._text_render_seq
            or self._search_query != query
            or not self.is_mounted
            or self.view_mode != ViewMode.TEXT
            or self.effective_scroll_mode != ScrollMode.PAGINATED
        ):
            return
        self.call_after_refresh(lambda: self._scroll_markdown_to_first_match(targets))

    def _apply_paginated_text(
        self,
        pages: tuple[int, ...],
        markdowns: tuple[str, ...],
        total: int,
    ) -> None:
        """Apply rendered (and highlighted) markdown to single or spread widgets."""
        awaitables: list[Any] = []
        targets: tuple[Markdown, ...]
        if len(pages) == 2:
            self.query_one("#spread-left-sep", Static).update(
                self._format_page_sep(pages[0], total)
            )
            self.query_one("#spread-right-sep", Static).update(
                self._format_page_sep(pages[1], total)
            )
            left_md = self.query_one("#pdf-spread-left", Markdown)
            right_md = self.query_one("#pdf-spread-right", Markdown)
            awaitables.append(left_md.update(self._format_display_markdown(markdowns[0])))
            awaitables.append(right_md.update(self._format_display_markdown(markdowns[1])))
            targets = (left_md, right_md)
        else:
            single_md = self.query_one("#pdf-content", Markdown)
            awaitables.append(single_md.update(self._format_display_markdown(markdowns[0])))
            targets = (single_md,)
        if self._search_query and (app := self._get_app()) is not None:
            app.run_worker(
                self._scroll_paginated_search_after_update(
                    awaitables, targets, self._text_render_seq, self._search_query
                ),
                exclusive=True,
                group="pdf-search-scroll",
            )

    def _show_paginated_page(self) -> None:
        """Display single Markdown page or 2-column TEXT spread."""
        engine = self._engine
        if not engine or engine.page_count <= 0:
            return
        scroll = self.query_one("#pdf-scroll")
        scroll.styles.scrollbar_gutter = "auto"
        md_widget = self.query_one("#pdf-content", Markdown)
        spread_widget = self.query_one("#pdf-spread")
        self._hide_image_widget()

        visible = self.get_visible_pages()
        if not visible:
            scroll.scroll_home(animate=False)
            return

        if len(visible) == 2:
            md_widget.display = False
            spread_widget.display = True
        else:
            spread_widget.display = False
            md_widget.display = True
        self._apply_text_width_styles()

        if not getattr(engine, "_closed", False) and all(engine.is_page_cached(p) for p in visible):
            # Invalidate any in-flight async text worker before updating synchronously.
            self._text_render_seq += 1
            markdowns = tuple(engine.get_page_markdown(p) for p in visible)
            self._apply_paginated_text(visible, markdowns, engine.page_count)
            scroll.scroll_home(animate=False)
            self._prefetch_adjacent()
            return

        loading_msg = t("viewer.loading_page")
        if len(visible) == 2:
            total = engine.page_count
            self.query_one("#spread-left-sep", Static).update(
                self._format_page_sep(visible[0], total)
            )
            self.query_one("#spread-right-sep", Static).update(
                self._format_page_sep(visible[1], total)
            )
            self.query_one("#pdf-spread-left", Markdown).update(loading_msg)
            self.query_one("#pdf-spread-right", Markdown).update(loading_msg)
        else:
            md_widget.update(loading_msg)
        self._schedule_text_render(visible)
        scroll.scroll_home(animate=False)

    # ── Continuous-mode helpers ──────────────────────────────────

    @staticmethod
    def _release_dynamic_widget(widget: Widget) -> None:
        release = getattr(widget, "release_resources", None)
        if callable(release):
            with suppress(Exception):
                release()

    def _pin_scroll_page(self, page: int) -> None:
        try:
            scroll = self.query_one("#pdf-scroll")
            self._pinned_scroll_target = (page, round(scroll.scroll_y))
        except Exception:
            self._pinned_scroll_target = None

    def _clear_dynamic_pages(self) -> None:
        """Remove all dynamically mounted sep / page widgets."""
        scroll = self.query_one("#pdf-scroll")
        keep = {
            self.query_one("#pdf-content", Markdown),
            self.query_one("#pdf-spread"),
            self.query_one("#pdf-image", _LazyPDFImage),
        }
        to_remove = [child for child in list(scroll.children) if child not in keep]
        for child in to_remove:
            self._release_dynamic_widget(child)
            child.display = False
        self._remove_dynamic_widgets(to_remove)
        self._loaded_pages.clear()
        self._loading_pages.clear()
        self._page_widgets.clear()
        self._page_raw_images.clear()
        self._page_cell_sizes.clear()
        self._pending_scroll_target = None
        self._pinned_scroll_target = None
        self._scroll_check_scheduled = False
        self._scroll_check_rearms = 0
        self._last_continuous_render_width = 0
        self._scroll_load_seq += 1
        self._continuous_res_seq += 1
        self._wake_refresh_waiters()

    def _load_dynamic_pages(self, start: int, end: int, scroll_to: int | None = None) -> None:
        """Load and mount page widgets for pages [start, end) asynchronously."""
        engine = self._engine
        if not engine or getattr(engine, "_closed", False) or engine.page_count <= 0:
            return
        app = self._get_app()
        if app is None:
            return

        start = max(0, start)
        end = min(end, engine.page_count)
        pages_to_load = [
            p
            for p in range(start, end)
            if p not in self._loaded_pages and p not in self._loading_pages
        ]
        if not pages_to_load:
            if scroll_to is not None and scroll_to in self._loaded_pages:
                pair = self._page_widgets.get(scroll_to)
                if pair is not None and pair[0].parent is not None:
                    self._compensating_scroll = True
                    try:
                        pair[0].scroll_visible(top=True, animate=False, immediate=True)
                        self._pin_scroll_page(scroll_to)
                    finally:
                        self._compensating_scroll = False
            return

        self._loading_pages.update(pages_to_load)
        if scroll_to is not None:
            self._pending_scroll_target = scroll_to
        seq = self._scroll_load_seq
        worker_fn = (
            self._load_dynamic_image_pages_async
            if self.view_mode == ViewMode.IMAGE
            else self._load_dynamic_pages_async
        )
        app.run_worker(
            cast(
                Any,
                partial(
                    worker_fn,
                    engine,
                    pages_to_load,
                    seq,
                    scroll_to=scroll_to,
                ),
            ),
            exclusive=False,
            group="pdf-continuous",
        )

    def _is_continuous_load_stale(
        self,
        engine: PDFEngine,
        seq: int,
        mode: ViewMode = ViewMode.TEXT,
    ) -> bool:
        return (
            seq != self._scroll_load_seq
            or self._engine is not engine
            or getattr(engine, "_closed", False)
            or not self.is_mounted
            or self.view_mode != mode
            or self.effective_scroll_mode != ScrollMode.CONTINUOUS
        )

    async def _load_dynamic_pages_async(
        self,
        engine: PDFEngine,
        pages_to_load: list[int],
        seq: int,
        scroll_to: int | None = None,
    ) -> None:
        """Fetch uncached page markdown off the UI thread, then mount widgets."""

        def _fetch_all() -> list[tuple[int, str]]:
            fetched: list[tuple[int, str]] = []
            for p in pages_to_load:
                if (
                    seq != self._scroll_load_seq
                    or self._engine is not engine
                    or getattr(engine, "_closed", False)
                ):
                    return []
                fetched.append((p, engine.get_page_markdown(p)))
            return fetched

        try:
            if any(not engine.is_page_cached(p) for p in pages_to_load):
                page_contents = await asyncio.to_thread(_fetch_all)
            else:
                page_contents = _fetch_all()

            while self._pending_removals:
                rem, batch = self._pending_removals.pop(0)
                if any(w.parent is not None for w in batch):
                    await rem

            if self._is_continuous_load_stale(engine, seq):
                if scroll_to is not None and self._pending_scroll_target == scroll_to:
                    self._pending_scroll_target = None
                return

            await self._mount_dynamic_pages_async(
                engine,
                page_contents,
                engine.page_count,
                seq,
                scroll_to=scroll_to,
            )
        except Exception:
            if scroll_to is not None and self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise
        finally:
            if seq == self._scroll_load_seq:
                self._loading_pages.difference_update(pages_to_load)

    def _build_dynamic_page_widgets(
        self,
        page_contents: list[tuple[int, str]],
        total_pages: int,
    ) -> tuple[list[int], list[Widget]]:
        """Build separator and Markdown widgets for unloaded pages."""
        cols, _ = self._viewport_dimensions()
        single_width = self._compute_text_width(cols, spread=False)
        mounted_pages: list[int] = []
        batch: list[Widget] = []
        for p, md in page_contents:
            if p in self._loaded_pages:
                continue
            self._loaded_pages.add(p)
            mounted_pages.append(p)
            sep_widget = Static(
                self._format_page_sep(p, total_pages),
                id=f"sep-{p}",
                classes="page-sep",
            )
            sep_widget.styles.width = single_width
            batch.append(sep_widget)
            rendered = self._format_display_markdown(md)
            md_widget = Markdown(
                rendered,
                id=f"page-{p}",
                classes="page-markdown",
            )
            md_widget.styles.width = single_width
            batch.append(md_widget)
            self._page_widgets[p] = (sep_widget, md_widget)
        return mounted_pages, batch

    async def _run_after_refresh(self, callback: Callable[[], None]) -> bool:
        """Schedule *callback* after the next screen refresh and await completion."""
        refresh_done = asyncio.Event()
        self._pending_refresh_events.append(refresh_done)

        def _wrapped() -> None:
            try:
                callback()
            finally:
                if refresh_done in self._pending_refresh_events:
                    self._pending_refresh_events.remove(refresh_done)
                refresh_done.set()

        if self.call_after_refresh(_wrapped):
            await refresh_done.wait()
            return True
        if refresh_done in self._pending_refresh_events:
            self._pending_refresh_events.remove(refresh_done)
        return False

    async def _mount_dynamic_pages_async(
        self,
        engine: PDFEngine,
        page_contents: list[tuple[int, str]],
        total_pages: int,
        seq: int,
        scroll_to: int | None = None,
    ) -> None:
        """Mount fetched Markdown pages into #pdf-scroll and evict far pages."""
        if not self.is_mounted or self._engine is not engine:
            return
        scroll = self.query_one("#pdf-scroll")
        img_widget = self.query_one("#pdf-image", _LazyPDFImage)

        unloaded = [
            (p, md)
            for p, md in sorted(page_contents, key=lambda item: item[0])
            if p not in self._loaded_pages
        ]
        if unloaded:
            existing_pages = sorted(self._loaded_pages)
            grouped: list[tuple[int | None, list[tuple[int, str]]]] = []
            for p, md in unloaded:
                anchor_page = next((ep for ep in existing_pages if ep > p), None)
                if grouped and grouped[-1][0] == anchor_page:
                    grouped[-1][1].append((p, md))
                else:
                    grouped.append((anchor_page, [(p, md)]))

            for anchor_page, group_items in grouped:
                if self._is_continuous_load_stale(engine, seq):
                    return
                anchor_widget: Widget | None = None
                before_widget: Widget = img_widget
                is_prepend = False
                if anchor_page is not None:
                    pair = self._page_widgets.get(anchor_page)
                    if pair is not None and pair[0].parent is scroll:
                        anchor_widget = pair[0]
                        before_widget = pair[0]
                        is_prepend = anchor_page <= self.current_page or (
                            bool(existing_pages) and group_items[0][0] < existing_pages[0]
                        )

                mounted_pages, batch = self._build_dynamic_page_widgets(group_items, total_pages)
                if not batch:
                    continue

                anchor_y_before = anchor_widget.virtual_region.y if anchor_widget is not None else 0
                anchor_laid_out = (
                    anchor_widget.outer_size.height > 0 if anchor_widget is not None else False
                )
                await scroll.mount_all(batch, before=before_widget)
                if self._is_continuous_load_stale(engine, seq):
                    self._remove_dynamic_widgets(batch)
                    batch_set = set(batch)
                    for p in mounted_pages:
                        pair = self._page_widgets.get(p)
                        if pair is not None and pair[0] in batch_set:
                            self._page_widgets.pop(p, None)
                            self._loaded_pages.discard(p)
                    return

                if is_prepend and anchor_widget is not None:
                    await self._compensate_prepend_scroll_async(
                        scroll,
                        anchor_widget,
                        anchor_y_before,
                        anchor_laid_out,
                        batch,
                        seq,
                    )

        self._evict_far_pages()

        if scroll_to is not None:
            if scroll_to in self._loaded_pages:

                def _scroll_later(target: int = scroll_to) -> None:
                    if self._pending_scroll_target == target:
                        self._pending_scroll_target = None
                    if seq == self._scroll_load_seq and self.is_mounted:
                        pair = self._page_widgets.get(target)
                        if pair is not None and pair[0].parent is not None:
                            self._compensating_scroll = True
                            try:
                                pair[0].scroll_visible(top=True, animate=False, immediate=True)
                            finally:
                                self._compensating_scroll = False
                            if self._search_query:
                                self._scroll_markdown_to_first_match((pair[1],))
                            self._pin_scroll_page(target)

                if not await self._run_after_refresh(_scroll_later):
                    if self._pending_scroll_target == scroll_to:
                        self._pending_scroll_target = None
            elif self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None

        if not self._is_continuous_load_stale(engine, seq):
            self._prefetch_adjacent()

    async def _load_dynamic_image_pages_async(
        self,
        engine: PDFEngine,
        pages_to_load: list[int],
        seq: int,
        scroll_to: int | None = None,
    ) -> None:
        """Mount zero-CLS pre-sized TIImage slots immediately, then rasterize off-thread."""
        try:
            while self._pending_removals:
                rem, batch = self._pending_removals.pop(0)
                if any(w.parent is not None for w in batch):
                    await rem

            if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                if scroll_to is not None and self._pending_scroll_target == scroll_to:
                    self._pending_scroll_target = None
                return

            if any(p not in getattr(engine, "_aspect_cache", {}) for p in pages_to_load):

                def _warm_aspects() -> None:
                    for p in pages_to_load:
                        if (
                            seq != self._scroll_load_seq
                            or self._engine is not engine
                            or getattr(engine, "_closed", False)
                        ):
                            return
                        engine.get_page_aspect_ratio(p)

                await asyncio.to_thread(_warm_aspects)
                if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                    if scroll_to is not None and self._pending_scroll_target == scroll_to:
                        self._pending_scroll_target = None
                    return

            scroll = self.query_one("#pdf-scroll")
            img_anchor_sentinel = self.query_one("#pdf-image", _LazyPDFImage)
            ti_cls = _get_ti_image_class()
            cols, rows = self._viewport_dimensions()
            if rows <= 0:
                rows = scroll.size.height
            content_cols = self._stable_image_cols(cols, scroll) if cols > 0 else 0
            render_width = self._get_image_render_width(spread=False, cols=cols)
            preencode = bool(getattr(ti_cls, "is_fast_tgp", False))
            total_pages = engine.page_count

            unloaded = [p for p in sorted(pages_to_load) if p not in self._loaded_pages]
            mounted_all: list[int] = []
            if unloaded:
                existing_pages = sorted(self._loaded_pages)
                grouped: list[tuple[int | None, list[int]]] = []
                for p in unloaded:
                    anchor_page = next((ep for ep in existing_pages if ep > p), None)
                    if grouped and grouped[-1][0] == anchor_page:
                        grouped[-1][1].append(p)
                    else:
                        grouped.append((anchor_page, [p]))

                for anchor_page, group_pages in grouped:
                    if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                        return
                    anchor_widget: Widget | None = None
                    before_widget: Widget = img_anchor_sentinel
                    is_prepend = False
                    if anchor_page is not None:
                        pair = self._page_widgets.get(anchor_page)
                        if pair is not None and pair[0].parent is scroll:
                            anchor_widget = pair[0]
                            before_widget = pair[0]
                            is_prepend = anchor_page <= self.current_page or (
                                bool(existing_pages) and group_pages[0] < existing_pages[0]
                            )

                    mounted_group: list[int] = []
                    batch_widgets: list[Widget] = []
                    for p in group_pages:
                        if p in self._loaded_pages:
                            continue
                        w_p, h_p = self._compute_continuous_page_cell_size(
                            p, cols, rows, content_cols
                        )
                        cached_img: Any = None
                        if engine.is_image_cached(p, render_width):
                            raw_cached = engine.render_page_image(p, render_width)
                            self._page_raw_images[p] = raw_cached
                            cached_img = self._prepare_display_image(
                                raw_cached, self._image_recolor, preencode=preencode
                            )
                        sep_w = Static(
                            self._format_page_sep(p, total_pages),
                            id=f"sep-{p}",
                            classes="page-sep",
                        )
                        sep_w.styles.height = 1
                        img_w = ti_cls(
                            cached_img,
                            id=f"page-{p}",
                            classes="page-image",
                        )
                        img_w.styles.width = w_p
                        img_w.styles.height = h_p
                        self._loaded_pages.add(p)
                        self._page_widgets[p] = (sep_w, img_w)
                        self._page_cell_sizes[p] = (w_p, h_p)
                        mounted_group.append(p)
                        mounted_all.append(p)
                        batch_widgets.extend((sep_w, img_w))

                    if not batch_widgets:
                        continue

                    self._sync_continuous_image_alignment(scroll, cols)
                    added_height = (
                        sum(2 + self._page_cell_sizes[p][1] for p in mounted_group)
                        if (is_prepend and anchor_widget is not None)
                        else 0
                    )
                    app = self._get_app()
                    batch_ctx = app.batch_update() if app is not None else nullcontext()
                    with batch_ctx:
                        await scroll.mount_all(batch_widgets, before=before_widget)
                        if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                            for w in batch_widgets:
                                self._release_dynamic_widget(w)
                            self._remove_dynamic_widgets(batch_widgets)
                            batch_set = set(batch_widgets)
                            for p in mounted_group:
                                pair = self._page_widgets.get(p)
                                if pair is not None and pair[0] in batch_set:
                                    self._page_widgets.pop(p, None)
                                    self._page_raw_images.pop(p, None)
                                    self._page_cell_sizes.pop(p, None)
                                    self._loaded_pages.discard(p)
                            return
                        if added_height > 0:
                            self._compensating_scroll = True
                            try:
                                cur_vs = scroll.virtual_size
                                cur_reg = scroll.scrollable_content_region
                                new_y = scroll.scroll_y + added_height
                                scroll.virtual_size = Size(
                                    max(cur_vs.width, cur_reg.width),
                                    max(
                                        cur_vs.height + added_height,
                                        int(cur_reg.height + new_y),
                                    ),
                                )
                                scroll._refresh_scrollbars()
                                scroll.scroll_to(
                                    y=new_y,
                                    animate=False,
                                    force=True,
                                    immediate=True,
                                )
                                if self._pinned_scroll_target is not None:
                                    self._pinned_scroll_target = (
                                        self._pinned_scroll_target[0],
                                        round(scroll.scroll_y),
                                    )
                            finally:
                                self._compensating_scroll = False

            now_cols, now_rows = self._viewport_dimensions()
            if now_cols > 0 and (now_cols != cols or (now_rows > 0 and now_rows != rows)):
                cols, rows = now_cols, now_rows
                self._reflow_continuous_images(cols, rows)
            elif rows > 0:
                self._last_viewport_height = rows

            if scroll_to is not None:
                if scroll_to in self._loaded_pages:
                    ordered_now = sorted(self._loaded_pages)
                    est_top = sum(
                        2 + self._page_cell_sizes[p][1]
                        for p in ordered_now
                        if p < scroll_to and p in self._page_cell_sizes
                    )
                    total_h = sum(
                        2 + self._page_cell_sizes[p][1]
                        for p in ordered_now
                        if p in self._page_cell_sizes
                    )
                    self._compensating_scroll = True
                    try:
                        cur_reg = scroll.scrollable_content_region
                        scroll.virtual_size = Size(
                            max(scroll.virtual_size.width, cur_reg.width),
                            max(total_h, cur_reg.height + est_top),
                        )
                        scroll._refresh_scrollbars()
                        scroll.scroll_to(
                            y=max(0, min(max(0, total_h - max(1, rows)), est_top)),
                            animate=False,
                            force=True,
                            immediate=True,
                        )
                        self._pin_scroll_page(scroll_to)
                    finally:
                        self._compensating_scroll = False

                    def _scroll_img_later(target: int = scroll_to) -> None:
                        if self._pending_scroll_target == target:
                            self._pending_scroll_target = None
                        if seq == self._scroll_load_seq and self.is_mounted:
                            pair = self._page_widgets.get(target)
                            if pair is not None and pair[0].parent is not None:
                                self._compensating_scroll = True
                                try:
                                    pair[0].scroll_visible(top=True, animate=False, immediate=True)
                                    self._pin_scroll_page(target)
                                finally:
                                    self._compensating_scroll = False

                    if not await self._run_after_refresh(_scroll_img_later):
                        if self._pending_scroll_target == scroll_to:
                            self._pending_scroll_target = None
                elif self._pending_scroll_target == scroll_to:
                    self._pending_scroll_target = None

            anchor = scroll_to if scroll_to is not None else self.current_page
            uncached_pages = sorted(
                (
                    p
                    for p in mounted_all
                    if p in self._page_widgets
                    and getattr(self._page_widgets[p][1], "image", None) is None
                ),
                key=lambda p: (abs(p - anchor), p),
            )

            def _render_single(page_num: int, rw: int, mode: str) -> tuple[Any, str, Any]:
                raw_img = engine.render_page_image(page_num, rw)
                disp_img = self._prepare_display_image(raw_img, mode, preencode=preencode)
                return raw_img, mode, disp_img

            for p in uncached_pages:
                if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                    return
                pair = self._page_widgets.get(p)
                if pair is None or pair[1].parent is None:
                    continue
                cur_cols, _ = self._viewport_dimensions()
                target_cols = cur_cols if cur_cols > 0 else cols
                cur_rw = self._get_image_render_width(spread=False, cols=target_cols)
                req_mode = self._image_recolor
                try:
                    raw_img, used_mode, pil_img = await asyncio.to_thread(
                        _render_single, p, cur_rw, req_mode
                    )
                except Exception:
                    if self._engine is not engine or getattr(engine, "_closed", False):
                        return
                    raise
                if self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                    return
                pair = self._page_widgets.get(p)
                if pair is not None and pair[1].parent is not None:
                    now_cols, _ = self._viewport_dimensions()
                    now_rw = self._get_image_render_width(
                        spread=False, cols=now_cols if now_cols > 0 else target_cols
                    )
                    existing_img = getattr(pair[1], "image", None)
                    if not (
                        existing_img is not None
                        and getattr(existing_img, "width", 0) == now_rw
                        and cur_rw != now_rw
                    ):
                        if used_mode != self._image_recolor:
                            pil_img = self._prepare_display_image(
                                raw_img, self._image_recolor, preencode=preencode
                            )
                        self._page_raw_images[p] = raw_img
                        cast(Any, pair[1]).image = pil_img

            self._evict_far_pages()
            if not self._is_continuous_load_stale(engine, seq, ViewMode.IMAGE):
                now_cols, _ = self._viewport_dimensions()
                eff_cols = now_cols if now_cols > 0 else cols
                now_rw = self._get_image_render_width(spread=False, cols=eff_cols)
                if eff_cols > 0 and self._all_continuous_images_match_width(now_rw):
                    self._last_image_width = eff_cols
                    self._last_continuous_render_width = now_rw
                elif eff_cols > 0 and self._resize_timer is None:
                    self._refresh_continuous_image_resolutions(eff_cols)
                self._prefetch_adjacent()
        except Exception:
            if scroll_to is not None and self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise
        finally:
            if seq == self._scroll_load_seq:
                self._loading_pages.difference_update(pages_to_load)

    async def _compensate_prepend_scroll_async(
        self,
        scroll: Widget,
        anchor_widget: Widget,
        anchor_y_before: int,
        anchor_laid_out: bool,
        batch: list[Widget],
        seq: int,
    ) -> None:
        """Wait for layout after prepending pages, then restore scroll anchor."""

        def _compensate() -> None:
            if seq == self._scroll_load_seq and self.is_mounted and anchor_widget.parent is scroll:
                if anchor_laid_out:
                    added_height = max(0, anchor_widget.virtual_region.y - anchor_y_before)
                else:
                    added_height = self._widgets_layout_height(batch)
                if added_height > 0:
                    self._compensating_scroll = True
                    try:
                        scroll.scroll_to(
                            y=scroll.scroll_y + added_height,
                            animate=False,
                            immediate=True,
                        )
                        if self._pinned_scroll_target is not None:
                            self._pinned_scroll_target = (
                                self._pinned_scroll_target[0],
                                round(scroll.scroll_y),
                            )
                    finally:
                        self._compensating_scroll = False

        await self._run_after_refresh(_compensate)

    @staticmethod
    def _widgets_layout_height(widgets: list[Widget]) -> int:
        """Compute total vertical layout space (including margins) of *widgets*."""
        total = 0
        prev_bottom = 0
        for w in widgets:
            h = w.outer_size.height
            if h <= 0:
                continue
            margin = w.styles.margin
            total += max(prev_bottom, margin.top) + h
            prev_bottom = margin.bottom
        total += prev_bottom
        return total

    def _remove_dynamic_widgets(self, widgets: list[Widget]) -> None:
        """Remove dynamic widgets in one batch and track until detached from DOM."""
        self._pending_removals = [
            item for item in self._pending_removals if any(w.parent is not None for w in item[1])
        ]
        if not widgets:
            return
        scroll = self.query_one("#pdf-scroll")
        batch = tuple(w for w in widgets if w.parent is scroll)
        if not batch:
            return
        self._pending_removals.append((scroll.remove_children(batch), batch))

    def _evict_far_pages(self) -> None:
        """Evict dynamically mounted pages outside the active continuous window."""
        is_image = self.view_mode == ViewMode.IMAGE
        max_window = self._IMAGE_MAX_LOADED_PAGES if is_image else 30
        if len(self._loaded_pages) <= max_window:
            return
        min_keep = self.current_page - (4 if is_image else 10)
        max_keep = self.current_page + (6 if is_image else 15)
        to_evict = sorted(p for p in self._loaded_pages if p < min_keep or p > max_keep)
        if not to_evict:
            return
        widgets: list[Widget] = []
        top_removed: list[Widget] = []
        top_image_fallback_height = 0
        for p in to_evict:
            pair = self._page_widgets.pop(p, None)
            self._page_raw_images.pop(p, None)
            cell_size = self._page_cell_sizes.pop(p, None)
            if pair is not None:
                widgets.extend(pair)
                if p < self.current_page:
                    top_removed.extend(pair)
                    if cell_size is not None:
                        top_image_fallback_height += 2 + cell_size[1]
            self._loaded_pages.discard(p)
        if top_removed or widgets:
            app = self._get_app()
            batch_ctx = app.batch_update() if app is not None else nullcontext()
            with batch_ctx:
                measured_top = self._widgets_layout_height(top_removed) if top_removed else 0
                removed_height = (
                    measured_top
                    if measured_top > 0
                    else (top_image_fallback_height if is_image else 0)
                )
                # remove_children() detaches asynchronously; hide and release graphics
                # resources now so any frame painted before prune completes excludes
                # these widgets and frees GPU/PIL memory immediately.
                for w in widgets:
                    self._release_dynamic_widget(w)
                    w.display = False
                if is_image and self._page_widgets:
                    with suppress(NoMatches):
                        evict_scroll = self.query_one("#pdf-scroll")
                        evict_cols, _ = self._viewport_dimensions()
                        self._sync_continuous_image_alignment(evict_scroll, evict_cols)
                if removed_height > 0:
                    try:
                        scroll = self.query_one("#pdf-scroll")
                        self._compensating_scroll = True
                        try:
                            scroll.scroll_to(
                                y=max(0.0, scroll.scroll_y - removed_height),
                                animate=False,
                                immediate=True,
                            )
                            if self._pinned_scroll_target is not None:
                                self._pinned_scroll_target = (
                                    self._pinned_scroll_target[0],
                                    round(scroll.scroll_y),
                                )
                        finally:
                            self._compensating_scroll = False
                    except NoMatches:
                        pass
                self._remove_dynamic_widgets(widgets)

    # ── Scroll-driven page loading (CONTINUOUS only) ─────────────

    def _on_container_scrolled(self) -> None:
        if (
            self._compensating_scroll
            or not self._scroll_tracking_active
            or not self.is_mounted
            or self.effective_scroll_mode != ScrollMode.CONTINUOUS
            or not self._loaded_pages
            or self._scroll_timer is None
            or self._scroll_timer._task is None
        ):
            return
        self._scroll_event_seq += 1
        if self._scroll_check_scheduled:
            return
        self._scroll_check_scheduled = True
        self._scheduled_scroll_seq = self._scroll_event_seq
        self._scroll_check_rearms = 0
        if not self.call_after_refresh(self._run_scheduled_scroll_check):
            self._scroll_check_scheduled = False

    def _run_scheduled_scroll_check(self) -> None:
        if (
            not self._scroll_tracking_active
            or not self.is_mounted
            or self.effective_scroll_mode != ScrollMode.CONTINUOUS
            or not self._loaded_pages
        ):
            self._scroll_check_scheduled = False
            self._scroll_check_rearms = 0
            return
        app = self._get_app()
        screen: Any = None
        with suppress(Exception):
            screen = self.screen
        scroll: Any = None
        with suppress(Exception):
            scroll = self.query_one("#pdf-scroll")
        seq_changed = self._scroll_event_seq != self._scheduled_scroll_seq
        can_refresh = (
            screen is not None
            and getattr(screen, "is_current", False)
            and not getattr(app, "_batch_count", 0)
        )
        refresh_pending = can_refresh and (
            getattr(screen, "_scroll_required", False)
            or getattr(screen, "_layout_required", False)
            or getattr(scroll, "_scroll_required", False)
            or getattr(scroll, "_layout_required", False)
        )
        if seq_changed or (refresh_pending and self._scroll_check_rearms < 4):
            self._scroll_check_rearms = 0 if seq_changed else self._scroll_check_rearms + 1
            self._scheduled_scroll_seq = self._scroll_event_seq
            if self.call_after_refresh(self._run_scheduled_scroll_check):
                return
        self._scroll_check_scheduled = False
        self._scroll_check_rearms = 0
        self._check_scroll()

    def _check_scroll(self) -> None:
        """Track visible page, load-ahead at both ends, and evict far pages."""
        try:
            if (
                not self.is_mounted
                or not self._engine
                or self._engine.page_count <= 0
                or self.effective_scroll_mode != ScrollMode.CONTINUOUS
                or not self._loaded_pages
            ):
                return

            is_image = self.view_mode == ViewMode.IMAGE
            if (
                not self._pending_render
                and self._pending_scroll_target is None
                and (is_image or not self._loading_pages)
            ):
                self._update_visible_page()

            scroll = self.query_one("#pdf-scroll")
            if self._pending_scroll_target is None:
                min_loaded = min(self._loaded_pages)
                max_loaded = max(self._loaded_pages)
                ahead = self._continuous_load_ahead()
                if is_image:
                    margin = max(24, scroll.size.height * 2)
                    need_down = (
                        scroll.max_scroll_y - scroll.scroll_y <= margin
                        or self.current_page >= max_loaded - 1
                    )
                    need_up = self.current_page <= min_loaded + 1 or (
                        self.current_page <= min_loaded + 2 and scroll.scroll_y <= margin
                    )
                else:
                    need_down = (
                        scroll.max_scroll_y > 0 and scroll.scroll_y >= scroll.max_scroll_y * 0.7
                    )
                    need_up = self.current_page <= min_loaded + 3 and scroll.scroll_y <= max(
                        12, scroll.size.height
                    )

                if (
                    need_down
                    and max_loaded < self._engine.page_count - 1
                    and not any(p >= max_loaded for p in self._loading_pages)
                ):
                    next_end = min(
                        max_loaded + ahead + 1,
                        self._engine.page_count,
                    )
                    self._load_dynamic_pages(max_loaded + 1, next_end)

                if (
                    need_up
                    and min_loaded > 0
                    and not any(p <= min_loaded for p in self._loading_pages)
                ):
                    prev_start = max(0, min_loaded - ahead)
                    self._load_dynamic_pages(prev_start, min_loaded)

            if not self._loading_pages:
                self._evict_far_pages()
        except (NoMatches, NoActiveAppError):
            return

    def _update_visible_page(self) -> None:
        """Determine which page is currently active in the continuous viewport."""
        if not self._loaded_pages or not self._engine:
            return
        scroll = self.query_one("#pdf-scroll")
        if scroll.region.height <= 0:
            return

        if self._pinned_scroll_target is not None:
            pinned_page, pinned_y = self._pinned_scroll_target
            if pinned_page in self._loaded_pages and round(scroll.scroll_y) == pinned_y:
                if self.current_page != pinned_page:
                    self.current_page = pinned_page
                return
            self._pinned_scroll_target = None

        viewport_top = scroll.region.y
        ordered = sorted(self._loaded_pages)
        last_doc_page = self._engine.page_count - 1
        if (
            ordered[-1] == last_doc_page
            and scroll.max_scroll_y > 0
            and scroll.scroll_y >= scroll.max_scroll_y - 1
        ):
            last_pair = self._page_widgets.get(last_doc_page)
            if (
                last_pair is not None
                and last_pair[0].region.height > 0
                and last_pair[0].region.y < scroll.region.bottom
            ):
                if self.current_page != last_doc_page:
                    self.current_page = last_doc_page
                return

        if self.view_mode == ViewMode.IMAGE and scroll.scroll_y > 0:
            threshold = viewport_top + min(8, max(2, scroll.region.height // 4))
        else:
            threshold = viewport_top + 2

        best = ordered[0]
        saw_laid_out = False
        for p in ordered:
            pair = self._page_widgets.get(p)
            if pair is None or pair[0].region.height <= 0:
                continue
            saw_laid_out = True
            if pair[0].region.y <= threshold:
                best = p
            else:
                break

        if saw_laid_out and best != self.current_page:
            self.current_page = best

    # ── Image & spread rendering ─────────────────────────────────

    def _image_render_params(
        self,
        visible: tuple[int, ...],
        cols: int | None = None,
        rows: int | None = None,
    ) -> tuple[int, float | None]:
        """Return (render_width, target_aspect) for rendering *visible* in IMAGE mode."""
        if cols is None or rows is None:
            vp_cols, vp_rows = self._viewport_dimensions()
            if cols is None:
                cols = vp_cols
            if rows is None:
                rows = vp_rows
        target_aspect = self._compressed_image_target_aspect(cols, rows, visible=visible)
        is_spread = len(visible) == 2
        if target_aspect is not None:
            render_width = self._compressed_boosted_render_width(
                visible, rows, self._natural_visible_aspect_ratio(visible), cols=cols
            )
        else:
            render_width = self._get_image_render_width(spread=is_spread, cols=cols)
        return render_width, target_aspect

    def _schedule_image_render(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        app = self._get_app()
        if app is None:
            return
        self._image_render_seq += 1
        seq = self._image_render_seq
        if self._image_render_in_flight:
            self._image_render_pending = True
            return
        self._image_render_worker_token += 1
        token = self._image_render_worker_token
        self._image_render_in_flight = True
        self._image_render_pending = False
        try:
            app.run_worker(
                cast(Any, partial(self._render_image_async, seq, token)),
                exclusive=True,
                group="pdf-image",
            )
        except Exception:
            if self._image_render_worker_token == token:
                self._image_render_in_flight = False
            raise

    async def _render_image_async(
        self, seq: int | None = None, worker_token: int | None = None
    ) -> None:
        """Render single or spread PDF image via textual-image."""
        cancelled = False
        try:
            if not self._engine or self._engine.page_count <= 0:
                return

            if seq is None:
                self._image_render_seq += 1
                seq = self._image_render_seq

            visible = self.get_visible_pages()
            if not visible:
                return

            cols, rows = self._viewport_dimensions()
            is_spread = len(visible) == 2
            render_width, target_aspect = self._image_render_params(visible, cols, rows)
            engine = self._engine

            ti_cls = _get_ti_image_class()
            preencode = bool(getattr(ti_cls, "is_fast_tgp", False))
            req_mode = self._image_recolor

            def _render_and_prepare() -> tuple[Any, str, Any]:
                if is_spread:
                    if target_aspect is not None:
                        raw = engine.render_spread_image(
                            visible[0], visible[1], render_width, target_aspect=target_aspect
                        )
                    else:
                        raw = engine.render_spread_image(visible[0], visible[1], render_width)
                else:
                    if target_aspect is not None:
                        raw = engine.render_page_image(
                            visible[0], render_width, target_aspect=target_aspect
                        )
                    else:
                        raw = engine.render_page_image(visible[0], render_width)
                disp = self._prepare_display_image(raw, req_mode, preencode=preencode)
                return raw, req_mode, disp

            try:
                raw_img, used_mode, pil_img = await asyncio.to_thread(_render_and_prepare)
            except Exception:
                if self._engine is not engine or getattr(engine, "_closed", False):
                    return
                raise

            if (
                seq != self._image_render_seq
                or self._engine is not engine
                or self.view_mode != ViewMode.IMAGE
                or self.effective_scroll_mode != ScrollMode.PAGINATED
                or self.get_visible_pages() != visible
            ):
                return

            if used_mode != self._image_recolor:
                pil_img = self._prepare_display_image(
                    raw_img, self._image_recolor, preencode=preencode
                )
            self._last_raw_image = raw_img

            if cols > 0:
                self._last_image_width = cols
                if rows > 0:
                    self._last_viewport_height = rows
            img_w = getattr(pil_img, "width", 0)
            img_h = getattr(pil_img, "height", 0)
            prev_pages = self._last_rendered_pages
            reset_scroll = self._reset_scroll_on_image_render or visible != prev_pages
            self._reset_scroll_on_image_render = False
            self._last_image_size = (img_w, img_h)
            self._last_image_aspect = target_aspect
            self._last_rendered_pages = visible
            if self._zoom_timer is not None:
                self._zoom_timer.stop()
                self._zoom_timer = None
            app = self._get_app()
            try:
                scroll = self.query_one("#pdf-scroll")
                ratio_x, ratio_y = self._capture_scroll_ratios(scroll)
                ctx = app.batch_update() if app is not None else nullcontext()
                with ctx:
                    tw, th = self._apply_image_zoom_styles(cols, rows, img_w, img_h)
                    img_widget = self.query_one("#pdf-image", _LazyPDFImage)
                    img_widget.ensure_delegate(ti_cls)
                    img_widget.image = pil_img
                    if reset_scroll:
                        scroll.scroll_home(animate=False, force=True, immediate=True)
                    else:
                        self._sync_image_scroll_position(
                            scroll,
                            cols,
                            rows,
                            tw,
                            th,
                            ratio_x=ratio_x,
                            ratio_y=ratio_y,
                            reset=False,
                        )
            except Exception:
                if not self.is_mounted:
                    return
                raise
            cur_cols, cur_rows = self._viewport_dimensions()
            cur_aspect = self._compressed_image_target_aspect(cur_cols, cur_rows)
            if cur_cols > 0 and (cur_cols != cols or cur_aspect != target_aspect):
                if self._resize_timer is None:
                    self._resize_timer = self.set_timer(
                        self._TGP_RESIZE_THROTTLE, self._on_resize_debounced
                    )
            self._prefetch_adjacent()
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if worker_token is not None and worker_token == self._image_render_worker_token:
                self._image_render_in_flight = False
                if (
                    not cancelled
                    and self._image_render_pending
                    and self._engine is not None
                    and not getattr(self._engine, "_closed", False)
                    and self._engine.page_count > 0
                    and self.view_mode == ViewMode.IMAGE
                    and self.effective_scroll_mode == ScrollMode.PAGINATED
                    and (follow_app := self._get_app()) is not None
                ):
                    follow_app.call_later(self._flush_pending_image_render)
                else:
                    self._image_render_pending = False

    def _flush_pending_image_render(self) -> None:
        if not self._image_render_pending:
            return
        self._image_render_pending = False
        if (
            self._image_render_in_flight
            or self.view_mode != ViewMode.IMAGE
            or self.effective_scroll_mode != ScrollMode.PAGINATED
            or self._engine is None
            or getattr(self._engine, "_closed", False)
            or self._engine.page_count <= 0
        ):
            return
        self._schedule_image_render()

    async def _render_text_async(self, pages: tuple[int, ...], seq: int) -> None:
        """Render single or spread text page(s) off the UI thread."""
        if not self._engine or not pages:
            return
        engine = self._engine

        def _fetch() -> tuple[str, ...]:
            return tuple(engine.get_page_markdown(p) for p in pages)

        try:
            markdowns = await asyncio.to_thread(_fetch)
        except Exception:
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise

        if (
            seq != self._text_render_seq
            or self._engine is not engine
            or self.view_mode != ViewMode.TEXT
            or self.effective_scroll_mode != ScrollMode.PAGINATED
            or (len(pages) == 2 and self.effective_layout != PageLayout.SPREAD)
            or self.get_visible_pages() != pages
        ):
            return
        try:
            self._apply_paginated_text(pages, markdowns, engine.page_count)
        except Exception:
            if not self.is_mounted:
                return
            raise
        self._prefetch_adjacent()

    def _schedule_text_render(self, pages: tuple[int, ...]) -> None:
        if (
            not pages
            or not self._engine
            or self._engine.page_count <= 0
            or any(not (0 <= p < self._engine.page_count) for p in pages)
        ):
            return
        app = self._get_app()
        if app is None:
            return
        self._text_render_seq += 1
        seq = self._text_render_seq
        app.run_worker(
            cast(Any, partial(self._render_text_async, pages, seq)),
            exclusive=True,
            group="pdf-text",
        )

    # ── Debounced rendering ──────────────────────────────────────

    def _schedule_render(self) -> None:
        """Debounce: coalesce rapid page flips into a single render."""
        self._reset_scroll_on_image_render = True
        if self._get_app() is None:
            return
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
            self._prefetch_timer = None
        self._prefetch_pending = False
        self._pending_render = True
        self._render_seq += 1
        seq = self._render_seq
        self.set_timer(0.04, lambda: self._do_deferred_render(seq))

    def _do_deferred_render(self, seq: int) -> None:
        if seq != self._render_seq:
            return
        self._pending_render = False
        if not self._engine or self._engine.page_count <= 0:
            return
        if self._get_app() is None:
            return

        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            self._scroll_to_loaded_page(self.current_page)
        elif self.view_mode == ViewMode.IMAGE:
            self._schedule_image_render()
            self.query_one("#pdf-scroll").scroll_home(animate=False, force=True, immediate=True)
        else:
            self._show_paginated_page()

    # ── Cooperative prefetch ─────────────────────────────────────

    def _arm_prefetch_timer(
        self,
        page_num: int,
        render_width: int,
        preencode: bool,
        *,
        target_aspect: float | None = None,
        spread_right_page: int | None = None,
    ) -> None:
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
        if target_aspect is None and spread_right_page is None:
            self._prefetch_timer = self.set_timer(
                0.05,
                lambda pp=page_num, rw=render_width, pe=preencode: self._prefetch_one(pp, rw, pe),
            )
        else:
            self._prefetch_timer = self.set_timer(
                0.05,
                lambda pp=page_num, rw=render_width, pe=preencode, ta=target_aspect, srp=spread_right_page: (
                    self._prefetch_one(pp, rw, pe, target_aspect=ta, spread_right_page=srp)
                ),
            )

    def _prefetch_adjacent(self) -> None:
        """Schedule background cache warm-up for nearby pages."""
        engine = self._engine
        if not engine or getattr(engine, "_closed", False) or engine.page_count <= 0:
            return
        if self._get_app() is None:
            return
        if self._prefetch_in_flight:
            self._prefetch_pending = True
            return

        total = engine.page_count
        mode = self.view_mode
        if mode == ViewMode.IMAGE:
            max_cached = getattr(engine, "_max_image_cache", 24)
        else:
            max_cached = getattr(engine, "_max_text_cache", 128)
        if max_cached <= 0:
            return

        eff_layout = self.effective_layout
        is_continuous = (
            self.scroll_mode == ScrollMode.CONTINUOUS and eff_layout == PageLayout.SINGLE
        )

        if mode == ViewMode.IMAGE:
            cols, rows = self._viewport_dimensions()
            if eff_layout == PageLayout.SPREAD:
                cur = self.get_visible_pages()
                adj_spreads: list[tuple[int, ...]] = []
                if cur:
                    if cur[-1] + 1 < total:
                        adj_spreads.append(
                            spread_pages_for(cur[-1] + 1, total, cover_page=self._cover_page)
                        )
                    if cur[0] > 0:
                        adj_spreads.append(
                            spread_pages_for(cur[0] - 1, total, cover_page=self._cover_page)
                        )
                spread_slots = max(0, getattr(engine, "_max_spread_cache", 6) - 1)
                single_slots = max(0, max_cached - 1)
                seen_pages = 0
                for spread_idx, sp in enumerate(adj_spreads):
                    rw, ta = self._image_render_params(sp, cols, rows)
                    if len(sp) == 2 and ta is not None:
                        if spread_idx >= spread_slots:
                            continue
                        if not engine.is_spread_image_cached(sp[0], sp[1], rw, target_aspect=ta):
                            self._arm_prefetch_timer(
                                sp[0],
                                rw,
                                True,
                                target_aspect=ta,
                                spread_right_page=sp[1],
                            )
                            return
                    elif len(sp) == 2:
                        half_w = max(200, (rw - 12) // 2)
                        for p in sp:
                            if seen_pages >= single_slots:
                                return
                            seen_pages += 1
                            if not engine.is_image_cached(p, half_w):
                                self._arm_prefetch_timer(p, half_w, False)
                                return
                    else:
                        if seen_pages >= single_slots:
                            return
                        seen_pages += 1
                        cached = (
                            engine.is_image_cached(sp[0], rw, target_aspect=ta)
                            if ta is not None
                            else engine.is_image_cached(sp[0], rw)
                        )
                        if not cached:
                            self._arm_prefetch_timer(sp[0], rw, True, target_aspect=ta)
                            return
                return

            if is_continuous and self._loaded_pages:
                min_l = min(self._loaded_pages)
                max_l = max(self._loaded_pages)
                raw_candidates = [max_l + 1, min_l - 1, max_l + 2, min_l - 2]
                img_candidates = [
                    p
                    for p in raw_candidates
                    if 0 <= p < total
                    and p not in self._loaded_pages
                    and p not in self._loading_pages
                ][: max(0, max_cached - len(self._loaded_pages) - 1)]
            else:
                page = self.current_page
                img_candidates = [
                    p for offset in (1, -1, 2, -2, 3, -3) if 0 <= (p := page + offset) < total
                ][: max(0, max_cached - 1)]
            for p in img_candidates:
                rw, ta = self._image_render_params((p,), cols, rows)
                cached = (
                    engine.is_image_cached(p, rw, target_aspect=ta)
                    if ta is not None
                    else engine.is_image_cached(p, rw)
                )
                if not cached:
                    self._arm_prefetch_timer(p, rw, True, target_aspect=ta)
                    return
            return

        candidates: list[int] = []
        if eff_layout == PageLayout.SPREAD:
            cur = self.get_visible_pages()
            if cur:
                if cur[-1] + 1 < total:
                    candidates.extend(
                        spread_pages_for(cur[-1] + 1, total, cover_page=self._cover_page)
                    )
                if cur[0] > 0:
                    candidates.extend(
                        spread_pages_for(cur[0] - 1, total, cover_page=self._cover_page)
                    )
        else:
            page = self.current_page
            for offset in (1, -1, 2, -2, 3, -3):
                p = page + offset
                if 0 <= p < total:
                    candidates.append(p)

        candidates = candidates[: max(0, max_cached - 1)]
        for p in candidates:
            if p in self._loading_pages or (is_continuous and p in self._loaded_pages):
                continue
            if not engine.is_page_cached(p):
                self._arm_prefetch_timer(p, 0, True)
                return

    def _prefetch_one(
        self,
        page_num: int,
        render_width: int | None = None,
        preencode: bool = True,
        *,
        target_aspect: float | None = None,
        spread_right_page: int | None = None,
    ) -> None:
        """Prefetch a single page or spread off the UI thread, then chain to next."""
        self._prefetch_timer = None
        if self._prefetch_in_flight:
            self._prefetch_pending = True
            return
        engine = self._engine
        if (
            not engine
            or getattr(engine, "_closed", False)
            or not (0 <= page_num < engine.page_count)
        ):
            return
        app = self._get_app()
        if app is None:
            return

        mode = self.view_mode
        if mode == ViewMode.IMAGE:
            if spread_right_page is not None:
                if not (0 <= spread_right_page < engine.page_count):
                    return
                if render_width is None:
                    render_width, target_aspect = self._image_render_params(
                        (page_num, spread_right_page)
                    )
                if target_aspect is not None:
                    if engine.is_spread_image_cached(
                        page_num, spread_right_page, render_width, target_aspect=target_aspect
                    ):
                        return
                elif engine.is_spread_image_cached(page_num, spread_right_page, render_width):
                    return
            else:
                if render_width is None:
                    render_width = self._get_image_render_width(spread=False)
                if target_aspect is not None:
                    if engine.is_image_cached(page_num, render_width, target_aspect=target_aspect):
                        return
                elif engine.is_image_cached(page_num, render_width):
                    return
        else:
            render_width = 0
            target_aspect = None
            spread_right_page = None
            if page_num in self._loading_pages or engine.is_page_cached(page_num):
                return

        self._prefetch_in_flight = True
        try:
            app.run_worker(
                cast(
                    Any,
                    partial(
                        self._prefetch_one_async,
                        engine,
                        page_num,
                        mode,
                        render_width,
                        preencode,
                        target_aspect=target_aspect,
                        spread_right_page=spread_right_page,
                    ),
                ),
                exclusive=True,
                group="pdf-prefetch",
            )
        except Exception:
            self._prefetch_in_flight = False
            raise

    async def _prefetch_one_async(
        self,
        engine: PDFEngine,
        page_num: int,
        mode: ViewMode,
        render_width: int,
        preencode: bool = True,
        *,
        target_aspect: float | None = None,
        spread_right_page: int | None = None,
    ) -> None:
        """Run a single page/spread prefetch in a background thread, then chain."""
        completed = False
        cancelled = False
        try:
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            if self._get_app() is None:
                return

            recolor_mode = self._image_recolor

            def _prefetch_image() -> None:
                if spread_right_page is not None:
                    if target_aspect is not None:
                        img = engine.render_spread_image(
                            page_num,
                            spread_right_page,
                            render_width,
                            target_aspect=target_aspect,
                        )
                    else:
                        img = engine.render_spread_image(page_num, spread_right_page, render_width)
                elif target_aspect is not None:
                    img = engine.render_page_image(
                        page_num, render_width, target_aspect=target_aspect
                    )
                else:
                    img = engine.render_page_image(page_num, render_width)
                if (
                    preencode
                    and recolor_mode == "none"
                    and getattr(_get_ti_image_class(), "is_fast_tgp", False)
                    and isinstance(img, PILImage.Image)
                ):
                    encode_pil_png_base64(img)

            try:
                if mode == ViewMode.IMAGE:
                    await asyncio.to_thread(_prefetch_image)
                else:
                    await asyncio.to_thread(engine.get_page_markdown, page_num)
                completed = True
            except Exception:
                return
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            self._prefetch_in_flight = False
            pending = self._prefetch_pending
            self._prefetch_pending = False
            if not cancelled:
                current_engine = self._engine
                if (
                    current_engine is not None
                    and not getattr(current_engine, "_closed", False)
                    and self._get_app() is not None
                    and (
                        pending
                        or (completed and current_engine is engine and self.view_mode == mode)
                    )
                ):
                    self._prefetch_adjacent()

    # ── Navigation, History & Zoom ──────────────────────────────

    def next_page(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        total = self._engine.page_count
        if self.effective_layout == PageLayout.SPREAD:
            target = next_spread_anchor(self.current_page, total, cover_page=self._cover_page)
            if target is None:
                return
        else:
            target = self.current_page + 1
            if target >= total:
                return
        self.current_page = target
        self._schedule_render()

    def prev_page(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        total = self._engine.page_count
        if self.effective_layout == PageLayout.SPREAD:
            target = prev_spread_anchor(self.current_page, total, cover_page=self._cover_page)
            if target is None:
                return
        else:
            target = self.current_page - 1
            if target < 0:
                return
        self.current_page = target
        self._schedule_render()

    def go_to_page(self, page: int, *, record_history: bool = True) -> None:
        if not self._engine or not (0 <= page < self._engine.page_count):
            return
        target = self._spread_anchor(page)
        if record_history and target != self.current_page:
            if not self._back_stack or self._back_stack[-1] != self.current_page:
                self._back_stack.append(self.current_page)
                if len(self._back_stack) > self._MAX_JUMP_HISTORY:
                    self._back_stack.pop(0)
            self._forward_stack.clear()
        self.current_page = target
        self._schedule_render()

    def _jump_stack(self, source: list[int], dest: list[int]) -> bool:
        if not self._engine or self._engine.page_count <= 0:
            return False
        total = self._engine.page_count
        target: int | None = None
        eff_layout = self.effective_layout
        while source:
            candidate = source.pop()
            if not (0 <= candidate < total):
                continue
            normalized = self._spread_anchor(candidate, layout=eff_layout)
            if normalized != self.current_page:
                target = normalized
                break
        if target is None:
            return False
        if 0 <= self.current_page < total and (not dest or dest[-1] != self.current_page):
            dest.append(self.current_page)
            if len(dest) > self._MAX_JUMP_HISTORY:
                dest.pop(0)
        self.go_to_page(target, record_history=False)
        return True

    def jump_back(self) -> bool:
        return self._jump_stack(self._back_stack, self._forward_stack)

    def jump_forward(self) -> bool:
        return self._jump_stack(self._forward_stack, self._back_stack)

    def first_page(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        if self.current_page == 0 and (
            self.effective_scroll_mode != ScrollMode.CONTINUOUS or 0 in self._loaded_pages
        ):
            scroll = self.query_one("#pdf-scroll")
            if isinstance(scroll, _ReaderScrollContainer):
                scroll.clear_pre_resize_ratios()
            scroll.scroll_home(
                animate=False,
                immediate=True,
                x_axis=scroll.scroll_y == 0,
            )
            self._pin_scroll_page(0)
            return
        self.go_to_page(0)

    def last_page(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        target = self._spread_anchor(self._engine.page_count - 1)
        if self.current_page == target and (
            self.effective_scroll_mode != ScrollMode.CONTINUOUS or target in self._loaded_pages
        ):
            scroll = self.query_one("#pdf-scroll")
            if isinstance(scroll, _ReaderScrollContainer):
                scroll.clear_pre_resize_ratios()
            scroll.scroll_end(
                animate=False,
                immediate=True,
                x_axis=scroll.is_vertical_scroll_end,
            )
            self._pin_scroll_page(target)
            return
        self.go_to_page(target)

    def scroll_lines(self, delta: int) -> None:
        if not self._engine:
            return
        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        scroll.scroll_relative(y=delta, animate=False, immediate=True)

    def scroll_half_page(self, direction: int) -> None:
        if not self._engine:
            return
        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        step = max(1, scroll.size.height // 2)
        scroll.scroll_relative(y=direction * step, animate=False, immediate=True)

    def scroll_page(self, direction: int) -> None:
        if not self._engine or direction == 0:
            return
        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        step = max(1, scroll.scrollable_content_region.height)
        sign = 1 if direction > 0 else -1
        scroll.scroll_relative(y=sign * step, animate=False, immediate=True)

    def scroll_horizontal(self, delta: int) -> None:
        """Pan horizontally when IMAGE zoom exceeds the viewport width."""
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        scroll = self.query_one("#pdf-scroll")
        if isinstance(scroll, _ReaderScrollContainer):
            scroll.clear_pre_resize_ratios()
        scroll.scroll_relative(x=delta, animate=False, immediate=True)

    def _has_document(self) -> bool:
        return self._engine is not None and self._engine.page_count > 0

    def _step_text_width(self, delta_steps: int) -> None:
        cols, _ = self._viewport_dimensions()
        is_spread = self.effective_layout == PageLayout.SPREAD
        min_r = self._SPREAD_TEXT_MIN_RATIO if is_spread else self._TEXT_WIDTH_MIN_RATIO
        if self._text_width_mode == TextWidthMode.CUSTOM:
            cur_r = max(min_r, min(self._TEXT_WIDTH_MAX_RATIO, self._text_width_ratio))
            next_r = round(cur_r + delta_steps * self._TEXT_WIDTH_STEP, 2)
        elif cols <= 0:
            cur_r = 1.0 if self._text_width_mode == TextWidthMode.FULL else self._TEXT_COMFORT_RATIO
            next_r = round(cur_r + delta_steps * self._TEXT_WIDTH_STEP, 2)
        else:
            computed = self._compute_text_width(cols, spread=is_spread)
            cur_cols = cols if computed == "1fr" else int(computed)
            eff = cur_cols / cols
            if delta_steps < 0:
                next_r = round(math.floor((eff - 1e-6) * 10) / 10, 2)
            else:
                next_r = round(math.ceil((eff + 1e-6) * 10) / 10, 2)

        next_r = max(min_r, min(self._TEXT_WIDTH_MAX_RATIO, next_r))
        if next_r >= 1.0:
            self._text_width_mode = TextWidthMode.FULL
            self._text_width_ratio = 1.0
        else:
            self._text_width_mode = TextWidthMode.CUSTOM
            self._text_width_ratio = next_r
        self._apply_text_width_styles()
        self._sync_indicators()

    def _flush_image_zoom(self) -> None:
        self._zoom_timer = None
        if (
            not self._engine
            or self._engine.page_count <= 0
            or self.view_mode != ViewMode.IMAGE
            or not self.is_mounted
        ):
            return
        if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
            cols, rows = self._viewport_dimensions()
            app = self._get_app()
            if app is not None:
                with app.batch_update():
                    self._reflow_continuous_images(cols, rows)
                    with suppress(Exception):
                        self.query_one("#pdf-scroll").refresh()
            else:
                self._reflow_continuous_images(cols, rows)
            return
        try:
            img_widget = self.query_one("#pdf-image", _LazyPDFImage)
            cols, rows = self._viewport_dimensions()
            if (
                img_widget.image is not None
                and self._last_image_size != (0, 0)
                and self._last_rendered_pages == self.get_visible_pages()
                and self._compressed_image_target_aspect(cols, rows) == self._last_image_aspect
            ):
                scroll = self.query_one("#pdf-scroll")
                ratio_x, ratio_y = self._capture_scroll_ratios(scroll)
                app = self._get_app()
                if app is not None:
                    with app.batch_update():
                        tw, th = self._apply_image_zoom_styles(cols, rows)
                        self._sync_image_scroll_position(
                            scroll,
                            cols,
                            rows,
                            tw,
                            th,
                            ratio_x=ratio_x,
                            ratio_y=ratio_y,
                            reset=(self._zoom_mode == ZoomMode.FIT_PAGE),
                        )
                        scroll.refresh()
                else:
                    tw, th = self._apply_image_zoom_styles(cols, rows)
                    self._sync_image_scroll_position(
                        scroll,
                        cols,
                        rows,
                        tw,
                        th,
                        ratio_x=ratio_x,
                        ratio_y=ratio_y,
                        reset=(self._zoom_mode == ZoomMode.FIT_PAGE),
                    )
                return
        except Exception:
            pass
        self._schedule_image_render()

    def _zoom_debounce_seconds(self) -> float:
        return (
            self._TGP_ZOOM_DEBOUNCE
            if getattr(_get_ti_image_class(), "is_fast_tgp", False)
            else self._ZOOM_DEBOUNCE
        )

    def _apply_zoom_change(self, *, immediate: bool = False) -> None:
        self._sync_indicators()
        if self._zoom_timer is not None:
            self._zoom_timer.stop()
            self._zoom_timer = None
        if immediate or self._get_app() is None:
            self._flush_image_zoom()
            return
        self._zoom_timer = self.set_timer(self._zoom_debounce_seconds(), self._flush_image_zoom)

    def zoom_in(self) -> None:
        if not self._has_document():
            return
        if self.view_mode == ViewMode.TEXT:
            self._step_text_width(1)
            return
        fit_p_r = self._fit_page_width_ratio()
        if self._zoom_mode == ZoomMode.FIT_WIDTH or (
            self._zoom_mode == ZoomMode.FIT_PAGE and fit_p_r >= 1.0 - 1e-6
        ):
            return
        if self._zoom_mode == ZoomMode.CUSTOM:
            if self._zoom_scale >= self._MAX_ZOOM - 1e-6:
                return
            next_scale = round(self._zoom_scale + self._ZOOM_STEP, 2)
        else:
            eff = self._effective_image_zoom_scale()
            if eff >= self._MAX_ZOOM - 1e-6:
                return
            next_scale = round(math.ceil((eff + 1e-6) / self._ZOOM_STEP) * self._ZOOM_STEP, 2)
        if next_scale >= self._MAX_ZOOM - 1e-6:
            self._zoom_mode = ZoomMode.FIT_WIDTH
            self._zoom_scale = 1.0
        else:
            self._zoom_mode = ZoomMode.CUSTOM
            self._zoom_scale = max(self._MIN_ZOOM, next_scale)
        self._apply_zoom_change()

    def zoom_out(self) -> None:
        if not self._has_document():
            return
        if self.view_mode == ViewMode.TEXT:
            self._step_text_width(-1)
            return
        if self._zoom_mode == ZoomMode.FIT_PAGE:
            return
        fit_p_r = self._fit_page_width_ratio()
        if self._zoom_mode == ZoomMode.CUSTOM:
            cur_scale = min(self._zoom_scale, self._MAX_ZOOM)
            next_scale = round(cur_scale - self._ZOOM_STEP, 2)
        else:
            eff = min(self._effective_image_zoom_scale(), self._MAX_ZOOM)
            next_scale = round(math.floor((eff - 1e-6) / self._ZOOM_STEP) * self._ZOOM_STEP, 2)
        if next_scale <= fit_p_r + 1e-6:
            self._zoom_mode = ZoomMode.FIT_PAGE
            self._zoom_scale = 1.0
        else:
            self._zoom_mode = ZoomMode.CUSTOM
            self._zoom_scale = max(self._MIN_ZOOM, min(self._MAX_ZOOM, next_scale))
        self._apply_zoom_change()

    def zoom_reset(self) -> None:
        if not self._has_document():
            return
        if self.view_mode == ViewMode.TEXT:
            self._text_width_mode = self._default_text_width_mode
            self._text_width_ratio = self._default_text_width_ratio
            self._apply_text_width_styles()
            self._sync_indicators()
            return
        self._zoom_mode = self._default_zoom_mode
        self._zoom_scale = 1.0
        self._apply_zoom_change()

    def toggle_fit_mode(self) -> None:
        if not self._has_document():
            return
        if self.view_mode == ViewMode.TEXT:
            if self._text_width_mode == TextWidthMode.COMFORT:
                self._text_width_mode = TextWidthMode.FULL
                self._text_width_ratio = 1.0
            elif self._text_width_mode == TextWidthMode.FULL:
                self._text_width_mode = TextWidthMode.COMFORT
                self._text_width_ratio = self._TEXT_COMFORT_RATIO
            elif self._text_width_ratio < 1.0:
                self._text_width_mode = TextWidthMode.FULL
                self._text_width_ratio = 1.0
            else:
                self._text_width_mode = TextWidthMode.COMFORT
                self._text_width_ratio = self._TEXT_COMFORT_RATIO
            self._apply_text_width_styles()
            self._sync_indicators()
            return

        if self._zoom_mode == ZoomMode.FIT_PAGE:
            self._zoom_mode = ZoomMode.FIT_WIDTH
        elif self._zoom_mode == ZoomMode.FIT_WIDTH:
            self._zoom_mode = ZoomMode.FIT_HEIGHT
        else:
            self._zoom_mode = ZoomMode.FIT_PAGE
        self._zoom_scale = 1.0
        self._apply_zoom_change()

    def set_search_highlight(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        regex: bool = False,
        refresh: bool = True,
    ) -> None:
        if not query:
            case_sensitive = False
            regex = False
        if (
            query == self._search_query
            and case_sensitive == self._search_case_sensitive
            and regex == self._search_regex
        ):
            return
        self._search_query = query
        self._search_case_sensitive = case_sensitive
        self._search_regex = regex
        if self._engine and self.view_mode == ViewMode.TEXT:
            if self.effective_scroll_mode == ScrollMode.CONTINUOUS:
                self._clear_dynamic_pages()
            if refresh:
                self._schedule_render()

    def clear_search_highlight(self, *, refresh: bool = True) -> None:
        self.set_search_status("")
        self.set_search_highlight("", refresh=refresh)

    def set_search_status(self, status: str) -> None:
        try:
            self.query_one(PageIndicator).search_status = status
        except Exception:
            pass

    def _scroll_to_loaded_page(self, page: int) -> None:
        """Ensure *page* is loaded and scroll to its separator."""
        if not self._engine:
            return
        if page not in self._loaded_pages:
            self._clear_dynamic_pages()
            self.query_one("#pdf-content", Markdown).display = False
            self._hide_image_widget()
            scroll = self.query_one("#pdf-scroll")
            self._compensating_scroll = True
            try:
                scroll.scroll_to(y=0, animate=False, force=True, immediate=True)
            finally:
                self._compensating_scroll = False
            back_pad = 2 if self.view_mode == ViewMode.IMAGE else 1
            ahead = self._continuous_load_ahead()
            start = max(0, page - back_pad)
            end = min(page + ahead + 1, self._engine.page_count)
            self._load_dynamic_pages(start, end, scroll_to=page)
            return

        pair = self._page_widgets.get(page)
        if pair is not None and pair[0].parent is not None:
            self._compensating_scroll = True
            try:
                pair[0].scroll_visible(top=True, animate=False, immediate=True)
            finally:
                self._compensating_scroll = False
            if self.view_mode == ViewMode.TEXT and self._search_query:
                self._scroll_markdown_to_first_match((pair[1],))
            self._pin_scroll_page(page)
        if self.view_mode == ViewMode.IMAGE:
            min_loaded = min(self._loaded_pages)
            max_loaded = max(self._loaded_pages)
            ahead = self._continuous_load_ahead()
            if (
                page >= max_loaded - 1
                and max_loaded < self._engine.page_count - 1
                and not any(p >= max_loaded for p in self._loading_pages)
            ):
                self._load_dynamic_pages(
                    max_loaded + 1,
                    min(max_loaded + ahead + 1, self._engine.page_count),
                )
            elif (
                page <= min_loaded + 1
                and min_loaded > 0
                and not any(p <= min_loaded for p in self._loading_pages)
            ):
                self._load_dynamic_pages(max(0, min_loaded - ahead), min_loaded)
        self._prefetch_adjacent()

    def get_current_text(self) -> str:
        visible = self.get_visible_pages()
        if not visible or not self._engine:
            return ""
        if len(visible) == 1:
            return self._engine.get_page_markdown(visible[0])
        parts = [f"--- Page {p + 1} ---\n{self._engine.get_page_markdown(p)}" for p in visible]
        return "\n\n".join(parts)

    def get_current_page_paragraphs(self) -> list[str]:
        """Return clean, non-empty paragraphs from currently visible page(s)."""
        raw = self.get_current_text()
        if not raw or not raw.strip():
            return []
        kept_lines = [
            line
            for line in raw.splitlines()
            if not _PAGE_SEP_LINE_RE.match(line) and not _HR_LINE_RE.match(line)
        ]
        cleaned = "\n".join(kept_lines)
        paragraphs: list[str] = []
        for block in re.split(r"\n[ \t]*\n+", cleaned):
            collapsed = " ".join(block.split())
            if not collapsed:
                continue
            collapsed = re.sub(r"^#{1,6}[ \t]+", "", collapsed).strip()
            if collapsed:
                paragraphs.append(collapsed)
        return paragraphs

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        """Navigate to internal page targets (e.g. #page=42, #p42, page:42, #42)."""
        href = (event.href or "").strip()
        match = _INTERNAL_PAGE_HREF_RE.match(href)
        if match is None:
            return
        event.stop()
        if not self._engine or self._engine.page_count <= 0:
            return
        page_idx = int(match.group(1)) - 1
        if 0 <= page_idx < self._engine.page_count:
            self.go_to_page(page_idx, record_history=True)
