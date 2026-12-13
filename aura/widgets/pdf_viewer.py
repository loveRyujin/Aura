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
import os
import re
from enum import Enum
from typing import TYPE_CHECKING

import textual_image.renderable  # noqa: F401 — detect terminal caps before App starts
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer
from textual.dom import NoActiveAppError
from textual.events import Resize
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Label, Markdown, Static

from aura.pdf_engine import PDFEngine

if TYPE_CHECKING:
    from textual.app import AwaitRemove
    from textual.timer import Timer
    from textual_image.widget._base import Image as _BaseImageWidget

_RENDERER_OVERRIDE = os.environ.get("AURA_RENDERER", "auto").lower()


def _select_image_widget() -> type[_BaseImageWidget]:
    """Select the textual-image widget class.

    Explicit AURA_RENDERER override takes priority; otherwise textual-image's
    own escape-sequence detection decides (halfcell on most WSL2 setups).
    """
    if _RENDERER_OVERRIDE == "sixel":
        from textual_image.widget.sixel import Image as SixelWidget
        return SixelWidget
    elif _RENDERER_OVERRIDE == "tgp":
        from textual_image.widget import TGPImage
        return TGPImage
    elif _RENDERER_OVERRIDE == "halfcell":
        from textual_image.widget import HalfcellImage
        return HalfcellImage
    elif _RENDERER_OVERRIDE == "unicode":
        from textual_image.widget import UnicodeImage
        return UnicodeImage
    else:
        from textual_image.widget import Image as AutoWidget
        return AutoWidget


TIImage = _select_image_widget()


def _renderer_label() -> str:
    name = TIImage.__module__
    if "sixel" in name:
        return "SIXEL"
    if "tgp" in name.lower() or TIImage.__name__ == "TGPImage":
        return "TGP"
    return "IMG"


class ViewMode(Enum):
    TEXT = "text"
    IMAGE = "image"


class ScrollMode(Enum):
    PAGINATED = "paginated"
    CONTINUOUS = "continuous"


class ZoomMode(Enum):
    FIT_WIDTH = "fit-width"
    FIT_HEIGHT = "fit-height"
    CUSTOM = "custom"


_MD_PROTECT_RE = re.compile(
    r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`|\]\([^)\n]+\))"
)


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

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        pattern = re.compile(query if regex else re.escape(query), flags)
    except re.error:
        return markdown

    def _wrap(match: re.Match[str]) -> str:
        text = match.group(0)
        if not text:
            return text
        if "`" in text:
            return f"**{text}**"
        return f"**`{text}`**"

    segments = _MD_PROTECT_RE.split(markdown)
    for idx in range(0, len(segments), 2):
        if segments[idx]:
            segments[idx] = pattern.sub(_wrap, segments[idx])
    return "".join(segments)


class PageIndicator(Static):
    page = reactive(0)
    total = reactive(0)
    mode = reactive(ViewMode.TEXT)
    scroll_mode = reactive(ScrollMode.PAGINATED)
    bookmarked = reactive(False)
    zoom_label = reactive("FIT-W")
    search_status = reactive("")

    def render(self) -> str:
        if self.total == 0:
            return "No file loaded"
        if self.mode == ViewMode.TEXT:
            mode_label = "TXT"
        else:
            zoom = f" {self.zoom_label}" if self.zoom_label else ""
            mode_label = f"{_renderer_label()}{zoom}"
        scroll_label = "SCROLL" if self.scroll_mode == ScrollMode.CONTINUOUS else "PAGE"
        bookmark_label = "  BM" if self.bookmarked else ""
        search_label = f"  {self.search_status}" if self.search_status else ""
        return (
            f" Page {self.page + 1}/{self.total}"
            f"  [{mode_label}]  [{scroll_label}]"
            f"{bookmark_label}{search_label}"
            f"  [v]view [c]scroll "
        )


class PDFViewer(Widget):
    """Main PDF content display with text/image mode toggle.

    Supports two scroll modes (toggled with ``c``):
    - PAGINATED: classic single-page view (left/right to flip).
    - CONTINUOUS: pages load dynamically as the user scrolls down.

    IMAGE view is always paginated.
    """

    _LOAD_AHEAD = 5
    _MAX_JUMP_HISTORY = 100
    _MIN_ZOOM = 0.5
    _MAX_ZOOM = 2.5
    _ZOOM_STEP = 0.25

    DEFAULT_CSS = """
    PDFViewer {
        width: 1fr;
        height: 1fr;
    }
    PDFViewer #pdf-scroll {
        height: 1fr;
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
        width: 1fr;
        height: auto;
    }
    """

    class PageChanged(Message):
        def __init__(self, page: int, total: int) -> None:
            super().__init__()
            self.page = page
            self.total = total

    current_page: reactive[int] = reactive(0)
    view_mode: reactive[ViewMode] = reactive(ViewMode.TEXT)
    scroll_mode: reactive[ScrollMode] = reactive(ScrollMode.PAGINATED)

    def __init__(self) -> None:
        super().__init__()
        self._engine: PDFEngine | None = None
        self._loaded_pages: set[int] = set()
        self._loading_pages: set[int] = set()
        self._pending_removals: list[tuple[AwaitRemove, Widget]] = []
        self._pending_scroll_target: int | None = None
        self._pending_render: bool = False
        self._render_seq: int = 0
        self._text_render_seq: int = 0
        self._image_render_seq: int = 0
        self._scroll_load_seq: int = 0
        self._resize_timer: Timer | None = None
        self._prefetch_timer: Timer | None = None
        self._last_image_width: int = 0
        self._zoom_mode: ZoomMode = ZoomMode.FIT_WIDTH
        self._zoom_scale: float = 1.0
        self._back_stack: list[int] = []
        self._forward_stack: list[int] = []
        self._search_query: str = ""
        self._search_case_sensitive: bool = False
        self._search_regex: bool = False

    def compose(self) -> ComposeResult:
        yield Label("Press [b]o[/b] to open a document", id="welcome-label")
        with ScrollableContainer(id="pdf-scroll"):
            yield Markdown("", id="pdf-content")
            yield TIImage(id="pdf-image")
        yield PageIndicator(id="page-bar")

    def on_mount(self) -> None:
        self.query_one("#pdf-scroll").display = False
        self.query_one("#page-bar").display = False
        self.query_one("#pdf-image").display = False
        self.query_one("#pdf-content").display = False
        self.set_interval(0.2, self._check_scroll)

    def on_unmount(self) -> None:
        self._stop_timers()

    def _stop_timers(self) -> None:
        if self._resize_timer is not None:
            self._resize_timer.stop()
            self._resize_timer = None
        if self._prefetch_timer is not None:
            self._prefetch_timer.stop()
            self._prefetch_timer = None

    def _get_app(self) -> App | None:
        try:
            app = self.app
        except NoActiveAppError:
            return None
        if isinstance(app, App) and not self.is_mounted:
            return None
        return app

    def _get_image_render_width(self) -> int:
        try:
            cols = self.query_one("#pdf-scroll").size.width
        except Exception:
            cols = 0
        base = max(800, cols * 10)
        if self._zoom_mode == ZoomMode.CUSTOM:
            return max(400, int(base * self._zoom_scale))
        return base

    def _apply_image_zoom_styles(self, cols: int) -> None:
        try:
            img_widget = self.query_one("#pdf-image", TIImage)
        except Exception:
            return
        if self._zoom_mode == ZoomMode.FIT_HEIGHT:
            img_widget.styles.width = "auto"
            img_widget.styles.height = "100%"
        elif self._zoom_mode == ZoomMode.CUSTOM:
            target_cols = max(20, int(max(cols, 80) * self._zoom_scale))
            img_widget.styles.width = target_cols
            img_widget.styles.height = "auto"
        else:
            img_widget.styles.width = "1fr"
            img_widget.styles.height = "auto"

    def _sync_zoom_indicator(self) -> None:
        try:
            indicator = self.query_one(PageIndicator)
        except Exception:
            return
        if self._zoom_mode == ZoomMode.FIT_HEIGHT:
            indicator.zoom_label = "FIT-H"
        elif self._zoom_mode == ZoomMode.CUSTOM:
            indicator.zoom_label = f"{int(round(self._zoom_scale * 100))}%"
        else:
            indicator.zoom_label = "FIT-W"

    def on_resize(self, event: Resize) -> None:
        """Debounced re-render when container width changes in IMAGE mode."""
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        if self._get_app() is None:
            return
        new_width = event.size.width
        if new_width <= 0 or new_width == self._last_image_width:
            return
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(
            0.15, lambda w=new_width: self._on_resize_debounced(w)
        )

    def _on_resize_debounced(self, width: int) -> None:
        self._resize_timer = None
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        if self._get_app() is None:
            return
        if width <= 0 or width == self._last_image_width:
            return
        self._last_image_width = width
        self._schedule_image_render()

    @property
    def engine(self) -> PDFEngine | None:
        return self._engine

    # ── Lifecycle ────────────────────────────────────────────────

    def show_loading(self, message: str = "Loading PDF...") -> None:
        """Show immediate loading state while a PDF opens off the UI thread."""
        self._stop_timers()
        self._pending_render = False
        self._render_seq += 1
        self._text_render_seq += 1
        self._image_render_seq += 1
        self._clear_dynamic_pages()

        self.query_one("#welcome-label").display = False
        self.query_one("#pdf-scroll").display = True
        self.query_one("#pdf-image").display = False
        md_widget = self.query_one("#pdf-content", Markdown)
        md_widget.display = True
        md_widget.update(message)

    def restore_state(self) -> None:
        """Restore the active PDF view or welcome label if an open fails."""
        if self._engine:
            self.query_one("#welcome-label").display = False
            self.query_one("#pdf-scroll").display = True
            self.query_one("#page-bar").display = True
            self._rebuild()
        else:
            self.query_one("#pdf-scroll").display = False
            self.query_one("#page-bar").display = False
            self.query_one("#pdf-image").display = False
            self.query_one("#pdf-content").display = False
            self.query_one("#welcome-label").display = True

    def load_pdf(self, engine: PDFEngine, initial_page: int = 0) -> None:
        self._stop_timers()
        self._last_image_width = 0
        self._back_stack.clear()
        self._forward_stack.clear()
        self._zoom_mode = ZoomMode.FIT_WIDTH
        self._zoom_scale = 1.0
        self._search_query = ""
        self._search_case_sensitive = False
        self._search_regex = False
        if self._engine:
            self._engine.close()
        self._engine = engine

        self.query_one("#welcome-label").display = False
        self.query_one("#pdf-scroll").display = True
        self.query_one("#page-bar").display = True

        target = min(max(0, initial_page), max(0, engine.page_count - 1))
        indicator = self.query_one(PageIndicator)
        indicator.search_status = ""
        self._sync_zoom_indicator()
        indicator.total = engine.page_count
        indicator.page = target
        self.current_page = target
        self._rebuild()

    # ── Reactive watchers ────────────────────────────────────────

    def watch_current_page(self, value: int) -> None:
        indicator = self.query_one(PageIndicator)
        indicator.page = value
        if self._engine:
            indicator.total = self._engine.page_count
            self.post_message(self.PageChanged(value, self._engine.page_count))

    def watch_view_mode(self, _value: ViewMode) -> None:
        self.query_one(PageIndicator).mode = _value
        self._rebuild()

    def watch_scroll_mode(self, _value: ScrollMode) -> None:
        self.query_one(PageIndicator).scroll_mode = _value
        self._rebuild()

    def set_bookmarked(self, bookmarked: bool) -> None:
        self.query_one(PageIndicator).bookmarked = bookmarked

    # ── Mode toggles ─────────────────────────────────────────────

    def toggle_view_mode(self) -> None:
        if self.view_mode == ViewMode.TEXT:
            self.view_mode = ViewMode.IMAGE
        else:
            self.view_mode = ViewMode.TEXT

    def toggle_scroll_mode(self) -> None:
        if self.scroll_mode == ScrollMode.PAGINATED:
            self.scroll_mode = ScrollMode.CONTINUOUS
        else:
            self.scroll_mode = ScrollMode.PAGINATED

    # ── Rendering ────────────────────────────────────────────────

    def _rebuild(self) -> None:
        """Rebuild content for the current view + scroll mode combination."""
        if not self._engine:
            return

        self._pending_render = False
        self._render_seq += 1
        if self.view_mode != ViewMode.IMAGE:
            self._image_render_seq += 1
        if self.view_mode != ViewMode.TEXT or self.scroll_mode != ScrollMode.PAGINATED:
            self._text_render_seq += 1

        md_widget = self.query_one("#pdf-content", Markdown)
        img_widget = self.query_one("#pdf-image", TIImage)

        self._clear_dynamic_pages()

        if self.view_mode == ViewMode.IMAGE:
            md_widget.display = False
            img_widget.display = True
            self._schedule_image_render()
        elif self.scroll_mode == ScrollMode.PAGINATED:
            img_widget.display = False
            md_widget.display = True
            md_widget.update("Loading page...")
            self._schedule_text_render(self.current_page)
        else:
            img_widget.display = False
            md_widget.display = False
            end = min(
                self.current_page + self._LOAD_AHEAD + 1, self._engine.page_count
            )
            self._load_dynamic_pages(self.current_page, end)

        self.query_one("#pdf-scroll").scroll_home(animate=False)
        self._prefetch_adjacent()

    # ── Paginated helpers ────────────────────────────────────────

    def _show_single_page(self) -> None:
        """Update the single Markdown widget to show current_page."""
        if not self._engine:
            return
        md_widget = self.query_one("#pdf-content", Markdown)
        md_widget.update("Loading page...")
        self._schedule_text_render(self.current_page)
        self.query_one("#pdf-scroll").scroll_home(animate=False)

    # ── Continuous-mode helpers ──────────────────────────────────

    def _clear_dynamic_pages(self) -> None:
        """Remove all dynamically mounted sep / page widgets."""
        scroll = self.query_one("#pdf-scroll")
        keep = {
            self.query_one("#pdf-content", Markdown),
            self.query_one("#pdf-image", TIImage),
        }
        self._remove_dynamic_widgets(
            [child for child in list(scroll.children) if child not in keep]
        )
        self._loaded_pages.clear()
        self._loading_pages.clear()
        self._pending_scroll_target = None
        self._scroll_load_seq += 1

    def _load_dynamic_pages(
        self, start: int, end: int, scroll_to: int | None = None
    ) -> None:
        """Load and mount Markdown widgets for pages [start, end) asynchronously."""
        engine = self._engine
        if not engine or getattr(engine, "_closed", False):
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
                try:
                    self.query_one(f"#sep-{scroll_to}").scroll_visible(
                        top=True, animate=False
                    )
                except Exception:
                    pass
            return

        self._loading_pages.update(pages_to_load)
        if scroll_to is not None:
            self._pending_scroll_target = scroll_to
        seq = self._scroll_load_seq
        app.run_worker(
            self._load_dynamic_pages_async(
                engine, pages_to_load, seq, scroll_to=scroll_to
            ),
            exclusive=False,
            group="pdf-continuous",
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
            return [(p, engine.get_page_markdown(p)) for p in pages_to_load]

        try:
            if any(not engine.is_page_cached(p) for p in pages_to_load):
                page_contents = await asyncio.to_thread(_fetch_all)
            else:
                page_contents = _fetch_all()

            while self._pending_removals:
                rem, widget = self._pending_removals.pop(0)
                if widget.parent is not None:
                    await rem
        except Exception:
            if scroll_to is not None and self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise
        finally:
            self._loading_pages.difference_update(pages_to_load)

        if (
            seq != self._scroll_load_seq
            or self._engine is not engine
            or getattr(engine, "_closed", False)
            or not self.is_mounted
            or self.view_mode != ViewMode.TEXT
            or self.scroll_mode != ScrollMode.CONTINUOUS
        ):
            if scroll_to is not None and self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None
            return

        self._mount_dynamic_pages(page_contents, engine.page_count, scroll_to=scroll_to)

    def _mount_dynamic_pages(
        self,
        page_contents: list[tuple[int, str]],
        total_pages: int,
        scroll_to: int | None = None,
    ) -> None:
        """Mount fetched Markdown pages into #pdf-scroll and evict far pages."""
        if not self.is_mounted or not self._engine:
            return
        scroll = self.query_one("#pdf-scroll")
        img_widget = self.query_one("#pdf-image", TIImage)

        batch: list[Widget] = []
        for p, md in page_contents:
            if p in self._loaded_pages:
                continue
            self._loaded_pages.add(p)
            batch.append(
                Static(
                    f"── Page {p + 1} / {total_pages} ──",
                    id=f"sep-{p}",
                    classes="page-sep",
                )
            )
            rendered = (
                highlight_markdown(
                    md,
                    self._search_query,
                    case_sensitive=self._search_case_sensitive,
                    regex=self._search_regex,
                )
                if self._search_query
                else md
            )
            batch.append(
                Markdown(
                    rendered,
                    id=f"page-{p}",
                )
            )
        if batch:
            scroll.mount_all(batch, before=img_widget)

        self._evict_far_pages()

        if scroll_to is not None:
            if scroll_to in self._loaded_pages:
                def _scroll_later(target: int = scroll_to) -> None:
                    if self._pending_scroll_target == target:
                        self._pending_scroll_target = None
                    try:
                        self.query_one(f"#sep-{target}").scroll_visible(
                            top=True, animate=False
                        )
                    except Exception:
                        pass

                self.call_after_refresh(_scroll_later)
            elif self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None

    def _remove_dynamic_widgets(self, widgets: list[Widget]) -> None:
        """Remove dynamic widgets and track them until detached from DOM."""
        self._pending_removals = [
            item for item in self._pending_removals if item[1].parent is not None
        ]
        for widget in widgets:
            self._pending_removals.append((widget.remove(), widget))

    def _evict_far_pages(self) -> None:
        """Evict dynamically mounted pages outside [current_page - 10, current_page + 15]."""
        if len(self._loaded_pages) <= 30:
            return
        min_keep = self.current_page - 10
        max_keep = self.current_page + 15
        to_evict = [
            p for p in list(self._loaded_pages) if p < min_keep or p > max_keep
        ]
        if not to_evict:
            return
        widgets: list[Widget] = []
        for p in to_evict:
            for selector in (f"#sep-{p}", f"#page-{p}"):
                try:
                    widgets.append(self.query_one(selector))
                except Exception:
                    pass
            self._loaded_pages.discard(p)
        if widgets:
            self._remove_dynamic_widgets(widgets)

    # ── Scroll-driven page loading (CONTINUOUS only) ─────────────

    def _check_scroll(self) -> None:
        """Periodic: load-ahead near bottom + track visible page."""
        try:
            if (
                not self._engine
                or self.view_mode != ViewMode.TEXT
                or self.scroll_mode != ScrollMode.CONTINUOUS
                or not self._loaded_pages
            ):
                return

            scroll = self.query_one("#pdf-scroll")
            if scroll.max_scroll_y > 0 and scroll.scroll_y >= scroll.max_scroll_y * 0.7:
                max_loaded = max(self._loaded_pages)
                if max_loaded < self._engine.page_count - 1:
                    next_end = min(
                        max_loaded + self._LOAD_AHEAD + 1,
                        self._engine.page_count,
                    )
                    self._load_dynamic_pages(max_loaded + 1, next_end)

            if (
                not self._pending_render
                and self._pending_scroll_target is None
                and not self._loading_pages
            ):
                self._update_visible_page()
            self._evict_far_pages()
        except Exception:
            pass

    def _update_visible_page(self) -> None:
        """Determine which page is at the top of the viewport."""
        if not self._loaded_pages:
            return
        scroll = self.query_one("#pdf-scroll")
        viewport_top = scroll.region.y

        best = min(self._loaded_pages)
        for p in sorted(self._loaded_pages):
            try:
                sep = self.query_one(f"#sep-{p}")
                if sep.region.y <= viewport_top + 2:
                    best = p
            except Exception:
                pass

        if best != self.current_page:
            self.current_page = best

    # ── Image rendering (single-page) ────────────────────────────

    def _schedule_image_render(self) -> None:
        if not self._engine:
            return
        app = self._get_app()
        if app is None:
            return
        self._image_render_seq += 1
        seq = self._image_render_seq
        app.run_worker(
            self._render_image_async(seq),
            exclusive=True,
            group="pdf-image",
        )

    async def _render_image_async(self, seq: int | None = None) -> None:
        """Render PDF page via textual-image (auto-selects TGP/Sixel/Unicode)."""
        if not self._engine:
            return

        if seq is None:
            self._image_render_seq += 1
            seq = self._image_render_seq

        scroll_area = self.query_one("#pdf-scroll")
        cols = scroll_area.size.width
        render_width = self._get_image_render_width()
        page = self.current_page
        engine = self._engine

        try:
            pil_img = await asyncio.to_thread(
                engine.render_page_image, page, render_width
            )
        except Exception:
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise

        if (
            seq != self._image_render_seq
            or self._engine is not engine
            or self.current_page != page
            or self.view_mode != ViewMode.IMAGE
        ):
            return

        if cols > 0:
            self._last_image_width = cols
        try:
            self._apply_image_zoom_styles(cols)
            img_widget = self.query_one("#pdf-image", TIImage)
            img_widget.image = pil_img
            self.query_one("#pdf-scroll").scroll_home(animate=False)
        except Exception:
            if not self.is_mounted:
                return
            raise

    async def _render_text_async(self, page: int, seq: int) -> None:
        """Render a text page in the background to avoid UI stalls."""
        if not self._engine:
            return

        engine = self._engine
        try:
            markdown = await asyncio.to_thread(engine.get_page_markdown, page)
        except Exception:
            if self._engine is not engine or getattr(engine, "_closed", False):
                return
            raise

        if (
            seq != self._text_render_seq
            or self._engine is not engine
            or self.current_page != page
            or self.view_mode != ViewMode.TEXT
            or self.scroll_mode != ScrollMode.PAGINATED
        ):
            return
        if self._search_query:
            markdown = highlight_markdown(
                markdown,
                self._search_query,
                case_sensitive=self._search_case_sensitive,
                regex=self._search_regex,
            )
        try:
            self.query_one("#pdf-content", Markdown).update(markdown)
            self.query_one("#pdf-scroll").scroll_home(animate=False)
        except Exception:
            if not self.is_mounted:
                return
            raise

    def _schedule_text_render(self, page: int) -> None:
        if not self._engine:
            return
        app = self._get_app()
        if app is None:
            return
        self._text_render_seq += 1
        seq = self._text_render_seq
        app.run_worker(
            self._render_text_async(page, seq),
            exclusive=True,
            group="pdf-text",
        )

    # ── Debounced rendering ──────────────────────────────────────

    def _schedule_render(self) -> None:
        """Debounce: coalesce rapid page flips into a single render."""
        if self._get_app() is None:
            return
        self._pending_render = True
        self._render_seq += 1
        seq = self._render_seq
        self.set_timer(0.04, lambda: self._do_deferred_render(seq))

    def _do_deferred_render(self, seq: int) -> None:
        if seq != self._render_seq:
            return
        self._pending_render = False
        if not self._engine:
            return
        if self._get_app() is None:
            return

        if self.view_mode == ViewMode.IMAGE:
            self._schedule_image_render()
            self.query_one("#pdf-scroll").scroll_home(animate=False)
        elif self.scroll_mode == ScrollMode.PAGINATED:
            self._show_single_page()
        else:
            self._scroll_to_loaded_page(self.current_page)

        self._prefetch_adjacent()

    # ── Cooperative prefetch ─────────────────────────────────────

    def _prefetch_adjacent(self) -> None:
        """Schedule background cache warm-up for nearby pages."""
        engine = self._engine
        if not engine or getattr(engine, "_closed", False):
            return
        if self._get_app() is None:
            return
        page = self.current_page
        mode = self.view_mode
        if mode == ViewMode.IMAGE:
            render_width = self._get_image_render_width()
            max_cached = getattr(engine, "_max_image_cache", 24)
        else:
            render_width = 0
            max_cached = getattr(engine, "_max_text_cache", 128)

        offsets: tuple[int, ...] = (1, -1, 2, -2, 3, -3)
        if max_cached > 0:
            offsets = offsets[: max(0, max_cached - 1)]
        else:
            return

        for offset in offsets:
            p = page + offset
            if 0 <= p < engine.page_count:
                is_cached = (
                    engine.is_image_cached(p, render_width)
                    if mode == ViewMode.IMAGE
                    else engine.is_page_cached(p)
                )
                if not is_cached:
                    if self._prefetch_timer is not None:
                        self._prefetch_timer.stop()
                    self._prefetch_timer = self.set_timer(
                        0.05, lambda pp=p: self._prefetch_one(pp)
                    )
                    return

    def _prefetch_one(self, page_num: int) -> None:
        """Prefetch a single page off the UI thread, then chain to next."""
        self._prefetch_timer = None
        engine = self._engine
        if not engine or getattr(engine, "_closed", False):
            return
        app = self._get_app()
        if app is None:
            return

        mode = self.view_mode
        if mode == ViewMode.IMAGE:
            render_width = self._get_image_render_width()
            if engine.is_image_cached(page_num, render_width):
                return
        else:
            render_width = 0
            if engine.is_page_cached(page_num):
                return

        app.run_worker(
            self._prefetch_one_async(engine, page_num, mode, render_width),
            exclusive=False,
        )

    async def _prefetch_one_async(
        self,
        engine: PDFEngine,
        page_num: int,
        mode: ViewMode,
        render_width: int,
    ) -> None:
        """Run a single page prefetch in a background thread, then chain."""
        if self._engine is not engine or getattr(engine, "_closed", False):
            return
        if self._get_app() is None:
            return

        try:
            if mode == ViewMode.IMAGE:
                await asyncio.to_thread(
                    engine.render_page_image, page_num, render_width
                )
            else:
                await asyncio.to_thread(engine.get_page_markdown, page_num)
        except Exception:
            return

        if (
            self._engine is not engine
            or getattr(engine, "_closed", False)
            or self.view_mode != mode
            or self._get_app() is None
        ):
            return
        self._prefetch_adjacent()

    # ── Navigation, History & Zoom ──────────────────────────────

    def next_page(self) -> None:
        if not self._engine:
            return
        target = self.current_page + 1
        if target >= self._engine.page_count:
            return
        self.current_page = target
        self._schedule_render()

    def prev_page(self) -> None:
        if not self._engine:
            return
        target = self.current_page - 1
        if target < 0:
            return
        self.current_page = target
        self._schedule_render()

    def go_to_page(self, page: int, *, record_history: bool = True) -> None:
        if not self._engine or not (0 <= page < self._engine.page_count):
            return
        if record_history and page != self.current_page:
            if not self._back_stack or self._back_stack[-1] != self.current_page:
                self._back_stack.append(self.current_page)
                if len(self._back_stack) > self._MAX_JUMP_HISTORY:
                    self._back_stack.pop(0)
            self._forward_stack.clear()
        self.current_page = page
        self._schedule_render()

    def jump_back(self) -> bool:
        if not self._engine or not self._back_stack:
            return False
        target = self._back_stack.pop()
        if target != self.current_page and (
            not self._forward_stack or self._forward_stack[-1] != self.current_page
        ):
            self._forward_stack.append(self.current_page)
            if len(self._forward_stack) > self._MAX_JUMP_HISTORY:
                self._forward_stack.pop(0)
        self.go_to_page(target, record_history=False)
        return True

    def jump_forward(self) -> bool:
        if not self._engine or not self._forward_stack:
            return False
        target = self._forward_stack.pop()
        if target != self.current_page and (
            not self._back_stack or self._back_stack[-1] != self.current_page
        ):
            self._back_stack.append(self.current_page)
            if len(self._back_stack) > self._MAX_JUMP_HISTORY:
                self._back_stack.pop(0)
        self.go_to_page(target, record_history=False)
        return True

    def first_page(self) -> None:
        if not self._engine:
            return
        if self.current_page == 0:
            self.query_one("#pdf-scroll").scroll_home(animate=False)
            return
        self.go_to_page(0)

    def last_page(self) -> None:
        if not self._engine or self._engine.page_count <= 0:
            return
        target = self._engine.page_count - 1
        if self.current_page == target:
            self.query_one("#pdf-scroll").scroll_end(animate=False)
            return
        self.go_to_page(target)

    def scroll_lines(self, delta: int) -> None:
        if not self._engine:
            return
        self.query_one("#pdf-scroll").scroll_relative(y=delta, animate=False)

    def scroll_half_page(self, direction: int) -> None:
        if not self._engine:
            return
        scroll = self.query_one("#pdf-scroll")
        step = max(1, scroll.size.height // 2)
        scroll.scroll_relative(y=direction * step, animate=False)

    def zoom_in(self) -> None:
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        base = 1.0 if self._zoom_mode != ZoomMode.CUSTOM else self._zoom_scale
        self._zoom_mode = ZoomMode.CUSTOM
        self._zoom_scale = min(self._MAX_ZOOM, round(base + self._ZOOM_STEP, 2))
        self._sync_zoom_indicator()
        self._schedule_image_render()
        self._prefetch_adjacent()

    def zoom_out(self) -> None:
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        base = 1.0 if self._zoom_mode != ZoomMode.CUSTOM else self._zoom_scale
        self._zoom_mode = ZoomMode.CUSTOM
        self._zoom_scale = max(self._MIN_ZOOM, round(base - self._ZOOM_STEP, 2))
        self._sync_zoom_indicator()
        self._schedule_image_render()
        self._prefetch_adjacent()

    def zoom_reset(self) -> None:
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        self._zoom_mode = ZoomMode.FIT_WIDTH
        self._zoom_scale = 1.0
        self._sync_zoom_indicator()
        self._schedule_image_render()
        self._prefetch_adjacent()

    def toggle_fit_mode(self) -> None:
        if not self._engine or self.view_mode != ViewMode.IMAGE:
            return
        if self._zoom_mode == ZoomMode.FIT_HEIGHT:
            self._zoom_mode = ZoomMode.FIT_WIDTH
        else:
            self._zoom_mode = ZoomMode.FIT_HEIGHT
        self._zoom_scale = 1.0
        self._sync_zoom_indicator()
        self._schedule_image_render()
        self._prefetch_adjacent()

    def set_search_highlight(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        regex: bool = False,
        refresh: bool = True,
    ) -> None:
        self._search_query = query
        self._search_case_sensitive = case_sensitive
        self._search_regex = regex
        if self._engine and self.view_mode == ViewMode.TEXT:
            if self.scroll_mode == ScrollMode.CONTINUOUS:
                self._clear_dynamic_pages()
            if refresh:
                self._schedule_render()

    def clear_search_highlight(self, *, refresh: bool = True) -> None:
        self._search_query = ""
        self._search_case_sensitive = False
        self._search_regex = False
        try:
            self.query_one(PageIndicator).search_status = ""
        except Exception:
            pass
        if self._engine and self.view_mode == ViewMode.TEXT:
            if self.scroll_mode == ScrollMode.CONTINUOUS:
                self._clear_dynamic_pages()
            if refresh:
                self._schedule_render()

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
            start = max(0, page - 1)
            end = min(page + self._LOAD_AHEAD + 1, self._engine.page_count)
            self._load_dynamic_pages(start, end, scroll_to=page)
            return

        try:
            sep = self.query_one(f"#sep-{page}")
            sep.scroll_visible(top=True, animate=False)
        except Exception:
            pass

    def get_current_text(self) -> str:
        if not self._engine:
            return ""
        return self._engine.get_page_markdown(self.current_page)
