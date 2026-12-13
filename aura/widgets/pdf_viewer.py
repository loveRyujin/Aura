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
    r"^[ \t]*(?P<fence_bt>`{3,})[^\n]*\n(?:[\s\S]*?\n)?[ \t]*(?P=fence_bt)`*[ \t]*(?=\n|$)"
    r"|^[ \t]*(?P<fence_tilde>~{3,})[^\n]*\n(?:[\s\S]*?\n)?[ \t]*(?P=fence_tilde)~*[ \t]*(?=\n|$)"
    r"|(?<!`)(?P<inline>`+)(?!`)[\s\S]*?(?<!`)(?P=inline)(?!`)"
    r"|<(?i:https?://|mailto:)[^>\n]+>"
    r"|\]\((?:[^()\n]|\([^)\n]*\))*\)"
    r"|^[ \t]*#{1,6}(?:[ \t]+|$)"
    r"|^[ \t]*(?:>[ \t]*)+"
    r"|^(?=[ \t|:-]*\|)(?=[ \t|:-]*-)[ \t|:-]+$",
    re.MULTILINE,
)


def _wrap_highlight_segment(text: str) -> str:
    if not text:
        return text
    if "`" in text:
        return f"**{text}**"
    return f"**`{text}`**"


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
        if "\n" not in text:
            return _wrap_highlight_segment(text)
        return "\n".join(
            _wrap_highlight_segment(line) if line.strip() else line
            for line in text.split("\n")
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
        self._pending_refresh_events: list[asyncio.Event] = []
        self._pending_scroll_target: int | None = None
        self._pending_render: bool = False
        self._render_seq: int = 0
        self._text_render_seq: int = 0
        self._image_render_seq: int = 0
        self._scroll_load_seq: int = 0
        self._resize_timer: Timer | None = None
        self._prefetch_timer: Timer | None = None
        self._scroll_timer: Timer | None = None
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
        self._scroll_timer = self.set_interval(0.2, self._check_scroll)

    def on_unmount(self) -> None:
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
            base_cols = cols if cols > 0 else 80
            target_cols = max(20, int(base_cols * self._zoom_scale))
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

        total = max(0, engine.page_count)
        target = min(max(0, initial_page), max(0, total - 1))
        indicator = self.query_one(PageIndicator)
        indicator.search_status = ""
        self._sync_zoom_indicator()
        indicator.total = total
        indicator.page = target
        self.current_page = target
        self._rebuild()

    # ── Reactive watchers ────────────────────────────────────────

    def watch_current_page(self, value: int) -> None:
        indicator = self.query_one(PageIndicator)
        indicator.page = value
        if self._engine:
            total = max(0, self._engine.page_count)
            indicator.total = total
            self.post_message(self.PageChanged(value, total))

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

        if self._engine.page_count <= 0:
            img_widget.display = False
            md_widget.display = True
            md_widget.update("Document has no pages")
            self.query_one("#pdf-scroll").scroll_home(animate=False)
            return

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
        if not self._engine or self._engine.page_count <= 0:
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
        self._wake_refresh_waiters()

    def _load_dynamic_pages(
        self, start: int, end: int, scroll_to: int | None = None
    ) -> None:
        """Load and mount Markdown widgets for pages [start, end) asynchronously."""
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

    def _is_continuous_load_stale(self, engine: PDFEngine, seq: int) -> bool:
        return (
            seq != self._scroll_load_seq
            or self._engine is not engine
            or getattr(engine, "_closed", False)
            or not self.is_mounted
            or self.view_mode != ViewMode.TEXT
            or self.scroll_mode != ScrollMode.CONTINUOUS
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
        mounted_pages: list[int] = []
        batch: list[Widget] = []
        for p, md in page_contents:
            if p in self._loaded_pages:
                continue
            self._loaded_pages.add(p)
            mounted_pages.append(p)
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
        return mounted_pages, batch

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
        img_widget = self.query_one("#pdf-image", TIImage)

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
                    try:
                        candidate = self.query_one(f"#sep-{anchor_page}")
                        if candidate.parent is scroll:
                            anchor_widget = candidate
                            before_widget = candidate
                            is_prepend = anchor_page <= self.current_page or (
                                bool(existing_pages)
                                and group_items[0][0] < existing_pages[0]
                            )
                    except Exception:
                        anchor_widget = None

                mounted_pages, batch = self._build_dynamic_page_widgets(
                    group_items, total_pages
                )
                if not batch:
                    continue

                anchor_y_before = (
                    anchor_widget.virtual_region.y if anchor_widget is not None else 0
                )
                anchor_laid_out = (
                    anchor_widget.outer_size.height > 0
                    if anchor_widget is not None
                    else False
                )
                await scroll.mount_all(batch, before=before_widget)
                if self._is_continuous_load_stale(engine, seq):
                    self._remove_dynamic_widgets(batch)
                    for p in mounted_pages:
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
                refresh_done = asyncio.Event()
                self._pending_refresh_events.append(refresh_done)

                def _scroll_later(target: int = scroll_to) -> None:
                    try:
                        if self._pending_scroll_target == target:
                            self._pending_scroll_target = None
                        if seq == self._scroll_load_seq and self.is_mounted:
                            try:
                                self.query_one(f"#sep-{target}").scroll_visible(
                                    top=True, animate=False, immediate=True
                                )
                            except Exception:
                                pass
                    finally:
                        if refresh_done in self._pending_refresh_events:
                            self._pending_refresh_events.remove(refresh_done)
                        refresh_done.set()

                if self.call_after_refresh(_scroll_later):
                    await refresh_done.wait()
                else:
                    if refresh_done in self._pending_refresh_events:
                        self._pending_refresh_events.remove(refresh_done)
                    if self._pending_scroll_target == scroll_to:
                        self._pending_scroll_target = None
            elif self._pending_scroll_target == scroll_to:
                self._pending_scroll_target = None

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
        refresh_done = asyncio.Event()
        self._pending_refresh_events.append(refresh_done)

        def _compensate() -> None:
            try:
                if (
                    seq == self._scroll_load_seq
                    and self.is_mounted
                    and anchor_widget.parent is scroll
                ):
                    if anchor_laid_out:
                        added_height = max(
                            0, anchor_widget.virtual_region.y - anchor_y_before
                        )
                    else:
                        added_height = self._widgets_layout_height(batch)
                    if added_height > 0:
                        scroll.scroll_to(
                            y=scroll.scroll_y + added_height,
                            animate=False,
                            immediate=True,
                        )
            finally:
                if refresh_done in self._pending_refresh_events:
                    self._pending_refresh_events.remove(refresh_done)
                refresh_done.set()

        if self.call_after_refresh(_compensate):
            await refresh_done.wait()
        elif refresh_done in self._pending_refresh_events:
            self._pending_refresh_events.remove(refresh_done)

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
        to_evict = sorted(
            p for p in self._loaded_pages if p < min_keep or p > max_keep
        )
        if not to_evict:
            return
        widgets: list[Widget] = []
        top_removed: list[Widget] = []
        for p in to_evict:
            page_widgets: list[Widget] = []
            for selector in (f"#sep-{p}", f"#page-{p}"):
                try:
                    w = self.query_one(selector)
                    widgets.append(w)
                    page_widgets.append(w)
                except Exception:
                    pass
            if p < self.current_page:
                top_removed.extend(page_widgets)
            self._loaded_pages.discard(p)
        if top_removed:
            removed_height = self._widgets_layout_height(top_removed)
            if removed_height > 0:
                try:
                    scroll = self.query_one("#pdf-scroll")
                    scroll.scroll_to(
                        y=max(0.0, scroll.scroll_y - removed_height),
                        animate=False,
                        immediate=True,
                    )
                except Exception:
                    pass
        if widgets:
            self._remove_dynamic_widgets(widgets)

    # ── Scroll-driven page loading (CONTINUOUS only) ─────────────

    def _check_scroll(self) -> None:
        """Periodic: track visible page, load-ahead at both ends, and evict far pages."""
        try:
            if (
                not self._engine
                or self._engine.page_count <= 0
                or self.view_mode != ViewMode.TEXT
                or self.scroll_mode != ScrollMode.CONTINUOUS
                or not self._loaded_pages
            ):
                return

            if (
                not self._pending_render
                and self._pending_scroll_target is None
                and not self._loading_pages
            ):
                self._update_visible_page()

            scroll = self.query_one("#pdf-scroll")
            if self._pending_scroll_target is None:
                min_loaded = min(self._loaded_pages)
                max_loaded = max(self._loaded_pages)
                if (
                    scroll.max_scroll_y > 0
                    and scroll.scroll_y >= scroll.max_scroll_y * 0.7
                    and max_loaded < self._engine.page_count - 1
                    and not any(p >= max_loaded for p in self._loading_pages)
                ):
                    next_end = min(
                        max_loaded + self._LOAD_AHEAD + 1,
                        self._engine.page_count,
                    )
                    self._load_dynamic_pages(max_loaded + 1, next_end)

                if (
                    scroll.scroll_y <= 5
                    and min_loaded > 0
                    and not any(p <= min_loaded for p in self._loading_pages)
                ):
                    prev_start = max(0, min_loaded - self._LOAD_AHEAD)
                    self._load_dynamic_pages(prev_start, min_loaded)

            if not self._loading_pages:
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
        if not self._engine or self._engine.page_count <= 0:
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
        if (
            not self._engine
            or self._engine.page_count <= 0
            or not (0 <= page < self._engine.page_count)
        ):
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
        if not self._engine or self._engine.page_count <= 0:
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
        if not engine or getattr(engine, "_closed", False) or engine.page_count <= 0:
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

    def _jump_stack(self, source: list[int], dest: list[int]) -> bool:
        if not self._engine or self._engine.page_count <= 0:
            return False
        total = self._engine.page_count
        target: int | None = None
        while source:
            candidate = source.pop()
            if 0 <= candidate < total and candidate != self.current_page:
                target = candidate
                break
        if target is None:
            return False
        if 0 <= self.current_page < total and (
            not dest or dest[-1] != self.current_page
        ):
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

    def _can_zoom_image(self) -> bool:
        return (
            self._engine is not None
            and self._engine.page_count > 0
            and self.view_mode == ViewMode.IMAGE
        )

    def _apply_zoom_change(self) -> None:
        self._sync_zoom_indicator()
        self._schedule_image_render()
        self._prefetch_adjacent()

    def zoom_in(self) -> None:
        if not self._can_zoom_image():
            return
        base = 1.0 if self._zoom_mode != ZoomMode.CUSTOM else self._zoom_scale
        self._zoom_mode = ZoomMode.CUSTOM
        self._zoom_scale = min(self._MAX_ZOOM, round(base + self._ZOOM_STEP, 2))
        self._apply_zoom_change()

    def zoom_out(self) -> None:
        if not self._can_zoom_image():
            return
        base = 1.0 if self._zoom_mode != ZoomMode.CUSTOM else self._zoom_scale
        self._zoom_mode = ZoomMode.CUSTOM
        self._zoom_scale = max(self._MIN_ZOOM, round(base - self._ZOOM_STEP, 2))
        self._apply_zoom_change()

    def zoom_reset(self) -> None:
        if not self._can_zoom_image():
            return
        self._zoom_mode = ZoomMode.FIT_WIDTH
        self._zoom_scale = 1.0
        self._apply_zoom_change()

    def toggle_fit_mode(self) -> None:
        if not self._can_zoom_image():
            return
        if self._zoom_mode == ZoomMode.FIT_HEIGHT:
            self._zoom_mode = ZoomMode.FIT_WIDTH
        else:
            self._zoom_mode = ZoomMode.FIT_HEIGHT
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
        if (
            not self._engine
            or self._engine.page_count <= 0
            or not (0 <= self.current_page < self._engine.page_count)
        ):
            return ""
        return self._engine.get_page_markdown(self.current_page)
