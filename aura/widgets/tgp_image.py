"""Fast Kitty Terminal Graphics Protocol (TGP) renderable and widget wrapper.

Uploads each image texture once per page and performs zoom/resize operations via
lightweight virtual placement updates (``a=p,U=1``) while pre-encoding PNG
payloads in a weakref-backed cache and flushing commands in a single write.
"""

from __future__ import annotations

import contextlib
import io
import sys
import threading
import weakref
from base64 import b64encode
from collections.abc import Callable
from functools import partial
from typing import IO, TYPE_CHECKING, Any, cast

import textual_image.renderable.tgp as tgp_mod
from PIL import Image as PILImage
from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style
from textual_image._geometry import ImageSize
from textual_image._pixeldata import PixelData, PixelMeta
from textual_image._terminal import (
    TerminalError,
    get_cell_size,
    prepare_terminal_sequence,
)
from textual_image._utils import StrOrBytesPath

if TYPE_CHECKING:
    from textual_image.widget._base import Image as _BaseImageWidget

_TGP_MESSAGE_START = "\x1b_G"
_TGP_MESSAGE_END = "\x1b\\"
_TGP_CHUNK_SIZE = 4096

_PLACEHOLDER_CHAR = chr(tgp_mod._PLACEHOLDER)
_DIACRITIC_CHARS = tuple(chr(cp) for cp in tgp_mod._NUMBER_TO_DIACRITIC)

_PNG_SUPPORTED_MODES: frozenset[str] = frozenset({"RGB", "RGBA", "L", "LA", "P", "1"})
# Reentrant: the weakref eviction callback can fire from a GC pass triggered
# by an allocation while this same thread already holds the lock.
_PNG_B64_LOCK = threading.RLock()
_PNG_B64_CACHE: dict[int, tuple[weakref.ref[PILImage.Image], str]] = {}

_TGP_MAX_IMAGE_ID = 0xFFFFFFFF

_TGP_SYNC_LOCK = threading.Lock()
_TGP_SYNC_MODE: bool = False
_PENDING_TGP_SEQUENCES: list[str] = []


def set_tgp_sync_mode(enabled: bool) -> None:
    """Enable or disable deferred TGP sequence emission for frame-synced output."""
    global _TGP_SYNC_MODE
    with _TGP_SYNC_LOCK:
        _TGP_SYNC_MODE = enabled


def is_tgp_sync_mode() -> bool:
    """Return True when TGP sequences are queued for frame-synced flushing."""
    with _TGP_SYNC_LOCK:
        return _TGP_SYNC_MODE


def drain_tgp_sequences() -> str:
    """Atomically drain and concatenate any queued TGP escape sequences."""
    with _TGP_SYNC_LOCK:
        if not _PENDING_TGP_SEQUENCES:
            return ""
        joined = "".join(_PENDING_TGP_SEQUENCES)
        _PENDING_TGP_SEQUENCES.clear()
        return joined


def _next_terminal_image_id() -> int:
    """Next TGP image id wrapped into the protocol's valid range [1, 2**32 - 1].

    textual-image seeds its shared counter with ``randint(1, 2**32)`` and only
    increments, so raw values can exceed 32 bits and break both the ``i=`` key
    and the placeholder id encoding.
    """
    raw = next(tgp_mod.Image._image_id_counter)
    return (raw - 1) % _TGP_MAX_IMAGE_ID + 1


def _evict_png_cache(img_id: int, ref: weakref.ref[PILImage.Image]) -> None:
    with _PNG_B64_LOCK:
        entry = _PNG_B64_CACHE.get(img_id)
        if entry is not None and entry[0] is ref:
            _PNG_B64_CACHE.pop(img_id, None)


def encode_pil_png_base64(image: PILImage.Image) -> str:
    """Encode *image* as base64 PNG once and cache weakly by object identity.

    Uses ``id(image)`` + ``weakref.ref`` callback because ``PIL.Image.Image``
    defines ``__eq__`` and is unhashable.
    """
    img_id = id(image)
    with _PNG_B64_LOCK:
        entry = _PNG_B64_CACHE.get(img_id)
        if entry is not None and entry[0]() is image:
            return entry[1]

    source = image if image.mode in _PNG_SUPPORTED_MODES else image.convert("RGB")
    buf = io.BytesIO()
    source.save(buf, format="PNG", compress_level=1)
    encoded = b64encode(buf.getbuffer()).decode("ascii")

    with _PNG_B64_LOCK:
        existing = _PNG_B64_CACHE.get(img_id)
        if existing is not None and existing[0]() is image:
            return existing[1]
        ref = weakref.ref(image, partial(_evict_png_cache, img_id))
        _PNG_B64_CACHE[img_id] = (ref, encoded)
    return encoded


def _format_tgp_command(*, payload: str | None = None, **kwargs: int | str | None) -> str:
    params = ",".join(f"{k}={v}" for k, v in kwargs.items() if v is not None)
    payload_part = f";{payload}" if payload else ""
    return prepare_terminal_sequence(
        f"{_TGP_MESSAGE_START}{params}{payload_part}{_TGP_MESSAGE_END}"
    )


def _write_tgp_sequences(sequences: list[str], *, immediate: bool = False) -> None:
    if not sequences:
        return
    if not immediate:
        with _TGP_SYNC_LOCK:
            if _TGP_SYNC_MODE:
                _PENDING_TGP_SEQUENCES.extend(sequences)
                return
    if not sys.__stdout__:
        raise TerminalError("sys.__stdout__ is None")
    sys.__stdout__.write("".join(sequences))
    sys.__stdout__.flush()


def _build_diacritic_segments(
    image_id: int, cell_width: int, cell_height: int
) -> tuple[Segment, ...]:
    style = Style(color=f"rgb({(image_id >> 16) & 255}, {(image_id >> 8) & 255}, {image_id & 255})")
    id_char = _DIACRITIC_CHARS[(image_id >> 24) & 255]
    col_chars = _DIACRITIC_CHARS[:cell_width]
    rows: list[Segment] = []
    for r in range(cell_height):
        prefix = f"{_PLACEHOLDER_CHAR}{_DIACRITIC_CHARS[r]}"
        line = "".join(f"{prefix}{col_char}{id_char}" for col_char in col_chars)
        rows.append(Segment(line + "\n", style=style))
    return tuple(rows)


class FastTGPRenderable:
    """Rich renderable that uploads TGP textures once and zooms via GPU placements."""

    def __init__(
        self,
        image: StrOrBytesPath | IO[bytes] | PILImage.Image,
        width: int | str | None = None,
        height: int | str | None = None,
        *,
        drain_retired_ids: Callable[[], list[int]] | None = None,
        peek_retired_ids: Callable[[], list[int]] | None = None,
        ack_retired_ids: Callable[[list[int]], None] | None = None,
    ) -> None:
        self._source = image
        if isinstance(image, PILImage.Image):
            self._source_width, self._source_height = image.size
        else:
            meta = PixelMeta(image)
            self._source_width = meta.width
            self._source_height = meta.height
        self._render_size = ImageSize(self._source_width, self._source_height, width, height)
        self.terminal_image_id: int | None = None
        self._placed_size: tuple[int, int] | None = None
        self._cached_segments_key: tuple[int, int, int] | None = None
        self._cached_segments: tuple[Segment, ...] = ()
        self._drain_retired_ids = drain_retired_ids
        self._peek_retired_ids = peek_retired_ids
        self._ack_retired_ids = ack_retired_ids

    def _get_retired_ids(self) -> tuple[list[int], bool]:
        if self._peek_retired_ids is not None:
            return self._peek_retired_ids(), self._ack_retired_ids is not None
        if self._drain_retired_ids is not None:
            return self._drain_retired_ids(), False
        return [], False

    def _ack_retired(self, ids: list[int], needs_ack: bool) -> None:
        if needs_ack and ids and self._ack_retired_ids is not None:
            self._ack_retired_ids(ids)

    def set_size(self, width: int | str | None, height: int | str | None) -> None:
        """Update target layout size without discarding the uploaded GPU texture."""
        self._render_size = ImageSize(self._source_width, self._source_height, width, height)

    def cleanup(self, *, immediate: bool = False) -> None:
        """Delete both virtual placement and GPU pixel data from the terminal."""
        if self.terminal_image_id is not None:
            _write_tgp_sequences(
                [_format_tgp_command(a="d", d="I", i=self.terminal_image_id, q=2)],
                immediate=immediate,
            )
            self.terminal_image_id = None
        self._placed_size = None
        self._cached_segments_key = None
        self._cached_segments = ()

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        terminal_sizes = get_cell_size()
        width, _ = self._render_size.get_cell_size(
            options.max_width, options.max_height, terminal_sizes
        )
        return Measurement(width, width)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        terminal_sizes = get_cell_size()
        cell_width, cell_height = self._render_size.get_cell_size(
            options.max_width, options.max_height, terminal_sizes
        )
        if cell_width <= 0 or cell_height <= 0:
            retired, needs_ack = self._get_retired_ids()
            if retired:
                _write_tgp_sequences(
                    [_format_tgp_command(a="d", d="I", i=old_id, q=2) for old_id in retired]
                )
                self._ack_retired(retired, needs_ack)
            return
        if cell_width > len(_DIACRITIC_CHARS) or cell_height > len(_DIACRITIC_CHARS):
            raise ValueError("Image to large to render")

        if self.terminal_image_id is None:
            image_id = _next_terminal_image_id()
            if isinstance(self._source, PILImage.Image):
                b64 = encode_pil_png_base64(self._source)
            else:
                b64 = PixelData(self._source).to_base64()

            commands: list[str] = []
            total_len = len(b64)
            if total_len == 0:
                commands.append(_format_tgp_command(a="t", i=image_id, f=100, m=0, q=2))
            else:
                for offset in range(0, total_len, _TGP_CHUNK_SIZE):
                    chunk = b64[offset : offset + _TGP_CHUNK_SIZE]
                    more = 1 if (offset + _TGP_CHUNK_SIZE) < total_len else 0
                    if offset == 0:
                        commands.append(
                            _format_tgp_command(
                                a="t",
                                i=image_id,
                                f=100,
                                m=more,
                                q=2,
                                payload=chunk,
                            )
                        )
                    else:
                        commands.append(_format_tgp_command(m=more, q=2, payload=chunk))

            commands.append(
                _format_tgp_command(
                    a="p",
                    i=image_id,
                    c=cell_width,
                    r=cell_height,
                    U=1,
                    q=2,
                )
            )
            retired, needs_ack = self._get_retired_ids()
            for old_id in retired:
                commands.append(_format_tgp_command(a="d", d="I", i=old_id, q=2))
            _write_tgp_sequences(commands)
            self._ack_retired(retired, needs_ack)
            self.terminal_image_id = image_id
            self._placed_size = (cell_width, cell_height)
        elif self._placed_size != (cell_width, cell_height):
            image_id = self.terminal_image_id
            _write_tgp_sequences(
                [
                    _format_tgp_command(a="d", d="i", i=image_id, q=2),
                    _format_tgp_command(
                        a="p",
                        i=image_id,
                        c=cell_width,
                        r=cell_height,
                        U=1,
                        q=2,
                    ),
                ]
            )
            self._placed_size = (cell_width, cell_height)

        assert self.terminal_image_id is not None
        seg_key = (self.terminal_image_id, cell_width, cell_height)
        if self._cached_segments_key != seg_key:
            self._cached_segments = _build_diacritic_segments(*seg_key)
            self._cached_segments_key = seg_key
        yield from self._cached_segments


def is_tgp_image_class(cls: type[Any]) -> bool:
    """Return True when *cls* uses Kitty TGP image rendering."""
    renderable_cls = getattr(cls, "_Renderable", None)
    if not isinstance(renderable_cls, type):
        return False
    return issubclass(renderable_cls, (tgp_mod.Image, FastTGPRenderable))


def _cleanup_widget_renderable(
    widget: Any, *, suppress: bool = True, immediate: bool = False
) -> None:
    renderable = getattr(widget, "_renderable", None)
    if renderable is not None:
        try:
            if isinstance(renderable, FastTGPRenderable):
                renderable.cleanup(immediate=immediate)
            else:
                renderable.cleanup()
        except Exception:
            if not suppress:
                raise
        finally:
            widget._renderable = None


def make_optimized_image_class(
    base_cls: type[_BaseImageWidget],
) -> type[_BaseImageWidget]:
    """Wrap *base_cls* with GPU-native TGP zooming or renderable-reuse stabilization."""
    base: Any = base_cls

    if is_tgp_image_class(base_cls):
        image_prop = cast(property, base.image)

        class _FastTGPImage(base, Renderable=FastTGPRenderable):  # type: ignore[call-arg]
            is_fast_tgp: bool = True
            _renderable: FastTGPRenderable | None
            _retired_image_ids: list[int]

            def _retired_ids(self) -> list[int]:
                retired = getattr(self, "_retired_image_ids", None)
                if retired is None:
                    retired = []
                    self._retired_image_ids = retired
                return retired

            def _peek_retired_ids(self) -> list[int]:
                retired = self._retired_ids()
                if not retired:
                    return []
                return list(dict.fromkeys(retired))

            def _ack_retired_ids(self, ids: list[int]) -> None:
                if not ids:
                    return
                acked = set(ids)
                retired = self._retired_ids()
                if retired:
                    retired[:] = [rid for rid in retired if rid not in acked]

            def _drain_retired_ids(self) -> list[int]:
                drained = self._peek_retired_ids()
                if drained:
                    self._ack_retired_ids(drained)
                return drained

            def _flush_retired_ids(self, *, immediate: bool = False) -> None:
                retired = self._peek_retired_ids()
                if retired:
                    _write_tgp_sequences(
                        [_format_tgp_command(a="d", d="I", i=old_id, q=2) for old_id in retired],
                        immediate=immediate,
                    )
                    self._ack_retired_ids(retired)

            def flush_retired(self, *, immediate: bool = False) -> None:
                """Flush any pending retired TGP texture deletions."""
                self._flush_retired_ids(immediate=immediate)

            def _retire_active_renderable(self) -> None:
                if isinstance(self._renderable, FastTGPRenderable):
                    old_id = self._renderable.terminal_image_id
                    if old_id is not None:
                        self._retired_ids().append(old_id)
                        self._renderable.terminal_image_id = None
                    self._renderable._placed_size = None
                    self._renderable._cached_segments_key = None
                    self._renderable._cached_segments = ()
                    self._renderable = None
                elif self._renderable is not None:
                    _cleanup_widget_renderable(self, suppress=False)

            @property
            def image(self) -> Any:
                return image_prop.fget(self) if image_prop.fget else self._image

            @image.setter
            def image(self, value: Any) -> None:
                if value is self._image and self._renderable is not None:
                    self.refresh(layout=True)
                    return
                self._retire_active_renderable()
                if image_prop.fset is not None:
                    image_prop.fset(self, value)
                if not self._image:
                    self._flush_retired_ids()

            def render(self) -> Any:
                if not self._image:
                    _cleanup_widget_renderable(self, suppress=False)
                    self._flush_retired_ids()
                    return ""
                styled_w, styled_h = self._get_styled_size()
                if (
                    isinstance(self._renderable, FastTGPRenderable)
                    and self._renderable._source is self._image
                ):
                    self._renderable.set_size(styled_w, styled_h)
                    return self._renderable
                self._retire_active_renderable()
                try:
                    renderable_cls = cast(Any, self._Renderable)
                    if renderable_cls is FastTGPRenderable:
                        self._renderable = renderable_cls(
                            self._image,
                            styled_w,
                            styled_h,
                            peek_retired_ids=self._peek_retired_ids,
                            ack_retired_ids=self._ack_retired_ids,
                        )
                    else:
                        self._renderable = renderable_cls(self._image, styled_w, styled_h)
                except OSError as e:
                    with contextlib.suppress(Exception):
                        self._flush_retired_ids()
                    if self.on_error is not None:
                        self._error_widget = self.on_error(e)
                        self.refresh(recompose=True)
                        return ""
                    raise
                return self._renderable

            def on_hide(self) -> None:
                with contextlib.suppress(Exception):
                    self._flush_retired_ids()

            def on_unmount(self) -> None:
                immediate = not is_tgp_sync_mode()
                _cleanup_widget_renderable(self, immediate=immediate)
                with contextlib.suppress(Exception):
                    self._flush_retired_ids(immediate=immediate)

        _FastTGPImage.__name__ = f"FastTGP{base_cls.__name__}"
        return cast("type[_BaseImageWidget]", _FastTGPImage)

    class _StableImage(base, Renderable=base._Renderable):  # type: ignore[call-arg]
        is_fast_tgp: bool = False
        _cached_render_key: tuple[Any, ...] | None = None

        def render(self) -> Any:
            if not self._image:
                self._cached_render_key = None
                return ""
            key = self._get_styled_size()
            if self._renderable is not None and self._cached_render_key == key:
                return self._renderable
            self._cached_render_key = key
            return super().render()

        def on_unmount(self) -> None:
            self._cached_render_key = None
            _cleanup_widget_renderable(self)

    _StableImage.__name__ = f"Stable{base_cls.__name__}"
    return cast("type[_BaseImageWidget]", _StableImage)
