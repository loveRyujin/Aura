"""Table of Contents sidebar panel."""

from __future__ import annotations

import dataclasses
from contextlib import suppress

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, Label, Tree
from textual.widgets.tree import TreeNode

from aura.i18n import t
from aura.pdf_engine import TOCEntry

_MIN_PANEL_WIDTH = 15
_MIN_VIEWER_WIDTH = 20
_ACTIVE_MARKER = "▸ "


def _max_panel_width(panel: Widget) -> int:
    """Largest width *panel* may take while leaving room for siblings and the viewer."""
    container = panel.parent
    screen_width = panel.screen.size.width if panel.screen is not None else 0
    container_width = (
        container.size.width
        if isinstance(container, Widget) and container.size.width > 0
        else screen_width
    )
    other_width = 0
    if isinstance(container, Widget):
        for child in container.children:
            if (
                child is panel
                or child.has_class("hidden")
                or not child.display
                or type(child).__name__ == "PDFViewer"
            ):
                continue
            sw = child.styles.width
            if sw is not None and sw.is_fraction:
                continue
            if sw is not None and sw.is_cells:
                w = int(round(sw.value))
            else:
                w = child.outer_size.width
            other_width += max(0, w)
    return min(
        container_width // 2,
        max(1, container_width - other_width - _MIN_VIEWER_WIDTH),
    )


class ResizeHandle(Widget):
    """Draggable handle on the panel's right edge for width adjustment."""

    DEFAULT_CSS = """
    ResizeHandle {
        width: 1;
        height: 100%;
        dock: right;
        background: $primary;
    }
    ResizeHandle:hover, ResizeHandle.-active {
        background: $accent;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._dragging = False

    def render(self) -> str:
        return ""

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self._dragging = True
        self.add_class("-active")
        self.capture_mouse()
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._dragging:
            self._dragging = False
            self.remove_class("-active")
            self.release_mouse()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging and isinstance(self.parent, Widget) and self.screen:
            toc = self.parent
            max_width = _max_panel_width(toc)
            requested = event.screen_x - toc.region.x + 1
            new_width = min(max_width, max(_MIN_PANEL_WIDTH, requested))
            toc.styles.width = new_width
            event.stop()


class _TOCFilterInput(Input):
    """Filter box: Esc clears the filter (or hands focus to the tree), Down enters the tree."""

    _BINDING_KEYS = {
        "clear_or_leave": "toc.clear_filter",
        "focus_tree": "toc.to_tree",
    }

    BINDINGS = [
        Binding("escape", "clear_or_leave", "Clear filter", show=False),
        Binding("down", "focus_tree", "To tree", show=False),
    ]

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.refresh_language()

    def refresh_language(self) -> None:
        for key, bindings in list(self._bindings.key_to_bindings.items()):
            self._bindings.key_to_bindings[key] = [
                dataclasses.replace(b, description=t(self._BINDING_KEYS[b.action]))
                if b.action in self._BINDING_KEYS
                else b
                for b in bindings
            ]

    def action_clear_or_leave(self) -> None:
        if self.value:
            self.value = ""
            return
        self._focus_tree()

    def action_focus_tree(self) -> None:
        self._focus_tree()

    def _focus_tree(self) -> None:
        panel = next((a for a in self.ancestors if isinstance(a, TOCPanel)), None)
        if panel is not None:
            panel.focus_tree()


class TOCPanel(Widget):
    """A collapsible panel showing the PDF table of contents."""

    DEFAULT_CSS = """
    TOCPanel {
        width: 30;
        height: 100%;
        padding: 0 0 0 1;
    }

    TOCPanel.hidden {
        display: none;
    }

    TOCPanel #toc-title {
        text-style: bold;
        padding: 1 0 0 0;
        color: $accent;
    }

    TOCPanel #toc-filter {
        margin: 0 1 1 0;
    }

    TOCPanel Tree {
        height: 1fr;
    }
    """

    _EXPAND_ALL_LIMIT = 80

    class EntrySelected(Message):
        """Emitted when a TOC entry is clicked."""

        def __init__(self, page: int) -> None:
            super().__init__()
            self.page = page

    def __init__(self) -> None:
        super().__init__()
        self._pending_entries: list[TOCEntry] | None = None
        # Valid (page >= 0) entries of the loaded document, in outline order.
        self._entries: list[TOCEntry] = []
        self._parents: list[int] = []
        self._entry_nodes: dict[int, TreeNode[int]] = {}
        self._active_index: int = -1
        self._filter_text: str = ""

    def compose(self) -> ComposeResult:
        yield ResizeHandle()
        yield Label(t("toc.title"), id="toc-title")
        yield _TOCFilterInput(
            placeholder=t("toc.filter_placeholder"),
            id="toc-filter",
            compact=True,
        )
        yield Tree(t("toc.root"), id="toc-tree")

    def refresh_language(self) -> None:
        """Update TOC header, filter placeholder, and empty/no-match tree leaf live in-place."""
        if not self.is_mounted:
            return
        with suppress(NoMatches):
            self.query_one("#toc-title", Label).update(t("toc.title"))
        with suppress(NoMatches):
            filter_input = self.query_one("#toc-filter", _TOCFilterInput)
            filter_input.placeholder = t("toc.filter_placeholder")
            filter_input.refresh_language()
        with suppress(NoMatches):
            tree = self.query_one(Tree)
            tree.root.set_label(t("toc.root"))
            if (
                self._pending_entries is None
                and len(tree.root.children) == 1
                and tree.root.children[0].data is None
            ):
                if not self._entries:
                    tree.root.children[0].set_label(t("toc.empty"))
                elif not self._visible_indices():
                    tree.root.children[0].set_label(t("toc.no_matches"))
                tree.refresh()

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        tree.show_root = False
        tree.guide_depth = 2
        tree.auto_expand = False

    # ── Loading ──────────────────────────────────────────────────

    def load_toc(self, entries: list[TOCEntry]) -> None:
        """Populate the tree from TOC entries (deferred while hidden)."""
        self._set_entries(entries)
        if self.has_class("hidden"):
            self._pending_entries = list(entries)
            return
        self._pending_entries = None
        self._populate_tree(entries)

    def _set_entries(self, entries: list[TOCEntry]) -> None:
        valid = [e for e in entries if e.page >= 0]
        if valid == self._entries:
            return
        self._entries = valid
        self._parents = self._compute_parents(valid)
        self._active_index = -1

    @staticmethod
    def _compute_parents(entries: list[TOCEntry]) -> list[int]:
        """Return the parent index of each entry (``-1`` for top level).

        A ``(level, index)`` stack is used so that skipped levels (``1 -> 3 -> 3``)
        attach to the nearest shallower entry instead of to a sibling leaf.
        """
        parents: list[int] = []
        stack: list[tuple[int, int]] = [(0, -1)]
        for i, entry in enumerate(entries):
            level = max(1, entry.level)
            while len(stack) > 1 and stack[-1][0] >= level:
                stack.pop()
            parents.append(stack[-1][1])
            stack.append((level, i))
        return parents

    def _visible_indices(self) -> list[int]:
        """Entries matching the filter plus their ancestors (outline order)."""
        query = self._filter_text.strip().casefold()
        if not query:
            return list(range(len(self._entries)))
        keep: set[int] = set()
        for i, entry in enumerate(self._entries):
            if query in entry.title.casefold():
                j = i
                while j >= 0 and j not in keep:
                    keep.add(j)
                    j = self._parents[j]
        return sorted(keep)

    def _label_for(self, index: int) -> Text:
        entry = self._entries[index]
        active = index == self._active_index
        label = Text(no_wrap=True, overflow="ellipsis")
        if active:
            label.append(_ACTIVE_MARKER, style="bold")
        label.append(entry.title, style="bold underline" if active else "")
        label.append(f" p.{entry.page + 1}", style="dim")
        return label

    def _populate_tree(self, entries: list[TOCEntry]) -> None:
        """Build the Textual Tree widget from TOC entries."""
        self._set_entries(entries)
        tree = self.query_one(Tree)
        tree.clear()
        self._entry_nodes = {}

        if not self._entries:
            tree.root.add_leaf(t("toc.empty"))
            return

        visible = self._visible_indices()
        if not visible:
            tree.root.add_leaf(t("toc.no_matches"))
            return

        has_children = {self._parents[i] for i in visible if self._parents[i] >= 0}
        for i in visible:
            parent_idx = self._parents[i]
            parent = (
                self._entry_nodes.get(parent_idx, tree.root)
                if parent_idx >= 0
                else tree.root
            )
            label = self._label_for(i)
            page = self._entries[i].page
            if i in has_children:
                node = parent.add(label, data=page)
            else:
                node = parent.add_leaf(label, data=page)
            self._entry_nodes[i] = node

        if self._filter_text.strip() or len(visible) <= self._EXPAND_ALL_LIMIT:
            tree.root.expand_all()
        else:
            tree.root.expand()
            self._reveal_active(scroll=False)

    @staticmethod
    def _find_branch_indices(entries: list[TOCEntry]) -> set[int]:
        """Return indices of entries that receive at least one child entry."""
        return {p for p in TOCPanel._compute_parents(entries) if p >= 0}

    # ── Filtering ────────────────────────────────────────────────

    def set_filter(self, text: str) -> None:
        """Filter displayed entries case-insensitively by title."""
        if text == self._filter_text:
            return
        self._filter_text = text
        if not self.has_class("hidden") and self._pending_entries is None:
            self._populate_tree(self._entries)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "toc-filter":
            event.stop()
            self.set_filter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "toc-filter":
            event.stop()
            self.focus_tree(first_match=True)

    def focus_tree(self, *, first_match: bool = False) -> None:
        tree = self.query_one(Tree)
        tree.focus()
        if first_match and self._filter_text.strip():
            query = self._filter_text.strip().casefold()
            for i, node in self._entry_nodes.items():
                if query in self._entries[i].title.casefold():
                    tree.move_cursor(node)
                    break
        elif tree.cursor_node is None and self._entry_nodes:
            tree.move_cursor(
                self._entry_nodes.get(self._active_index)
                or next(iter(self._entry_nodes.values()))
            )

    # ── Active chapter tracking ──────────────────────────────────

    def _find_active_index(self, page: int) -> int:
        best = -1
        best_page = -1
        for i, entry in enumerate(self._entries):
            # Later entries with the same page are deeper/more specific.
            if entry.page <= page and entry.page >= best_page:
                best, best_page = i, entry.page
        return best

    @property
    def active_title(self) -> str:
        if 0 <= self._active_index < len(self._entries):
            return self._entries[self._active_index].title
        return ""

    def set_active_page(self, page: int) -> str:
        """Highlight the chapter containing *page* and return its plain title.

        Never posts :class:`EntrySelected`; returns ``""`` when no chapter applies.
        """
        new_index = self._find_active_index(page)
        old_index = self._active_index
        if new_index != old_index:
            self._active_index = new_index
            for idx in (old_index, new_index):
                node = self._entry_nodes.get(idx)
                if node is not None:
                    node.set_label(self._label_for(idx))
            self._reveal_active(scroll=True)
        return self.active_title

    def _reveal_active(self, *, scroll: bool) -> None:
        node = self._entry_nodes.get(self._active_index)
        if node is None:
            return
        ancestor = node.parent
        while ancestor is not None:
            if not ancestor.is_expanded:
                ancestor.expand()
            ancestor = ancestor.parent
        if not scroll or not self.is_mounted:
            return
        tree = self.query_one(Tree)
        if not tree.has_focus and not self.has_class("hidden"):
            self.call_after_refresh(self._scroll_to_active)

    def _scroll_to_active(self) -> None:
        node = self._entry_nodes.get(self._active_index)
        if node is None:
            return
        tree = self.query_one(Tree)
        if node.tree is tree and node.line >= 0:
            tree.scroll_to_node(node, animate=False)

    # ── Layout ───────────────────────────────────────────────────

    def clamp_to_available_width(self) -> None:
        """Shrink the panel if needed so the PDF viewer retains readable space."""
        if not self.is_mounted or self.screen is None or self.has_class("hidden"):
            return
        max_width = _max_panel_width(self)
        sw = self.styles.width
        if sw is not None and sw.is_cells:
            cur_w = int(round(sw.value))
        else:
            cur_w = self.outer_size.width
        if cur_w > max_width:
            self.styles.width = max_width

    # ── Events ───────────────────────────────────────────────────

    def _navigate_to(self, page: int | None) -> None:
        if page is not None:
            self.post_message(self.EntrySelected(page=page))

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        self._navigate_to(event.node.data)

    def toggle(self) -> None:
        self.toggle_class("hidden")
        if not self.has_class("hidden") and self._pending_entries is not None:
            entries = self._pending_entries
            self._pending_entries = None
            self._populate_tree(entries)
