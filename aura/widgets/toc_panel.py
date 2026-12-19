"""Table of Contents sidebar panel."""

from __future__ import annotations

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Label, Tree
from textual.widgets.tree import TreeNode

from aura.pdf_engine import TOCEntry

_MIN_PANEL_WIDTH = 15
_MIN_VIEWER_WIDTH = 20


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
            container = toc.parent
            container_width = (
                container.size.width
                if isinstance(container, Widget) and container.size.width > 0
                else self.screen.size.width
            )
            other_width = 0
            if isinstance(container, Widget):
                for child in container.children:
                    if (
                        child is toc
                        or child.has_class("hidden")
                        or not child.display
                        or type(child).__name__ == "PDFViewer"
                    ):
                        continue
                    sw = child.styles.width
                    if sw is not None and sw.is_fraction:
                        continue
                    w = child.outer_size.width
                    if w <= 0 and sw is not None and sw.is_cells:
                        w = int(round(sw.value))
                    other_width += max(0, w)
            max_width = min(
                container_width // 2,
                max(1, container_width - other_width - _MIN_VIEWER_WIDTH),
            )
            requested = event.screen_x - toc.region.x + 1
            new_width = min(max_width, max(_MIN_PANEL_WIDTH, requested))
            toc.styles.width = new_width
            event.stop()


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
        padding: 1 0;
        color: $accent;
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

    def compose(self) -> ComposeResult:
        yield ResizeHandle()
        yield Label("Table of Contents", id="toc-title")
        yield Tree("TOC", id="toc-tree")

    def on_mount(self) -> None:
        tree = self.query_one(Tree)
        tree.show_root = False
        tree.guide_depth = 2
        tree.auto_expand = False

    def load_toc(self, entries: list[TOCEntry]) -> None:
        """Populate the tree from TOC entries (deferred while hidden)."""
        if self.has_class("hidden"):
            self._pending_entries = list(entries)
            return
        self._pending_entries = None
        self._populate_tree(entries)

    def _populate_tree(self, entries: list[TOCEntry]) -> None:
        """Build the Textual Tree widget from TOC entries."""
        tree = self.query_one(Tree)
        tree.clear()

        if not entries:
            tree.root.add_leaf("(No table of contents)")
            return

        branches = self._find_branch_indices(entries)

        node_stack: list[TreeNode] = []
        for i, entry in enumerate(entries):
            level = max(1, entry.level)
            while node_stack and len(node_stack) >= level:
                node_stack.pop()

            parent = node_stack[-1] if node_stack else tree.root
            label = Text(entry.title)
            if i in branches:
                node = parent.add(label, data=entry.page)
            else:
                node = parent.add_leaf(label, data=entry.page)
            node_stack.append(node)

        if len(entries) <= self._EXPAND_ALL_LIMIT:
            tree.root.expand_all()
        else:
            tree.root.expand()

    @staticmethod
    def _find_branch_indices(entries: list[TOCEntry]) -> set[int]:
        """Return indices of entries whose next sibling has a deeper level."""
        return {
            i
            for i, entry in enumerate(entries)
            if i + 1 < len(entries) and max(1, entries[i + 1].level) > max(1, entry.level)
        }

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
