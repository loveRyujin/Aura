"""Tests for Simplified Chinese (zh) localization and live refresh_language() across widgets."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Button, Checkbox, Input, Label, Markdown, Static, TextArea, Tree
from textual.widgets._markdown import MarkdownBlock

from aura.bookmarks import Bookmark
from aura.config import AIConfig
from aura.i18n import get_language, set_language, t
from aura.pdf_engine import PDFEngine, TOCEntry
from aura.recent_files import RecentFile
from aura.widgets.file_dialog import FileDialog
from aura.widgets.modals import (
    BookmarkAction,
    BookmarkEditResult,
    BookmarkItem,
    BookmarksScreen,
    ConfirmDeleteScreen,
    EditBookmarkScreen,
    ExportNotesResult,
    ExportNotesScreen,
    GoToPageScreen,
    ModelConfigScreen,
    RenameSessionScreen,
)
from aura.widgets.pdf_viewer import PageIndicator, PDFViewer
from aura.widgets.search_dialog import SearchDialog
from aura.widgets.toc_panel import TOCPanel


@pytest.fixture(autouse=True)
def _reset_language_after_test() -> Iterator[None]:
    """Always start and finish every test in default English ('en') mode."""
    set_language("en")
    try:
        yield
    finally:
        set_language("en")


def _create_mixed_pdf(path: Path, page_texts: list[str]) -> Path:
    """Create a test PDF where empty strings produce blank (scanned-like) pages."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _markdown_plain_text(md_widget: Markdown) -> str:
    blocks = [
        getattr(getattr(block, "_content", None), "plain", "")
        for block in md_widget.query(MarkdownBlock)
    ]
    joined = " ".join(part for part in blocks if part)
    return joined or str(getattr(md_widget, "_markdown", "") or "")


class _ViewerHostApp(App[None]):
    def compose(self) -> ComposeResult:
        yield PDFViewer()


class _TOCHostApp(App[None]):
    def compose(self) -> ComposeResult:
        yield TOCPanel()


class _ModalHostApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.toasts: list[str] = []

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: str = "information",
        timeout: float | None = None,
        markup: bool = True,
    ) -> None:
        self.toasts.append(message)
        super().notify(
            message,
            title=title,
            severity=severity,  # type: ignore[arg-type]
            timeout=timeout,
            markup=markup,
        )


class TestPDFViewerAndPageIndicatorI18n:
    def test_welcome_loading_and_empty_document_live_language_transitions(self) -> None:
        zero_engine = SimpleNamespace(
            page_count=0,
            _closed=False,
            get_page_markdown=lambda _p: "",
            is_page_cached=lambda _p: False,
            is_image_cached=lambda _p, _w: False,
            close=lambda: None,
        )

        async def _run() -> None:
            set_language("zh")
            app = _ViewerHostApp()
            async with app.run_test(size=(100, 26)) as pilot:
                viewer = app.query_one(PDFViewer)
                welcome = viewer.query_one("#welcome-label", Label)
                indicator = viewer.query_one(PageIndicator)
                md_widget = viewer.query_one("#pdf-content", Markdown)

                assert str(welcome.content) == "按 [b]o[/b] 打开文档"
                assert indicator.render() == "未加载文件"

                # Live transition zh -> en -> zh on welcome screen
                set_language("en")
                viewer.refresh_language()
                await pilot.pause()
                assert str(welcome.content) == "Press [b]o[/b] to open a document"
                assert indicator.render() == "No file loaded"

                set_language("zh")
                viewer.refresh_language()
                await pilot.pause()
                assert str(welcome.content) == "按 [b]o[/b] 打开文档"
                assert indicator.render() == "未加载文件"

                # Default show_loading() localizes and updates live via refresh_language()
                viewer.show_loading()
                await pilot.pause()
                assert md_widget._markdown == "正在加载文档..."

                set_language("en")
                viewer.refresh_language()
                await pilot.pause()
                assert md_widget._markdown == "Loading PDF..."

                set_language("zh")
                viewer.refresh_language()
                await pilot.pause()
                assert md_widget._markdown == "正在加载文档..."

                # Explicit custom loading message is preserved across refresh_language()
                viewer.show_loading("正在打开 paper.pdf...")
                set_language("en")
                viewer.refresh_language()
                await pilot.pause()
                assert md_widget._markdown == "正在打开 paper.pdf..."

                # Zero-page document localizes and transitions live
                set_language("zh")
                viewer.load_pdf(zero_engine)  # type: ignore[arg-type]
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert md_widget._markdown == "文档没有可显示的页面"

                set_language("en")
                viewer.refresh_language()
                await pilot.pause()
                assert md_widget._markdown == "Document has no pages"

                set_language("zh")
                viewer.refresh_language()
                await pilot.pause()
                assert md_widget._markdown == "文档没有可显示的页面"

        asyncio.run(_run())

    def test_scanned_hint_separators_and_page_indicator_across_modes(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_mixed_pdf(
            tmp_path / "bilingual_viewer.pdf",
            [
                "",  # Page 0: blank scanned page
                "",  # Page 1: blank scanned page (left spread page)
                "Page three extractable body text.",  # Page 2: right spread page
                "Page four conclusion text.",  # Page 3
            ],
        )

        async def _run() -> None:
            set_language("zh")
            app = _ViewerHostApp()
            async with app.run_test(size=(140, 28)) as pilot:
                viewer = app.query_one(PDFViewer)
                indicator = viewer.query_one(PageIndicator)
                engine = PDFEngine(pdf_path)
                try:
                    with patch.object(engine, "_render_with_pdf2image", return_value=None):
                        viewer.load_pdf(engine, initial_page=0)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        # 1. Single-page TEXT on blank page 0 in Chinese
                        md_single = viewer.query_one("#pdf-content", Markdown)
                        assert "本页无可提取文本" in _markdown_plain_text(md_single)
                        viewer.set_bookmarked(True)
                        bar_zh = indicator.render()
                        assert "第 1/4 页 (25%)" in bar_zh
                        assert "[文本 100列]" in bar_zh
                        assert "[单页]" in bar_zh
                        assert "[翻页]" in bar_zh
                        assert "书签" in bar_zh
                        assert "[v]视图 [d]双页 [c]滚动" in bar_zh
                        # Canonical reactive properties remain backward-compatible
                        assert indicator.layout_label == "1P"
                        assert indicator.text_width_label == "100col"

                        # Live zh -> en -> zh updates scanned-page hint & PageIndicator
                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert "No extractable text on this page" in _markdown_plain_text(
                            md_single
                        )
                        bar_en = indicator.render()
                        assert "Page 1/4 (25%)" in bar_en
                        assert "[TXT 100col]" in bar_en
                        assert "[1P]" in bar_en
                        assert "[PAGE]" in bar_en
                        assert "  BM  " in bar_en
                        assert "[v]view [d]spread [c]scroll" in bar_en

                        set_language("zh")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert "本页无可提取文本" in _markdown_plain_text(md_single)

                        # 2. Spread TEXT mode (pages 2-3: page 1 blank, page 2 has text)
                        viewer.toggle_layout()
                        viewer.go_to_page(1)
                        await pilot.pause(0.08)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        left_sep = viewer.query_one("#spread-left-sep", Static)
                        right_sep = viewer.query_one("#spread-right-sep", Static)
                        left_md = viewer.query_one("#pdf-spread-left", Markdown)
                        right_md = viewer.query_one("#pdf-spread-right", Markdown)

                        assert str(left_sep.content) == "── 第 2 / 4 页 ──"
                        assert str(right_sep.content) == "── 第 3 / 4 页 ──"
                        assert "本页无可提取文本" in _markdown_plain_text(left_md)
                        assert "Page three extractable body text." in _markdown_plain_text(
                            right_md
                        )
                        spread_bar_zh = indicator.render()
                        assert "第 2-3/4 页 (75%)" in spread_bar_zh
                        assert "[双页·封面]" in spread_bar_zh
                        assert indicator.layout_label == "2P·C"

                        # Toggle cover page off -> [双页], narrow terminal -> [双页→单页]
                        assert viewer.toggle_cover_page() is True
                        viewer.go_to_page(1)
                        await pilot.pause(0.08)
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                        assert "[双页]" in indicator.render()
                        assert indicator.layout_label == "2P"
                        assert viewer.toggle_cover_page() is True
                        viewer.go_to_page(1)
                        await pilot.pause(0.08)
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        # Live zh -> en -> zh updates spread separators & blank left column only
                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(left_sep.content) == "── Page 2 / 4 ──"
                        assert str(right_sep.content) == "── Page 3 / 4 ──"
                        assert "No extractable text on this page" in _markdown_plain_text(
                            left_md
                        )
                        assert "Page three extractable body text." in _markdown_plain_text(
                            right_md
                        )
                        assert "Pages 2-3/4 (75%)" in indicator.render()
                        assert "[2P·C]" in indicator.render()

                        set_language("zh")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(left_sep.content) == "── 第 2 / 4 页 ──"
                        assert str(right_sep.content) == "── 第 3 / 4 页 ──"
                        assert "本页无可提取文本" in _markdown_plain_text(left_md)

                        # Narrow terminal triggers responsive 2P->1P fallback badge in Chinese
                        await pilot.resize_terminal(80, 26)
                        await pilot.pause()
                        assert indicator.layout_label == "2P→1P"
                        assert "[双页→单页]" in indicator.render()
                        assert "[文本 适宽]" in indicator.render()

                        # Switch back to single-page layout
                        viewer.toggle_layout()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        # 3. Continuous TEXT mode: #sep-* and blank #page-0/#page-1 refresh live
                        viewer.go_to_page(0)
                        await pilot.pause(0.08)
                        assert viewer.toggle_scroll_mode() is True
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        sep0 = viewer.query_one("#sep-0", Static)
                        sep2 = viewer.query_one("#sep-2", Static)
                        page0_md = viewer.query_one("#page-0", Markdown)
                        page2_md = viewer.query_one("#page-2", Markdown)
                        assert str(sep0.content) == "── 第 1 / 4 页 ──"
                        assert str(sep2.content) == "── 第 3 / 4 页 ──"
                        assert "本页无可提取文本" in _markdown_plain_text(page0_md)
                        assert "Page three extractable body text." in _markdown_plain_text(
                            page2_md
                        )
                        assert "[连续]" in indicator.render()

                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(sep0.content) == "── Page 1 / 4 ──"
                        assert str(sep2.content) == "── Page 3 / 4 ──"
                        assert "No extractable text on this page" in _markdown_plain_text(
                            page0_md
                        )
                        assert "[SCROLL]" in indicator.render()

                        set_language("zh")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(sep0.content) == "── 第 1 / 4 页 ──"
                        assert "本页无可提取文本" in _markdown_plain_text(page0_md)
                        assert "[连续]" in indicator.render()

                        # 4. IMAGE mode (continuous & paginated): fit modes + recolor badges
                        viewer.toggle_view_mode()
                        await app.workers.wait_for_complete()
                        await pilot.pause()

                        img_sep0 = viewer.query_one("#sep-0", Static)
                        assert str(img_sep0.content) == "── 第 1 / 4 页 ──"
                        assert "整页]" in indicator.render()
                        assert "[v]视图 [d]双页 [c]滚动 [f]适应" in indicator.render()
                        assert indicator.zoom_label == "FIT-P"

                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(img_sep0.content) == "── Page 1 / 4 ──"
                        assert "FIT-P]" in indicator.render()

                        set_language("zh")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert str(img_sep0.content) == "── 第 1 / 4 页 ──"

                        # Cycle fit modes & recolor in Chinese
                        viewer.toggle_fit_mode()
                        await pilot.pause()
                        assert indicator.zoom_label == "FIT-W"
                        assert "适宽]" in indicator.render()

                        viewer.toggle_fit_mode()
                        await pilot.pause()
                        assert indicator.zoom_label == "FIT-H"
                        assert "适高]" in indicator.render()

                        viewer.set_image_recolor("dark")
                        assert "[暗色]" in indicator.render()
                        viewer.set_image_recolor("sepia")
                        assert "[护眼]" in indicator.render()

                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert "[SEPIA]" in indicator.render()
                finally:
                    engine.close()

        asyncio.run(_run())

    def test_uncached_loading_page_message_localized_and_refreshed(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_mixed_pdf(tmp_path / "uncached.pdf", ["Slow page body"])

        async def _run() -> None:
            set_language("zh")
            app = _ViewerHostApp()
            async with app.run_test(size=(90, 24)) as pilot:
                viewer = app.query_one(PDFViewer)
                engine = PDFEngine(pdf_path)
                gate = asyncio.Event()

                async def _held_to_thread(fn, *args, **kwargs):
                    await gate.wait()
                    return fn(*args, **kwargs)

                try:
                    with patch(
                        "aura.widgets.pdf_viewer.asyncio.to_thread",
                        side_effect=_held_to_thread,
                    ):
                        viewer.load_pdf(engine, initial_page=0)
                        await pilot.pause()
                        md_widget = viewer.query_one("#pdf-content", Markdown)
                        assert md_widget._markdown == "正在加载页面..."

                        set_language("en")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert md_widget._markdown == "Loading page..."

                        set_language("zh")
                        viewer.refresh_language()
                        await pilot.pause()
                        assert md_widget._markdown == "正在加载页面..."

                        gate.set()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                finally:
                    gate.set()
                    engine.close()

        asyncio.run(_run())


class TestTOCPanelI18n:
    def test_toc_panel_chinese_rendering_and_live_refresh(self) -> None:
        entries = [
            TOCEntry(level=1, title="第一章 绪论", page=0),
            TOCEntry(level=2, title="1.1 研究背景", page=2),
        ]

        async def _run() -> None:
            set_language("zh")
            app = _TOCHostApp()
            async with app.run_test(size=(90, 26)) as pilot:
                toc = app.query_one(TOCPanel)
                title = toc.query_one("#toc-title", Label)
                filter_input = toc.query_one("#toc-filter", Input)
                tree = toc.query_one(Tree)

                assert str(title.content) == "目录"
                assert filter_input.placeholder == "筛选目录..."
                assert str(tree.root.label) == "目录"

                # Empty TOC localized & live refreshable (including while hidden)
                toc.load_toc([])
                await pilot.pause()
                assert [str(n.label) for n in tree.root.children] == ["（暂无目录）"]

                set_language("en")
                toc.refresh_language()
                await pilot.pause()
                assert str(title.content) == "Table of Contents"
                assert filter_input.placeholder == "Filter TOC..."
                assert str(tree.root.label) == "TOC"
                assert [str(n.label) for n in tree.root.children] == ["(No table of contents)"]

                # Refresh while hidden updates empty leaf before un-hiding
                toc.toggle()
                assert toc.has_class("hidden")
                set_language("zh")
                toc.refresh_language()
                toc.toggle()
                await pilot.pause()
                assert str(title.content) == "目录"
                assert filter_input.placeholder == "筛选目录..."
                assert [str(n.label) for n in tree.root.children] == ["（暂无目录）"]

                # Populate entries and filter to zero matches -> localized no-matches leaf
                toc.load_toc(entries)
                await pilot.pause()
                filter_input.value = "不存在的章节"
                await pilot.pause()
                assert [str(n.label) for n in tree.root.children] == ["（无匹配章节）"]

                set_language("en")
                toc.refresh_language()
                await pilot.pause()
                assert [str(n.label) for n in tree.root.children] == ["(No matching entries)"]

                set_language("zh")
                toc.refresh_language()
                await pilot.pause()
                assert [str(n.label) for n in tree.root.children] == ["（无匹配章节）"]

        asyncio.run(_run())


class TestFileAndSearchDialogsI18n:
    def test_file_dialog_chinese_labels_live_refresh_and_error_toasts(
        self, tmp_path: Path
    ) -> None:
        bad_txt = tmp_path / "readme.txt"
        bad_txt.write_text("unsupported", encoding="utf-8")
        recent = [
            RecentFile(
                path=str(tmp_path / "sample.pdf"),
                title="深度学习导论",
                last_opened="2026-01-01T00:00:00Z",
                current_page=5,
            )
        ]

        async def _run() -> None:
            set_language("zh")
            app = _ModalHostApp()
            async with app.run_test(size=(110, 30)) as pilot:
                dialog = FileDialog(start_dir=tmp_path, recent_files=recent)
                app.push_screen(dialog)
                await pilot.pause()

                assert str(dialog.query_one("#dialog-title", Label).content) == "打开文档"
                assert "选择 PDF / EPUB / MOBI / XPS / CBZ 文件" in str(
                    dialog.query_one("#dialog-hint", Label).content
                )
                assert str(dialog.query_one("#file-up-btn", Button).label) == "↑ 上级"
                assert str(dialog.query_one("#file-home-btn", Button).label) == "~ 主目录"
                assert (
                    dialog.query_one("#file-path-input", Input).placeholder
                    == "输入目录或文档路径..."
                )
                assert str(dialog.query_one("#file-show-hidden", Checkbox).label) == "显示隐藏文件"
                assert str(dialog.query_one("#recent-title", Label).content) == "最近打开"

                # Error notifications localized in Chinese
                path_input = dialog.query_one("#file-path-input", Input)
                path_input.focus()
                path_input.value = str(bad_txt)
                await pilot.press("enter")
                await pilot.pause()
                assert any("不支持的文档格式: readme.txt" in msg for msg in app.toasts)

                path_input.value = str(tmp_path / "missing.pdf")
                await pilot.press("enter")
                await pilot.pause()
                assert any("路径不存在:" in msg for msg in app.toasts)

                # Live refresh_language() zh -> en -> zh
                set_language("en")
                dialog.refresh_language()
                await pilot.pause()
                assert str(dialog.query_one("#dialog-title", Label).content) == "Open Document"
                assert str(dialog.query_one("#file-up-btn", Button).label) == "↑ Up"
                assert str(dialog.query_one("#file-home-btn", Button).label) == "~ Home"
                assert str(dialog.query_one("#file-show-hidden", Checkbox).label) == "Show hidden"
                assert str(dialog.query_one("#recent-title", Label).content) == "Recent Files"

                set_language("zh")
                dialog.refresh_language()
                await pilot.pause()
                assert str(dialog.query_one("#dialog-title", Label).content) == "打开文档"
                assert str(dialog.query_one("#file-up-btn", Button).label) == "↑ 上级"

        asyncio.run(_run())

    def test_search_dialog_chinese_labels_and_live_status_messages(self) -> None:
        async def _run() -> None:
            set_language("zh")
            app = _ModalHostApp()
            async with app.run_test(size=(100, 28)) as pilot:
                dialog = SearchDialog()
                app.push_screen(dialog)
                await pilot.pause()

                title = dialog.query_one("#search-title", Label)
                search_input = dialog.query_one("#search-input", Input)
                opt_case = dialog.query_one("#opt-case", Checkbox)
                opt_regex = dialog.query_one("#opt-regex", Checkbox)
                status = dialog.query_one("#search-status", Label)

                assert str(title.content) == "文档内搜索"
                assert search_input.placeholder == "输入关键词搜索..."
                assert str(opt_case.label) == "区分大小写 (Alt+C)"
                assert str(opt_regex.label) == "正则表达式 (Alt+R)"

                # Searching... status and clearing in Chinese
                dialog.set_searching(True)
                await pilot.pause()
                assert str(status.content) == "正在搜索..."

                set_language("en")
                dialog.refresh_language()
                await pilot.pause()
                assert str(title.content) == "Search in Document"
                assert str(status.content) == "Searching..."

                set_language("zh")
                dialog.refresh_language()
                await pilot.pause()
                assert str(status.content) == "正在搜索..."

                dialog.set_searching(False)
                await pilot.pause()
                assert str(status.content) == ""

                # 0, 1, N matches status messages and live language transition
                dialog.set_results([])
                await pilot.pause()
                assert str(status.content) == "未找到匹配结果"

                dialog.set_results([(0, "量子力学基础")])
                await pilot.pause()
                assert str(status.content) == "1 处匹配"

                dialog.set_results([(0, "第一处"), (3, "第二处"), (7, "第三处")])
                await pilot.pause()
                assert str(status.content) == "3 处匹配"

                set_language("en")
                dialog.refresh_language()
                await pilot.pause()
                assert str(status.content) == "3 matches"
                assert str(opt_case.label) == "Case sensitive (Alt+C)"
                assert str(opt_regex.label) == "Regex (Alt+R)"

                set_language("zh")
                dialog.refresh_language()
                await pilot.pause()
                assert str(status.content) == "3 处匹配"

        asyncio.run(_run())


class TestModalsI18n:
    def test_goto_bookmarks_edit_export_rename_and_delete_modals_in_chinese(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            set_language("zh")
            app = _ModalHostApp()
            async with app.run_test(size=(110, 34)) as pilot:
                # 1. GoToPageScreen
                goto_results: list[int | None] = []
                goto_screen = GoToPageScreen(15)
                app.push_screen(goto_screen, callback=goto_results.append)
                await pilot.pause()
                goto_labels = [str(lbl.content) for lbl in goto_screen.query(Label)]
                assert "跳转到页码 (1-15):" in goto_labels
                goto_input = goto_screen.query_one("#goto-input", Input)
                assert goto_input.placeholder == "输入页码"

                goto_input.value = "abc"
                await pilot.press("enter")
                await pilot.pause()
                assert any("请输入有效的数字" in msg for msg in app.toasts)

                goto_input.value = "99"
                await pilot.press("enter")
                await pilot.pause()
                assert any("页码必须在 1-15 之间" in msg for msg in app.toasts)

                goto_input.value = "5"
                await pilot.press("enter")
                await pilot.pause()
                assert goto_results == [4]

                # 2. BookmarksScreen (empty + populated with note tag)
                empty_bm = BookmarksScreen([])
                app.push_screen(empty_bm)
                await pilot.pause()
                assert (
                    str(empty_bm.query_one("#bookmarks-title", Label).content)
                    == "书签列表（Enter: 跳转, e: 编辑批注, d: 删除, x: 导出）"
                )
                empty_labels = [str(lbl.content) for lbl in empty_bm.query(Label)]
                assert "当前文档暂无书签。" in empty_labels
                await pilot.press("escape")
                await pilot.pause()

                bm_actions: list[int | BookmarkAction | None] = []
                populated_bm = BookmarksScreen(
                    [
                        Bookmark(
                            book_path=str(tmp_path / "book.pdf"),
                            page=2,
                            title="第三章 注意力机制",
                            created_at="2026-01-01T00:00:00Z",
                            note="核心公式推导",
                        )
                    ]
                )
                app.push_screen(populated_bm, callback=bm_actions.append)
                await pilot.pause()
                item_label = populated_bm.query_one(BookmarkItem).query_one(Label)
                item_plain = Text.from_markup(str(item_label.content)).plain
                assert "[批注] 核心公式推导" in item_plain
                await pilot.press("e")
                await pilot.pause()
                assert isinstance(bm_actions[-1], BookmarkAction)
                assert (bm_actions[-1].action, bm_actions[-1].page) == ("edit", 2)

                # 3. EditBookmarkScreen (with paragraphs)
                edit_results: list[BookmarkEditResult | None] = []
                edit_screen = EditBookmarkScreen(
                    "初始标题",
                    note="",
                    excerpt="",
                    paragraphs=["第一段原文内容。", "第二段实验结论。"],
                )
                app.push_screen(edit_screen, callback=edit_results.append)
                await pilot.pause()
                assert (
                    str(edit_screen.query_one("#bookmark-edit-heading", Label).content)
                    == "书签与阅读批注"
                )
                assert (
                    str(edit_screen.query_one("#bookmark-paragraphs-label", Label).content)
                    == "本页段落（按 Enter/Space 勾选加入摘录）:"
                )
                edit_labels = [str(lbl.content) for lbl in edit_screen.query(Label)]
                assert "标题:" in edit_labels
                assert "阅读笔记:" in edit_labels
                assert "原文摘录 / 引用（可选）:" in edit_labels
                assert (
                    edit_screen.query_one("#bookmark-note-input", TextArea).placeholder
                    == "记录阅读笔记、思考或要点..."
                )
                assert (
                    edit_screen.query_one("#bookmark-excerpt-input", TextArea).placeholder
                    == "摘录本页原文段落..."
                )
                assert str(edit_screen.query_one("#bookmark-save", Button).label) == "保存"
                assert str(edit_screen.query_one("#bookmark-cancel", Button).label) == "取消"

                edit_title_input = edit_screen.query_one("#bookmark-title-input", Input)
                edit_title_input.value = "   "
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert any("书签标题不能为空。" in msg for msg in app.toasts)

                edit_title_input.value = "更新后的中文书签"
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert edit_results == [
                    BookmarkEditResult(title="更新后的中文书签", note="", excerpt="")
                ]

                # 4. ExportNotesScreen
                export_results: list[ExportNotesResult | None] = []
                out_file = str(tmp_path / "reading-notes.md")
                export_screen = ExportNotesScreen(out_file, 3, 1, 4)
                app.push_screen(export_screen, callback=export_results.append)
                await pilot.pause()
                assert (
                    str(export_screen.query_one("#export-title", Label).content)
                    == "导出笔记与问答 (Markdown)"
                )
                assert (
                    str(export_screen.query_one("#export-summary", Label).content)
                    == "书签/批注: 3  |  已收藏问答: 1/4"
                )
                export_labels = [str(lbl.content) for lbl in export_screen.query(Label)]
                assert "导出路径（兼容 Obsidian / Logseq）:" in export_labels
                assert (
                    str(export_screen.query_one("#export-bookmarks", Checkbox).label)
                    == "包含书签与阅读批注"
                )
                assert (
                    str(export_screen.query_one("#export-pinned-only", Checkbox).label)
                    == "仅导出已收藏的 AI 问答（取消勾选则导出全部问答）"
                )
                assert str(export_screen.query_one("#export-confirm", Button).label) == "导出"
                assert str(export_screen.query_one("#export-cancel", Button).label) == "取消"

                export_path_input = export_screen.query_one("#export-path", Input)
                export_path_input.value = ""
                await pilot.press("enter")
                await pilot.pause()
                assert any("导出路径不能为空。" in msg for msg in app.toasts)

                export_path_input.value = out_file
                await pilot.click("#export-confirm")
                await pilot.pause()
                assert export_results == [
                    ExportNotesResult(
                        output_path=out_file,
                        include_bookmarks=True,
                        only_pinned_qa=True,
                    )
                ]

                # 5. RenameSessionScreen
                rename_results: list[str | None] = []
                rename_screen = RenameSessionScreen("旧会话")
                app.push_screen(rename_screen, callback=rename_results.append)
                await pilot.pause()
                assert [str(lbl.content) for lbl in rename_screen.query(Label)] == ["重命名会话:"]
                rename_screen.query_one("#rename-input", Input).value = "论文精读"
                await pilot.press("enter")
                await pilot.pause()
                assert rename_results == ["论文精读"]

                # 6. ConfirmDeleteScreen (markup-safe bracketed session title)
                del_results: list[bool] = []
                del_screen = ConfirmDeleteScreen("论文精读 [v1]")
                app.push_screen(del_screen, callback=del_results.append)
                await pilot.pause()
                del_plains = [
                    Text.from_markup(str(lbl.content)).plain for lbl in del_screen.query(Label)
                ]
                assert "确定删除会话「论文精读 [v1]」？" in del_plains
                assert "按 Y 确认删除，按 Esc/N 取消。" in del_plains
                await pilot.press("y")
                await pilot.pause()
                assert del_results == [True]

        asyncio.run(_run())

    def test_model_config_screen_wizard_and_runtime_switch_in_chinese(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_target = tmp_path / "dir [1]" / "aura.toml"
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env-present")

        async def _run() -> None:
            set_language("zh")
            app = _ModalHostApp()
            async with app.run_test(size=(110, 34)) as pilot:
                # 1. First-run wizard mode
                wizard = ModelConfigScreen(
                    AIConfig(provider="openai", model="gpt-4o-mini"),
                    is_first_run=True,
                    save_path=save_target,
                )
                app.push_screen(wizard)
                await pilot.pause()

                assert str(wizard.query_one("#cfg-title", Label).content) == "AI 初始配置向导"
                assert "未检测到 aura.toml 或 API 密钥环境变量" in str(
                    wizard.query_one("#cfg-hint", Label).content
                )
                row_labels = [str(lbl.content) for lbl in wizard.query(".cfg-label")]
                assert row_labels == ["服务商:", "模型:", "API 密钥:", "API 地址:"]
                assert f"保存到 {save_target}" in str(
                    wizard.query_one("#cfg-save", Checkbox).label
                )
                assert str(wizard.query_one("#cfg-apply", Button).label) == "应用"
                assert str(wizard.query_one("#cfg-cancel", Button).label) == "取消"
                assert (
                    wizard.query_one("#cfg-api-key", Input).placeholder
                    == "当前使用环境变量 OPENAI_API_KEY（也可手动输入）"
                )
                assert wizard.query_one("#cfg-model", Input).placeholder.startswith("默认: ")
                await pilot.press("escape")
                await pilot.pause()

                # 2. Runtime switch mode + dynamic provider placeholder transitions + validation
                monkeypatch.delenv("OPENAI_API_KEY", raising=False)
                switch_screen = ModelConfigScreen(
                    AIConfig(provider="openai", model="gpt-4o-mini"),
                    is_first_run=False,
                    save_path=save_target,
                )
                app.push_screen(switch_screen)
                await pilot.pause()

                assert str(switch_screen.query_one("#cfg-title", Label).content) == "切换 AI 模型"
                assert len(switch_screen.query("#cfg-hint")) == 0
                assert (
                    switch_screen.query_one("#cfg-api-key", Input).placeholder
                    == "输入 API 密钥（或设置环境变量 OPENAI_API_KEY）"
                )

                provider_input = switch_screen.query_one("#cfg-provider", Input)
                provider_input.value = "ollama"
                await pilot.pause()
                assert (
                    switch_screen.query_one("#cfg-api-key", Input).placeholder
                    == "本地 Ollama 无需密钥"
                )
                assert switch_screen.query_one("#cfg-api-base", Input).placeholder.startswith(
                    "默认: "
                )

                provider_input.value = "custom-compatible"
                await pilot.pause()
                assert (
                    switch_screen.query_one("#cfg-model", Input).placeholder
                    == "例如 gpt-4o-mini, claude-3-haiku-20240307, llama3"
                )
                assert (
                    switch_screen.query_one("#cfg-api-key", Input).placeholder
                    == "API 密钥（Ollama 或已设环境变量时可选）"
                )
                assert (
                    switch_screen.query_one("#cfg-api-base", Input).placeholder
                    == "可选的自定义接口地址"
                )

                # Validation notifications in Chinese
                provider_input.value = ""
                switch_screen.query_one("#cfg-apply", Button).press()
                await pilot.pause()
                assert any("服务商不能为空。" in msg for msg in app.toasts)

                provider_input.value = "custom-compatible"
                switch_screen.query_one("#cfg-model", Input).value = ""
                switch_screen.query_one("#cfg-apply", Button).press()
                await pilot.pause()
                assert any("模型名称不能为空。" in msg for msg in app.toasts)
                await pilot.press("escape")
                await pilot.pause()

        asyncio.run(_run())

    def test_autouse_fixture_restores_english_default(self) -> None:
        assert get_language() == "en"
        assert t("viewer.no_file_loaded") == "No file loaded"
