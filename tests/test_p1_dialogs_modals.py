"""P1 tests for TOCPanel, FileDialog, SearchDialog, and modal form submissions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Input, Label, ListView, TextArea, Tree

from aura.bookmarks import Bookmark
from aura.config import AIConfig
from aura.pdf_engine import TOCEntry
from aura.widgets.file_dialog import FileDialog, FilteredDirectoryTree, _PDFDirectoryTree
from aura.widgets.modals import (
    BookmarkAction,
    BookmarkEditResult,
    BookmarkParagraphItem,
    BookmarksScreen,
    ConfirmDeleteScreen,
    EditBookmarkScreen,
    ExportNotesResult,
    ExportNotesScreen,
    GoToPageScreen,
    ModelConfigResult,
    ModelConfigScreen,
    RenameSessionScreen,
)
from aura.widgets.search_dialog import SearchDialog, SearchResult, SearchSelection
from aura.widgets.toc_panel import TOCPanel


class PDFViewer(Widget):
    """Lightweight stand-in matching type(child).__name__ == 'PDFViewer' for layout tests."""

    DEFAULT_CSS = """
    PDFViewer {
        width: 1fr;
        height: 100%;
    }
    """


class _SiblingSidebar(Widget):
    DEFAULT_CSS = """
    _SiblingSidebar {
        width: 45;
        height: 100%;
    }
    """


class _TOCLayoutApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.selected_pages: list[int] = []

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield TOCPanel()
            yield PDFViewer()
            yield _SiblingSidebar()

    def on_tocpanel_entry_selected(self, event: TOCPanel.EntrySelected) -> None:
        self.selected_pages.append(event.page)


class _HostApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.search_requests: list[SearchDialog.SearchRequested] = []
        self.live_queries: list[SearchDialog.LiveQueryChanged] = []

    def on_search_dialog_search_requested(self, event: SearchDialog.SearchRequested) -> None:
        self.search_requests.append(event)

    def on_search_dialog_live_query_changed(
        self, event: SearchDialog.LiveQueryChanged
    ) -> None:
        self.live_queries.append(event)


class TestTOCPanelP1:
    def test_active_chapter_tracking_filter_and_escape_behavior(self) -> None:
        entries = [
            TOCEntry(level=1, title="Part I", page=2),
            TOCEntry(level=2, title="Chapter 1: Foundations", page=2),
            TOCEntry(level=3, title="1.1 Preliminaries", page=5),
            TOCEntry(level=1, title="Part II", page=10),
            TOCEntry(level=2, title="Chapter 2: Applications", page=12),
        ]

        async def _run() -> None:
            app = _TOCLayoutApp()
            async with app.run_test(size=(110, 30)) as pilot:
                toc = app.query_one(TOCPanel)
                tree = toc.query_one(Tree)
                filter_input = toc.query_one("#toc-filter", Input)

                toc.load_toc(entries)
                await pilot.pause()

                # Page before first TOC entry returns empty title and posts no EntrySelected.
                assert toc.set_active_page(0) == ""
                assert app.selected_pages == []

                # Page 2 picks deepest/latest matching entry ("Chapter 1: Foundations").
                assert toc.set_active_page(3) == "Chapter 1: Foundations"
                await pilot.pause()
                assert app.selected_pages == []
                part1 = tree.root.children[0]
                ch1 = part1.children[0]
                assert "▸ Chapter 1: Foundations p.3" == ch1.label.plain
                assert not part1.label.plain.startswith("▸ ")

                # Moving to page 6 highlights 1.1 Preliminaries and unmarks Chapter 1.
                assert toc.set_active_page(6) == "1.1 Preliminaries"
                await pilot.pause()
                assert not ch1.label.plain.startswith("▸ ")
                assert ch1.children[0].label.plain == "▸ 1.1 Preliminaries p.6"
                assert app.selected_pages == []

                # Case-insensitive filter keeps matching entry + ancestors.
                filter_input.focus()
                filter_input.value = "APPLIC"
                await pilot.pause()
                assert len(tree.root.children) == 1
                assert tree.root.children[0].label.plain == "Part II p.11"
                assert [c.label.plain for c in tree.root.children[0].children] == [
                    "Chapter 2: Applications p.13"
                ]

                # Unmatched filter shows graceful placeholder.
                filter_input.value = "nonexistent-heading"
                await pilot.pause()
                assert [c.label.plain for c in tree.root.children] == ["(No matching entries)"]

                # First Escape clears filter; second Escape moves focus to the tree.
                await pilot.press("escape")
                await pilot.pause()
                assert filter_input.value == ""
                assert len(tree.root.children) == 2

                await pilot.press("escape")
                await pilot.pause()
                assert tree.has_focus

        asyncio.run(_run())

    def test_clamp_to_available_width_preserves_viewer_space(self) -> None:
        async def _run() -> None:
            app = _TOCLayoutApp()
            async with app.run_test(size=(110, 24)) as pilot:
                toc = app.query_one(TOCPanel)
                viewer = app.query_one(PDFViewer)
                toc.styles.width = 40
                await pilot.pause()

                # Shrink terminal to 80 cols with 45-col sibling sidebar -> TOC must clamp
                # to <= 15 cols (80 - 45 - 20 = 15) so PDFViewer keeps >= 20 cols.
                await pilot.resize_terminal(80, 24)
                toc.clamp_to_available_width()
                await pilot.pause()

                assert toc.region.width <= 15
                assert viewer.region.width >= 20

        asyncio.run(_run())


class TestFileDialogP1:
    def test_dotfile_filtering_and_toggle_hidden(self, tmp_path: Path) -> None:
        visible_dir = tmp_path / "papers"
        visible_dir.mkdir()
        hidden_dir = tmp_path / ".obsidian"
        hidden_dir.mkdir()
        visible_pdf = tmp_path / "visible.pdf"
        visible_pdf.write_bytes(b"%PDF-1.4")
        hidden_pdf = tmp_path / ".draft.pdf"
        hidden_pdf.write_bytes(b"%PDF-1.4")
        notes_txt = tmp_path / "notes.txt"
        notes_txt.write_text("plain text", encoding="utf-8")

        all_paths = [visible_dir, hidden_dir, visible_pdf, hidden_pdf, notes_txt]
        assert _PDFDirectoryTree is FilteredDirectoryTree

        # Default __new__ instance and default constructed instance hide dotfiles.
        bare_tree = _PDFDirectoryTree.__new__(_PDFDirectoryTree)
        assert set(bare_tree.filter_paths(all_paths)) == {visible_dir, visible_pdf}

        async def _run() -> None:
            app = _HostApp()
            async with app.run_test(size=(100, 30)) as pilot:
                dialog = FileDialog(start_dir=tmp_path)
                app.push_screen(dialog)
                await pilot.pause()

                tree = dialog.query_one(FilteredDirectoryTree)
                assert tree.show_hidden is False
                assert set(tree.filter_paths(all_paths)) == {visible_dir, visible_pdf}

                # Ctrl+H toggles hidden files on and updates the checkbox.
                await pilot.press("ctrl+h")
                await pilot.pause()
                assert dialog.show_hidden is True
                assert dialog.query_one("#file-show-hidden", Checkbox).value is True
                assert tree.show_hidden is True
                assert set(tree.filter_paths(all_paths)) == {
                    visible_dir,
                    hidden_dir,
                    visible_pdf,
                    hidden_pdf,
                }

                # Toggling checkbox off hides dotfiles again.
                dialog.query_one("#file-show-hidden", Checkbox).value = False
                await pilot.pause()
                assert tree.show_hidden is False
                assert set(tree.filter_paths(all_paths)) == {visible_dir, visible_pdf}

        asyncio.run(_run())

    def test_parent_home_and_path_input_navigation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home_user"
        nested = fake_home / "library" / "physics"
        nested.mkdir(parents=True)
        book_pdf = fake_home / "library" / "quantum.pdf"
        book_pdf.write_bytes(b"%PDF-1.4")
        unsupported = fake_home / "library" / "todo.txt"
        unsupported.write_text("todo", encoding="utf-8")

        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        async def _run() -> None:
            app = _HostApp()
            dismissed: list[Path | None] = []
            async with app.run_test(size=(100, 30)) as pilot:
                dialog = FileDialog(start_dir=nested)
                app.push_screen(dialog, callback=dismissed.append)
                await pilot.pause()

                tree = dialog.query_one(FilteredDirectoryTree)
                path_input = dialog.query_one("#file-path-input", Input)
                assert tree.has_focus
                assert dialog.current_dir == nested.resolve()
                assert path_input.value == str(nested.resolve())

                # Backspace while tree is focused navigates to parent directory.
                await pilot.press("backspace")
                await pilot.pause()
                assert dialog.current_dir == (fake_home / "library").resolve()
                assert Path(str(tree.path)).resolve() == (fake_home / "library").resolve()
                assert path_input.value == str((fake_home / "library").resolve())

                # Clicking [↑ Up] moves up one more directory to fake_home.
                await pilot.click("#file-up-btn")
                await pilot.pause()
                assert dialog.current_dir == fake_home.resolve()

                # Submitting ~/library/physics in #file-path-input expands ~ and re-roots tree.
                path_input.focus()
                await pilot.pause()
                path_input.value = "~/library/physicsx"
                path_input.action_end()
                # Backspace inside #file-path-input edits characters instead of navigating up!
                await pilot.press("backspace")
                await pilot.pause()
                assert path_input.value == "~/library/physics"
                assert dialog.current_dir == fake_home.resolve()

                await pilot.press("enter")
                await pilot.pause()
                assert dialog.current_dir == nested.resolve()

                # Clicking [~ Home] jumps back to Path.home().
                await pilot.click("#file-home-btn")
                await pilot.pause()
                assert dialog.current_dir == fake_home.resolve()

                # Unsupported file or missing path keeps dialog open.
                path_input.focus()
                path_input.value = str(unsupported)
                await pilot.press("enter")
                await pilot.pause()
                assert dismissed == []

                path_input.value = "~/does-not-exist.pdf"
                await pilot.press("enter")
                await pilot.pause()
                assert dismissed == []

                # Submitting a valid supported document path dismisses immediately with Path.
                path_input.value = "~/library/quantum.pdf"
                await pilot.press("enter")
                await pilot.pause()
                assert dismissed == [book_pdf.resolve()]

        asyncio.run(_run())


class TestEditBookmarkAndModalsP1:
    def test_edit_bookmark_enter_focus_multiline_excerpt_and_paragraph_picker(self) -> None:
        paragraphs = [
            "First paragraph on the page.",
            "Second [bracket] [/b] paragraph with formulas.",
            "Third concluding paragraph.",
        ]

        async def _run() -> None:
            app = _HostApp()
            results: list[BookmarkEditResult | None] = []
            async with app.run_test(size=(100, 32)) as pilot:
                screen = EditBookmarkScreen(
                    "Initial Title",
                    note="Line A\nLine B",
                    excerpt="First paragraph on the page.",
                    paragraphs=paragraphs,
                )
                app.push_screen(screen, callback=results.append)
                await pilot.pause()

                title_input = screen.query_one("#bookmark-title-input", Input)
                note_area = screen.query_one("#bookmark-note-input", TextArea)
                excerpt_area = screen.query_one("#bookmark-excerpt-input", TextArea)
                para_list = screen.query_one("#bookmark-paragraph-list", ListView)

                assert title_input.has_focus
                assert excerpt_area.text == "First paragraph on the page."

                # Pressing Enter in #bookmark-title-input moves focus to #bookmark-note-input
                # WITHOUT prematurely submitting or closing the modal!
                title_input.value = "Updated Chapter Title"
                await pilot.press("enter")
                await pilot.pause()
                assert results == []
                assert app.screen is screen
                assert note_area.has_focus

                # Toggle paragraphs into #bookmark-excerpt-input via keyboard (Space & Enter).
                items = list(screen.query(BookmarkParagraphItem))
                assert len(items) == 3
                assert items[0].is_selected is True
                assert items[1].is_selected is False

                para_list.focus()
                para_list.index = 1
                await pilot.press("space")
                await pilot.pause()
                assert items[1].is_selected is True
                assert excerpt_area.text == (
                    "First paragraph on the page.\n\n"
                    "Second [bracket] [/b] paragraph with formulas."
                )

                # Pressing Enter on first paragraph untoggles/removes it while keeping second.
                para_list.index = 0
                await pilot.press("enter")
                await pilot.pause()
                assert items[0].is_selected is False
                assert excerpt_area.text == "Second [bracket] [/b] paragraph with formulas."

                # Append a multi-line custom quote line and save with Ctrl+S.
                excerpt_area.load_text(
                    "Second [bracket] [/b] paragraph with formulas.\nContinued line 2."
                )
                await pilot.press("ctrl+s")
                await pilot.pause()

                assert len(results) == 1
                assert results[0] == BookmarkEditResult(
                    title="Updated Chapter Title",
                    note="Line A\nLine B",
                    excerpt=(
                        "Second [bracket] [/b] paragraph with formulas.\nContinued line 2."
                    ),
                )

        asyncio.run(_run())

    def test_edit_bookmark_without_paragraphs_omits_picker_and_validates_title(self) -> None:
        async def _run() -> None:
            app = _HostApp()
            results: list[BookmarkEditResult | None] = []
            async with app.run_test(size=(80, 24)) as pilot:
                screen = EditBookmarkScreen(title="Keyword Title", excerpt="Multi\nLine")
                app.push_screen(screen, callback=results.append)
                await pilot.pause()

                assert len(screen.query("#bookmark-paragraph-list")) == 0
                title_input = screen.query_one("#bookmark-title-input", Input)
                title_input.value = "   "
                await pilot.press("ctrl+s")
                await pilot.pause()
                assert results == []

                title_input.value = "Valid Title"
                save_btn = screen.query_one("#bookmark-save", Button)
                save_btn.focus()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert results == [
                    BookmarkEditResult(title="Valid Title", note="", excerpt="Multi\nLine")
                ]

        asyncio.run(_run())

    def test_all_modals_form_submissions(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = _HostApp()
            async with app.run_test(size=(100, 32)) as pilot:
                # 1. BookmarksScreen: jump, edit, delete, export
                book_str = str(tmp_path / "book.pdf")
                bms = [
                    Bookmark(
                        book_path=book_str,
                        page=1,
                        title="Intro",
                        created_at="t1",
                        note="Note 1",
                    ),
                    Bookmark(
                        book_path=book_str,
                        page=4,
                        title="Methods",
                        created_at="t2",
                    ),
                ]
                bm_results: list[int | BookmarkAction | None] = []
                app.push_screen(BookmarksScreen(bms), callback=bm_results.append)
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert bm_results == [1]

                app.push_screen(BookmarksScreen(bms), callback=bm_results.append)
                await pilot.pause()
                await pilot.press("down", "e")
                await pilot.pause()
                assert isinstance(bm_results[-1], BookmarkAction)
                assert (bm_results[-1].action, bm_results[-1].page) == ("edit", 4)

                app.push_screen(BookmarksScreen(bms), callback=bm_results.append)
                await pilot.pause()
                await pilot.press("d")
                await pilot.pause()
                assert isinstance(bm_results[-1], BookmarkAction)
                assert (bm_results[-1].action, bm_results[-1].page) == ("delete", 1)

                app.push_screen(BookmarksScreen(bms), callback=bm_results.append)
                await pilot.pause()
                await pilot.press("x")
                await pilot.pause()
                assert isinstance(bm_results[-1], BookmarkAction)
                assert (bm_results[-1].action, bm_results[-1].page) == ("export", -1)

                # 2. ExportNotesScreen: validation + submit
                exp_results: list[ExportNotesResult | None] = []
                exp_screen = ExportNotesScreen(str(tmp_path / "notes.md"), 2, 1, 3)
                app.push_screen(exp_screen, callback=exp_results.append)
                await pilot.pause()
                exp_input = exp_screen.query_one("#export-path", Input)
                exp_input.value = "   "
                await pilot.press("enter")
                await pilot.pause()
                assert exp_results == []

                exp_input.value = str(tmp_path / "exported.md")
                exp_screen.query_one("#export-pinned-only", Checkbox).value = False
                await pilot.click("#export-confirm")
                await pilot.pause()
                assert exp_results == [
                    ExportNotesResult(
                        output_path=str(tmp_path / "exported.md"),
                        include_bookmarks=True,
                        only_pinned_qa=False,
                    )
                ]

                # 3. GoToPageScreen: invalid input stays open; valid 1-based page returns 0-based
                goto_results: list[int | None] = []
                goto_screen = GoToPageScreen(10)
                app.push_screen(goto_screen, callback=goto_results.append)
                await pilot.pause()
                goto_input = goto_screen.query_one("#goto-input", Input)
                for bad in ("abc", "0", "11"):
                    goto_input.value = bad
                    await pilot.press("enter")
                    await pilot.pause()
                    assert goto_results == []
                goto_input.value = "7"
                await pilot.press("enter")
                await pilot.pause()
                assert goto_results == [6]

                # 4. RenameSessionScreen: trims title and maps blank to None
                rename_results: list[str | None] = []
                ren_screen = RenameSessionScreen("Old")
                app.push_screen(ren_screen, callback=rename_results.append)
                await pilot.pause()
                ren_screen.query_one("#rename-input", Input).value = "  Clean Title  "
                await pilot.press("enter")
                await pilot.pause()
                assert rename_results == ["Clean Title"]

                ren_blank = RenameSessionScreen("Old")
                app.push_screen(ren_blank, callback=rename_results.append)
                await pilot.pause()
                ren_blank.query_one("#rename-input", Input).value = "   "
                await pilot.press("enter")
                await pilot.pause()
                assert rename_results == ["Clean Title", None]

                # 5. ConfirmDeleteScreen: n dismisses False
                del_results: list[bool] = []
                app.push_screen(ConfirmDeleteScreen("Chat"), callback=del_results.append)
                await pilot.pause()
                await pilot.press("n")
                await pilot.pause()
                assert del_results == [False]

                # 6. ModelConfigScreen: provider switch updates default model & submits
                cfg_results: list[ModelConfigResult | None] = []
                cfg_screen = ModelConfigScreen(
                    AIConfig(provider="openai", model="gpt-4o-mini"),
                    is_first_run=False,
                    save_path=tmp_path / "aura.toml",
                )
                app.push_screen(cfg_screen, callback=cfg_results.append)
                await pilot.pause()
                prov_input = cfg_screen.query_one("#cfg-provider", Input)
                prov_input.value = "ollama"
                await pilot.pause()
                cfg_screen.query_one("#cfg-save", Checkbox).value = True
                await pilot.click("#cfg-apply")
                await pilot.pause()
                assert len(cfg_results) == 1
                assert cfg_results[0] is not None
                assert cfg_results[0].provider == "ollama"
                assert cfg_results[0].model != ""
                assert cfg_results[0].save_to_file is True

        asyncio.run(_run())


class TestSearchDialogLiveAndKeyboardP1:
    def test_live_debounced_query_status_and_down_to_results(self) -> None:
        async def _run() -> None:
            app = _HostApp()
            dismissed: list[SearchSelection | None] = []
            async with app.run_test(size=(90, 28)) as pilot:
                dialog = SearchDialog()
                app.push_screen(dialog, callback=dismissed.append)
                await pilot.pause()

                search_input = dialog.query_one("#search-input", Input)
                status = dialog.query_one("#search-status", Label)
                lv = dialog.query_one("#search-results", ListView)
                assert SearchDialog.SearchSubmitted is SearchDialog.SearchRequested

                # Single character (< 2 chars) does not fire LiveQueryChanged.
                search_input.value = "q"
                await asyncio.sleep(0.24)
                await pilot.pause()
                assert app.live_queries == []

                # Rapid typing within debounce window coalesces to one LiveQueryChanged.
                search_input.value = "qu"
                await pilot.pause()
                search_input.value = "qua"
                await pilot.pause()
                search_input.value = "quantum"
                await pilot.pause()
                assert app.live_queries == []

                await asyncio.sleep(0.24)
                await pilot.pause()
                assert len(app.live_queries) == 1
                assert app.live_queries[0].query == "quantum"
                assert app.live_queries[0].case_sensitive is False
                assert app.live_queries[0].regex is False

                # Searching indicator + empty results status.
                dialog.set_searching(True)
                await pilot.pause()
                assert str(status.content) == "Searching..."

                dialog.set_results([], request_id=app.live_queries[-1].request_id)
                await pilot.pause()
                assert str(status.content) == "No matches found"
                assert lv.display is False

                # Clearing input to "" fires LiveQueryChanged("") after debounce.
                search_input.value = ""
                await asyncio.sleep(0.24)
                await pilot.pause()
                assert len(app.live_queries) == 2
                assert app.live_queries[-1].query == ""

                # Immediate Enter submits SearchSubmitted without waiting for debounce.
                search_input.value = "tensor"
                await pilot.press("enter")
                await pilot.pause()
                assert len(app.search_requests) == 1
                assert app.search_requests[0].query == "tensor"
                await asyncio.sleep(0.24)
                await pilot.pause()
                # Debounce timer was cancelled by Enter, so no duplicate LiveQueryChanged.
                assert len(app.live_queries) == 2

                # Populate 2 matches -> status shows "2 matches".
                matches = [(1, "tensor field on page 2"), (4, "metric tensor on page 5")]
                dialog.set_results(matches, request_id=app.search_requests[-1].request_id)
                await pilot.pause()
                assert str(status.content) == "2 matches"
                assert lv.display is True
                assert len(list(dialog.query(SearchResult))) == 2

                # Single match shows "1 match".
                dialog.set_results([matches[0]], request_id=app.search_requests[-1].request_id)
                await pilot.pause()
                assert str(status.content) == "1 match"

                # Restore 2 matches, press Down from #search-input -> moves focus to results,
                # press Down again to second item, press Enter -> dismisses selection!
                dialog.set_results(matches, request_id=app.search_requests[-1].request_id)
                await pilot.pause()
                assert search_input.has_focus
                await pilot.press("down")
                await pilot.pause()
                assert lv.has_focus
                await pilot.press("down")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()

                assert len(dismissed) == 1
                assert dismissed[0] == SearchSelection(
                    page=4,
                    query="tensor",
                    case_sensitive=False,
                    regex=False,
                    results=matches,
                )

        asyncio.run(_run())
