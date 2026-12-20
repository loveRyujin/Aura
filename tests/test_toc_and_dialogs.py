"""Tests for TOCPanel, FileDialog, SearchDialog, and aura.__main__ CLI."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Button, Checkbox, Input, Label, ListView, Tree

import aura.widgets as widgets_pkg
from aura.__main__ import _clear_cache_dir, main
from aura.pdf_engine import TOCEntry
from aura.recent_files import RecentFile
from aura.widgets.file_dialog import FileDialog, RecentFileItem, _escape_markup
from aura.widgets.modals import (
    BookmarksScreen,
    ConfirmDeleteScreen,
    EditBookmarkScreen,
    ExportNotesScreen,
    GoToPageScreen,
    ModelConfigScreen,
    RenameSessionScreen,
)
from aura.widgets.search_dialog import SearchDialog, SearchResult, SearchSelection
from aura.widgets.toc_panel import TOCPanel


class _TOCTestApp(App):
    def compose(self) -> ComposeResult:
        yield TOCPanel()


class _DialogHostApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.search_requests: list[SearchDialog.SearchRequested] = []

    def on_search_dialog_search_requested(self, event: SearchDialog.SearchRequested) -> None:
        self.search_requests.append(event)


class TestTOCPanelSafety:
    def test_markup_like_titles_render_literally_without_markup_error(self) -> None:
        entries = [
            TOCEntry(level=1, title="[/] Closing Slash", page=0),
            TOCEntry(level=2, title="[/b] Bold Closer [red]Title", page=1),
            TOCEntry(level=1, title="[unclosed bracket [1", page=2),
        ]

        async def _run() -> None:
            app = _TOCTestApp()
            async with app.run_test() as pilot:
                panel = app.query_one(TOCPanel)
                panel.load_toc(entries)
                await pilot.pause()

                tree = panel.query_one(Tree)
                root_children = tree.root.children
                assert len(root_children) == 2
                assert isinstance(root_children[0].label, Text)
                assert root_children[0].label.plain == "[/] Closing Slash p.1"
                assert len(root_children[0].children) == 1
                assert isinstance(root_children[0].children[0].label, Text)
                assert (
                    root_children[0].children[0].label.plain
                    == "[/b] Bold Closer [red]Title p.2"
                )
                assert isinstance(root_children[1].label, Text)
                assert root_children[1].label.plain == "[unclosed bracket [1 p.3"

        asyncio.run(_run())

    def test_non_positive_levels_clamped_without_index_error(self) -> None:
        entries = [
            TOCEntry(level=0, title="Zero Level", page=0),
            TOCEntry(level=-3, title="Negative Level", page=1),
            TOCEntry(level=1, title="Normal Sibling", page=2),
            TOCEntry(level=2, title="Nested Child", page=3),
            TOCEntry(level=0, title="Back To Root", page=4),
            TOCEntry(level=3, title="Deep Under Zero", page=5),
        ]
        # Consistent branch detection: level <= 0 clamps to 1, so only indices 2 (1->2)
        # and 4 (1->3) have deeper children.
        assert TOCPanel._find_branch_indices(entries) == {2, 4}

        async def _run() -> None:
            app = _TOCTestApp()
            async with app.run_test() as pilot:
                panel = app.query_one(TOCPanel)
                panel.load_toc(entries)
                await pilot.pause()

                tree = panel.query_one(Tree)
                top = tree.root.children
                assert [node.label.plain for node in top] == [
                    "Zero Level p.1",
                    "Negative Level p.2",
                    "Normal Sibling p.3",
                    "Back To Root p.5",
                ]
                assert [node.label.plain for node in top[2].children] == ["Nested Child p.4"]
                assert [node.label.plain for node in top[3].children] == ["Deep Under Zero p.6"]

        asyncio.run(_run())

    def test_skipped_levels_and_negative_pages_never_vanish(self) -> None:
        entries = [
            TOCEntry(level=1, title="Unresolved Frontmatter", page=-1),
            TOCEntry(level=1, title="Chapter 1", page=0),
            TOCEntry(level=3, title="Skipped 1.0.1", page=2),
            TOCEntry(level=3, title="Skipped 1.0.2", page=4),
            TOCEntry(level=2, title="Section 1.1", page=5),
            TOCEntry(level=3, title="Broken Leaf", page=-2),
            TOCEntry(level=4, title="Deep 1.1.0.1", page=7),
            TOCEntry(level=1, title="Chapter 2", page=10),
        ]

        async def _run() -> None:
            app = _TOCTestApp()
            async with app.run_test() as pilot:
                panel = app.query_one(TOCPanel)
                panel.load_toc(entries)
                await pilot.pause()

                tree = panel.query_one(Tree)
                top = tree.root.children
                assert [n.label.plain for n in top] == ["Chapter 1 p.1", "Chapter 2 p.11"]
                ch1_children = top[0].children
                assert [n.label.plain for n in ch1_children] == [
                    "Skipped 1.0.1 p.3",
                    "Skipped 1.0.2 p.5",
                    "Section 1.1 p.6",
                ]
                assert ch1_children[0].allow_expand is False
                assert ch1_children[1].allow_expand is False
                assert ch1_children[2].allow_expand is True
                assert [n.label.plain for n in ch1_children[2].children] == [
                    "Deep 1.1.0.1 p.8"
                ]

        asyncio.run(_run())


class TestFileDialogMarkupEscaping:
    def test_escape_markup_escapes_unclosed_and_trailing_brackets(self) -> None:
        escaped = _escape_markup("doc [unclosed [")
        assert escaped.count(r"\[") == 2

    def test_recent_file_item_with_unclosed_bracket_renders_safely(self, tmp_path: Path) -> None:
        recent = [
            RecentFile(
                path=str(tmp_path / "draft [unclosed [1.pdf"),
                title="Report [2026 [final",
                last_opened="2026-01-01T00:00:00Z",
                current_page=2,
            ),
            RecentFile(
                path=str(tmp_path / "[/b]weird[/].pdf"),
                title="[/] [red]Broken",
                last_opened="2026-01-01T00:00:00Z",
                current_page=0,
            ),
        ]

        async def _run() -> None:
            app = _DialogHostApp()
            async with app.run_test() as pilot:
                dialog = FileDialog(start_dir=tmp_path, recent_files=recent)
                app.push_screen(dialog)
                await pilot.pause()

                items = list(dialog.query(RecentFileItem))
                assert len(items) == 2

        asyncio.run(_run())


class TestSearchDialogRequestTracking:
    def test_request_id_filters_stale_results_and_errors(self) -> None:
        async def _run() -> None:
            app = _DialogHostApp()
            async with app.run_test() as pilot:
                dialog = SearchDialog()
                app.push_screen(dialog)
                await pilot.pause()

                search_input = dialog.query_one("#search-input", Input)
                search_input.value = "first"
                await pilot.press("enter")
                await pilot.pause()

                search_input.value = "second"
                await pilot.press("enter")
                await pilot.pause()

                assert len(app.search_requests) == 2
                req1, req2 = app.search_requests
                assert req1.request_id == 1
                assert req2.request_id == 2
                assert dialog._request_id == 2

                # Stale results and stale errors from req1 must be ignored.
                dialog.show_results([(0, "stale first")], request_id=req1.request_id)
                dialog.show_error("stale error", request_id=req1.request_id)
                await pilot.pause()
                lv = dialog.query_one("#search-results", ListView)
                no_results = dialog.query_one("#no-results", Label)
                assert lv.display is False
                assert len(list(dialog.query(SearchResult))) == 0
                assert no_results.display is False

                # Matching req2 updates results.
                dialog.show_results([(3, "fresh second")], request_id=req2.request_id)
                await pilot.pause()
                assert lv.display is True
                results = list(dialog.query(SearchResult))
                assert len(results) == 1
                assert results[0].snippet == "fresh second"

                # Matching req2 error displays error.
                dialog.show_error("bad pattern [unclosed", request_id=req2.request_id)
                await pilot.pause()
                assert lv.display is False
                assert no_results.display is True

        asyncio.run(_run())

    def test_input_and_checkbox_changes_clear_stale_results(self) -> None:
        async def _run() -> None:
            app = _DialogHostApp()
            async with app.run_test() as pilot:
                dialog = SearchDialog()
                app.push_screen(dialog)
                await pilot.pause()

                search_input = dialog.query_one("#search-input", Input)
                lv = dialog.query_one("#search-results", ListView)
                no_results = dialog.query_one("#no-results", Label)

                # Populate results for "alpha".
                search_input.value = "alpha"
                await pilot.press("enter")
                await pilot.pause()
                dialog.show_results(
                    [(1, "alpha match")], request_id=app.search_requests[-1].request_id
                )
                await pilot.pause()
                assert lv.display is True
                assert len(lv.children) == 1

                # Toggling checkbox with non-empty input clears stale results immediately
                # and dispatches a fresh search request.
                prev_count = len(app.search_requests)
                dialog.query_one("#opt-case", Checkbox).value = True
                await pilot.pause()
                assert lv.display is False
                assert len(lv.children) == 0
                assert dialog._last_results == []
                assert no_results.display is False
                assert len(app.search_requests) == prev_count + 1
                assert app.search_requests[-1].case_sensitive is True

                # Populate results again, then clear input -> stale results must disappear.
                dialog.show_results(
                    [(2, "alpha case")], request_id=app.search_requests[-1].request_id
                )
                await pilot.pause()
                assert lv.display is True

                search_input.value = ""
                await pilot.pause()
                assert lv.display is False
                assert len(lv.children) == 0
                assert dialog._last_results == []
                assert no_results.display is False

                # Toggling checkbox with empty input keeps results cleared and does not submit.
                dialog.show_error("previous error")
                await pilot.pause()
                assert no_results.display is True
                count_before = len(app.search_requests)
                dialog.query_one("#opt-regex", Checkbox).value = True
                await pilot.pause()
                assert no_results.display is False
                assert lv.display is False
                assert len(app.search_requests) == count_before

        asyncio.run(_run())


class TestMainCLI:
    def test_clear_cache_dir_missing_file_and_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_dir = tmp_path / "missing-cache"
        monkeypatch.setattr("aura.__main__.get_cache_dir", lambda: missing_dir)
        assert _clear_cache_dir() == 0

        cache_as_file = tmp_path / "cache-file"
        cache_as_file.write_text("not a dir", encoding="utf-8")
        monkeypatch.setattr("aura.__main__.get_cache_dir", lambda: cache_as_file)
        assert _clear_cache_dir() == 0

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        real_subdir = cache_dir / "indexes"
        real_subdir.mkdir()
        (real_subdir / "item.bin").write_text("x", encoding="utf-8")
        real_file = cache_dir / "temp.dat"
        real_file.write_text("y", encoding="utf-8")

        external_target_dir = tmp_path / "external_dir"
        external_target_dir.mkdir()
        preserved_file = external_target_dir / "keep.txt"
        preserved_file.write_text("keep", encoding="utf-8")
        dir_symlink = cache_dir / "linked_dir"
        dir_symlink.symlink_to(external_target_dir, target_is_directory=True)

        external_target_file = tmp_path / "external.txt"
        external_target_file.write_text("stay", encoding="utf-8")
        file_symlink = cache_dir / "linked_file"
        file_symlink.symlink_to(external_target_file)

        monkeypatch.setattr("aura.__main__.get_cache_dir", lambda: cache_dir)
        removed = _clear_cache_dir()

        assert removed == 4
        assert list(cache_dir.iterdir()) == []
        assert preserved_file.exists()
        assert external_target_file.exists()

    def test_main_rejects_missing_file_and_config_with_exit_2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        missing_pdf = tmp_path / "nope.pdf"
        monkeypatch.setattr(sys, "argv", ["aura", str(missing_pdf)])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        assert f"Error: file not found: {missing_pdf}" in capsys.readouterr().err

        # Directory path passed as file must also exit 2
        monkeypatch.setattr(sys, "argv", ["aura", str(tmp_path)])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        assert f"Error: file not found: {tmp_path}" in capsys.readouterr().err

        # Valid file with missing --config must exit 2
        valid_pdf = tmp_path / "book.pdf"
        valid_pdf.write_bytes(b"%PDF-1.4")
        missing_cfg = tmp_path / "missing.toml"
        monkeypatch.setattr(
            sys,
            "argv",
            ["aura", str(valid_pdf), "--config", str(missing_cfg)],
        )
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        assert f"Error: config file not found: {missing_cfg}" in capsys.readouterr().err

    def test_main_runs_app_when_no_args_or_valid_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_app = MagicMock()
        monkeypatch.setattr("aura.app.AuraApp", mock_app)

        monkeypatch.setattr(sys, "argv", ["aura"])
        main()
        mock_app.assert_called_once_with(file_path=None, config=None)
        mock_app.return_value.run.assert_called_once_with()

        mock_app.reset_mock()
        valid_pdf = tmp_path / "book.pdf"
        valid_pdf.write_bytes(b"%PDF-1.4")
        valid_cfg = tmp_path / "aura.toml"
        valid_cfg.write_text('[ai]\nprovider = "ollama"\nmodel = "llama3"\n', encoding="utf-8")

        with patch("aura.config.AppConfig.load", return_value="LOADED_CFG") as mock_load:
            monkeypatch.setattr(
                sys,
                "argv",
                ["aura", str(valid_pdf), "--config", str(valid_cfg)],
            )
            main()
        mock_load.assert_called_once_with(valid_cfg)
        mock_app.assert_called_once_with(file_path=valid_pdf, config="LOADED_CFG")
        mock_app.return_value.run.assert_called_once_with()


class TestLazyImportsAndWidgetsInit:
    def test_widgets_init_lazy_exports_and_all(self) -> None:
        expected = {
            "AISidebar",
            "BookmarksScreen",
            "ConfirmDeleteScreen",
            "EditBookmarkScreen",
            "ExportNotesScreen",
            "FileDialog",
            "GoToPageScreen",
            "ModelConfigScreen",
            "PDFViewer",
            "RenameSessionScreen",
            "SearchDialog",
            "TOCPanel",
        }
        assert expected.issubset(set(widgets_pkg.__all__))
        assert expected.issubset(set(dir(widgets_pkg)))
        assert widgets_pkg.ExportNotesScreen is ExportNotesScreen
        assert widgets_pkg.ModelConfigScreen is ModelConfigScreen
        with pytest.raises(AttributeError):
            _ = widgets_pkg.DoesNotExistWidget

    def test_import_isolation_no_litellm_or_textual_image(self) -> None:
        file_dialog_check = (
            "import sys; "
            "import aura.widgets.file_dialog; "
            "from aura.widgets import ExportNotesScreen, ModelConfigScreen; "
            "assert 'textual_image' not in sys.modules; "
            "assert 'litellm' not in sys.modules; "
            "assert ExportNotesScreen.__name__ == 'ExportNotesScreen'; "
            "assert ModelConfigScreen.__name__ == 'ModelConfigScreen'"
        )
        subprocess.run(
            [sys.executable, "-c", file_dialog_check],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        app_check = (
            "import asyncio, os, shutil, sys, tempfile\n"
            "tmp = tempfile.mkdtemp()\n"
            "try:\n"
            "    os.environ['HOME'] = tmp\n"
            "    os.environ['XDG_CONFIG_HOME'] = tmp + '/cfg'\n"
            "    os.environ['XDG_DATA_HOME'] = tmp + '/data'\n"
            "    os.environ['XDG_CACHE_HOME'] = tmp + '/cache'\n"
            "    import aura.app\n"
            "    import aura.widgets.pdf_viewer\n"
            "    import aura.pdf_engine\n"
            "    assert 'litellm' not in sys.modules\n"
            "    assert not any(m == 'textual_image' or m.startswith('textual_image.') for m in sys.modules)\n"
            "    assert not any(m == 'pymupdf4llm' or m.startswith('pymupdf4llm.') for m in sys.modules)\n"
            "    from aura.config import AppConfig\n"
            "    async def _headless():\n"
            "        app = aura.app.AuraApp(config=AppConfig())\n"
            "        async with app.run_test(size=(80, 24)) as pilot:\n"
            "            await pilot.pause()\n"
            "    asyncio.run(_headless())\n"
            "    assert 'litellm' not in sys.modules\n"
            "    assert not any(m == 'textual_image' or m.startswith('textual_image.') for m in sys.modules)\n"
            "    assert not any(m == 'pymupdf4llm' or m.startswith('pymupdf4llm.') for m in sys.modules)\n"
            "finally:\n"
            "    shutil.rmtree(tmp, ignore_errors=True)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", app_check],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert res.returncode == 0, res.stderr


class TestSearchResultDirectRender:
    def test_height_one_direct_render_batch_extend_and_empty_clear(self) -> None:
        async def _run() -> None:
            app = _DialogHostApp()
            dismissed: list[SearchSelection | None] = []
            async with app.run_test(size=(80, 24)) as pilot:
                dialog = SearchDialog(initial_query="alpha")
                app.push_screen(dialog, callback=dismissed.append)
                await pilot.pause()

                lv = dialog.query_one("#search-results", ListView)
                with patch.object(lv, "clear", wraps=lv.clear) as spy_clear:
                    dialog._clear_results()
                    spy_clear.assert_not_called()

                long_snippet = (
                    "prefix [unclosed [b]alpha[/b] " + ("word " * 50) + "trailing alpha end"
                )
                results = [(0, long_snippet), (4, "second alpha hit")]
                dialog.show_results(results)
                await pilot.pause()

                items = list(dialog.query(SearchResult))
                assert len(items) == 2
                # Direct render(): no nested Label widgets and single-line height
                assert len(list(items[0].query(Label))) == 0
                assert items[0].region.height == 1
                assert items[1].region.height == 1

                rendered = items[0].render()
                assert isinstance(rendered, Text)
                assert rendered.plain.startswith("p.1  prefix [unclosed [b]alpha[/b] ")
                assert any(span.style == "reverse bold" for span in rendered.spans)

                # Selecting item dismisses SearchSelection cleanly
                lv.focus()
                lv.index = 1
                lv.action_select_cursor()
                await pilot.pause()
                assert len(dismissed) == 1
                assert isinstance(dismissed[0], SearchSelection)
                assert dismissed[0].page == 4
                assert dismissed[0].query == "alpha"
                assert dismissed[0].results == results

        asyncio.run(_run())


class TestModalsBaseContracts:
    def test_modals_preserve_ids_escape_and_confirm_delete_contract(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aura.config import AIConfig

        weird_cfg = tmp_path / "dir [unclosed" / "aura.toml"
        monkeypatch.setattr("aura.widgets.modals.get_config_file", lambda: weird_cfg)

        async def _run() -> None:
            app = _DialogHostApp()
            async with app.run_test(size=(100, 32)) as pilot:
                # ConfirmDeleteScreen: Escape dismisses False (not None) and uses $error border
                delete_results: list[bool] = []
                del_screen = ConfirmDeleteScreen("Session [1]")
                app.push_screen(del_screen, callback=delete_results.append)
                await pilot.pause()
                del_border = del_screen.query_one("#delete-container").styles.border
                await pilot.press("escape")
                await pilot.pause()
                assert delete_results == [False]

                # ConfirmDeleteScreen: Y dismisses True
                app.push_screen(ConfirmDeleteScreen("Session 2"), callback=delete_results.append)
                await pilot.pause()
                await pilot.press("y")
                await pilot.pause()
                assert delete_results == [False, True]

                # RenameSessionScreen uses primary border (distinct from ConfirmDeleteScreen)
                rename_results: list[str | None] = []
                rename_screen = RenameSessionScreen("Old Title")
                app.push_screen(rename_screen, callback=rename_results.append)
                await pilot.pause()
                assert rename_screen.query_one("#rename-container").styles.border != del_border
                assert rename_screen.query_one("#rename-input", Input).value == "Old Title"
                await pilot.press("escape")
                await pilot.pause()
                assert rename_results == [None]

                # GoToPageScreen, BookmarksScreen, EditBookmarkScreen, ExportNotesScreen, ModelConfigScreen
                for screen, required_ids in (
                    (GoToPageScreen(10), ("#goto-container", "#goto-input")),
                    (BookmarksScreen([]), ("#bookmarks-container", "#bookmarks-title")),
                    (
                        EditBookmarkScreen("T"),
                        (
                            "#bookmark-edit-container",
                            "#bookmark-title-input",
                            "#bookmark-note-input",
                            "#bookmark-excerpt-input",
                            "#bookmark-save",
                            "#bookmark-cancel",
                        ),
                    ),
                    (
                        ExportNotesScreen("/tmp/out.md", 1, 1, 2),
                        (
                            "#export-container",
                            "#export-path",
                            "#export-bookmarks",
                            "#export-pinned-only",
                            "#export-confirm",
                            "#export-cancel",
                        ),
                    ),
                    (
                        ModelConfigScreen(AIConfig(), is_first_run=True),
                        (
                            "#model-cfg-container",
                            "#cfg-title",
                            "#cfg-hint",
                            "#cfg-provider",
                            "#cfg-model",
                            "#cfg-api-key",
                            "#cfg-api-base",
                            "#cfg-save",
                            "#cfg-apply",
                            "#cfg-cancel",
                        ),
                    ),
                ):
                    results: list[object] = []
                    app.push_screen(screen, callback=results.append)
                    await pilot.pause()
                    for selector in required_ids:
                        assert screen.query_one(selector) is not None
                    if isinstance(screen, ModelConfigScreen):
                        assert isinstance(screen.query_one("#cfg-apply", Button), Button)
                    await pilot.press("escape")
                    await pilot.pause()
                    assert results == [None]

        asyncio.run(_run())
