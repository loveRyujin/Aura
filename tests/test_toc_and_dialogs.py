"""Tests for TOCPanel, FileDialog, SearchDialog, and aura.__main__ CLI."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Checkbox, Input, Label, ListView, Tree

from aura.__main__ import _clear_cache_dir, main
from aura.pdf_engine import TOCEntry
from aura.recent_files import RecentFile
from aura.widgets.file_dialog import FileDialog, RecentFileItem, _escape_markup
from aura.widgets.search_dialog import SearchDialog, SearchResult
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
                assert root_children[0].label.plain == "[/] Closing Slash"
                assert len(root_children[0].children) == 1
                assert isinstance(root_children[0].children[0].label, Text)
                assert root_children[0].children[0].label.plain == "[/b] Bold Closer [red]Title"
                assert isinstance(root_children[1].label, Text)
                assert root_children[1].label.plain == "[unclosed bracket [1"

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
                    "Zero Level",
                    "Negative Level",
                    "Normal Sibling",
                    "Back To Root",
                ]
                assert [node.label.plain for node in top[2].children] == ["Nested Child"]
                assert [node.label.plain for node in top[3].children] == ["Deep Under Zero"]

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
