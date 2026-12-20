"""Tests for P1 CLI flags (--page/-p, --resume/-r, --doctor, fail-fast validation) and aura.doctor."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from textual.widgets import DataTable, Input, Static

from aura.__main__ import main
from aura.app import AuraApp
from aura.config import AIConfig, AppConfig, EmbeddingConfig, UIConfig
from aura.doctor import collect_doctor_report, format_doctor_report, mask_api_key, run_doctor
from aura.widgets.help_screen import HELP_CATEGORIES, HelpScreen, format_binding_spec
from aura.widgets.pdf_viewer import PDFViewer


def _make_pdf(path: Path, pages: int = 5) -> Path:
    doc = pymupdf.open()
    for idx in range(pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Sample page {idx + 1}")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def isolated_aura_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setattr("aura.storage._DEFAULT_DB_PATH", tmp_path / "aura.db")
    monkeypatch.setattr("aura.storage._LEGACY_DIR", tmp_path / "legacy")
    monkeypatch.setattr("aura.bookmarks._DEFAULT_PATH", tmp_path / "bookmarks.json")
    monkeypatch.setattr("aura.recent_files._DEFAULT_PATH", tmp_path / "recent.json")
    monkeypatch.setattr("aura.session._DEFAULT_DIR", tmp_path / "sessions")
    monkeypatch.setattr("aura.rag._INDEX_DIR", tmp_path / "indexes")
    monkeypatch.setattr("aura.config.USER_CONFIG_PATH", tmp_path / "aura.toml")
    monkeypatch.setattr("aura.config.DEFAULT_CONFIG_PATHS", [tmp_path / "aura.toml"])
    return tmp_path


class TestCLIEnhancements:
    """Tests for fail-fast CLI validation, ~ expansion, --page/-p, --resume/-r, and --doctor."""

    def test_expanduser_and_fail_fast_validation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))

        # 1. Non-existent ~ file exits 2 with clean stderr before launching Textual
        with pytest.raises(SystemExit) as exc:
            main(["~/missing_book.pdf"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "Error: file not found:" in err
        assert str(fake_home / "missing_book.pdf") in err

        # 2. Directory exits 2
        subdir = fake_home / "docs"
        subdir.mkdir()
        with pytest.raises(SystemExit) as exc:
            main(["~/docs"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "Error: file not found:" in err
        assert "not a regular file" in err

        # 3. Unsupported document extension exits 2 with supported list
        bad_txt = fake_home / "notes.txt"
        bad_txt.write_text("hello", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(["~/notes.txt"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "unsupported document format '.txt'" in err
        assert ".pdf" in err
        assert ".epub" in err
        assert ".cbz" in err

        # 4. Invalid --page < 1 exits 2
        good_pdf = _make_pdf(fake_home / "book.pdf", pages=3)
        with pytest.raises(SystemExit) as exc:
            main([str(good_pdf), "--page", "0"])
        assert exc.value.code == 2
        assert "--page must be >= 1" in capsys.readouterr().err

        # 5. Valid ~ path + -p 3 expands ~ and passes initial_page=2 (0-based)
        mock_app = MagicMock()
        monkeypatch.setattr("aura.app.AuraApp", mock_app)
        main(["~/book.pdf", "-p", "3"])
        mock_app.assert_called_once_with(
            file_path=good_pdf,
            config=None,
            initial_page=2,
        )
        mock_app.return_value.run.assert_called_once_with()

    def test_resume_flag_wiring_and_runtime_reopen_or_empty_fallback(
        self,
        isolated_aura_env: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_app = MagicMock()
        monkeypatch.setattr("aura.app.AuraApp", mock_app)
        main(["--resume"])
        mock_app.assert_called_once_with(
            file_path=None,
            config=None,
            resume_recent=True,
        )

        # Runtime test 1: no recent files -> stays on welcome screen & shows warning toast
        async def _run_empty_resume() -> None:
            toasts: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _capture(self: AuraApp, message: str, *a, **kw) -> None:
                toasts.append((str(message), str(kw.get("severity", "information"))))
                orig_notify(self, message, *a, **kw)

            with patch.object(AuraApp, "notify", _capture):
                app = AuraApp(
                    config=AppConfig(ai=AIConfig(provider="ollama")),
                    resume_recent=True,
                )
                async with app.run_test() as pilot:
                    await pilot.pause()
                    assert app.query_one(PDFViewer).engine is None
                    assert any("No recent documents" in msg for msg, _ in toasts)

        asyncio.run(_run_empty_resume())

        # Runtime test 2: records recent book at page 4, deletes newer stale entry, resumes valid book
        pdf_valid = _make_pdf(isolated_aura_env / "resumable.pdf", pages=6)
        pdf_deleted = _make_pdf(isolated_aura_env / "deleted.pdf", pages=2)

        async def _run_valid_resume() -> None:
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=2),
            ):
                seed_app = AuraApp(
                    file_path=pdf_valid,
                    config=AppConfig(ai=AIConfig(provider="ollama")),
                    initial_page=3,
                )
                async with seed_app.run_test() as pilot:
                    if seed_app._open_worker:
                        await seed_app._open_worker.wait()
                    await pilot.pause()
                    assert seed_app.query_one(PDFViewer).current_page == 3
                    seed_app._recent_files.record_open(str(pdf_deleted), current_page=1)

                pdf_deleted.unlink()

                resumed_app = AuraApp(
                    config=AppConfig(ai=AIConfig(provider="ollama")),
                    resume_recent=True,
                )
                async with resumed_app.run_test() as pilot:
                    if resumed_app._open_worker:
                        await resumed_app._open_worker.wait()
                    await pilot.pause()
                    viewer = resumed_app.query_one(PDFViewer)
                    assert viewer.engine is not None
                    assert viewer.engine.path == pdf_valid.resolve()
                    assert viewer.current_page == 3

        asyncio.run(_run_valid_resume())

    def test_cli_doctor_flag_prints_report_and_masks_secrets(
        self,
        isolated_aura_env: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        secret_key = "sk-super-secret-value-9876"
        cfg_file = isolated_aura_env / "doctor_test.toml"
        cfg_file.write_text(
            f'[ai]\nprovider = "openai"\nmodel = "gpt-4o-mini"\napi_key = "{secret_key}"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("AURA_RENDERER", "sixel")

        main(["--config", str(cfg_file), "--doctor"])
        out = capsys.readouterr().out

        assert "Aura Doctor" in out
        assert "[System]" in out
        assert "[XDG & Storage Paths]" in out
        assert "[Terminal & Graphics]" in out
        assert "Sixel" in out
        assert "Kitty TGP" in out
        assert "Halfcell" in out
        assert "[SQLite & Retrieval Backends]" in out
        assert "SQLite FTS5:" in out
        assert "sqlite-vec:" in out
        assert "[Document & Raster Backends]" in out
        assert "PyMuPDF:" in out
        assert "Poppler:" in out
        assert "[AI & Embedding Readiness (offline check)]" in out
        assert "READY" in out
        # Full secret key must NEVER appear in diagnostic output!
        assert secret_key not in out
        assert "sk-...9876" in out


class TestDoctorAndHelpUnits:
    """Direct unit tests for aura.doctor and aura.widgets.help_screen helpers."""

    def test_mask_api_key_never_leaks_any_length(self) -> None:
        assert mask_api_key("") == "(not set)"
        assert mask_api_key("   ") == "(not set)"
        for raw in ("a", "ab", "abc", "sk-1", "sk-test", "sk-12345", "sk-proj-abcdef123456"):
            masked = mask_api_key(raw)
            assert raw not in masked
            assert masked != "(not set)"

    def test_run_doctor_returns_zero_and_reports_unconfigured_state(
        self,
        isolated_aura_env: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        cfg = AppConfig(
            ai=AIConfig(provider="openai", api_key=""),
            embedding=EmbeddingConfig(provider="openai", api_key=""),
            ui=UIConfig(image_recolor="dark"),
        )
        report = collect_doctor_report(config=cfg)
        assert report["ai"]["ready"] is False
        assert report["embedding"]["ready"] is False
        assert report["sqlite"]["fts5_ok"] is True
        assert report["pdf"]["pymupdf_ok"] is True

        buf = io.StringIO()
        rc = run_doctor(config=cfg, stream=buf)
        assert rc == 0
        formatted = format_doctor_report(report)
        assert "NOT CONFIGURED" in formatted
        assert "Aura Doctor" in buf.getvalue()

    def test_doctor_probes_live_pty_under_generic_term_and_tmux(
        self,
        tmp_path: Path,
    ) -> None:
        import json
        import os
        import select
        import subprocess
        import sys
        import threading

        if sys.platform == "win32":
            pytest.skip("POSIX pty test")
        import pty

        stripped_keys = {
            "AURA_RENDERER",
            "TERM_PROGRAM",
            "KITTY_WINDOW_ID",
            "GHOSTTY_RESOURCES_DIR",
            "WEZTERM_EXECUTABLE",
            "WEZTERM_PANE",
            "ITERM_SESSION_ID",
            "WT_SESSION",
            "KONSOLE_VERSION",
            "KONSOLE_DBUS_SESSION",
            "ALACRITTY_WINDOW_ID",
            "VSCODE_PID",
            "TMUX",
            "STY",
            "TEXTUAL_CELL_WIDTH",
            "TEXTUAL_CELL_HEIGHT",
        }
        script = (
            "import json, sys\n"
            "from aura.config import AppConfig\n"
            "from aura.doctor import collect_doctor_report\n"
            "rep = collect_doctor_report(config=AppConfig())\n"
            "print('DOC:' + json.dumps(rep['terminal']), file=sys.stderr)\n"
        )

        def _probe_doctor(extra_env: dict[str, str], reply: bytes) -> dict[str, object]:
            master, slave = pty.openpty()
            buf = bytearray()
            stop = threading.Event()

            def _responder() -> None:
                replied = False
                while not stop.is_set():
                    ready, _, _ = select.select([master], [], [], 0.01)
                    if not ready:
                        continue
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if not replied and b"\x1b[c" in buf:
                        replied = True
                        os.write(master, reply)

            t = threading.Thread(target=_responder, daemon=True)
            t.start()

            env = {k: v for k, v in os.environ.items() if k not in stripped_keys}
            env["HOME"] = str(tmp_path)
            env["XDG_CONFIG_HOME"] = str(tmp_path / "cfg")
            env["XDG_DATA_HOME"] = str(tmp_path / "data")
            env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
            env["TERM"] = "xterm-256color"
            env["TERM_PROGRAM"] = ""
            env.update(extra_env)

            try:
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    stdin=slave,
                    stdout=slave,
                    stderr=subprocess.PIPE,
                    env=env,
                    text=True,
                    timeout=5.0,
                )
            finally:
                stop.set()
                os.close(slave)
                t.join(timeout=1.0)
                os.close(master)

            assert proc.returncode == 0, proc.stderr
            line = next(ln for ln in proc.stderr.splitlines() if ln.startswith("DOC:"))
            return json.loads(line[len("DOC:") :])

        tgp_term = _probe_doctor(
            {"TMUX": "/tmp/tmux-1000/default,99,0"},
            b"\x1b_Gi=1;OK\x1b\\\x1b[6;22;11t\x1b[?62c",
        )
        assert tgp_term["kitty_tgp"] is True
        assert tgp_term["sixel"] is False
        assert tgp_term["effective_protocol"] == "Kitty TGP (auto-detected)"
        assert tgp_term["cell_size"] == "11x22 px"

        sixel_term = _probe_doctor({}, b"\x1b[6;18;9t\x1b[?62;4c")
        assert sixel_term["sixel"] is True
        assert sixel_term["kitty_tgp"] is False
        assert sixel_term["effective_protocol"] == "Sixel (auto-detected)"
        assert sixel_term["cell_size"] == "9x18 px"

    def test_help_screen_key_formatter_and_override_rendering(self) -> None:
        assert format_binding_spec("right,l,space") == "→ / l / Space"
        assert format_binding_spec("ctrl+p") == "Ctrl+P"
        assert format_binding_spec("question_mark") == "?"
        assert format_binding_spec("H,shift+left") == "H / Shift+←"

        screen = HelpScreen({"next_page": "space", "show_help": "f1"})
        _markup, plain = screen._build_help_markup("")
        assert "Space" in plain
        assert "f1" in plain
        assert "AI Assistant & Slash Commands" in plain
        assert "/vision" in plain

        _m_filtered, plain_filtered = screen._build_help_markup("nonexistent_binding_xyz")
        assert "No keybindings matching 'nonexistent_binding_xyz'." in plain_filtered


class TestHelpScreenTable:
    """Tests for the DataTable-based `?` HelpScreen layout, navigation, filtering, and sizing."""

    def test_help_screen_datatable_columns_zebra_overrides_and_navigation(
        self,
        isolated_aura_env: Path,
    ) -> None:
        total_entries = sum(len(entries) for _, entries in HELP_CATEGORIES)
        cfg = AppConfig(
            ai=AIConfig(provider="ollama"),
            ui=UIConfig(keybindings={"next_page": "space", "show_help": "f1"}),
        )

        async def _run() -> None:
            app = AuraApp(config=cfg)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                app.action_show_help()
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                help_screen = app.screen

                table = help_screen.query_one("#help-table", DataTable)
                empty = help_screen.query_one("#help-empty", Static)
                assert table.display is True
                assert empty.display is False
                assert table.zebra_stripes is True
                assert table.cursor_type == "row"
                assert table.show_header is True
                assert help_screen.focused is table

                headers = [col.label.plain for col in table.ordered_columns]
                assert headers == ["Category", "Key / Command", "Action"]
                assert table.row_count == total_entries

                categories_seen = {str(table.get_row_at(i)[0]) for i in range(table.row_count)}
                assert categories_seen == {
                    "Navigation",
                    "View & Zoom",
                    "Search",
                    "Bookmarks",
                    "AI & Commands",
                }

                # Custom keybinding override row shows `*` badge and `(custom)` marker
                rows_plain = [
                    tuple(str(cell) for cell in table.get_row_at(i))
                    for i in range(table.row_count)
                ]
                assert any(
                    cat == "Navigation"
                    and key == "Space *"
                    and act.endswith("(custom)")
                    for cat, key, act in rows_plain
                )
                assert "Space *" in help_screen.rendered_text
                assert "(custom)" in help_screen.rendered_text
                assert "Document & Navigation" in help_screen.rendered_text

                # Keyboard row navigation: j / down / k / up / Ctrl+D / Ctrl+U / PgDn / PgUp / G / g / End / Home
                assert table.cursor_row == 0
                await pilot.press("j")
                await pilot.pause()
                assert table.cursor_row == 1
                await pilot.press("down")
                await pilot.pause()
                assert table.cursor_row == 2
                await pilot.press("k")
                await pilot.pause()
                assert table.cursor_row == 1
                await pilot.press("up")
                await pilot.pause()
                assert table.cursor_row == 0

                await pilot.press("ctrl+d")
                await pilot.pause()
                half_row = table.cursor_row
                assert half_row >= 3

                await pilot.press("ctrl+u")
                await pilot.pause()
                assert table.cursor_row == 0

                await pilot.press("space")
                await pilot.pause()
                assert table.cursor_row > 0
                await pilot.press("pageup")
                await pilot.pause()
                assert table.cursor_row == 0

                await pilot.press("G")
                await pilot.pause()
                assert table.cursor_row == total_entries - 1

                await pilot.press("g")
                await pilot.pause()
                assert table.cursor_row == 0

                await pilot.press("end")
                await pilot.pause()
                assert table.cursor_row == total_entries - 1

                await pilot.press("home")
                await pilot.pause()
                assert table.cursor_row == 0

                # Closing via q
                await pilot.press("q")
                await pilot.pause()
                assert not isinstance(app.screen, HelpScreen)

        asyncio.run(_run())

    def test_help_screen_live_filter_empty_state_and_input_focus_flow(
        self,
        isolated_aura_env: Path,
    ) -> None:
        total_entries = sum(len(entries) for _, entries in HELP_CATEGORIES)
        cfg = AppConfig(
            ai=AIConfig(provider="ollama"),
            ui=UIConfig(keybindings={"next_page": "space"}),
        )

        async def _run() -> None:
            app = AuraApp(config=cfg)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                await pilot.press("question_mark")
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                help_screen = app.screen
                table = help_screen.query_one("#help-table", DataTable)
                empty = help_screen.query_one("#help-empty", Static)
                filter_input = help_screen.query_one("#help-filter", Input)

                # `/` focuses `#help-filter`; typing `q` or `?` filters instead of closing
                await pilot.press("slash")
                await pilot.pause()
                assert help_screen.focused is filter_input

                await pilot.press("q")
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                assert filter_input.value == "q"
                assert 0 < table.row_count < total_entries

                await pilot.press("backspace", "question_mark")
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                assert filter_input.value == "?"
                assert table.row_count >= 1

                # Full category keywords still match 100% despite concise Category labels
                for query, expected_cat in (
                    ("Document & Navigation", "Navigation"),
                    ("Spread", "View & Zoom"),
                    ("Recolor", "View & Zoom"),
                    ("Yank", "Bookmarks"),
                    ("Slash", "AI & Commands"),
                ):
                    filter_input.value = query
                    await pilot.pause()
                    assert table.display is True
                    assert empty.display is False
                    assert table.row_count >= 1
                    cats = {str(table.get_row_at(i)[0]) for i in range(table.row_count)}
                    assert expected_cat in cats

                # Filtering by `custom` isolates customized bindings
                filter_input.value = "custom"
                await pilot.pause()
                assert table.row_count == 1
                assert str(table.get_row_at(0)[1]) == "Space *"

                # Zero-match query (with unclosed bracket) shows `#help-empty` safely
                filter_input.value = "no_such_key_[unclosed"
                await pilot.pause()
                assert table.display is False
                assert table.row_count == 0
                assert empty.display is True
                assert (
                    help_screen.rendered_text
                    == "No keybindings matching 'no_such_key_[unclosed'."
                )

                # Clearing filter restores full table
                filter_input.value = ""
                await pilot.pause()
                assert table.display is True
                assert empty.display is False
                assert table.row_count == total_entries

                # `Down` and `Enter` in `#help-filter` return focus to `#help-table`
                await pilot.press("down")
                await pilot.pause()
                assert help_screen.focused is table

                await pilot.press("slash")
                await pilot.pause()
                assert help_screen.focused is filter_input
                await pilot.press("enter")
                await pilot.pause()
                assert help_screen.focused is table

                await pilot.press("question_mark")
                await pilot.pause()
                assert not isinstance(app.screen, HelpScreen)

        asyncio.run(_run())

    def test_help_screen_responsive_layout_at_80x24_and_120x36(
        self,
        isolated_aura_env: Path,
    ) -> None:
        cfg = AppConfig(ai=AIConfig(provider="ollama"))

        async def _run() -> None:
            app = AuraApp(config=cfg)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                await pilot.press("question_mark")
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                table = app.screen.query_one("#help-table", DataTable)

                # 80x24: sticky header visible, zero horizontal overflow, long actions wrap cleanly
                header_line = table.render_line(0).text
                assert "Category" in header_line
                assert "Key / Command" in header_line
                assert "Action" in header_line
                assert table.show_horizontal_scrollbar is False
                assert table.max_scroll_x == 0
                assert table.virtual_size.width == table.scrollable_content_region.width
                act_width_80 = table.ordered_columns[2].width
                assert max(row.height for row in table.rows.values()) >= 2

                # Resize dynamically to 120x36: Action column expands to fill width, single-line rows
                await pilot.resize_terminal(120, 36)
                await pilot.pause()
                act_width_120 = table.ordered_columns[2].width
                assert act_width_120 > act_width_80
                assert table.show_horizontal_scrollbar is False
                assert table.max_scroll_x == 0
                assert table.virtual_size.width == table.scrollable_content_region.width
                assert all(row.height == 1 for row in table.rows.values())

        asyncio.run(_run())
