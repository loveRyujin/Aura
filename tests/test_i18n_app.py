"""Tests for i18n integration across config, CLI, doctor, HelpScreen, CommandPalette, and AuraApp."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from textual.widgets import DataTable, Footer, Input, Label, Static

from aura.__main__ import main
from aura.app import AuraApp
from aura.command_palette import AuraCommandProvider
from aura.config import AIConfig, AppConfig, UIConfig
from aura.doctor import collect_doctor_report, format_doctor_report, run_doctor
from aura.i18n import get_language, set_language
from aura.widgets.ai_sidebar import AISidebar
from aura.widgets.help_screen import HELP_CATEGORIES, HelpScreen
from aura.widgets.pdf_viewer import PDFViewer
from aura.widgets.toc_panel import TOCPanel


@pytest.fixture(autouse=True)
def _reset_ui_language() -> object:
    """Always reset global UI language to 'en' before and after each test."""
    set_language("en")
    try:
        yield
    finally:
        set_language("en")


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


def _make_sample_pdf(path: Path, pages: int = 3) -> Path:
    doc = pymupdf.open()
    for idx in range(pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Section {idx + 1}\nSample content on page {idx + 1}.")
    doc.set_toc([[1, "Introduction", 1], [1, "Architecture", 2]])
    doc.save(str(path))
    doc.close()
    return path


def _footer_rendered_text(app: AuraApp) -> str:
    footer = app.query_one(Footer)
    return " ".join(str(child.render()) for child in footer.children)


class TestConfigLanguagePersistence:
    """Tests for UIConfig.language normalization and TOML serialization."""

    def test_default_language_is_en_and_normalizes_aliases(self, tmp_path: Path) -> None:
        assert UIConfig().language == "en"
        assert UIConfig(language="zh-CN").language == "zh"
        assert UIConfig(language="简体中文").language == "zh"
        assert UIConfig(language="en_US.UTF-8").language == "en"
        assert UIConfig(language="unsupported-locale").language == "en"

        repo_example = Path(__file__).resolve().parent.parent / "config.example.toml"
        example_cfg = AppConfig.load(repo_example)
        assert example_cfg.load_error is None
        assert example_cfg.ui.language == "en"

        bad_toml = tmp_path / "bad_lang.toml"
        bad_toml.write_text('[ui]\nlanguage = "fr"\n', encoding="utf-8")
        assert AppConfig.load(bad_toml).ui.language == "en"

        non_str_toml = tmp_path / "int_lang.toml"
        non_str_toml.write_text("[ui]\nlanguage = 123\n", encoding="utf-8")
        assert AppConfig.load(non_str_toml).ui.language == "en"

    def test_language_save_and_load_round_trip(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "aura.toml"
        cfg = AppConfig(ui=UIConfig(theme="nord", language="zh-Hans"))
        assert cfg.ui.language == "zh"
        cfg.save(cfg_path)

        raw_toml = cfg_path.read_text(encoding="utf-8")
        assert 'language = "zh"' in raw_toml

        reloaded = AppConfig.load(cfg_path)
        assert reloaded.load_error is None
        assert reloaded.ui.language == "zh"
        assert reloaded.ui.theme == "nord"


class TestCLILangAndDoctor:
    """Tests for `--lang` CLI flag validation, precedence, and `--doctor` output."""

    def test_cli_invalid_lang_exits_2_with_stderr(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["--lang", "klingon"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "klingon" in err
        assert "en, zh" in err

    def test_cli_valid_lang_applies_to_config_and_global_i18n(
        self,
        isolated_aura_env: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg_file = isolated_aura_env / "custom.toml"
        cfg_file.write_text('[ai]\nprovider = "ollama"\n\n[ui]\nlanguage = "en"\n', encoding="utf-8")

        mock_app = MagicMock()
        monkeypatch.setattr("aura.app.AuraApp", mock_app)

        main(["--config", str(cfg_file), "--lang", "zh-CN"])

        assert get_language() == "zh"
        mock_app.assert_called_once()
        passed_cfg = mock_app.call_args.kwargs["config"]
        assert isinstance(passed_cfg, AppConfig)
        assert passed_cfg.ui.language == "zh"
        mock_app.return_value.run.assert_called_once_with()

    def test_cli_lang_without_config_file_passes_zh_config(
        self,
        isolated_aura_env: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_app = MagicMock()
        monkeypatch.setattr("aura.app.AuraApp", mock_app)

        main(["--lang", "zh"])

        assert get_language() == "zh"
        passed_cfg = mock_app.call_args.kwargs["config"]
        assert isinstance(passed_cfg, AppConfig)
        assert passed_cfg.ui.language == "zh"

    def test_doctor_reports_active_ui_language(
        self,
        isolated_aura_env: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        main(["--lang", "zh", "--doctor"])
        out = capsys.readouterr().out
        assert "UI language:    zh (简体中文)" in out

        en_report = collect_doctor_report(config=AppConfig(ui=UIConfig(language="en")))
        assert en_report["ui"]["language"] == "en"
        assert "UI language:    en (English)" in format_doctor_report(en_report)

        buf = io.StringIO()
        assert run_doctor(config=AppConfig(ui=UIConfig(language="zh")), stream=buf) == 0
        assert "UI language:    zh (简体中文)" in buf.getvalue()


class TestAuraAppLiveLanguageSwitch:
    """Tests for `F2` live Footer/panel refresh, `/lang` handler, and persistence."""

    def test_f2_toggle_language_updates_footer_calls_widget_refresh_and_persists(
        self,
        isolated_aura_env: Path,
    ) -> None:
        cfg_path = isolated_aura_env / "aura.toml"
        AppConfig(ai=AIConfig(provider="ollama"), ui=UIConfig(language="en")).save(cfg_path)
        loaded_cfg = AppConfig.load(cfg_path)

        expected_zh_footer_labels = (
            "退出",
            "打开",
            "目录",
            "AI 助手",
            "视图",
            "双页",
            "滚动",
            "搜索",
            "跳页",
            "书签",
            "批注",
            "书签栏",
            "导出",
            "帮助",
            "下页",
            "上页",
        )
        expected_en_footer_labels = (
            "Quit",
            "Open",
            "TOC",
            "AI",
            "View",
            "Spread",
            "Scroll",
            "Search",
            "Go to",
            "Bookmark",
            "Edit Note",
            "Bookmarks",
            "Export",
            "Help",
            "Next",
            "Prev",
        )

        async def _run() -> None:
            notifications: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _capture(self: AuraApp, message: str, *a: object, **kw: object) -> None:
                notifications.append((str(message), str(kw.get("severity", "information"))))
                orig_notify(self, message, *a, **kw)  # type: ignore[arg-type]

            with patch.object(AuraApp, "notify", _capture):
                app = AuraApp(config=loaded_cfg)
                async with app.run_test(size=(180, 36)) as pilot:
                    await pilot.pause()
                    assert get_language() == "en"
                    assert app.title == "Aura PDF Reader"
                    en_footer = _footer_rendered_text(app)
                    for lbl in expected_en_footer_labels:
                        assert lbl in en_footer

                    # Attach spy refresh_language hooks on mounted panels
                    viewer = app.query_one(PDFViewer)
                    toc = app.query_one(TOCPanel)
                    sidebar = app.query_one(AISidebar)
                    refreshed: list[str] = []
                    orig_v = getattr(viewer, "refresh_language", None)
                    orig_t = getattr(toc, "refresh_language", None)
                    orig_s = getattr(sidebar, "refresh_language", None)

                    def _wrap(name: str, fn: object) -> object:
                        def _inner() -> None:
                            refreshed.append(name)
                            if callable(fn):
                                fn()

                        return _inner

                    with (
                        patch.object(
                            viewer,
                            "refresh_language",
                            _wrap("viewer", orig_v),
                            create=True,
                        ),
                        patch.object(
                            toc,
                            "refresh_language",
                            _wrap("toc", orig_t),
                            create=True,
                        ),
                        patch.object(
                            sidebar,
                            "refresh_language",
                            _wrap("sidebar", orig_s),
                            create=True,
                        ),
                    ):
                        # Press F2 -> live switch to Simplified Chinese
                        notifications.clear()
                        await pilot.press("f2")
                        await pilot.pause()

                        assert get_language() == "zh"
                        assert app.config.ui.language == "zh"
                        assert app.title == "Aura 文档阅读器"
                        assert refreshed == ["viewer", "toc", "sidebar"]

                        zh_footer = _footer_rendered_text(app)
                        for lbl in expected_zh_footer_labels:
                            assert lbl in zh_footer

                        assert AppConfig.load(cfg_path).ui.language == "zh"
                        assert any("简体中文" in msg for msg, _ in notifications)

                        # Localized user-facing notifications in Chinese mode
                        notifications.clear()
                        app.action_search()
                        assert any("当前未加载文档" in msg for msg, _ in notifications)

                        # Press F2 again -> live switch back to English
                        notifications.clear()
                        await pilot.press("f2")
                        await pilot.pause()

                        assert get_language() == "en"
                        assert app.config.ui.language == "en"
                        assert app.title == "Aura PDF Reader"
                        restored_footer = _footer_rendered_text(app)
                        for lbl in expected_en_footer_labels:
                            assert lbl in restored_footer
                        assert AppConfig.load(cfg_path).ui.language == "en"
                        assert any("Switched language to English." in msg for msg, _ in notifications)

                        # Exact English toast restored in English mode
                        notifications.clear()
                        app.action_search()
                        assert any(msg == "No document loaded." for msg, _ in notifications)

        asyncio.run(_run())

    def test_startup_in_zh_and_slash_lang_handler_variants(
        self,
        isolated_aura_env: Path,
    ) -> None:
        cfg = AppConfig(ai=AIConfig(provider="ollama"), ui=UIConfig(language="zh"))

        async def _run() -> None:
            notifications: list[tuple[str, str]] = []
            orig_notify = AuraApp.notify

            def _capture(self: AuraApp, message: str, *a: object, **kw: object) -> None:
                notifications.append((str(message), str(kw.get("severity", "information"))))
                orig_notify(self, message, *a, **kw)  # type: ignore[arg-type]

            with patch.object(AuraApp, "notify", _capture):
                app = AuraApp(config=cfg)
                async with app.run_test(size=(180, 36)) as pilot:
                    await pilot.pause()
                    assert get_language() == "zh"
                    assert app.title == "Aura 文档阅读器"
                    assert "退出" in _footer_rendered_text(app)

                    # 1. `/lang list` -> lists available languages without changing language
                    notifications.clear()
                    app.on_aisidebar_language_switch_requested(
                        SimpleNamespace(language_arg="list")
                    )
                    assert get_language() == "zh"
                    assert any(
                        "en (English), zh (简体中文)" in msg and sev == "information"
                        for msg, sev in notifications
                    )

                    # 2. `/lang invalid` -> localized warning suggesting `/lang zh` or `/lang en`
                    notifications.clear()
                    app.on_aisidebar_language_switch_requested(
                        SimpleNamespace(language_arg="esperanto")
                    )
                    assert get_language() == "zh"
                    assert any(
                        "esperanto" in msg
                        and "/lang zh" in msg
                        and "/lang en" in msg
                        and sev == "warning"
                        for msg, sev in notifications
                    )

                    # 3. `/lang en` -> switches to English
                    notifications.clear()
                    app.on_aisidebar_language_switch_requested(
                        SimpleNamespace(language_arg="en")
                    )
                    await pilot.pause()
                    assert get_language() == "en"
                    assert "Quit" in _footer_rendered_text(app)

                    # 4. `/lang` (empty arg) -> toggles back to Chinese
                    notifications.clear()
                    app.on_aisidebar_language_switch_requested(
                        SimpleNamespace(language_arg="  ")
                    )
                    await pilot.pause()
                    assert get_language() == "zh"
                    assert "退出" in _footer_rendered_text(app)

                    # 5. Save failure surfaces warning toast without crashing
                    cfg_file = isolated_aura_env / "ro.toml"
                    app.config._source_path = cfg_file
                    notifications.clear()
                    with patch.object(
                        AppConfig,
                        "save",
                        side_effect=OSError("read-only filesystem"),
                    ):
                        app.set_ui_language("en", persist=True, notify_user=True)
                    assert get_language() == "en"
                    assert any(
                        "read-only filesystem" in msg and sev == "warning"
                        for msg, sev in notifications
                    )

        asyncio.run(_run())


class TestBilingualHelpScreenAndPalette:
    """Tests for Chinese HelpScreen DataTable, bilingual `/` filter, and Chinese CommandPalette."""

    def test_chinese_help_screen_datatable_and_bilingual_filter(
        self,
        isolated_aura_env: Path,
    ) -> None:
        total_entries = sum(len(entries) for _, entries in HELP_CATEGORIES)
        cfg = AppConfig(
            ai=AIConfig(provider="ollama"),
            ui=UIConfig(language="zh", keybindings={"next_page": "space"}),
        )

        async def _run() -> None:
            app = AuraApp(config=cfg)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                app.action_show_help()
                await pilot.pause()
                assert isinstance(app.screen, HelpScreen)
                help_screen = app.screen

                title_lbl = help_screen.query_one("#help-title", Label)
                filter_input = help_screen.query_one("#help-filter", Input)
                footer_lbl = help_screen.query_one("#help-footer-hint", Label)
                table = help_screen.query_one("#help-table", DataTable)
                empty = help_screen.query_one("#help-empty", Static)

                assert "Aura 快捷键与命令速查" in str(title_lbl.content)
                assert "筛选" in filter_input.placeholder
                assert "关闭" in str(footer_lbl.content)

                headers = [col.label.plain for col in table.ordered_columns]
                assert headers == ["分类", "快捷键 / 命令", "功能说明"]
                assert table.row_count == total_entries

                categories_seen = {str(table.get_row_at(i)[0]) for i in range(table.row_count)}
                assert categories_seen == {
                    "页面导航",
                    "视图缩放",
                    "搜索历史",
                    "书签批注",
                    "AI 与命令",
                }

                rows_plain = [
                    tuple(str(cell) for cell in table.get_row_at(i))
                    for i in range(table.row_count)
                ]
                # Custom badge localized to (自定义), plus F2 and /lang [zh|en] rows present
                assert any(
                    key == "Space *" and act.endswith("(自定义)")
                    for _cat, key, act in rows_plain
                )
                assert any(key == "F2" and "语言" in act for _cat, key, act in rows_plain)
                assert any(
                    key == "/lang [zh|en]" and "语言" in act
                    for _cat, key, act in rows_plain
                )

                # Bilingual `/` filter works for both English & Chinese queries (with or without leading `/`)
                for q in ("zoom", "/zoom", "缩放", "/缩放"):
                    filter_input.value = q
                    await pilot.pause()
                    assert table.display is True
                    assert table.row_count >= 2
                    matched_actions = " ".join(
                        str(table.get_row_at(i)[2]) for i in range(table.row_count)
                    )
                    assert "放大" in matched_actions or "缩放" in matched_actions

                # Both "custom" and "自定义" filter custom bindings in Chinese mode
                for q in ("custom", "自定义"):
                    filter_input.value = q
                    await pilot.pause()
                    assert table.row_count == 1
                    assert str(table.get_row_at(0)[1]) == "Space *"

                # Localized empty filter state
                filter_input.value = "不存在的快捷键_xyz"
                await pilot.pause()
                assert table.display is False
                assert empty.display is True
                assert "未找到匹配「不存在的快捷键_xyz」" in help_screen.rendered_text

                # Live refresh_language() while HelpScreen is open restores English headers
                filter_input.value = ""
                await pilot.pause()
                app.set_ui_language("en", persist=False, notify_user=False)
                await pilot.pause()
                assert [col.label.plain for col in table.ordered_columns] == [
                    "Category",
                    "Key / Command",
                    "Action",
                ]

        asyncio.run(_run())

    def test_bilingual_command_palette_entries_and_language_toggle_command(
        self,
        isolated_aura_env: Path,
    ) -> None:
        pdf_path = _make_sample_pdf(isolated_aura_env / "palette_i18n.pdf", pages=3)
        cfg = AppConfig(ai=AIConfig(provider="ollama"), ui=UIConfig(language="en"))

        async def _run() -> None:
            with patch(
                "aura.rag.RAGService.get_index_status",
                return_value=SimpleNamespace(exists=True, ready=True, stale=False, chunk_count=3),
            ):
                app = AuraApp(file_path=pdf_path, config=cfg)
                async with app.run_test(size=(130, 40)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Add a bookmark on page 1 so bookmark entries appear in palette
                    app.action_toggle_bookmark()
                    await pilot.pause()

                    provider = AuraCommandProvider(app.screen)

                    # English discovery includes prominent Switch Language command
                    en_hits = [hit async for hit in provider.discover()]
                    en_titles = [str(hit.text) for hit in en_hits]
                    assert "Open file" in en_titles
                    assert "Switch Language (English / 简体中文)" in en_titles
                    assert any(t.startswith("Chapter: Introduction (p.1)") for t in en_titles)
                    assert any(t.startswith("Bookmark: p.1 —") for t in en_titles)

                    # Invoking the Switch Language palette hit switches app to Chinese
                    lang_hit = next(
                        h
                        for h in en_hits
                        if str(h.text) == "Switch Language (English / 简体中文)"
                    )
                    lang_hit.command()
                    await pilot.pause()
                    assert get_language() == "zh"

                    # Chinese discovery localizes actions, slash commands, chapters, and bookmarks
                    zh_hits = [hit async for hit in provider.discover()]
                    zh_titles = [str(hit.text) for hit in zh_hits]
                    assert "打开文件" in zh_titles
                    assert "切换语言（简体中文 / English）" in zh_titles
                    assert "快捷键与命令帮助" in zh_titles
                    assert any("AI /summary — 使用 AI 总结当前页或章节" == t for t in zh_titles)
                    assert any(t.startswith("章节: Introduction (p.1)") for t in zh_titles)
                    assert any(t.startswith("书签: p.1 —") for t in zh_titles)

                    # Searching in Chinese or English matches localized Chinese command hits
                    zh_search = [hit async for hit in provider.search("切换语言")]
                    assert any("切换语言（简体中文 / English）" == str(h.text) for h in zh_search)
                    en_alias_search = [hit async for hit in provider.search("Open file")]
                    assert any("打开文件" == str(h.text) for h in en_alias_search)

        asyncio.run(_run())
