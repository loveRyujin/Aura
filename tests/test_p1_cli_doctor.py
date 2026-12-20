"""Tests for P1 CLI flags (--page/-p, --resume/-r, --doctor, fail-fast validation) and aura.doctor."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from aura.__main__ import main
from aura.app import AuraApp
from aura.config import AIConfig, AppConfig, EmbeddingConfig, UIConfig
from aura.doctor import collect_doctor_report, format_doctor_report, mask_api_key, run_doctor
from aura.widgets.help_screen import HelpScreen, format_binding_spec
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
