"""Tests for config.py - Configuration management."""

import os
import tempfile
import tomllib
from pathlib import Path

from aura.config import (
    EMBEDDING_PROVIDER_DEFAULTS,
    AIConfig,
    AppConfig,
    EmbeddingConfig,
    UIConfig,
)


class TestAIConfig:
    """Tests for the AIConfig dataclass."""

    def test_defaults(self):
        config = AIConfig()
        assert config.provider == "openai"
        assert config.model == "gpt-4o-mini"
        assert config.api_key == ""
        assert config.api_base == ""
        assert config.temperature == 0.7
        assert config.max_tokens == 2048

    def test_custom_values(self):
        config = AIConfig(
            provider="anthropic",
            model="claude-3-sonnet",
            api_key="sk-test",
            api_base="https://api.anthropic.com",
            temperature=0.5,
            max_tokens=4096,
        )
        assert config.provider == "anthropic"
        assert config.model == "claude-3-sonnet"
        assert config.api_key == "sk-test"
        assert config.api_base == "https://api.anthropic.com"
        assert config.temperature == 0.5
        assert config.max_tokens == 4096


class TestAIConfigResolved:
    """Tests for resolved properties."""

    def test_resolved_model_openai(self):
        config = AIConfig(provider="openai", model="gpt-4o")
        assert config.resolved_model == "gpt-4o"

    def test_resolved_model_ollama_adds_prefix(self):
        config = AIConfig(provider="ollama", model="llama3")
        assert config.resolved_model == "ollama/llama3"

    def test_resolved_model_ollama_keeps_existing_prefix(self):
        config = AIConfig(provider="ollama", model="ollama/llama3")
        assert config.resolved_model == "ollama/llama3"

    def test_resolved_model_anthropic(self):
        config = AIConfig(provider="anthropic", model="claude-3-haiku")
        assert config.resolved_model == "claude-3-haiku"

    def test_resolved_api_base_custom(self):
        config = AIConfig(api_base="https://custom.api.com")
        assert config.resolved_api_base == "https://custom.api.com"

    def test_resolved_api_base_ollama_default(self):
        config = AIConfig(provider="ollama")
        assert config.resolved_api_base == "http://localhost:11434"

    def test_resolved_api_base_openai_default(self):
        config = AIConfig(provider="openai")
        assert config.resolved_api_base == ""

    def test_resolved_api_base_anthropic_default(self):
        config = AIConfig(provider="anthropic")
        assert config.resolved_api_base == ""


class TestEmbeddingConfig:
    """Tests for the EmbeddingConfig dataclass."""

    def test_defaults(self):
        config = EmbeddingConfig()
        assert config.provider == "openai"
        assert config.model == "text-embedding-3-small"
        assert config.api_key == ""
        assert config.api_base == ""
        assert config.dimension == 512
        assert config.chunk_size == 1024
        assert config.chunk_overlap == 128
        assert config.top_k == 5


class TestEmbeddingConfigResolved:
    """Tests for EmbeddingConfig resolved properties."""

    def test_resolved_model_openai(self):
        config = EmbeddingConfig(provider="openai", model="text-embedding-3-small")
        assert config.resolved_model == "text-embedding-3-small"

    def test_resolved_model_ollama_adds_prefix(self):
        config = EmbeddingConfig(provider="ollama", model="nomic-embed-text")
        assert config.resolved_model == "ollama/nomic-embed-text"

    def test_resolved_model_gemini_adds_and_preserves_prefix(self):
        cfg_bare = EmbeddingConfig(provider="gemini", model="text-embedding-004")
        assert cfg_bare.resolved_model == "gemini/text-embedding-004"
        cfg_prefixed = EmbeddingConfig(provider="gemini", model="gemini/text-embedding-004")
        assert cfg_prefixed.resolved_model == "gemini/text-embedding-004"

    def test_resolved_api_base_custom(self):
        config = EmbeddingConfig(api_base="https://custom.api.com")
        assert config.resolved_api_base == "https://custom.api.com"

    def test_resolved_api_base_ollama_default(self):
        config = EmbeddingConfig(provider="ollama")
        assert config.resolved_api_base == "http://localhost:11434"


class TestAppConfig:
    """Tests for the AppConfig class."""

    def test_defaults(self):
        config = AppConfig()
        assert isinstance(config.ai, AIConfig)
        assert isinstance(config.embedding, EmbeddingConfig)

    def test_custom_nested_configs(self):
        ai = AIConfig(provider="ollama", model="llama3")
        embedding = EmbeddingConfig(provider="ollama", model="nomic-embed-text")
        config = AppConfig(ai=ai, embedding=embedding)

        assert config.ai.provider == "ollama"
        assert config.embedding.provider == "ollama"


class TestAppConfigLoad:
    """Tests for AppConfig.load() method."""

    def test_load_returns_defaults_when_no_file(self, monkeypatch):
        # Make sure no config file exists
        monkeypatch.setattr("aura.config.DEFAULT_CONFIG_PATHS", [])
        config = AppConfig.load()
        assert config.ai.provider == "openai"
        assert config.embedding.provider == "openai"

    def test_load_from_specific_path(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(
                b"""
[ai]
provider = "ollama"
model = "llama3"

[embedding]
provider = "ollama"
model = "nomic-embed-text"
"""
            )
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            assert config.ai.provider == "ollama"
            assert config.ai.model == "llama3"
            assert config.embedding.provider == "ollama"
            assert config.embedding.model == "nomic-embed-text"

            os.unlink(f.name)

    def test_load_uses_defaults_for_missing_fields(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(b"[ai]\nprovider = 'anthropic'\n")
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            # Should use provider-specific defaults for missing fields
            assert config.ai.provider == "anthropic"
            assert config.ai.model == "claude-3-haiku-20240307"  # Anthropic default
            assert config.ai.temperature == 0.7  # Global default

            os.unlink(f.name)

    def test_load_ai_temperature(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(b"[ai]\ntemperature = 0.3\n")
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            assert config.ai.temperature == 0.3

            os.unlink(f.name)

    def test_load_embedding_dimension(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(b"[embedding]\ndimension = 768\n")
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            assert config.embedding.dimension == 768

            os.unlink(f.name)

    def test_load_anthropic_ai_falls_back_to_openai_embedding(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(b'[ai]\nprovider = "anthropic"\n')
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            assert config.ai.provider == "anthropic"
            assert config.embedding.provider == "openai"
            assert config.embedding.model == "text-embedding-3-small"

            os.unlink(f.name)

    def test_load_ollama_ai_inherits_ollama_embedding(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".toml", delete=False) as f:
            f.write(b'[ai]\nprovider = "ollama"\n')
            f.flush()

            config = AppConfig.load(path=Path(f.name))
            assert config.ai.provider == "ollama"
            assert config.embedding.provider == "ollama"
            assert config.embedding.model == "nomic-embed-text"
            assert config.embedding.dimension == 768

            os.unlink(f.name)

    def test_load_openai_ai_uses_512_embedding_dimension(self, tmp_path: Path):
        cfg_file = tmp_path / "openai.toml"
        cfg_file.write_text('[ai]\nprovider = "openai"\n', encoding="utf-8")

        config = AppConfig.load(path=cfg_file)
        assert config.ai.provider == "openai"
        assert config.embedding.provider == "openai"
        assert config.embedding.dimension == 512

    def test_load_explicit_embedding_dimension_overrides_provider_default(self, tmp_path: Path):
        cfg_file = tmp_path / "custom_dim.toml"
        cfg_file.write_text(
            '[ai]\nprovider = "ollama"\n\n[embedding]\ndimension = 384\n',
            encoding="utf-8",
        )

        config = AppConfig.load(path=cfg_file)
        assert config.embedding.provider == "ollama"
        assert config.embedding.dimension == 384

    def test_embedding_provider_defaults_include_dimensions(self):
        assert EMBEDDING_PROVIDER_DEFAULTS["ollama"]["dimension"] == "768"
        assert EMBEDDING_PROVIDER_DEFAULTS["openai"]["dimension"] == "512"
        assert EMBEDDING_PROVIDER_DEFAULTS["gemini"]["dimension"] == "768"
        assert EMBEDDING_PROVIDER_DEFAULTS["gemini"]["model"] == "text-embedding-004"
        assert EmbeddingConfig.default_dimension_for("ollama") == 768
        assert EmbeddingConfig.default_dimension_for("openai") == 512
        assert EmbeddingConfig.default_dimension_for("gemini") == 768
        assert EmbeddingConfig().dimension == 512

    def test_load_gemini_ai_inherits_gemini_embedding(self, tmp_path: Path):
        cfg_file = tmp_path / "gemini.toml"
        cfg_file.write_text('[ai]\nprovider = "gemini"\n', encoding="utf-8")

        config = AppConfig.load(path=cfg_file)
        assert config.ai.provider == "gemini"
        assert config.ai.model == "gemini/gemini-2.5-flash"
        assert config.embedding.provider == "gemini"
        assert config.embedding.model == "text-embedding-004"
        assert config.embedding.resolved_model == "gemini/text-embedding-004"
        assert config.embedding.dimension == 768


class TestConfigEnvAndSave:
    """Tests for env-var API key resolution, provider detection, and TOML save."""

    def test_resolved_api_key_prefers_explicit_then_env_fallback(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
        monkeypatch.setenv("GEMINI_API_KEY", "gem-env")

        cfg_env = AIConfig(provider="openai", api_key="")
        assert cfg_env.resolved_api_key == "sk-from-env"

        cfg_explicit = AIConfig(provider="openai", api_key="sk-explicit")
        assert cfg_explicit.resolved_api_key == "sk-explicit"

        emb_env = EmbeddingConfig(provider="openai", api_key="")
        assert emb_env.resolved_api_key == "sk-from-env"

        ant = AIConfig(provider="anthropic")
        assert ant.resolved_api_key == "sk-ant-env"

        gem = AIConfig(provider="gemini", model="gemini-2.5-flash")
        assert gem.resolved_api_key == "gem-env"
        assert gem.resolved_model == "gemini/gemini-2.5-flash"

    def test_detect_and_apply_env_provider_fallback(self, monkeypatch):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        cfg = AppConfig()
        assert cfg.is_ai_configured() is False
        assert AppConfig.detect_env_provider() is None
        assert cfg.apply_env_provider_fallback() is False

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        assert AppConfig.detect_env_provider() == ("anthropic", "ANTHROPIC_API_KEY")
        assert cfg.apply_env_provider_fallback() is True
        assert cfg.ai.provider == "anthropic"
        assert cfg.ai.model == "claude-3-haiku-20240307"
        assert cfg.is_ai_configured() is True

    def test_save_and_reload_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "nested" / "aura.toml"
            cfg = AppConfig(
                ai=AIConfig(
                    provider="anthropic",
                    model="claude-3-5-sonnet",
                    api_key='sk-"quoted"\\test',
                    api_base="https://proxy.example/v1",
                    temperature=0.25,
                    max_tokens=4096,
                ),
                embedding=EmbeddingConfig(
                    provider="ollama",
                    model="nomic-embed-text",
                    dimension=768,
                    top_k=8,
                ),
            )
            saved = cfg.save(target)
            assert saved.exists()

            reloaded = AppConfig.load(saved)
            assert reloaded.ai.provider == "anthropic"
            assert reloaded.ai.model == "claude-3-5-sonnet"
            assert reloaded.ai.api_key == 'sk-"quoted"\\test'
            assert reloaded.ai.api_base == "https://proxy.example/v1"
            assert reloaded.ai.temperature == 0.25
            assert reloaded.ai.max_tokens == 4096
            assert reloaded.embedding.provider == "ollama"
            assert reloaded.embedding.model == "nomic-embed-text"
            assert reloaded.embedding.dimension == 768
            assert reloaded.embedding.top_k == 8

    def test_ui_theme_colors_and_keybindings_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "ui.toml"
            cfg = AppConfig(
                ui=UIConfig(
                    theme="nord",
                    colors={"primary": "#7AA2F7", "accent": "#7DCFFF"},
                    keybindings={"next_page": "space", "export_notes": "E"},
                )
            )
            cfg.save(target)
            reloaded = AppConfig.load(target)
            assert reloaded.ui.theme == "nord"
            assert reloaded.ui.colors == {
                "primary": "#7AA2F7",
                "accent": "#7DCFFF",
            }
            assert reloaded.ui.keybindings == {
                "next_page": "space",
                "export_notes": "E",
            }

    def test_ui_colors_native_bool_and_dynamic_xdg_paths(self, tmp_path: Path, monkeypatch):
        toml_file = tmp_path / "bool_colors.toml"
        toml_file.write_text(
            '[ui]\ntheme = "custom"\n\n[ui.colors]\nprimary = "#112233"\ndark = false\n',
            encoding="utf-8",
        )
        loaded = AppConfig.load(toml_file)
        assert loaded.ui.colors == {"primary": "#112233", "dark": "false"}

        dyn_xdg = tmp_path / "dyn_xdg"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(dyn_xdg))
        monkeypatch.chdir(tmp_path)
        saved = AppConfig().save()
        assert saved == dyn_xdg / "aura" / "aura.toml"
        assert saved.exists()
        assert AppConfig.find_config_file() == saved

    def test_ui_reader_layout_and_zoom_defaults_and_validation(self, tmp_path: Path):
        defaults = UIConfig()
        assert defaults.default_layout == "single"
        assert defaults.text_width == "comfort"
        assert defaults.image_fit == "fit-page"
        assert defaults.image_recolor == "none"
        assert defaults.spread_cover_page is True
        assert defaults.spread_min_width == 110

        target = tmp_path / "reader_ui.toml"
        cfg = AppConfig(
            ui=UIConfig(
                default_layout="spread",
                text_width="80",
                image_fit="fit-height",
                image_recolor="dark",
                spread_cover_page=False,
                spread_min_width=130,
            )
        )
        cfg.save(target)
        reloaded = AppConfig.load(target)
        assert reloaded.ui.default_layout == "spread"
        assert reloaded.ui.text_width == "80"
        assert reloaded.ui.image_fit == "fit-height"
        assert reloaded.ui.image_recolor == "dark"
        assert reloaded.ui.spread_cover_page is False
        assert reloaded.ui.spread_min_width == 130

        sepia_file = tmp_path / "sepia.toml"
        sepia_file.write_text('[ui]\nimage_recolor = " SEPIA "\n', encoding="utf-8")
        assert AppConfig.load(sepia_file).ui.image_recolor == "sepia"

        clamped_file = tmp_path / "clamped.toml"
        clamped_file.write_text(
            '[ui]\ndefault_layout = "UNKNOWN"\ntext_width = 30\n'
            'image_fit = "invalid"\nimage_recolor = "neon"\n'
            'spread_cover_page = "nope"\nspread_min_width = 40\n',
            encoding="utf-8",
        )
        clamped = AppConfig.load(clamped_file)
        assert clamped.ui.default_layout == "single"
        assert clamped.ui.text_width == "50"
        assert clamped.ui.image_fit == "fit-page"
        assert clamped.ui.image_recolor == "none"
        assert clamped.ui.spread_cover_page is True
        assert clamped.ui.spread_min_width == 60

        pct_file = tmp_path / "pct.toml"
        pct_file.write_text(
            '[ui]\ntext_width = "150%"\nspread_min_width = true\n',
            encoding="utf-8",
        )
        pct = AppConfig.load(pct_file)
        assert pct.ui.text_width == "100"
        assert pct.ui.spread_min_width == 110

        full_file = tmp_path / "full.toml"
        full_file.write_text('[ui]\ntext_width = "FULL"\n', encoding="utf-8")
        assert AppConfig.load(full_file).ui.text_width == "full"

    def test_save_preserves_0600_mode(self, tmp_path: Path):
        target = tmp_path / "aura.toml"
        saved = AppConfig().save(target)
        assert saved == target
        if os.name == "posix":
            assert saved.stat().st_mode & 0o777 == 0o600

    def test_env_fallback_syncs_gemini_and_anthropic_embeddings(self, monkeypatch):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        # Gemini-only env syncs both AI and embedding to Gemini
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-gem-only")
        gem_cfg = AppConfig()
        assert gem_cfg.apply_env_provider_fallback() is True
        assert gem_cfg.ai.provider == "gemini"
        assert gem_cfg.ai.model == "gemini/gemini-2.5-flash"
        assert gem_cfg.embedding.provider == "gemini"
        assert gem_cfg.embedding.model == "text-embedding-004"
        assert gem_cfg.embedding.dimension == 768
        assert gem_cfg.embedding.resolved_api_key == "AIza-gem-only"

        # Anthropic + Gemini env (no OpenAI key) uses Anthropic for AI and Gemini for embeddings
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-key")
        ant_gem_cfg = AppConfig()
        assert ant_gem_cfg.apply_env_provider_fallback() is True
        assert ant_gem_cfg.ai.provider == "anthropic"
        assert ant_gem_cfg.embedding.provider == "gemini"
        assert ant_gem_cfg.embedding.model == "text-embedding-004"
        assert ant_gem_cfg.embedding.dimension == 768

    def test_sync_embedding_preserves_explicit_custom_embedding(self, tmp_path: Path, monkeypatch):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-env")

        cfg_file = tmp_path / "custom_emb.toml"
        cfg_file.write_text(
            '[ai]\nprovider = "openai"\napi_key = "sk-1"\n\n'
            '[embedding]\nprovider = "ollama"\nmodel = "bge-m3"\ndimension = 1024\n',
            encoding="utf-8",
        )
        cfg = AppConfig.load(cfg_file)
        cfg.ai.provider = "anthropic"
        cfg.ai.api_key = "sk-ant"
        assert (
            cfg.sync_embedding_with_ai(old_ai_provider="openai", old_ai_key="sk-1") is False
        )
        assert cfg.embedding.provider == "ollama"
        assert cfg.embedding.model == "bge-m3"
        assert cfg.embedding.dimension == 1024

    def test_active_source_path_save_preserves_local_cwd_and_ui_sections(
        self, tmp_path: Path, monkeypatch
    ):
        cwd_dir = tmp_path / "project"
        cwd_dir.mkdir()
        xdg_dir = tmp_path / "xdg"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
        monkeypatch.chdir(cwd_dir)

        local_toml = cwd_dir / "aura.toml"
        local_toml.write_text(
            '[ai]\nprovider = "openai"\nmodel = "gpt-4o-mini"\n\n'
            '[ui]\ntheme = "textual-dark"\ndefault_layout = "spread"\n'
            'text_width = "85"\nimage_fit = "fit-width"\n'
            'spread_cover_page = false\nspread_min_width = 120\n\n'
            '[ui.colors]\nprimary = "#7AA2F7"\naccent = "#7DCFFF"\n\n'
            '[ui.keybindings]\nnext_page = "space"\nexport_notes = "E"\n',
            encoding="utf-8",
        )

        loaded = AppConfig.load()
        assert loaded.source_path == local_toml
        assert loaded.save_target_path == local_toml

        loaded.ai.provider = "ollama"
        loaded.ai.model = "llama3"
        loaded.sync_embedding_with_ai(old_ai_provider="openai")
        loaded.ui.theme = "nord"
        saved_path = loaded.save()

        assert saved_path == local_toml
        assert not (xdg_dir / "aura" / "aura.toml").exists()

        reloaded = AppConfig.load()
        assert reloaded.source_path == local_toml
        assert reloaded.ai.provider == "ollama"
        assert reloaded.ai.model == "llama3"
        assert reloaded.embedding.provider == "ollama"
        assert reloaded.ui.theme == "nord"
        assert reloaded.ui.default_layout == "spread"
        assert reloaded.ui.text_width == "85"
        assert reloaded.ui.image_fit == "fit-width"
        assert reloaded.ui.spread_cover_page is False
        assert reloaded.ui.spread_min_width == 120
        assert reloaded.ui.colors == {"primary": "#7AA2F7", "accent": "#7DCFFF"}
        assert reloaded.ui.keybindings == {"next_page": "space", "export_notes": "E"}

    def test_malformed_toml_returns_default_config_with_load_error(self, tmp_path: Path):
        bad_syntax = tmp_path / "broken.toml"
        bad_syntax.write_text('[ai\nprovider = "openai"\n', encoding="utf-8")

        cfg = AppConfig.load(bad_syntax)
        assert cfg.load_error is not None
        assert str(bad_syntax) in cfg.load_error
        assert cfg.source_path == bad_syntax
        assert cfg.ai == AIConfig()
        assert cfg.embedding == EmbeddingConfig()
        assert cfg.ui == UIConfig()

        bad_type = tmp_path / "bad_type.toml"
        bad_type.write_text('ai = "not-a-table"\n', encoding="utf-8")
        cfg_type = AppConfig.load(bad_type)
        assert cfg_type.load_error is not None
        assert str(bad_type) in cfg_type.load_error

    def test_config_example_toml_and_project_license_metadata(self):
        repo_root = Path(__file__).resolve().parent.parent
        example_path = repo_root / "config.example.toml"
        with open(example_path, "rb") as f:
            raw_example = tomllib.load(f)

        assert raw_example["ai"]["provider"] == "openai"
        assert raw_example["embedding"]["provider"] == "openai"
        assert raw_example["embedding"]["model"] == "text-embedding-3-small"
        assert raw_example["embedding"]["dimension"] == 512

        parsed = AppConfig.load(example_path)
        assert parsed.load_error is None
        assert parsed.ai.provider == "openai"
        assert parsed.ai.model == "gpt-4o-mini"
        assert parsed.embedding.provider == "openai"
        assert parsed.embedding.model == "text-embedding-3-small"
        assert parsed.embedding.dimension == 512
        assert parsed.ui.theme == "textual-dark"
        assert parsed.ui.image_recolor == "none"

        license_path = repo_root / "LICENSE"
        assert license_path.is_file()
        license_text = license_path.read_text(encoding="utf-8")
        assert "MIT License" in license_text
        assert "Copyright (c) 2026 lichen" in license_text

        with open(repo_root / "pyproject.toml", "rb") as f:
            pyproject = tomllib.load(f)
        assert pyproject["project"]["license"] == "MIT"
        assert pyproject["project"]["license-files"] == ["LICENSE"]
