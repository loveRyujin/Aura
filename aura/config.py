"""Configuration management for Aura."""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from aura.paths import get_config_file, get_legacy_config_dir

CONFIG_FILENAME = "aura.toml"
USER_CONFIG_PATH = get_config_file()
_LEGACY_CONFIG_PATH = get_legacy_config_dir() / CONFIG_FILENAME
DEFAULT_CONFIG_PATHS = (
    [Path.cwd() / CONFIG_FILENAME, USER_CONFIG_PATH]
    if USER_CONFIG_PATH == _LEGACY_CONFIG_PATH
    else [Path.cwd() / CONFIG_FILENAME, USER_CONFIG_PATH, _LEGACY_CONFIG_PATH]
)
_INITIAL_USER_CONFIG_PATH = USER_CONFIG_PATH
_INITIAL_DEFAULT_CONFIG_PATHS = list(DEFAULT_CONFIG_PATHS)


def _effective_user_config_path() -> Path:
    if USER_CONFIG_PATH != _INITIAL_USER_CONFIG_PATH:
        return USER_CONFIG_PATH
    return get_config_file()


def _effective_default_config_paths() -> list[Path]:
    if DEFAULT_CONFIG_PATHS != _INITIAL_DEFAULT_CONFIG_PATHS:
        return list(DEFAULT_CONFIG_PATHS)
    candidates = [
        Path.cwd() / CONFIG_FILENAME,
        _effective_user_config_path(),
        get_legacy_config_dir() / CONFIG_FILENAME,
    ]
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique

ENV_API_KEY_MAP: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "ollama": {"api_base": "http://localhost:11434", "model": "llama3"},
    "openai": {"api_base": "", "model": "gpt-4o-mini"},
    "anthropic": {"api_base": "", "model": "claude-3-haiku-20240307"},
    "gemini": {"api_base": "", "model": "gemini/gemini-2.5-flash"},
}

EMBEDDING_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "ollama": {
        "api_base": "http://localhost:11434",
        "model": "nomic-embed-text",
        "dimension": "768",
    },
    "openai": {
        "api_base": "",
        "model": "text-embedding-3-small",
        "dimension": "512",
    },
}


@dataclass
class AIConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    api_base: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048

    @property
    def resolved_model(self) -> str:
        """Return the LiteLLM model string with provider prefix when needed."""
        if self.provider == "ollama" and not self.model.startswith("ollama/"):
            return f"ollama/{self.model}"
        if self.provider == "gemini" and not self.model.startswith("gemini/"):
            return f"gemini/{self.model}"
        if self.provider == "anthropic" and not self.model.startswith("anthropic/"):
            return self.model
        return self.model

    @property
    def resolved_api_base(self) -> str:
        """Return api_base, falling back to provider defaults."""
        if self.api_base:
            return self.api_base
        return PROVIDER_DEFAULTS.get(self.provider, {}).get("api_base", "")

    @property
    def resolved_api_key(self) -> str:
        """Return explicit api_key or fall back to provider env var."""
        if self.api_key:
            return self.api_key
        env_var = ENV_API_KEY_MAP.get(self.provider, "")
        return os.environ.get(env_var, "").strip() if env_var else ""


@dataclass
class EmbeddingConfig:
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    api_key: str = ""
    api_base: str = ""
    dimension: int = 512
    chunk_size: int = 1024
    chunk_overlap: int = 128
    top_k: int = 5

    @classmethod
    def default_dimension_for(cls, provider: str) -> int:
        """Return the default embedding dimension for *provider*."""
        defaults = EMBEDDING_PROVIDER_DEFAULTS.get(provider, {})
        return int(defaults.get("dimension", cls.dimension))

    @property
    def resolved_model(self) -> str:
        if self.provider == "ollama" and not self.model.startswith("ollama/"):
            return f"ollama/{self.model}"
        return self.model

    @property
    def resolved_api_base(self) -> str:
        if self.api_base:
            return self.api_base
        return EMBEDDING_PROVIDER_DEFAULTS.get(self.provider, {}).get("api_base", "")

    @property
    def resolved_api_key(self) -> str:
        """Return explicit api_key or fall back to provider env var."""
        if self.api_key:
            return self.api_key
        env_var = ENV_API_KEY_MAP.get(self.provider, "")
        return os.environ.get(env_var, "").strip() if env_var else ""


_VALID_LAYOUTS = frozenset({"single", "spread"})
_VALID_IMAGE_FITS = frozenset({"fit-page", "fit-width", "fit-height"})


def _normalize_text_width(raw: object) -> str:
    """Normalize [ui].text_width to 'comfort', 'full', or clamped '50'..'100'."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(max(50, min(100, raw)))
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in ("comfort", "full"):
            return val
        num_str = val[:-1].strip() if val.endswith("%") else val
        if num_str.isdigit():
            return str(max(50, min(100, int(num_str))))
    return "comfort"


@dataclass
class UIConfig:
    theme: str = "textual-dark"
    colors: dict[str, str] = field(default_factory=dict)
    keybindings: dict[str, str] = field(default_factory=dict)
    default_layout: str = "single"
    text_width: str = "comfort"
    image_fit: str = "fit-page"
    spread_cover_page: bool = True
    spread_min_width: int = 110


@dataclass
class AppConfig:
    ai: AIConfig = field(default_factory=AIConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    @classmethod
    def find_config_file(cls, path: Path | None = None) -> Path | None:
        if path is not None:
            return path if path.exists() else None
        for candidate in _effective_default_config_paths():
            if candidate.exists():
                return candidate
        return None

    @classmethod
    def has_config_file(cls) -> bool:
        return cls.find_config_file() is not None

    @classmethod
    def detect_env_provider(cls) -> tuple[str, str] | None:
        """Return (provider, env_var) for the first non-empty provider key env var."""
        for provider, env_var in ENV_API_KEY_MAP.items():
            if os.environ.get(env_var, "").strip():
                return (provider, env_var)
        return None

    def is_ai_configured(self) -> bool:
        """Return True when the active AI provider is ready to make calls."""
        if self.ai.provider == "ollama":
            return True
        return bool(self.ai.resolved_api_key or self.ai.api_base)

    def apply_env_provider_fallback(self) -> bool:
        """Switch to an available env-var provider if current AI config lacks credentials."""
        if self.is_ai_configured():
            return False
        detected = self.detect_env_provider()
        if not detected:
            return False
        provider, _ = detected
        defaults = PROVIDER_DEFAULTS.get(provider, {})
        self.ai.provider = provider
        if defaults.get("model"):
            self.ai.model = defaults["model"]
        return True

    def to_toml(self) -> str:
        lines = [
            "[ai]",
            f"provider = {json.dumps(self.ai.provider)}",
            f"model = {json.dumps(self.ai.model)}",
            f"api_key = {json.dumps(self.ai.api_key)}",
            f"api_base = {json.dumps(self.ai.api_base)}",
            f"temperature = {self.ai.temperature}",
            f"max_tokens = {self.ai.max_tokens}",
            "",
            "[embedding]",
            f"provider = {json.dumps(self.embedding.provider)}",
            f"model = {json.dumps(self.embedding.model)}",
            f"api_key = {json.dumps(self.embedding.api_key)}",
            f"api_base = {json.dumps(self.embedding.api_base)}",
            f"dimension = {self.embedding.dimension}",
            f"chunk_size = {self.embedding.chunk_size}",
            f"chunk_overlap = {self.embedding.chunk_overlap}",
            f"top_k = {self.embedding.top_k}",
            "",
            "[ui]",
            f"theme = {json.dumps(self.ui.theme)}",
            f"default_layout = {json.dumps(self.ui.default_layout)}",
            f"text_width = {json.dumps(self.ui.text_width)}",
            f"image_fit = {json.dumps(self.ui.image_fit)}",
            f"spread_cover_page = {'true' if self.ui.spread_cover_page else 'false'}",
            f"spread_min_width = {self.ui.spread_min_width}",
        ]
        if self.ui.colors:
            lines.append("")
            lines.append("[ui.colors]")
            for key in sorted(self.ui.colors):
                lines.append(f"{key} = {json.dumps(self.ui.colors[key])}")
        if self.ui.keybindings:
            lines.append("")
            lines.append("[ui.keybindings]")
            for action in sorted(self.ui.keybindings):
                lines.append(f"{action} = {json.dumps(self.ui.keybindings[action])}")
        lines.append("")
        return "\n".join(lines)

    def save(self, path: Path | None = None) -> Path:
        """Persist configuration atomically to TOML."""
        target_base = path if path is not None else _effective_user_config_path()
        target = Path(os.path.abspath(os.path.expanduser(str(target_base))))
        target.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_toml()
        fd, tmp_path = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        found = cls.find_config_file(path)
        if found is not None:
            return cls._from_file(found)
        return cls()

    @classmethod
    def _from_file(cls, path: Path) -> AppConfig:
        with open(path, "rb") as f:
            data = tomllib.load(f)

        ai_data = data.get("ai", {})
        provider = ai_data.get("provider", AIConfig.provider)
        defaults = PROVIDER_DEFAULTS.get(provider, {})
        ai = AIConfig(
            provider=provider,
            model=ai_data.get("model", defaults.get("model", AIConfig.model)),
            api_key=ai_data.get("api_key", AIConfig.api_key),
            api_base=ai_data.get("api_base", AIConfig.api_base),
            temperature=ai_data.get("temperature", AIConfig.temperature),
            max_tokens=ai_data.get("max_tokens", AIConfig.max_tokens),
        )

        default_emb_provider = (
            provider
            if provider in EMBEDDING_PROVIDER_DEFAULTS
            else EmbeddingConfig.provider
        )
        emb_data = data.get("embedding", {})
        emb_provider = emb_data.get("provider", default_emb_provider)
        emb_defaults = EMBEDDING_PROVIDER_DEFAULTS.get(emb_provider, {})
        default_dimension = EmbeddingConfig.default_dimension_for(emb_provider)
        embedding = EmbeddingConfig(
            provider=emb_provider,
            model=emb_data.get(
                "model", emb_defaults.get("model", EmbeddingConfig.model)
            ),
            api_key=emb_data.get("api_key", EmbeddingConfig.api_key),
            api_base=emb_data.get("api_base", EmbeddingConfig.api_base),
            dimension=emb_data.get("dimension", default_dimension),
            chunk_size=emb_data.get("chunk_size", EmbeddingConfig.chunk_size),
            chunk_overlap=emb_data.get("chunk_overlap", EmbeddingConfig.chunk_overlap),
            top_k=emb_data.get("top_k", EmbeddingConfig.top_k),
        )

        ui_data = data.get("ui", {})
        theme_val = ui_data.get("theme", UIConfig.theme)
        theme = str(theme_val).strip() if isinstance(theme_val, str) else UIConfig.theme
        if not theme:
            theme = UIConfig.theme

        raw_colors = ui_data.get("colors", {})
        colors: dict[str, str] = {}
        if isinstance(raw_colors, dict):
            for k, v in raw_colors.items():
                if not isinstance(k, str):
                    continue
                if isinstance(v, bool):
                    colors[k.strip()] = "true" if v else "false"
                elif isinstance(v, str) and v.strip():
                    colors[k.strip()] = v.strip()

        raw_keys = ui_data.get("keybindings", {})
        keybindings: dict[str, str] = {}
        if isinstance(raw_keys, dict):
            for k, v in raw_keys.items():
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    keybindings[k.strip()] = v.strip()

        raw_layout = ui_data.get("default_layout", UIConfig.default_layout)
        default_layout = (
            raw_layout.strip().lower()
            if isinstance(raw_layout, str)
            and raw_layout.strip().lower() in _VALID_LAYOUTS
            else UIConfig.default_layout
        )

        text_width = _normalize_text_width(ui_data.get("text_width", UIConfig.text_width))

        raw_fit = ui_data.get("image_fit", UIConfig.image_fit)
        image_fit = (
            raw_fit.strip().lower()
            if isinstance(raw_fit, str) and raw_fit.strip().lower() in _VALID_IMAGE_FITS
            else UIConfig.image_fit
        )

        raw_cover = ui_data.get("spread_cover_page", UIConfig.spread_cover_page)
        spread_cover_page = (
            raw_cover if isinstance(raw_cover, bool) else UIConfig.spread_cover_page
        )

        raw_min_width = ui_data.get("spread_min_width", UIConfig.spread_min_width)
        spread_min_width = (
            max(60, min(300, raw_min_width))
            if isinstance(raw_min_width, int) and not isinstance(raw_min_width, bool)
            else UIConfig.spread_min_width
        )

        ui = UIConfig(
            theme=theme,
            colors=colors,
            keybindings=keybindings,
            default_layout=default_layout,
            text_width=text_width,
            image_fit=image_fit,
            spread_cover_page=spread_cover_page,
            spread_min_width=spread_min_width,
        )

        return cls(ai=ai, embedding=embedding, ui=ui)
