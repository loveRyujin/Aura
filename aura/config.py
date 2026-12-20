"""Configuration management for Aura."""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from aura.i18n import normalize_language
from aura.paths import atomic_write_text, get_config_file, get_legacy_config_dir, normalize_path

_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _format_toml_key(key: str) -> str:
    return key if _BARE_TOML_KEY_RE.match(key) else json.dumps(key)

CONFIG_FILENAME = "aura.toml"
USER_CONFIG_PATH = get_config_file()
_LEGACY_CONFIG_PATH = get_legacy_config_dir() / CONFIG_FILENAME
DEFAULT_CONFIG_PATHS = list(
    dict.fromkeys([Path.cwd() / CONFIG_FILENAME, USER_CONFIG_PATH, _LEGACY_CONFIG_PATH])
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
    return list(
        dict.fromkeys(
            [
                Path.cwd() / CONFIG_FILENAME,
                _effective_user_config_path(),
                get_legacy_config_dir() / CONFIG_FILENAME,
            ]
        )
    )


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
    "gemini": {
        "api_base": "",
        "model": "text-embedding-004",
        "dimension": "768",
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
        if self.provider == "gemini" and not self.model.startswith("gemini/"):
            return f"gemini/{self.model}"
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
_VALID_IMAGE_RECOLORS = frozenset({"none", "dark", "sepia"})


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
    image_recolor: str = "none"
    spread_cover_page: bool = True
    spread_min_width: int = 110
    language: str = "en"

    def __post_init__(self) -> None:
        self.language = normalize_language(
            self.language if isinstance(self.language, str) else None,
            default="en",
        )


@dataclass
class AppConfig:
    ai: AIConfig = field(default_factory=AIConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    load_error: str | None = field(default=None, repr=False, compare=False)
    _source_path: Path | None = field(default=None, repr=False, compare=False)
    _has_custom_embedding: bool = field(default=False, repr=False, compare=False)

    @property
    def source_path(self) -> Path | None:
        """Return the active TOML file path this config was loaded from or saved to."""
        return self._source_path

    @property
    def save_target_path(self) -> Path:
        """Return the resolved file path that ``save()`` will write to by default."""
        target_base = (
            self._source_path if self._source_path is not None else _effective_user_config_path()
        )
        return Path(normalize_path(target_base))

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

    @classmethod
    def detect_env_embedding_provider(cls) -> tuple[str, str] | None:
        """Return (provider, env_var) for the first embedding-capable key in env."""
        for provider in ("openai", "gemini"):
            env_var = ENV_API_KEY_MAP.get(provider, "")
            if env_var and os.environ.get(env_var, "").strip():
                return (provider, env_var)
        return None

    def is_ai_configured(self) -> bool:
        """Return True when the active AI provider is ready to make calls."""
        if self.ai.provider == "ollama":
            return True
        return bool(self.ai.resolved_api_key or self.ai.api_base)

    def is_embedding_configured(self) -> bool:
        """Return True when the active embedding provider has credentials or is local."""
        if self.embedding.provider == "ollama":
            return True
        return bool(self.embedding.resolved_api_key or self.embedding.api_base)

    def sync_embedding_with_ai(
        self,
        *,
        old_ai_provider: str = "",
        old_ai_key: str = "",
        old_ai_base: str = "",
    ) -> bool:
        """Sync ``embedding`` settings when the AI provider changes unless customized."""
        _ = old_ai_provider
        default_emb_models = {
            d["model"] for d in EMBEDDING_PROVIDER_DEFAULTS.values() if d.get("model")
        }
        has_separate_key = bool(self.embedding.api_key and self.embedding.api_key != old_ai_key)
        has_custom_model = bool(
            self.embedding.model and self.embedding.model not in default_emb_models
        )
        is_customized = has_separate_key or has_custom_model or self._has_custom_embedding

        changed = False
        provider = self.ai.provider

        if not is_customized and provider in EMBEDDING_PROVIDER_DEFAULTS:
            emb_defaults = EMBEDDING_PROVIDER_DEFAULTS[provider]
            if self.embedding.provider != provider:
                self.embedding.provider = provider
                self.embedding.model = emb_defaults.get("model", self.embedding.model)
                self.embedding.dimension = EmbeddingConfig.default_dimension_for(provider)
                self.embedding.api_key = "" if provider == "ollama" else self.ai.api_key
                self.embedding.api_base = self.ai.api_base
                return True

            target_key = "" if provider == "ollama" else self.ai.api_key
            if (
                not self.embedding.api_key or self.embedding.api_key == old_ai_key
            ) and self.embedding.api_key != target_key:
                self.embedding.api_key = target_key
                changed = True
            if (
                not self.embedding.api_base or self.embedding.api_base == old_ai_base
            ) and self.embedding.api_base != self.ai.api_base:
                self.embedding.api_base = self.ai.api_base
                changed = True
            return changed

        if self.embedding.provider == provider:
            target_key = "" if provider == "ollama" else self.ai.api_key
            if target_key and not has_separate_key and self.embedding.api_key != target_key:
                self.embedding.api_key = target_key
                changed = True
            if (
                self.ai.api_base
                and (not self.embedding.api_base or self.embedding.api_base == old_ai_base)
                and self.embedding.api_base != self.ai.api_base
            ):
                self.embedding.api_base = self.ai.api_base
                changed = True
            return changed

        if not is_customized and not self.is_embedding_configured():
            detected_emb = self.detect_env_embedding_provider()
            if detected_emb is not None:
                emb_provider, _ = detected_emb
                emb_defaults = EMBEDDING_PROVIDER_DEFAULTS[emb_provider]
                target_dim = EmbeddingConfig.default_dimension_for(emb_provider)
                if (
                    self.embedding.provider != emb_provider
                    or self.embedding.model != emb_defaults["model"]
                    or self.embedding.dimension != target_dim
                ):
                    self.embedding.provider = emb_provider
                    self.embedding.model = emb_defaults["model"]
                    self.embedding.dimension = target_dim
                    self.embedding.api_key = ""
                    self.embedding.api_base = ""
                    changed = True
        return changed

    def apply_env_provider_fallback(self) -> bool:
        """Switch to an available env-var provider if current AI config lacks credentials."""
        if self.is_ai_configured():
            return False
        detected = self.detect_env_provider()
        if not detected:
            return False
        old_provider = self.ai.provider
        old_key = self.ai.api_key
        old_base = self.ai.api_base
        provider, _ = detected
        defaults = PROVIDER_DEFAULTS.get(provider, {})
        self.ai.provider = provider
        if defaults.get("model"):
            self.ai.model = defaults["model"]
        self.sync_embedding_with_ai(
            old_ai_provider=old_provider,
            old_ai_key=old_key,
            old_ai_base=old_base,
        )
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
            f"language = {json.dumps(normalize_language(self.ui.language, default='en'))}",
            f"default_layout = {json.dumps(self.ui.default_layout)}",
            f"text_width = {json.dumps(self.ui.text_width)}",
            f"image_fit = {json.dumps(self.ui.image_fit)}",
            f"image_recolor = {json.dumps(self.ui.image_recolor)}",
            f"spread_cover_page = {'true' if self.ui.spread_cover_page else 'false'}",
            f"spread_min_width = {self.ui.spread_min_width}",
        ]
        if self.ui.colors:
            lines.append("")
            lines.append("[ui.colors]")
            for key in sorted(self.ui.colors):
                lines.append(f"{_format_toml_key(key)} = {json.dumps(self.ui.colors[key])}")
        if self.ui.keybindings:
            lines.append("")
            lines.append("[ui.keybindings]")
            for action in sorted(self.ui.keybindings):
                lines.append(f"{_format_toml_key(action)} = {json.dumps(self.ui.keybindings[action])}")
        lines.append("")
        return "\n".join(lines)

    def save(self, path: Path | None = None) -> Path:
        """Persist configuration atomically to TOML."""
        target = Path(normalize_path(path)) if path is not None else self.save_target_path
        atomic_write_text(target, self.to_toml(), mode=0o600)
        self._source_path = target
        self.load_error = None
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        found = cls.find_config_file(path)
        if found is not None:
            resolved = Path(normalize_path(found))
            try:
                cfg = cls._from_file(resolved)
                cfg._source_path = resolved
                return cfg
            except (tomllib.TOMLDecodeError, OSError, ValueError, TypeError) as exc:
                return cls(
                    load_error=f"Failed to load {resolved}: {exc}",
                    _source_path=resolved,
                )
        return cls()

    @classmethod
    def _from_file(cls, path: Path) -> AppConfig:
        with open(path, "rb") as f:
            data = tomllib.load(f)

        ai_data = data.get("ai", {})
        if not isinstance(ai_data, dict):
            raise ValueError("Section [ai] must be a table")
        provider = str(ai_data.get("provider", AIConfig.provider))
        defaults = PROVIDER_DEFAULTS.get(provider, {})
        raw_temp = ai_data.get("temperature", AIConfig.temperature)
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            raise ValueError("[ai].temperature must be a number")
        raw_max_tokens = ai_data.get("max_tokens", AIConfig.max_tokens)
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
            raise ValueError("[ai].max_tokens must be an integer")
        ai = AIConfig(
            provider=provider,
            model=str(ai_data.get("model", defaults.get("model", AIConfig.model))),
            api_key=str(ai_data.get("api_key", AIConfig.api_key)),
            api_base=str(ai_data.get("api_base", AIConfig.api_base)),
            temperature=float(raw_temp),
            max_tokens=raw_max_tokens,
        )

        default_emb_provider = (
            provider if provider in EMBEDDING_PROVIDER_DEFAULTS else EmbeddingConfig.provider
        )
        emb_data = data.get("embedding", {})
        if not isinstance(emb_data, dict):
            raise ValueError("Section [embedding] must be a table")
        emb_provider = str(emb_data.get("provider", default_emb_provider))
        emb_defaults = EMBEDDING_PROVIDER_DEFAULTS.get(emb_provider, {})
        default_dimension = EmbeddingConfig.default_dimension_for(emb_provider)
        raw_dim = emb_data.get("dimension", default_dimension)
        raw_chunk_size = emb_data.get("chunk_size", EmbeddingConfig.chunk_size)
        raw_chunk_overlap = emb_data.get("chunk_overlap", EmbeddingConfig.chunk_overlap)
        raw_top_k = emb_data.get("top_k", EmbeddingConfig.top_k)
        for field_name, field_val in (
            ("dimension", raw_dim),
            ("chunk_size", raw_chunk_size),
            ("chunk_overlap", raw_chunk_overlap),
            ("top_k", raw_top_k),
        ):
            if isinstance(field_val, bool) or not isinstance(field_val, int):
                raise ValueError(f"[embedding].{field_name} must be an integer")
        embedding = EmbeddingConfig(
            provider=emb_provider,
            model=str(emb_data.get("model", emb_defaults.get("model", EmbeddingConfig.model))),
            api_key=str(emb_data.get("api_key", EmbeddingConfig.api_key)),
            api_base=str(emb_data.get("api_base", EmbeddingConfig.api_base)),
            dimension=raw_dim,
            chunk_size=raw_chunk_size,
            chunk_overlap=raw_chunk_overlap,
            top_k=raw_top_k,
        )
        default_emb_models = {
            d["model"] for d in EMBEDDING_PROVIDER_DEFAULTS.values() if d.get("model")
        }
        has_custom_embedding = bool(
            ("provider" in emb_data and emb_provider != default_emb_provider)
            or ("api_key" in emb_data and embedding.api_key and embedding.api_key != ai.api_key)
            or ("model" in emb_data and embedding.model not in default_emb_models)
            or ("api_base" in emb_data and embedding.api_base and embedding.api_base != ai.api_base)
        )

        ui_data = data.get("ui", {})
        if not isinstance(ui_data, dict):
            raise ValueError("Section [ui] must be a table")
        theme_val = ui_data.get("theme", UIConfig.theme)
        theme = str(theme_val).strip() if isinstance(theme_val, str) else UIConfig.theme
        if not theme:
            theme = UIConfig.theme

        raw_lang = ui_data.get("language", UIConfig.language)
        language = normalize_language(
            raw_lang if isinstance(raw_lang, str) else None,
            default="en",
        )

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
            if isinstance(raw_layout, str) and raw_layout.strip().lower() in _VALID_LAYOUTS
            else UIConfig.default_layout
        )

        text_width = _normalize_text_width(ui_data.get("text_width", UIConfig.text_width))

        raw_fit = ui_data.get("image_fit", UIConfig.image_fit)
        image_fit = (
            raw_fit.strip().lower()
            if isinstance(raw_fit, str) and raw_fit.strip().lower() in _VALID_IMAGE_FITS
            else UIConfig.image_fit
        )

        raw_recolor = ui_data.get("image_recolor", UIConfig.image_recolor)
        image_recolor = (
            raw_recolor.strip().lower()
            if isinstance(raw_recolor, str)
            and raw_recolor.strip().lower() in _VALID_IMAGE_RECOLORS
            else UIConfig.image_recolor
        )

        raw_cover = ui_data.get("spread_cover_page", UIConfig.spread_cover_page)
        spread_cover_page = raw_cover if isinstance(raw_cover, bool) else UIConfig.spread_cover_page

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
            image_recolor=image_recolor,
            spread_cover_page=spread_cover_page,
            spread_min_width=spread_min_width,
            language=language,
        )

        return cls(
            ai=ai,
            embedding=embedding,
            ui=ui,
            _has_custom_embedding=has_custom_embedding,
        )
