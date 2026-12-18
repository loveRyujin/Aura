"""XDG / platform-standard directory resolution and path helpers for Aura."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from platformdirs import user_cache_dir, user_config_dir, user_data_dir

APP_NAME = "aura"


def normalize_path(path: str | Path) -> str:
    """Return an expanded absolute path without resolving symlinks."""
    raw = str(path)
    if not raw:
        return ""
    return os.path.abspath(os.path.expanduser(raw))


def _resolve_dir(env_var: str, fallback: Callable[[str], str]) -> Path:
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(os.path.abspath(os.path.expanduser(override))) / APP_NAME
    return Path(fallback(APP_NAME))


def get_config_dir() -> Path:
    """Return the user configuration directory (honors ``XDG_CONFIG_HOME``)."""
    return _resolve_dir("XDG_CONFIG_HOME", user_config_dir)


def get_data_dir() -> Path:
    """Return the user persistent data directory (honors ``XDG_DATA_HOME``)."""
    return _resolve_dir("XDG_DATA_HOME", user_data_dir)


def get_cache_dir() -> Path:
    """Return the user clearable cache directory (honors ``XDG_CACHE_HOME``)."""
    return _resolve_dir("XDG_CACHE_HOME", user_cache_dir)


def get_legacy_config_dir() -> Path:
    """Return the pre-XDG ``~/.config/aura`` directory for seamless migration."""
    return Path.home() / ".config" / APP_NAME


def get_config_file() -> Path:
    """Return the default user configuration TOML file path."""
    return get_config_dir() / "aura.toml"


def get_state_db_path() -> Path:
    """Return the unified SQLite database path for bookmarks, sessions, and recents."""
    return get_data_dir() / "aura.db"


def get_index_dir() -> Path:
    """Return the clearable RAG vector/FTS5 index cache directory."""
    return get_cache_dir() / "indexes"


def atomic_write_text(
    target: Path,
    content: str,
    *,
    mode: int | None = None,
) -> None:
    """Atomically write UTF-8 text to *target* via temp file + fsync + replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(target: Path, data: object) -> None:
    """Atomically serialize *data* as pretty-printed UTF-8 JSON to *target*."""
    atomic_write_text(target, json.dumps(data, ensure_ascii=False, indent=2))
