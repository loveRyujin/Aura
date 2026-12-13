"""Entry point for Aura: python -m aura [file.pdf]"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from aura import __version__
from aura.paths import (
    get_cache_dir,
    get_config_dir,
    get_config_file,
    get_data_dir,
    get_index_dir,
    get_state_db_path,
)


def _clear_cache_dir() -> int:
    cache_dir = get_cache_dir()
    if not cache_dir.is_dir():
        return 0
    removed = 0
    for child in list(cache_dir.iterdir()):
        if child.is_symlink() or not child.is_dir():
            child.unlink(missing_ok=True)
        else:
            shutil.rmtree(child)
        removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Aura - TUI PDF Reader with AI")
    parser.add_argument("file", nargs="?", help="Document file to open")
    parser.add_argument("--config", "-c", help="Path to config file (aura.toml)")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--paths",
        action="store_true",
        help="Print resolved XDG config, data, and cache paths and exit",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Remove cached retrieval indexes and temporary cache files and exit",
    )
    args = parser.parse_args()

    if args.paths:
        print(f"config_dir={get_config_dir()}")
        print(f"config_file={get_config_file()}")
        print(f"data_dir={get_data_dir()}")
        print(f"state_db={get_state_db_path()}")
        print(f"cache_dir={get_cache_dir()}")
        print(f"index_dir={get_index_dir()}")
        return

    if args.clear_cache:
        count = _clear_cache_dir()
        print(f"Cleared {count} cache entries under {get_cache_dir()}")
        return

    file_path = Path(args.file) if args.file else None
    if file_path is not None and not file_path.is_file():
        print(f"Error: file not found: {file_path}", file=sys.stderr)
        sys.exit(2)

    config_path = Path(args.config) if args.config else None
    if config_path is not None and not config_path.is_file():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(2)

    from aura.app import AuraApp
    from aura.config import AppConfig

    config = AppConfig.load(config_path) if config_path else None

    app = AuraApp(file_path=file_path, config=config)
    app.run()


if __name__ == "__main__":
    main()
