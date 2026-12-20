"""Entry point for Aura: python -m aura [file.pdf]"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aura import __version__
from aura.paths import (
    get_cache_dir,
    get_config_dir,
    get_config_file,
    get_data_dir,
    get_index_dir,
    get_state_db_path,
)
from aura.pdf_engine import SUPPORTED_EXTENSIONS, is_supported_document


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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aura - TUI PDF Reader with AI")
    parser.add_argument("file", nargs="?", help="Document file to open")
    parser.add_argument("--config", "-c", help="Path to config file (aura.toml)")
    parser.add_argument(
        "--lang",
        default=None,
        help="UI language: en or zh",
    )
    parser.add_argument(
        "--page",
        "-p",
        type=int,
        default=None,
        help="1-based starting page number (overrides saved session progress)",
    )
    parser.add_argument(
        "--resume",
        "-r",
        action="store_true",
        help="Reopen the most recent existing document when no file is given",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Print diagnostic report for terminal, storage, PDF/RAG backends, and AI config",
    )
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
    args = parser.parse_args(argv)

    parsed_lang: str | None = None
    if args.lang is not None:
        from aura.i18n import parse_language, set_language, t

        parsed_lang = parse_language(args.lang)
        if parsed_lang is None:
            print(
                t("cli.error.invalid_lang", lang=args.lang),
                file=sys.stderr,
            )
            sys.exit(2)
        set_language(parsed_lang)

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

    config_path = Path(args.config).expanduser() if args.config else None

    if args.doctor:
        from aura.config import AppConfig
        from aura.doctor import run_doctor

        if parsed_lang is not None:
            doc_cfg = AppConfig.load(config_path)
            if config_path is None and (
                not AppConfig.has_config_file() or doc_cfg.load_error is not None
            ):
                doc_cfg.apply_env_provider_fallback()
            doc_cfg.ui.language = parsed_lang
            run_doctor(config=doc_cfg, config_path=config_path)
        elif config_path is not None:
            run_doctor(config_path=config_path)
        else:
            run_doctor()
        return

    if args.page is not None and args.page < 1:
        print(f"Error: --page must be >= 1 (got {args.page})", file=sys.stderr)
        sys.exit(2)

    file_path = Path(args.file).expanduser() if args.file else None
    if file_path is not None:
        if not file_path.exists():
            print(f"Error: file not found: {file_path}", file=sys.stderr)
            sys.exit(2)
        if not file_path.is_file():
            print(
                f"Error: file not found: {file_path} (not a regular file)",
                file=sys.stderr,
            )
            sys.exit(2)
        if not is_supported_document(file_path):
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            suffix_desc = file_path.suffix or file_path.name
            print(
                f"Error: unsupported document format '{suffix_desc}': {file_path} "
                f"(supported formats: {supported})",
                file=sys.stderr,
            )
            sys.exit(2)

    if config_path is not None and not config_path.is_file():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(2)

    from aura.app import AuraApp
    from aura.config import AppConfig

    if config_path is not None:
        config: AppConfig | None = AppConfig.load(config_path)
    elif parsed_lang is not None:
        config = AppConfig.load()
        if not AppConfig.has_config_file() or config.load_error is not None:
            config.apply_env_provider_fallback()
    else:
        config = None

    if parsed_lang is not None and config is not None:
        from aura.i18n import set_language

        config.ui.language = parsed_lang
        set_language(parsed_lang)

    app_kwargs: dict[str, Any] = {
        "file_path": file_path,
        "config": config,
    }
    if args.page is not None:
        app_kwargs["initial_page"] = args.page - 1
    if args.resume and file_path is None:
        app_kwargs["resume_recent"] = True

    app = AuraApp(**app_kwargs)
    app.run()


if __name__ == "__main__":
    main()
