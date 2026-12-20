"""Environment, terminal graphics, storage, PDF/RAG, and AI config diagnostics for Aura."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, TextIO

from aura import __version__
from aura.config import ENV_API_KEY_MAP, AppConfig
from aura.i18n import get_language, language_label, normalize_language
from aura.paths import (
    get_cache_dir,
    get_config_dir,
    get_config_file,
    get_data_dir,
    get_index_dir,
    get_state_db_path,
)


def mask_api_key(key: str) -> str:
    """Return a masked representation of *key* without leaking secret characters."""
    stripped = key.strip()
    if not stripped:
        return "(not set)"
    if len(stripped) <= 3:
        return "****"
    if len(stripped) <= 8:
        return f"{stripped[:2]}****"
    return f"{stripped[:3]}...{stripped[-4:]}"


def _probe_sqlite_capabilities() -> dict[str, Any]:
    fts5_ok = False
    fts5_detail = "available"
    vec_ok = False
    vec_detail = "unavailable"

    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.execute("CREATE VIRTUAL TABLE temp._aura_doctor_fts USING fts5(content)")
            conn.execute("DROP TABLE temp._aura_doctor_fts")
            fts5_ok = True
        except Exception as exc:
            fts5_detail = f"unavailable ({exc})"

        try:
            import sqlite_vec

            if hasattr(conn, "enable_load_extension"):
                conn.enable_load_extension(True)
                try:
                    sqlite_vec.load(conn)
                finally:
                    conn.enable_load_extension(False)
                row = conn.execute("SELECT vec_version()").fetchone()
                vec_ver = str(row[0]) if row and row[0] else "loaded"
                vec_ok = True
                vec_detail = f"available ({vec_ver})"
            else:
                vec_detail = "unavailable (Python sqlite3 built without loadable extensions)"
        except Exception as exc:
            vec_detail = f"unavailable ({exc}; FTS5 fallback active)"
    finally:
        conn.close()

    return {
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_ok": fts5_ok,
        "fts5_detail": fts5_detail,
        "sqlite_vec_ok": vec_ok,
        "sqlite_vec_detail": vec_detail,
    }


def _probe_pdf_backends() -> dict[str, Any]:
    pymupdf_ok = False
    pymupdf_detail = "not installed"
    try:
        import pymupdf

        ver = getattr(pymupdf, "__version__", None) or getattr(pymupdf, "VersionBind", "installed")
        pymupdf_ok = True
        pymupdf_detail = f"available (v{ver})"
    except Exception as exc:
        pymupdf_detail = f"unavailable ({exc})"

    pymupdf4llm_ok = False
    pymupdf4llm_detail = "not installed"
    try:
        import pymupdf4llm

        ver_llm = getattr(pymupdf4llm, "__version__", "installed")
        pymupdf4llm_ok = True
        pymupdf4llm_detail = f"available (v{ver_llm})"
    except Exception as exc:
        pymupdf4llm_detail = f"unavailable ({exc})"

    pdftocairo = shutil.which("pdftocairo")
    pdftoppm = shutil.which("pdftoppm")
    poppler_bins = [name for name, found in (("pdftocairo", pdftocairo), ("pdftoppm", pdftoppm)) if found]
    poppler_ok = bool(poppler_bins)
    if poppler_ok:
        chosen = pdftocairo or pdftoppm or ""
        poppler_detail = f"available ({', '.join(poppler_bins)} -> {chosen})"
    else:
        poppler_detail = "not found in PATH (using PyMuPDF built-in raster fallback)"

    return {
        "pymupdf_ok": pymupdf_ok,
        "pymupdf_detail": pymupdf_detail,
        "pymupdf4llm_ok": pymupdf4llm_ok,
        "pymupdf4llm_detail": pymupdf4llm_detail,
        "poppler_ok": poppler_ok,
        "poppler_detail": poppler_detail,
    }


def _probe_terminal_environment() -> dict[str, Any]:
    stdout_tty = bool(sys.__stdout__ and sys.__stdout__.isatty())
    raw_renderer_env = os.environ.get("AURA_RENDERER", "").strip()
    renderer_override = raw_renderer_env.lower() if raw_renderer_env else "auto"
    term = os.environ.get("TERM", "") or "(unset)"
    term_program = os.environ.get("TERM_PROGRAM", "") or "(unset)"

    sixel_ok = False
    tgp_ok = False
    cell_size_str = "unknown"

    try:
        from aura.widgets.tgp_image import ensure_terminal_probed

        caps = ensure_terminal_probed(renderer_override)
        sixel_ok = bool(getattr(caps, "sixel", False))
        tgp_ok = bool(getattr(caps, "tgp", False))
        cs = getattr(caps, "cell_size", None)
        if cs is not None and getattr(cs, "width", 0) > 0 and getattr(cs, "height", 0) > 0:
            cell_size_str = f"{cs.width}x{cs.height} px"
    except Exception as exc:
        cell_size_str = f"probe failed ({exc})"

    if renderer_override == "tgp":
        effective_protocol = "Kitty TGP (forced via AURA_RENDERER=tgp)"
    elif renderer_override == "sixel":
        effective_protocol = "Sixel (forced via AURA_RENDERER=sixel)"
    elif renderer_override == "halfcell":
        effective_protocol = "Halfcell (forced via AURA_RENDERER=halfcell)"
    elif renderer_override == "unicode":
        effective_protocol = "Unicode (forced via AURA_RENDERER=unicode)"
    elif stdout_tty and sixel_ok:
        effective_protocol = "Sixel (auto-detected)"
    elif stdout_tty and tgp_ok:
        effective_protocol = "Kitty TGP (auto-detected)"
    elif stdout_tty:
        effective_protocol = "Halfcell (TTY fallback)"
    else:
        effective_protocol = "Halfcell / Unicode fallback (non-TTY stdout)"

    return {
        "stdout_tty": stdout_tty,
        "term": term,
        "term_program": term_program,
        "aura_renderer": raw_renderer_env or "auto (default)",
        "kitty_tgp": tgp_ok,
        "sixel": sixel_ok,
        "halfcell": True,
        "effective_protocol": effective_protocol,
        "cell_size": cell_size_str,
    }


def _describe_key_source(explicit_key: str, provider: str) -> tuple[str, str]:
    if explicit_key.strip():
        return mask_api_key(explicit_key), "config"
    env_var = ENV_API_KEY_MAP.get(provider, "")
    if env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return mask_api_key(env_val), f"env:{env_var}"
    return "(not set)", "none"


def collect_doctor_report(
    config: AppConfig | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Gather all diagnostic checks without performing any network calls."""
    if config is not None:
        cfg = deepcopy(config)
        active_lang = normalize_language(cfg.ui.language, default="en")
    else:
        cfg = AppConfig.load(config_path)
        if config_path is None and (not AppConfig.has_config_file() or cfg.load_error is not None):
            cfg.apply_env_provider_fallback()
        if cfg.source_path is not None:
            active_lang = normalize_language(cfg.ui.language, default="en")
        else:
            active_lang = get_language() if get_language() != "en" else normalize_language(cfg.ui.language, default="en")

    resolved_cfg_file = cfg.source_path or AppConfig.find_config_file(config_path) or get_config_file()
    state_db = get_state_db_path()
    index_dir = get_index_dir()

    ai_masked_key, ai_key_source = _describe_key_source(cfg.ai.api_key, cfg.ai.provider)
    emb_masked_key, emb_key_source = _describe_key_source(
        cfg.embedding.api_key, cfg.embedding.provider
    )

    return {
        "aura_version": __version__,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os_platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "ui_language": active_lang,
        "ui": {
            "language": active_lang,
            "language_label": language_label(active_lang),
            "theme": cfg.ui.theme,
        },
        "paths": {
            "config_dir": str(get_config_dir()),
            "config_file": str(resolved_cfg_file),
            "config_file_exists": Path(resolved_cfg_file).is_file(),
            "data_dir": str(get_data_dir()),
            "state_db": str(state_db),
            "state_db_exists": state_db.is_file(),
            "cache_dir": str(get_cache_dir()),
            "index_dir": str(index_dir),
            "index_dir_exists": index_dir.is_dir(),
        },
        "terminal": _probe_terminal_environment(),
        "sqlite": _probe_sqlite_capabilities(),
        "pdf": _probe_pdf_backends(),
        "config_load_error": cfg.load_error,
        "ai": {
            "provider": cfg.ai.provider,
            "model": cfg.ai.resolved_model,
            "api_base": cfg.ai.resolved_api_base or "(provider default)",
            "api_key_masked": ai_masked_key,
            "api_key_source": ai_key_source,
            "ready": cfg.is_ai_configured(),
        },
        "embedding": {
            "provider": cfg.embedding.provider,
            "model": cfg.embedding.resolved_model,
            "dimension": cfg.embedding.dimension,
            "api_base": cfg.embedding.resolved_api_base or "(provider default)",
            "api_key_masked": emb_masked_key,
            "api_key_source": emb_key_source,
            "ready": cfg.is_embedding_configured(),
        },
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format a collected doctor report into human-readable lines."""
    paths = report["paths"]
    term = report["terminal"]
    sq = report["sqlite"]
    pdf = report["pdf"]
    ai = report["ai"]
    emb = report["embedding"]

    cfg_state = "exists" if paths["config_file_exists"] else "not created yet"
    db_state = "exists" if paths["state_db_exists"] else "not created yet"
    ai_status = "READY" if ai["ready"] else "NOT CONFIGURED (set api_key in aura.toml or env)"
    emb_status = (
        "READY"
        if emb["ready"]
        else "NOT CONFIGURED (hybrid RAG will fall back to SQLite FTS5 keyword search)"
    )

    ui_info = report.get("ui", {})
    ui_lang = normalize_language(
        ui_info.get("language") or report.get("ui_language") or get_language(),
        default="en",
    )
    ui_lang_label = ui_info.get("language_label") or language_label(ui_lang)

    lines = [
        f"Aura Doctor (v{report['aura_version']})",
        "=" * 44,
        "",
        "[System]",
        f"  Python:         {report['python_version']} ({report['python_executable']})",
        f"  OS / Platform:  {report['os_platform']}",
        f"  UI language:    {ui_lang} ({ui_lang_label})",
        "",
        "[XDG & Storage Paths]",
        f"  config_dir:     {paths['config_dir']}",
        f"  config_file:    {paths['config_file']} ({cfg_state})",
        f"  data_dir:       {paths['data_dir']}",
        f"  state_db:       {paths['state_db']} ({db_state})",
        f"  cache_dir:      {paths['cache_dir']}",
        f"  index_dir:      {paths['index_dir']}",
        "",
        "[Terminal & Graphics]",
        f"  stdout TTY:     {'yes' if term['stdout_tty'] else 'no'}",
        f"  TERM:           {term['term']}",
        f"  TERM_PROGRAM:   {term['term_program']}",
        f"  AURA_RENDERER:  {term['aura_renderer']}",
        (
            f"  Protocols:      Kitty TGP={'detected' if term['kitty_tgp'] else 'no'}, "
            f"Sixel={'detected' if term['sixel'] else 'no'}, Halfcell=available"
        ),
        f"  Active mode:    {term['effective_protocol']}",
        f"  Cell size:      {term['cell_size']}",
        "",
        "[SQLite & Retrieval Backends]",
        f"  SQLite:         {sq['sqlite_version']}",
        f"  SQLite FTS5:    {sq['fts5_detail']}",
        f"  sqlite-vec:     {sq['sqlite_vec_detail']}",
        "",
        "[Document & Raster Backends]",
        f"  PyMuPDF:        {pdf['pymupdf_detail']}",
        f"  PyMuPDF4LLM:    {pdf['pymupdf4llm_detail']}",
        f"  Poppler:        {pdf['poppler_detail']}",
        "",
        "[AI & Embedding Readiness (offline check)]",
    ]
    if report["config_load_error"]:
        lines.append(f"  Config warning: {report['config_load_error']}")
    lines.extend(
        [
            (
                f"  AI provider:    {ai['provider']} ({ai['model']}) — {ai_status}"
            ),
            (
                f"  AI credentials: key={ai['api_key_masked']} "
                f"(source={ai['api_key_source']}), base={ai['api_base']}"
            ),
            (
                f"  Embedding:      {emb['provider']} ({emb['model']}, dim={emb['dimension']}) "
                f"— {emb_status}"
            ),
            (
                f"  Embedding key:  key={emb['api_key_masked']} "
                f"(source={emb['api_key_source']}), base={emb['api_base']}"
            ),
        ]
    )
    return "\n".join(lines)


def run_doctor(
    *,
    config: AppConfig | None = None,
    config_path: Path | None = None,
    stream: TextIO | None = None,
) -> int:
    """Print Aura's diagnostic report and return exit status ``0``."""
    out = stream if stream is not None else sys.stdout
    report = collect_doctor_report(config=config, config_path=config_path)
    print(format_doctor_report(report), file=out)
    return 0
