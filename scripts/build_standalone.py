"""Build script to package Aura as a standalone executable via PyInstaller."""

import os
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent


def build() -> None:
    args = [
        str(ROOT / "aura" / "__main__.py"),
        "--name=aura",
        "--onefile",
        "--console",
        f"--add-data={ROOT / 'aura' / 'styles' / 'app.tcss'}{os.pathsep}aura/styles",
        "--collect-all=litellm",
        "--collect-all=pymupdf",
        "--collect-all=sqlite_vec",
        "--collect-all=textual",
        "--collect-all=textual_image",
        "--collect-submodules=aura",
        "--collect-submodules=rich._unicode_data",
        "--hidden-import=aura",
        "--hidden-import=aura.app",
        "--hidden-import=aura.config",
        "--hidden-import=aura.pdf_engine",
        "--hidden-import=aura.ai_service",
        "--hidden-import=aura.rag",
        "--hidden-import=aura.vector_store",
        "--hidden-import=aura.chunker",
        "--hidden-import=aura.embedding",
        "--hidden-import=aura.session",
        "--hidden-import=aura.bookmarks",
        "--hidden-import=aura.recent_files",
        "--hidden-import=aura.paths",
        "--hidden-import=aura.storage",
        "--hidden-import=aura.exporter",
        "--hidden-import=aura.widgets",
        "--hidden-import=aura.widgets.pdf_viewer",
        "--hidden-import=aura.widgets.ai_sidebar",
        "--hidden-import=aura.widgets.toc_panel",
        "--hidden-import=aura.widgets.file_dialog",
        "--hidden-import=aura.widgets.search_dialog",
        "--hidden-import=aura.widgets.modals",
        "--hidden-import=litellm",
        "--hidden-import=pdf2image",
        "--hidden-import=platformdirs",
        "--hidden-import=pymupdf4llm",
        "--hidden-import=sqlite_vec",
        "--hidden-import=textual_image",
        f"--distpath={ROOT / 'dist'}",
        f"--workpath={ROOT / 'build'}",
        f"--specpath={ROOT}",
        "--clean",
    ]
    if "--debug" in sys.argv:
        args.append("--debug=all")

    PyInstaller.__main__.run(args)


if __name__ == "__main__":
    build()
