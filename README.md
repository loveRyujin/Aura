# Aura - TUI PDF Reader with AI Assistant

A modern terminal-based PDF reader built with [Textual](https://textual.textualize.io/), featuring an integrated AI assistant for analyzing and summarizing book content.

> **Status:** Alpha preview. Core features are usable, but the project is still evolving.
> **Note:** The author is still learning the related terminal graphics protocols.

## Features

- **Multi-Format Documents** - Read PDF, EPUB, MOBI, XPS, and CBZ files (with automatic image-mode switching for comics and clean text-mode restoration)
- **PDF Rendering** - Text mode (Markdown) and true-aspect-ratio image mode (Sixel / Kitty TGP / Halfcell / Unicode) with single-page or two-page spread (`d` / `D`), zoom/fit modes (`f`), and dark/sepia page recoloring (`i`)
- **Two Scroll Modes** - Paginated and continuous scrolling for both text and single-page image views, toggle with `c`
- **Command Palette & Help Overlay** - Fuzzy-search reader actions, TOC chapters, bookmarks, and quick AI commands with `Ctrl+P`, or open the filterable keybinding cheat-sheet with `?`
- **Smooth Navigation** - Vim scrolling (`j`/`k`/`Ctrl+d`/`Ctrl+u`/`gg`/`G`), jump history (`Ctrl+o`/`Ctrl+i`), and adjacent-page prefetch
- **Table of Contents** - Collapsible, resizable TOC panel extracted from document outline
- **Full-Text Search** - Case-sensitive and regex search with `/`, in-page highlighting, and `n`/`N` match navigation
- **AI Assistant** - Hybrid RAG (SQLite FTS5 + `sqlite-vec` with RRF), clickable `[p.N]` citation jumps with collapsible source previews, explicit scope switcher (Book / Chapter / Page), multimodal `/vision` Q&A, multi-line input, and prompt history
- **Session Management & Configuration** - Per-book chat sessions, runtime model switcher (`/model` / `Ctrl+T`), first-run setup wizard, environment API key fallback, and live token usage counter
- **Multi-LLM Support** - OpenAI, Anthropic, Ollama, and 100+ providers via LiteLLM
- **File Browser** - Open any PDF with the built-in file dialog
- **Recent Files** - Reopen recently viewed PDFs and keep reading progress
- **Bookmarks, Notes & Markdown Export** - Annotate pages with notes & excerpts (`M`), star AI Q&A (`Ctrl+B`), and export Obsidian / Logseq compatible Markdown (`E`)
- **Unified Storage & XDG Layout** - Local SQLite database (`aura.db`) for bookmarks, sessions, and recents with automatic legacy JSON migration and clean XDG config/data/cache separation (`--paths`, `--clear-cache`)
- **Custom Themes & Keybindings** - Switch built-in themes with `/theme`, define custom `[ui.colors]` palettes, and remap actions in `[ui.keybindings]`
- **Bilingual UI (English / 简体中文)** - Instant live language switching without restart via `F2`, `/lang [zh|en]`, or `Ctrl+P`, plus `--lang zh|en` CLI override and `[ui] language = "zh"` config persistence
- **Type-Checked & Ready to Distribute** - Verified with `ruff` and `mypy`, packaged via PyInstaller, Python wheel/sdist (PyPI Trusted Publishing), and Homebrew formula

## Requirements

- Python >= 3.13
- A terminal emulator (not an IDE console)
- Poppler utils (`pdftoppm` / `pdftocairo`) available in `PATH`

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd Aura

# Recommended (modern uv workflow)
uv sync --python 3.14

# Ensure Poppler is installed (Linux example)
sudo apt-get install -y poppler-utils

# Or with pip
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Method 1: with uv (no manual activate needed)
uv run aura path/to/file.pdf

# Start at a specific 1-based page (overrides saved session progress)
uv run aura path/to/file.pdf --page 42
uv run aura path/to/file.pdf -p 42

# Reopen the most recent existing document
uv run aura --resume
uv run aura -r

# Method 2: Python module
uv run python -m aura path/to/file.pdf

# Launch without file (use 'o' to open file browser)
uv run aura

# Launch with Simplified Chinese or English UI (overrides aura.toml)
uv run aura --lang zh path/to/file.pdf
uv run aura --lang en path/to/file.pdf

# Run environment, terminal graphics, SQLite/sqlite-vec, PDF/Poppler & AI diagnostics
uv run aura --doctor

# Inspect resolved XDG config / data / cache paths or clear retrieval cache
uv run aura --paths
uv run aura --clear-cache
```

## Build Standalone Executable

Package Aura as a single binary that runs without Python installed:

```bash
# Install build dependency (uv extra group)
uv sync --extra build

# Build the executable
uv run python scripts/build_standalone.py

# The binary is at dist/aura
./dist/aura path/to/file.pdf
```

## Build Python Packages

Build a source distribution and wheel for local verification:

```bash
uv build
```

## Keybindings

| Key              | Action                                        |
|------------------|-----------------------------------------------|
| `o`              | Open document (PDF / EPUB / MOBI / XPS / CBZ) |
| `t`              | Toggle TOC panel (filterable & tracks chapter)|
| `a`              | Toggle AI sidebar                             |
| `Ctrl+P`         | Open Command Palette (actions, chapters, bookmarks, AI) |
| `F2`             | Toggle UI language (English / 简体中文)       |
| `?`              | Open filterable keybindings & commands help   |
| `y`              | Copy selected text to clipboard               |
| `m`              | Toggle bookmark for current page              |
| `M`              | Edit bookmark title, note, excerpt & paragraphs |
| `B`              | Open bookmark list (`x` inside to export)     |
| `E`              | Export notes & pinned Q&A to Markdown         |
| `Ctrl+N`         | New chat session                              |
| `Ctrl+R`         | Rename current session                        |
| `Ctrl+D`         | Delete current session (when AI focused)      |
| `Ctrl+B`         | Pin / unpin latest AI answer for export       |
| `Ctrl+S`         | Cycle AI context scope (Book / Chapter / Page)|
| `Ctrl+T`         | Switch AI provider / model                    |
| `Ctrl+G`         | Jump to cited page from latest AI reply       |
| `Shift+Enter` / `Ctrl+J` | Insert newline in AI chat input       |
| `↑` / `↓` / `Tab` | Browse prompt history / complete `/` command |
| `v`              | Toggle view mode (text / image)               |
| `d` / `D`        | Toggle two-page spread layout / solo cover    |
| `c`              | Toggle scroll mode (paginated / continuous for text & 1P image) |
| `i`              | Cycle image recolor mode (none / dark / sepia)|
| `+` / `=` / `-`  | Zoom in / out (image) or adjust text width    |
| `0` / `f`        | Reset zoom / cycle fit modes (Fit-Page / Fit-Width / Fit-Height) |
| `H` / `L` (`Shift+←` / `Shift+→`) | Pan zoomed page left / right |
| `/`              | Search (live debounced, case-sensitive & regex) |
| `n` / `N`        | Next / previous search match (or next page)   |
| `Esc`            | Clear active search highlights                |
| `g` / `gg` / `G` | Go to page dialog / first page / last page    |
| `j` / `k`        | Scroll down / up                              |
| `Ctrl+d` / `Ctrl+u` | Half-page scroll down / up                 |
| `Ctrl+o` / `Ctrl+i` | Jump back / forward in history             |
| `←` / `h` / `b`  | Previous page                                 |
| `→` / `l`        | Next page                                     |
| `q`              | Quit                                          |

## Image Rendering

Aura supports terminal graphics protocols for higher-quality PDF rendering in image mode (`v`):

| Protocol  | Terminals                                |
|-----------|------------------------------------------|
| Kitty TGP | Kitty                                    |
| Sixel     | WezTerm, Windows Terminal 1.22+, iTerm2  |
| Halfcell  | Any terminal (fallback)                  |

The renderer is auto-detected. To force a specific one, set the `AURA_RENDERER` environment variable:

```bash
AURA_RENDERER=sixel aura book.pdf
AURA_RENDERER=tgp aura book.pdf
AURA_RENDERER=halfcell aura book.pdf
```

Under the hood, Aura rasterizes PDF pages through Poppler (`pdftocairo` / `pdftoppm`) via `pdf2image`, then renders them with terminal graphics protocols (Kitty TGP / Sixel / Halfcell). If Poppler-backed rendering is unavailable for a page, Aura falls back to the internal PyMuPDF raster path.

## AI Configuration

Create an `aura.toml` in the project directory or `~/.config/aura/aura.toml`:

**OpenAI (default):**

```toml
[ai]
provider = "openai"
model = "gpt-4o-mini"
api_key = "sk-..."
```

**Ollama (local, no API key needed):**

```toml
[ai]
provider = "ollama"
model = "llama3"        # or qwen2, mistral, gemma2, etc.
```

**Anthropic:**

```toml
[ai]
provider = "anthropic"
model = "claude-3-haiku-20240307"
api_key = "sk-ant-..."
```

The `provider` field controls how the model string is resolved. For Ollama, `api_base` defaults to `http://localhost:11434` and the `ollama/` prefix is auto-added (`gemini/` is auto-added for Gemini). If no `aura.toml` is present, Aura also detects `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY` environment variables automatically, or launches a first-run Setup Wizard when opening the AI sidebar. Press `Ctrl+T` (or type `/model`) at any time to switch models or save settings to your XDG config file (`aura --paths` prints exact locations).

See `config.example.toml` for all options.

Aura uses [LiteLLM](https://docs.litellm.ai/) under the hood, supporting 100+ LLM providers.

### AI Slash Commands

- `/summary` — Summarize the current page (or current chapter in Chapter scope)
- `/keypoints` — Extract key bullet points
- `/translate [lang]` — Translate content (default: Chinese ↔ English)
- `/explain <concept>` — Explain a concept in document context
- `/quiz` — Generate 3–5 quiz questions with answers
- `/vision [question]` — Analyze the rendered image of the current page (formulas, diagrams, scans)
- `/model` — Switch AI provider / model at runtime
- `/theme [name|list]` — Switch UI theme at runtime (e.g. `/theme nord`)
- `/lang [zh|en|list]` — Switch or toggle UI language at runtime (English / 简体中文)

## RAG Indexing

Aura automatically builds a local hybrid retrieval index (SQLite FTS5 + `sqlite-vec` fused via Reciprocal Rank Fusion) the first time you open a document. While indexing runs in the background, `Page` and `Chapter` scope queries as well as page/vision slash commands (`/summary`, `/keypoints`, `/translate`, `/quiz`, `/vision`) remain immediately usable (and `Book` scope gracefully answers from the current page until indexing completes). Later opens of the same file reuse the local index automatically.

If the document changes, Aura detects the change and rebuilds the index before allowing new questions. If RAG indexing fails (or when querying offline), Aura falls back cleanly to FTS5 keyword matches or current-page Q&A so you can keep asking questions.

## Storage, Themes & Distribution

Aura follows standard XDG directories (via `platformdirs`):
- **Config**: `$XDG_CONFIG_HOME/aura/aura.toml` (also reads `./aura.toml` and legacy `~/.config/aura/aura.toml`)
- **Persistent Data**: `$XDG_DATA_HOME/aura/aura.db` (unified SQLite storage for bookmarks, notes, sessions, and recent files, automatically migrating legacy JSON files once on startup)
- **Clearable Cache**: `$XDG_CACHE_HOME/aura/indexes/` (hybrid FTS5 + vector retrieval indexes; clear anytime with `aura --clear-cache`)

Customize UI language (`[ui] language = "zh"` or `"en"`), themes, and bindings in `aura.toml` under `[ui]`, `[ui.colors]`, and `[ui.keybindings]` (see [config.example.toml](config.example.toml)).

In the bookmark list (`B`), `Enter` jumps to the selected bookmark, `e` edits its title/note/excerpt, `d` removes it, and `x` opens the Markdown export dialog.

For quality checks and release automation:
- `uv run ruff check aura tests && uv run mypy aura && uv run pytest -q`
- Releases attach cross-platform binaries, `SHA256SUMS.txt`, a rendered Homebrew formula ([packaging/homebrew/aura.rb](packaging/homebrew/aura.rb)), and optionally publish to PyPI when repository variable `ENABLE_PYPI_PUBLISH` is set to `true`.

## Tech Stack

- **[Textual](https://textual.textualize.io/)** - Modern Python TUI framework
- **[PyMuPDF](https://pymupdf.readthedocs.io/)** - High-performance PDF parsing
- **[PyMuPDF4LLM](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/)** - PDF to Markdown conversion
- **[textual-image](https://github.com/lnqs/textual-image)** - Terminal graphics protocol support (Sixel / Kitty TGP / Halfcell)
- **[LiteLLM](https://docs.litellm.ai/)** - Unified LLM API gateway
