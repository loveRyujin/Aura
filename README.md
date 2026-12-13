# Aura - TUI PDF Reader with AI Assistant

A modern terminal-based PDF reader built with [Textual](https://textual.textualize.io/), featuring an integrated AI assistant for analyzing and summarizing book content.

> **Status:** Alpha preview. Core features are usable, but the project is still evolving.
> **Note:** The author is still learning the related terminal graphics protocols.

## Features

- **Multi-Format Documents** - Read PDF, EPUB, MOBI, XPS, and CBZ files
- **PDF Rendering** - Text mode (Markdown) and image mode (Sixel / Kitty TGP / Halfcell) with zoom controls
- **Two Scroll Modes** - Paginated (classic single-page) and continuous scrolling, toggle with `c`
- **Smooth Navigation** - Vim scrolling (`j`/`k`/`Ctrl+d`/`Ctrl+u`/`gg`/`G`), jump history (`Ctrl+o`/`Ctrl+i`), and adjacent-page prefetch
- **Table of Contents** - Collapsible, resizable TOC panel extracted from document outline
- **Full-Text Search** - Case-sensitive and regex search with `/`, in-page highlighting, and `n`/`N` match navigation
- **AI Assistant** - Hybrid RAG (SQLite FTS5 + `sqlite-vec` with RRF), clickable `[p.N]` citation jumps with collapsible source previews, explicit scope switcher (Book / Chapter / Page), multimodal `/vision` Q&A, multi-line input, and prompt history
- **Session Management & Configuration** - Per-book chat sessions, runtime model switcher (`/model` / `Ctrl+T`), first-run setup wizard, environment API key fallback, and live token usage counter
- **Multi-LLM Support** - OpenAI, Anthropic, Ollama, and 100+ providers via LiteLLM
- **File Browser** - Open any PDF with the built-in file dialog
- **Recent Files** - Reopen recently viewed PDFs and keep reading progress
- **Bookmarks** - Save important pages and jump back to them quickly
- **Standalone Build** - Package as a single executable with PyInstaller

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

# Method 2: Python module
uv run python -m aura path/to/file.pdf

# Launch without file (use 'o' to open file browser)
uv run aura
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
| `t`              | Toggle TOC panel                              |
| `a`              | Toggle AI sidebar                             |
| `m`              | Toggle bookmark for current page              |
| `M`              | Edit current bookmark title                   |
| `B`              | Open bookmark list                            |
| `Ctrl+N`         | New chat session                              |
| `Ctrl+R`         | Rename current session                        |
| `Ctrl+D`         | Delete current session (when AI focused)      |
| `Ctrl+S`         | Cycle AI context scope (Book / Chapter / Page)|
| `Ctrl+T`         | Switch AI provider / model                    |
| `Ctrl+G`         | Jump to cited page from latest AI reply       |
| `Shift+Enter` / `Ctrl+J` | Insert newline in AI chat input       |
| `↑` / `↓`        | Browse prompt history in AI chat input        |
| `v`              | Toggle view mode (text / image)               |
| `c`              | Toggle scroll mode (page / scroll)            |
| `+` / `=` / `-`  | Zoom in / out (image mode)                    |
| `0` / `f`        | Reset zoom / toggle fit width or height       |
| `/`              | Search (case-sensitive & regex options)       |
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

The `provider` field controls how the model string is resolved. For Ollama, `api_base` defaults to `http://localhost:11434` and the `ollama/` prefix is auto-added (`gemini/` is auto-added for Gemini). If no `aura.toml` is present, Aura also detects `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY` environment variables automatically, or launches a first-run Setup Wizard when opening the AI sidebar. Press `Ctrl+T` (or type `/model`) at any time to switch models or save settings to `~/.config/aura/aura.toml`.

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

## RAG Indexing

Aura automatically builds a local hybrid retrieval index (SQLite FTS5 + `sqlite-vec` fused via Reciprocal Rank Fusion) the first time you open a document. While indexing is running, AI questions are disabled and the sidebar shows progress. Once complete, later opens of the same file reuse the local index automatically.

If the document changes, Aura detects the change and rebuilds the index before allowing new questions. If RAG indexing fails (or when querying offline), Aura falls back cleanly to FTS5 keyword matches or current-page Q&A so you can keep asking questions.

In the bookmark list, `Enter` jumps to the selected bookmark, `e` edits its title, and `d` removes it.

## Tech Stack

- **[Textual](https://textual.textualize.io/)** - Modern Python TUI framework
- **[PyMuPDF](https://pymupdf.readthedocs.io/)** - High-performance PDF parsing
- **[PyMuPDF4LLM](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/)** - PDF to Markdown conversion
- **[textual-image](https://github.com/lnqs/textual-image)** - Terminal graphics protocol support (Sixel / Kitty TGP / Halfcell)
- **[LiteLLM](https://docs.litellm.ai/)** - Unified LLM API gateway
