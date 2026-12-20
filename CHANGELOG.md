# Changelog

All notable changes to Aura are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-20

### Added

- **Reader Core & Multi-Format Support (Phase 2)**:
  - Jump history stack (`Ctrl+o` / `Ctrl+i`) tracking locations before TOC, bookmark, search, and go-to-page jumps.
  - Upgraded full-text search with case-sensitive and regex toggles, in-page keyword highlighting, `n` / `N` match navigation, and `Esc` highlight clearing.
  - Complete Vim navigation (`j` / `k` scrolling, `Ctrl+d` / `Ctrl+u` half-page scrolling, `gg` / `G` first/last page).
  - Image mode zoom controls (`+` / `-` / `0` / `f`).
  - Multi-format ebook support via PyMuPDF for **EPUB**, **MOBI**, **XPS**, and **CBZ** alongside PDF.
- **AI Reading Assistant & Hybrid RAG (Phase 3)**:
  - Hybrid retrieval combining SQLite FTS5 full-text search and `sqlite-vec` vector search with Reciprocal Rank Fusion (RRF), offline FTS5 fallback, and automatic index upgrades.
  - Clickable `[p.N]` citation jumps (`Ctrl+G` or inline links/pills) with collapsible source previews in `AISidebar`.
  - Multimodal `/vision` command sending rendered page images to vision-capable models.
  - Explicit AI context scope switcher (`Ctrl+S` / toolbar: Book / Chapter / Page), runtime provider/model switcher (`Ctrl+T` / `/model`), environment API key fallback (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`), first-run setup wizard, and live token usage display.
  - Multi-line chat input (`Shift+Enter` / `Ctrl+J`) and prompt history browsing (`↑` / `↓`, preserving unsent drafts).
- **Knowledge Management, Unified Storage, Themes & Distribution (Phase 4)**:
  - Bookmarks upgraded with notes and excerpts (`M`), pinned AI Q&A (`Ctrl+B`), and Obsidian / Logseq compatible Markdown export with YAML frontmatter (`E`, or `x` in the bookmark list).
  - Unified SQLite storage (`aura.db`) for bookmarks, sessions, messages, and recent files with automatic one-time migration from legacy JSON files.
  - Standard XDG directory layout via `platformdirs` (`config`, `data`, `cache`) plus `--paths` and `--clear-cache` CLI flags.
  - Custom `[ui]` / `[ui.colors]` themes, runtime `/theme` switching, and `[ui.keybindings]` action remapping.
  - Release distribution support with optional PyPI Trusted Publishing (`ENABLE_PYPI_PUBLISH`) and a Homebrew Formula template (`packaging/homebrew/aura.rb`).
- **Centered Layout, Two-Page Book Spread & Single-Page Image Continuous Scroll**:
  - Centered comfortable text width (`COMFORT`) and fit-to-page image defaults (`FIT-P`), unified `+`/`-`/`0`/`f` zoom, `H`/`L` horizontal panning, and `[ui]` layout config persistence.
  - Paginated two-page book spread (`d` / `D` toggles) with narrow-screen single-page fallback, full-height horizontal compression for spread and narrow single-page image views, and spread-aware bookmarks and AI context.
  - Single-page Image Mode intra-page vertical scrolling (`j`/`k`/`Ctrl+d`/`Ctrl+u`/`PageUp`/`PageDown`/`Home`/`End` and mouse wheel) and continuous scroll mode (`c`) with per-page horizontal centering, `FIT-W` (`100%`) viewport-width zoom cap, zero-CLS aspect-ratio placeholders, and scroll-anchor preservation across zoom, resize, and page boundaries.

### Performance

- **Frame-Synced Kitty TGP Rendering & Atomic Texture Swaps**:
  - Added `FastTGPRenderable` for one-time texture upload, lightweight virtual placement scaling (`U=1`), weakref-backed PNG pre-encoding, batched TGP writes, and atomic DEC Mode 2026 synchronized frame updates on `WriterThread`.
  - Switched Kitty TGP texture updates to single-batch atomic swaps and freed evicted continuous-scroll textures with `d=I`.
- **Full-Stack Performance Audit**:
  - **PDF Engine & Rendering**: Cached Poppler lookup, bounded LRU spread cache with 128 MiB combined image/spread byte cap, zero-copy `samples_mv` PIL construction outside `_doc_lock`, independent-handle search with pre-filtering, cached per-page Markdown reuse, and Sixel cached-resize cropping.
  - **RAG, Embeddings & SQLite**: Lazy-loaded `litellm.aembedding`, bounded concurrent remote embeddings with automatic sequential retry on 429 rate limits, single-transaction batch indexing, rank-then-join FTS5 queries, SQLite WAL `PRAGMA synchronous=NORMAL`, and consolidated atomic file writes in `aura/paths.py`.
  - **AI & Viewer**: Lazy-imported `litellm`, frozen streaming chunks, optimized SQLite session persistence, shared markup utilities (`aura/markup.py`), and viewer/UI rendering optimizations across `PDFViewer`, `AuraApp`, and modal dialogs.

### Fixed

- **Audit Hardening (AI, RAG, Engine & CLI)**:
  - Resolved streaming/compression races, RAG reconfiguration races, stream rollback, session rename reset, `Ctrl+D` keybinding priority, and dynamic XDG path resolution.
  - Hardened Rich/Textual markup escaping across TOC, dialogs, search highlights, and AI output; added search request IDs, CLI validation, and PyInstaller packaging fixes.
  - Aligned Ollama 768-dim embedding defaults, auto-healed corrupted index databases, fixed chunk overlap, and validated embedding responses.
  - Hardened `PDFEngine` zero-page and raster fallback guards, bidirectional continuous scroll, and zoom/jump-history edge cases.
- **UI, Scrollbar, TGP & Image Continuous Scroll Fixes**:
  - Added a slim, constant-height 1-column scrollbar (`_CleanScrollBarRender`) and instant non-animated drag/click scrolling (`_ReaderScrollContainer`); closed the synchronous frame window during continuous-scroll page eviction.
  - Isolated header/footer from sidebars, redesigned the AI session header, and reserved at least 20 viewer columns when both TOC and AI sidebars are open or resized.
  - Hardened TGP cache locking (reentrant PNG cache lock), protocol-range image ID wrapping (`[1, 2**32 - 1]`), retired-texture flushing on hide/unmount/errors, coalesced sidebar-drag renders, and aligned 1P/2P compressed prefetch and spread aspect-ratio calculations.
  - Preserved pre-resize scroll ratios, boundary-zoom separator offsets, prepend target pinning, and reflow scroll anchors in single-page continuous image mode; guarded Sixel hover probes and fixed `End` horizontal scrolling.

### Changed

- Added `mypy` static type checking (`uv run mypy aura`) to dev dependencies, CI, and Release verification workflows.
- Formatted the codebase with `ruff format` and eliminated timer/worker flakiness in CI tests.
- Updated `textual-image[textual]` minimum requirement to `>=0.14.4`.
- Bumped GitHub Actions workflow versions (`actions/checkout` v7, `astral-sh/setup-uv` v7, `actions/upload-artifact` v7, `actions/download-artifact` v8).

## [0.1.0] - 2026-12-13

### Added

- Initial Alpha release of Aura, a Textual-based TUI PDF reader with an integrated AI assistant.
- Text (Markdown via PyMuPDF4LLM) and terminal graphics image rendering (Kitty TGP / Sixel / Halfcell) with paginated and continuous text scrolling.
- Collapsible Table of Contents, full-text search, file browser, recent files, bookmarks, and per-book AI chat sessions powered by LiteLLM and local `sqlite-vec` RAG indexing.
- Async PDF opening, thread-safe LRU rendering caches, standalone PyInstaller build script, and GitHub Actions CI/Release workflows.

[0.2.0]: https://github.com/loveRyujin/Aura/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/loveRyujin/Aura/releases/tag/v0.1.0
