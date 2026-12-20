"""Central bilingual (English / Simplified Chinese) localization foundation for Aura."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "zh")

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "zh": "简体中文",
}

_EN_ALIASES: frozenset[str] = frozenset(
    {
        "en",
        "en-us",
        "en_us",
        "en-gb",
        "en_gb",
        "eng",
        "english",
        "英文",
        "英语",
    }
)

_ZH_ALIASES: frozenset[str] = frozenset(
    {
        "zh",
        "zh-cn",
        "zh_cn",
        "zh-hans",
        "zh_hans",
        "zh-hans-cn",
        "zh_hans_cn",
        "zh-sg",
        "zh_sg",
        "cn",
        "chs",
        "chi",
        "zho",
        "chinese",
        "simplified chinese",
        "简体",
        "中文",
        "简体中文",
        "汉语",
    }
)

_LOCK = threading.RLock()
_current_language: str = "en"


def parse_language(value: str | None) -> str | None:
    """Parse *value* into ``'en'`` or ``'zh'``, or return ``None`` if unrecognized."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned in _EN_ALIASES:
        return "en"
    if cleaned in _ZH_ALIASES:
        return "zh"

    # Support POSIX locale strings such as "en_US.UTF-8" or "zh_CN.utf8@euro".
    base = cleaned.split("@", 1)[0].split(".", 1)[0].strip()
    if base != cleaned:
        if base in _EN_ALIASES:
            return "en"
        if base in _ZH_ALIASES:
            return "zh"
    return None


def is_valid_language(value: str | None) -> bool:
    """Return ``True`` if *value* maps to a supported language code."""
    return parse_language(value) is not None


def normalize_language(
    value: str | None,
    *,
    default: str = "en",
    strict: bool = False,
) -> str:
    """Normalize *value* to ``'en'`` or ``'zh'``.

    Falls back to *default* (normalized, or ``'en'``) for configuration resilience
    unless ``strict=True``, in which case ``ValueError`` is raised on unknown values.
    """
    parsed = parse_language(value)
    if parsed is not None:
        return parsed
    if strict:
        raise ValueError(f"Unsupported language: {value!r}")
    fallback = parse_language(default)
    return fallback if fallback is not None else "en"


def get_language() -> str:
    """Return the active UI language code (``'en'`` or ``'zh'``)."""
    with _LOCK:
        return _current_language


def set_language(lang: str) -> str:
    """Normalize and set the active UI language, returning the normalized code."""
    normalized = normalize_language(lang, default="en")
    with _LOCK:
        global _current_language
        _current_language = normalized
        return _current_language


def toggle_language() -> str:
    """Toggle the active UI language between ``'en'`` and ``'zh'`` and return the new code."""
    with _LOCK:
        global _current_language
        _current_language = "zh" if _current_language == "en" else "en"
        return _current_language


def is_zh() -> bool:
    """Return ``True`` when the active UI language is Simplified Chinese (``'zh'``)."""
    return get_language() == "zh"


def language_label(lang: str | None = None) -> str:
    """Return human-readable display label (e.g. ``'English'`` / ``'简体中文'``)."""
    code = normalize_language(lang) if lang is not None else get_language()
    return LANGUAGE_LABELS.get(code, code)


def _safe_format(template: str, fallback_en: str, kwargs: Mapping[str, Any]) -> str:
    """Format *template* with *kwargs* without raising on missing/malformed placeholders."""
    if not kwargs:
        return template
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError, ValueError):
        if fallback_en and fallback_en != template:
            try:
                return fallback_en.format(**kwargs)
            except (KeyError, IndexError, ValueError):
                pass
        return template


# ── Built-in bilingual catalog: key -> (English, 简体中文) ───────

_CATALOG: dict[str, tuple[str, str]] = {
    # ── App, Viewer, Dialog & AI Sidebar Bindings ────────────────
    "binding.quit": ("Quit", "退出"),
    "binding.open_file": ("Open", "打开"),
    "binding.toggle_toc": ("TOC", "目录"),
    "binding.toggle_ai": ("AI", "AI 助手"),
    "binding.toggle_view": ("View", "视图"),
    "binding.toggle_layout": ("Spread", "双页"),
    "binding.toggle_cover_page": ("Cover", "封面"),
    "binding.toggle_scroll": ("Scroll", "滚动"),
    "binding.cycle_image_recolor": ("Recolor", "色调"),
    "binding.search": ("Search", "搜索"),
    "binding.g_prefix": ("Go to", "跳页"),
    "binding.last_page": ("Last Page", "末页"),
    "binding.toggle_bookmark": ("Bookmark", "书签"),
    "binding.edit_bookmark": ("Edit Note", "批注"),
    "binding.show_bookmarks": ("Bookmarks", "书签栏"),
    "binding.yank_selection": ("Copy", "复制"),
    "binding.export_notes": ("Export", "导出"),
    "binding.show_help": ("Help", "帮助"),
    "binding.toggle_language": ("Lang", "语言"),
    "binding.next_page": ("Next", "下页"),
    "binding.prev_page": ("Prev", "上页"),
    "binding.next_match_or_page": ("Next", "下一处"),
    "binding.prev_match": ("Prev Match", "上一处"),
    "binding.clear_search": ("Clear Search", "清除搜索"),
    "binding.scroll_down": ("Down", "下滚"),
    "binding.scroll_up": ("Up", "上滚"),
    "binding.half_page_down": ("Half Down", "半页下"),
    "binding.half_page_up": ("Half Up", "半页上"),
    "binding.page_down": ("Page Down", "下一页"),
    "binding.page_up": ("Page Up", "上一页"),
    "binding.jump_back": ("Back", "后退"),
    "binding.jump_forward": ("Forward", "前进"),
    "binding.zoom_in": ("Zoom+", "放大"),
    "binding.zoom_out": ("Zoom-", "缩小"),
    "binding.zoom_reset": ("Zoom 100%", "重置缩放"),
    "binding.toggle_fit_mode": ("Fit W/H", "适应宽/高"),
    "binding.pan_left": ("Pan Left", "左移"),
    "binding.pan_right": ("Pan Right", "右移"),
    "binding.ai_cancel_stream": ("Cancel", "取消"),
    "binding.ai_clear_chat": ("Clear", "清空"),
    "binding.ai_new_session": ("New Session", "新会话"),
    "binding.ai_rename_session": ("Rename Session", "重命名"),
    "binding.ai_delete_session": ("Delete Session", "删除会话"),
    "binding.ai_cycle_scope": ("Scope", "范围"),
    "binding.ai_switch_model": ("Model", "模型"),
    "binding.ai_jump_citation": ("Jump Cite", "跳转引用"),
    "binding.ai_pin_message": ("Pin Q&A", "收藏问答"),
    "binding.cancel": ("Cancel", "取消"),
    "binding.close": ("Close", "关闭"),
    "binding.save": ("Save", "保存"),
    "binding.edit": ("Edit", "编辑"),
    "binding.delete": ("Delete", "删除"),
    "binding.export": ("Export", "导出"),
    "binding.filter": ("Filter", "筛选"),
    "binding.hidden": ("Hidden", "隐藏文件"),
    "binding.parent_directory": ("Parent Directory", "上级目录"),
    "binding.case": ("Case", "区分大小写"),
    "binding.regex": ("Regex", "正则"),
    "binding.top": ("Top", "顶部"),
    "binding.bottom": ("Bottom", "底部"),
    # ── App Title, Lifecycle & Notifications ─────────────────────
    "app.title": ("Aura PDF Reader", "Aura 文档阅读器"),
    "app.opening_file": ("Opening {name}...", "正在打开 {name}..."),
    "app.config_error_title": ("Configuration Error", "配置错误"),
    "app.invalid_theme_config": (
        "Invalid theme configuration: {error}",
        "主题配置无效: {error}",
    ),
    "app.no_recent_documents": (
        "No recent documents found to resume.",
        "未找到可恢复的最近阅读文档。",
    ),
    "app.encrypted_pdf_title": ("Encrypted Document", "加密文档"),
    "app.encrypted_pdf_msg": (
        "Cannot open password-protected PDF '{name}'. Remove the password first.",
        "无法打开受密码保护的 PDF「{name}」，请先移除密码。",
    ),
    "app.open_pdf_failed": ("Failed to open PDF: {error}", "打开文档失败: {error}"),
    "app.no_document_loaded": ("No document loaded.", "当前未加载文档。"),
    "app.no_pdf_loaded": ("No PDF loaded.", "当前未加载 PDF。"),
    "app.index_building_fallback": (
        "Index still building — answering from current page context",
        "检索索引构建中 — 先基于当前页内容回答",
    ),
    "app.cited_page_out_of_range": (
        "Cited page p.{page} is out of range.",
        "引用的页码 p.{page} 超出文档范围。",
    ),
    "app.themes_list": ("Themes: {themes}", "可用主题: {themes}"),
    "app.unknown_theme": (
        "Unknown theme '{name}'. Use /theme list.",
        "未知主题「{name}」。请使用 /theme list 查看列表。",
    ),
    "app.theme_switched": ("Switched theme to {name}.", "已切换主题为 {name}。"),
    "app.theme_switched_save_failed": (
        "Switched theme to {name} (failed to save config: {error}).",
        "已切换主题为 {name}（保存配置失败: {error}）。",
    ),
    "app.language_current": (
        "Current language: {label} ({code}). Usage: /lang [en|zh]",
        "当前语言: {label} ({code})。用法: /lang [en|zh]",
    ),
    "app.language_unknown": (
        "Unknown language '{name}'. Supported: en, zh.",
        "未知语言「{name}」。支持: en, zh。",
    ),
    "app.language_switched": (
        "Switched language to {label}.",
        "界面语言已切换为 {label}。",
    ),
    "app.language_switched_save_failed": (
        "Switched language to {label} (failed to save config: {error}).",
        "界面语言已切换为 {label}（保存配置失败: {error}）。",
    ),
    "app.qa_pinned": (
        "Pinned Q&A for Markdown export.",
        "已收藏该问答（用于 Markdown 导出）。",
    ),
    "app.qa_unpinned": (
        "Unpinned Q&A for Markdown export.",
        "已取消收藏该问答。",
    ),
    "app.save_config_failed": (
        "Failed to save config: {error}",
        "保存配置失败: {error}",
    ),
    "app.model_switched_saved": (
        "Model switched to {model} (saved to {filename}).",
        "模型已切换为 {model}（已保存至 {filename}）。",
    ),
    "app.model_switched": (
        "Model switched to {model}.",
        "模型已切换为 {model}。",
    ),
    "app.no_session_to_rename": (
        "No active session to rename.",
        "当前没有可重命名的会话。",
    ),
    "app.session_renamed": (
        "Renamed session to '{title}'.",
        "会话已重命名为「{title}」。",
    ),
    "app.no_session_to_delete": (
        "No active session to delete.",
        "当前没有可删除的会话。",
    ),
    "app.session_deleted": (
        "Deleted session '{title}'.",
        "已删除会话「{title}」。",
    ),
    "app.bookmark_added": ("Bookmarked p.{page}.", "已为第 {page} 页添加书签。"),
    "app.bookmark_removed": (
        "Removed bookmark from p.{page}.",
        "已移除第 {page} 页的书签。",
    ),
    "app.bookmark_note_saved": (
        "Saved note for p.{page}.",
        "已保存第 {page} 页的阅读批注。",
    ),
    "app.no_text_selected": ("No text selected", "未选中任何文本"),
    "app.copied_selection": (
        "Copied selection to clipboard.",
        "已将选中文本复制到剪贴板。",
    ),
    "app.image_recolor": ("Image recolor: {mode}", "图像色调: {mode}"),
    "app.ai_in_progress": (
        "AI response already in progress.",
        "AI 正在回复中，请稍候。",
    ),
    "app.export_failed": ("Export failed: {error}", "导出失败: {error}"),
    "app.export_succeeded": (
        "Exported notes to {path}.",
        "已将笔记导出至 {path}。",
    ),
    "app.spread_narrow_fallback": (
        "Spread layout enabled (requires ≥{min_width} columns; using single page until widened).",
        "已开启双页视图（需至少 {min_width} 列宽，当前窗口较窄暂以单页显示）。",
    ),
    "app.enable_spread_first": (
        "Enable spread layout (d) first.",
        "请先开启双页并排视图 (d)。",
    ),
    "app.continuous_requires_single": (
        "Continuous scroll is only available in single-page layout (press d for single page).",
        "连续滚动仅支持单页视图（请按 d 切换为单页）。",
    ),
    # ── PDFViewer & PageIndicator ────────────────────────────────
    "viewer.welcome": (
        "Press [b]o[/b] to open a document",
        "按 [b]o[/b] 打开文档",
    ),
    "viewer.loading_pdf": ("Loading PDF...", "正在加载文档..."),
    "viewer.loading_page": ("Loading page...", "正在加载页面..."),
    "viewer.empty_document": ("Document has no pages", "文档没有可显示的页面"),
    "viewer.no_file_loaded": ("No file loaded", "未加载文件"),
    "viewer.scanned_page_hint": (
        "> *No extractable text on this page — press `v` for Image Mode or ask AI with `/vision`.*",
        "> *本页无可提取文本 — 按 `v` 切换图像模式，或输入 `/vision` 让 AI 识别页面图像。*",
    ),
    "viewer.page_sep": (
        "── Page {page} / {total} ──",
        "── 第 {page} / {total} 页 ──",
    ),
    "viewer.page_single": (
        "Page {page}/{total} ({pct}%)",
        "第 {page}/{total} 页 ({pct}%)",
    ),
    "viewer.page_range": (
        "Pages {start}-{end}/{total} ({pct}%)",
        "第 {start}-{end}/{total} 页 ({pct}%)",
    ),
    "viewer.hint_text": (
        "[v]view [d]spread [c]scroll",
        "[v]视图 [d]双页 [c]滚动",
    ),
    "viewer.hint_image": (
        "[v]view [d]spread [c]scroll [f]fit",
        "[v]视图 [d]双页 [c]滚动 [f]适应",
    ),
    "viewer.status_view_text": ("[v]text", "[v]文本"),
    "viewer.status_view_image": ("[v]image", "[v]图像"),
    "viewer.status_layout_1p": ("[d]1P", "[d]单页"),
    "viewer.status_layout_2p": ("[d]2P", "[d]双页"),
    "viewer.status_scroll_page": ("[c]page", "[c]翻页"),
    "viewer.status_scroll_continuous": ("[c]scroll", "[c]连续"),
    "viewer.status_fit": ("[f]fit", "[f]适应"),
    "viewer.mode_txt": ("TXT", "文本"),
    "viewer.scroll_page": ("PAGE", "翻页"),
    "viewer.scroll_continuous": ("SCROLL", "连续"),
    "viewer.layout_1p": ("1P", "单页"),
    "viewer.layout_2p": ("2P", "双页"),
    "viewer.layout_2p_cover": ("2P·C", "双页·封面"),
    "viewer.layout_2p_fallback": ("2P→1P", "双页→单页"),
    "viewer.bookmark_badge": ("BM", "书签"),
    "viewer.recolor.none": ("none", "原色"),
    "viewer.recolor.dark": ("dark", "暗色"),
    "viewer.recolor.sepia": ("sepia", "护眼"),
    "viewer.recolor_badge.dark": ("DARK", "暗色"),
    "viewer.recolor_badge.sepia": ("SEPIA", "护眼"),
    "viewer.fit_text": ("FIT", "适宽"),
    "viewer.fit_page": ("FIT-P", "整页"),
    "viewer.fit_width": ("FIT-W", "适宽"),
    "viewer.fit_height": ("FIT-H", "适高"),
    # ── TOCPanel ─────────────────────────────────────────────────
    "toc.title": ("Table of Contents", "目录"),
    "toc.root": ("TOC", "目录"),
    "toc.filter_placeholder": ("Filter TOC...", "筛选目录..."),
    "toc.empty": ("(No table of contents)", "（暂无目录）"),
    "toc.no_matches": ("(No matching entries)", "（无匹配章节）"),
    "toc.clear_filter": ("Clear filter", "清除筛选"),
    "toc.to_tree": ("To tree", "进入目录树"),
    # ── FileDialog ───────────────────────────────────────────────
    "file_dialog.title": ("Open Document", "打开文档"),
    "file_dialog.hint": (
        "Select a PDF / EPUB / MOBI / XPS / CBZ file (Backspace: parent, Ctrl+H: hidden, Esc: cancel)",
        "选择 PDF / EPUB / MOBI / XPS / CBZ 文件（Backspace: 上级, Ctrl+H: 隐藏文件, Esc: 取消）",
    ),
    "file_dialog.up_btn": ("↑ Up", "↑ 上级"),
    "file_dialog.home_btn": ("~ Home", "~ 主目录"),
    "file_dialog.path_placeholder": (
        "Enter directory or document path...",
        "输入目录或文档路径...",
    ),
    "file_dialog.show_hidden": ("Show hidden", "显示隐藏文件"),
    "file_dialog.recent_title": ("Recent Files", "最近打开"),
    "file_dialog.dir_not_found": (
        "Directory not found: {path}",
        "未找到目录: {path}",
    ),
    "file_dialog.invalid_path": ("Invalid path: {path}", "无效路径: {path}"),
    "file_dialog.unsupported_format": (
        "Unsupported document format: {name}",
        "不支持的文档格式: {name}",
    ),
    "file_dialog.path_not_found": (
        "Path not found: {path}",
        "路径不存在: {path}",
    ),
    # ── SearchDialog ─────────────────────────────────────────────
    "search.title": ("Search in Document", "文档内搜索"),
    "search.placeholder": ("Type to search...", "输入关键词搜索..."),
    "search.case_sensitive": ("Case sensitive (Alt+C)", "区分大小写 (Alt+C)"),
    "search.regex": ("Regex (Alt+R)", "正则表达式 (Alt+R)"),
    "search.searching": ("Searching...", "正在搜索..."),
    "search.no_matches": ("No matches found", "未找到匹配结果"),
    "search.one_match": ("1 match", "1 处匹配"),
    "search.many_matches": ("{count} matches", "{count} 处匹配"),
    "search.focus_results": ("Results", "结果列表"),
    # ── Modals (Bookmarks, EditNote, Export, GoTo, Session, Model) ─
    "modal.save": ("Save", "保存"),
    "modal.cancel": ("Cancel", "取消"),
    "modal.export": ("Export", "导出"),
    "modal.apply": ("Apply", "应用"),
    "modal.delete": ("Delete", "删除"),
    "modal.bookmarks.title": (
        "Bookmarks (Enter: jump, e: note/edit, d: delete, x: export)",
        "书签列表（Enter: 跳转, e: 编辑批注, d: 删除, x: 导出）",
    ),
    "modal.bookmarks.empty": (
        "No bookmarks for this document yet.",
        "当前文档暂无书签。",
    ),
    "modal.bookmarks.note_tag": ("note", "批注"),
    "modal.edit_bookmark.heading": (
        "Bookmark & Reading Note",
        "书签与阅读批注",
    ),
    "modal.edit_bookmark.title_label": ("Title:", "标题:"),
    "modal.edit_bookmark.note_label": ("Note:", "阅读笔记:"),
    "modal.edit_bookmark.note_placeholder": (
        "Write reading notes or takeaways...",
        "记录阅读笔记、思考或要点...",
    ),
    "modal.edit_bookmark.paragraphs_label": (
        "Page paragraphs (Enter/Space to toggle into excerpt):",
        "本页段落（按 Enter/Space 勾选加入摘录）:",
    ),
    "modal.edit_bookmark.toggle_paragraph": ("Toggle Paragraph", "切换段落摘录"),
    "modal.edit_bookmark.excerpt_label": (
        "Excerpt / Quote (optional):",
        "原文摘录 / 引用（可选）:",
    ),
    "modal.edit_bookmark.excerpt_placeholder": (
        "Quoted passage from this page...",
        "摘录本页原文段落...",
    ),
    "modal.edit_bookmark.title_empty_error": (
        "Bookmark title cannot be empty.",
        "书签标题不能为空。",
    ),
    "modal.export.title": (
        "Export Notes & Q&A (Markdown)",
        "导出笔记与问答 (Markdown)",
    ),
    "modal.export.summary": (
        "Bookmarks/notes: {bookmarks_count}  |  Pinned Q&A: {pinned_qa_count}/{total_qa_count}",
        "书签/批注: {bookmarks_count}  |  已收藏问答: {pinned_qa_count}/{total_qa_count}",
    ),
    "modal.export.path_label": (
        "Output path (Obsidian / Logseq compatible):",
        "导出路径（兼容 Obsidian / Logseq）:",
    ),
    "modal.export.include_bookmarks": (
        "Include bookmarks and reading notes",
        "包含书签与阅读批注",
    ),
    "modal.export.only_pinned_qa": (
        "Export pinned AI Q&A only (uncheck for all Q&A)",
        "仅导出已收藏的 AI 问答（取消勾选则导出全部问答）",
    ),
    "modal.export.path_empty_error": (
        "Output path cannot be empty.",
        "导出路径不能为空。",
    ),
    "modal.goto.label": (
        "Go to page (1-{total}):",
        "跳转到页码 (1-{total}):",
    ),
    "modal.goto.placeholder": ("Page number", "输入页码"),
    "modal.goto.range_error": (
        "Page must be 1-{total}",
        "页码必须在 1-{total} 之间",
    ),
    "modal.goto.invalid_number": (
        "Enter a valid number",
        "请输入有效的数字",
    ),
    "modal.rename_session.label": ("Rename session:", "重命名会话:"),
    "modal.delete_session.prompt": (
        "Delete session '{title}'?",
        "确定删除会话「{title}」？",
    ),
    "modal.delete_session.hint": (
        "Press Y to delete or Esc/N to cancel.",
        "按 Y 确认删除，按 Esc/N 取消。",
    ),
    "modal.model.title_wizard": ("AI Setup Wizard", "AI 初始配置向导"),
    "modal.model.title_switch": ("Switch AI Model", "切换 AI 模型"),
    "modal.model.first_run_hint": (
        "No aura.toml or API key env var detected (OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY). Configure a provider or choose ollama for local models.",
        "未检测到 aura.toml 或 API 密钥环境变量（OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY）。请配置服务商，或选择 ollama 使用本地模型。",
    ),
    "modal.model.provider_label": ("Provider:", "服务商:"),
    "modal.model.model_label": ("Model:", "模型:"),
    "modal.model.api_key_label": ("API Key:", "API 密钥:"),
    "modal.model.api_base_label": ("API Base:", "API 地址:"),
    "modal.model.default_placeholder": ("Default: {value}", "默认: {value}"),
    "modal.model.model_examples": (
        "e.g. gpt-4o-mini, claude-3-haiku-20240307, llama3",
        "例如 gpt-4o-mini, claude-3-haiku-20240307, llama3",
    ),
    "modal.model.key_ollama": (
        "Not needed for local Ollama",
        "本地 Ollama 无需密钥",
    ),
    "modal.model.key_from_env": (
        "Using {env_var} from environment (or enter key)",
        "当前使用环境变量 {env_var}（也可手动输入）",
    ),
    "modal.model.key_enter_or_env": (
        "Enter API key (or set {env_var})",
        "输入 API 密钥（或设置环境变量 {env_var}）",
    ),
    "modal.model.key_optional": (
        "API key (optional for Ollama / env vars)",
        "API 密钥（Ollama 或已设环境变量时可选）",
    ),
    "modal.model.base_optional": (
        "Optional custom endpoint URL",
        "可选的自定义接口地址",
    ),
    "modal.model.save_to_path": ("Save to {path}", "保存到 {path}"),
    "modal.model.provider_empty_error": (
        "Provider cannot be empty.",
        "服务商不能为空。",
    ),
    "modal.model.model_empty_error": (
        "Model cannot be empty.",
        "模型名称不能为空。",
    ),
    # ── AISidebar, AIService & Slash Commands ────────────────────
    "ai.header_title": ("AI Assistant", "AI 助手"),
    "ai.default_session_bar": ("Chat 1 ▾", "对话 1 ▾"),
    "ai.no_session": ("No session", "无会话"),
    "ai.new_chat": ("New Chat", "新对话"),
    "ai.ai_chat": ("AI Chat", "AI 对话"),
    "ai.session_msgs": ("{count} msgs", "{count} 条消息"),
    "ai.btn_new": ("+New", "+新建"),
    "ai.btn_rename": ("Rename", "重命名"),
    "ai.btn_delete": ("Del", "删除"),
    "ai.btn_clear": ("Clear", "清空"),
    "ai.scope.book": ("Book", "全书"),
    "ai.scope.chapter": ("Chapter", "章节"),
    "ai.scope.page": ("Page", "当前页"),
    "ai.scope_btn": ("Scope: {scope} [^S]", "范围: {scope} [^S]"),
    "ai.model_btn": ("Model: {model} [^T]", "模型: {model} [^T]"),
    "ai.empty_prompt": (
        "Ask a question or try a quick prompt:",
        "输入问题，或点击下方快捷提问:",
    ),
    "ai.quick_prompt.summarize": (
        "Summarize the document",
        "总结这篇文档的核心内容",
    ),
    "ai.quick_prompt.concepts": (
        "Explain the key concepts",
        "解释文中的关键概念",
    ),
    "ai.quick_prompt.takeaways": (
        "What are the main takeaways?",
        "有哪些主要核心要点？",
    ),
    "ai.quick_prompt.translate": (
        "Translate to Chinese",
        "将当前页翻译为中文",
    ),
    "ai.user_label": ("You", "你"),
    "ai.error_label": ("Error", "错误"),
    "ai.thinking_status": (
        "Thinking... [dim]Esc to cancel[/]",
        "思考中... [dim]按 Esc 取消[/]",
    ),
    "ai.cancelled_badge": ("[Cancelled]", "[已取消]"),
    "ai.cancelled_status": ("Cancelled", "已取消"),
    "ai.summary_banner": (
        "[Earlier conversation summarized]",
        "[早期对话已自动摘要]",
    ),
    "ai.compressed_tag": ("compressed", "已摘要"),
    "ai.cited_label": ("Cited:", "引用:"),
    "ai.sources_count": ("Sources ({count})", "参考片段 ({count})"),
    "ai.sources_toggle": (
        "Sources ({count}) {arrow}",
        "参考片段 ({count}) {arrow}",
    ),
    "ai.pin": ("Pin", "收藏"),
    "ai.pinned": ("Pinned", "已收藏"),
    "ai.pin_chip": ("☆ Pin", "☆ 收藏"),
    "ai.pinned_chip": ("★ Pinned", "★ 已收藏"),
    "ai.rag.building": ("Building retrieval index...", "正在构建检索索引..."),
    "ai.rag.stale": (
        "Document changed, rebuilding index...",
        "文档已变更，正在重建索引...",
    ),
    "ai.rag.building_progress": (
        "Building index: {done}/{total}",
        "正在构建索引: {done}/{total}",
    ),
    "ai.rag.indexing_progress": (
        "Indexing {done}/{total} (Page/Chapter Q&A ready)...",
        "索引构建中 {done}/{total}（当前页/章节问答可用）...",
    ),
    "ai.rag.indexing_ready": (
        "Indexing (Page/Chapter Q&A ready)...",
        "索引构建中（当前页/章节问答可用）...",
    ),
    "ai.rag.page_chapter_ready_suffix": (
        "{base} (Page/Chapter Q&A ready)...",
        "{base}（当前页/章节问答可用）...",
    ),
    "ai.rag.ready": ("Index ready", "索引已就绪"),
    "ai.rag.ready_chunks": (
        "Index ready ({count} chunks)",
        "索引已就绪（{count} 个片段）",
    ),
    "ai.rag.no_text": (
        "No extractable text (current-page mode)",
        "无可提取文本（当前页模式）",
    ),
    "ai.rag.failed": (
        "Index failed (current-page mode): {error}",
        "索引构建失败（当前页模式）: {error}",
    ),
    "ai.input.placeholder_initial": (
        "Ask about the book... (/ commands, Shift+Enter newline)",
        "向 AI 提问关于本书的内容...（/ 命令，Shift+Enter 换行）",
    ),
    "ai.input.placeholder_book": (
        "Ask about the book... (/ for commands)",
        "向 AI 提问关于全书的内容...（输入 / 查看命令）",
    ),
    "ai.input.placeholder_page": (
        "Ask about the current page... (/ for commands)",
        "向 AI 提问关于当前页的内容...（输入 / 查看命令）",
    ),
    "ai.input.placeholder_wait": (
        "Wait for indexing to finish before asking questions",
        "请等待索引构建完成后再提问",
    ),
    "ai.blocked.no_doc": (
        "No document loaded. Press 'o' to open a document first.",
        "当前未加载文档。请先按 'o' 打开文档。",
    ),
    "ai.blocked.indexing": (
        "The retrieval index for this book is still being built. Please wait until indexing finishes before asking questions.",
        "当前文档的检索索引仍在构建中，请等待索引完成后再提问。",
    ),
    "ai.slash.summary.desc": (
        "Summarize current page / section",
        "总结当前页或章节内容",
    ),
    "ai.slash.keypoints.desc": (
        "Extract key bullet points",
        "提炼核心要点列表",
    ),
    "ai.slash.translate.desc": (
        "Translate content (default: zh↔en)",
        "翻译内容（默认：中英互译）",
    ),
    "ai.slash.explain.desc": (
        "Explain a concept in context",
        "结合上下文解释概念",
    ),
    "ai.slash.explain.usage": (
        "Usage: /explain <concept>",
        "用法: /explain <概念>",
    ),
    "ai.slash.quiz.desc": (
        "Generate quiz questions",
        "生成自测问答题（附答案）",
    ),
    "ai.slash.vision.desc": (
        "Analyze current page image (formulas, diagrams, scans)",
        "分析当前页面图像（公式、图表、扫描件）",
    ),
    "ai.slash.model.desc": (
        "Switch AI provider / model",
        "切换 AI 服务商或模型",
    ),
    "ai.slash.theme.desc": (
        "Switch UI theme (e.g. /theme nord, /theme list)",
        "切换界面主题（如 /theme nord, /theme list）",
    ),
    "ai.slash.lang.desc": (
        "Switch UI language (en / zh)",
        "切换界面语言（en / zh）",
    ),
    "ai.slash.usage_generic": (
        "Usage: /{name} <args>",
        "用法: /{name} <参数>",
    ),
    # ── HelpScreen (`?`) ─────────────────────────────────────────
    "help.title": (
        "Aura Keybindings & Commands",
        "Aura 快捷键与命令速查",
    ),
    "help.filter_placeholder": (
        "Press / to filter bindings, commands, or categories...",
        "按 / 筛选快捷键、命令或分类...",
    ),
    "help.col.category": ("Category", "分类"),
    "help.col.keys": ("Key / Command", "快捷键 / 命令"),
    "help.col.action": ("Action", "功能说明"),
    "help.footer_hint": (
        "j/k ↑/↓: Move • Ctrl+D/U: Page • /: Filter • ?/q/Esc: Close",
        "j/k ↑/↓: 移动 • Ctrl+D/U: 翻页 • /: 筛选 • ?/q/Esc: 关闭",
    ),
    "help.custom_suffix": ("(custom)", "(自定义)"),
    "help.empty_filter": (
        "No keybindings matching '{query}'.",
        "未找到匹配「{query}」的快捷键或命令。",
    ),
    "help.cat.nav.full": ("Document & Navigation", "文档与页面导航"),
    "help.cat.nav.short": ("Navigation", "页面导航"),
    "help.cat.view.full": (
        "View / Spread / Image Zoom & Recolor",
        "视图 / 双页 / 图像缩放与色调",
    ),
    "help.cat.view.short": ("View & Zoom", "视图缩放"),
    "help.cat.search.full": ("Search & Jump History", "搜索与跳转历史"),
    "help.cat.search.short": ("Search", "搜索历史"),
    "help.cat.bookmarks.full": (
        "Bookmarks / Notes / Yank & Export",
        "书签 / 批注 / 复制与导出",
    ),
    "help.cat.bookmarks.short": ("Bookmarks", "书签批注"),
    "help.cat.ai.full": (
        "AI Assistant & Slash Commands",
        "AI 助手与斜杠命令",
    ),
    "help.cat.ai.short": ("AI & Commands", "AI 与命令"),
    "help.entry.open_file": (
        "Open document (PDF / EPUB / MOBI / XPS / CBZ)",
        "打开文档 (PDF / EPUB / MOBI / XPS / CBZ)",
    ),
    "help.entry.toggle_toc": (
        "Toggle Table of Contents panel",
        "显示 / 隐藏目录侧边栏",
    ),
    "help.entry.next_page": (
        "Next page (or spread)",
        "下一页（或下一组双页）",
    ),
    "help.entry.prev_page": (
        "Previous page (or spread)",
        "上一页（或上一组双页）",
    ),
    "help.entry.scroll_down": ("Scroll down", "向下滚动"),
    "help.entry.scroll_up": ("Scroll up", "向上滚动"),
    "help.entry.half_page": (
        "Half-page scroll down / up",
        "向下 / 向上滚动半页",
    ),
    "help.entry.full_page": (
        "Full-page scroll down / up",
        "向下 / 向上滚动整页",
    ),
    "help.entry.g_prefix": (
        "Go to page dialog / jump to first page",
        "打开跳页对话框 / 跳至首页",
    ),
    "help.entry.last_page": ("Jump to last page", "跳至末页"),
    "help.entry.command_palette": (
        "Open Command Palette (actions, chapters, bookmarks, AI)",
        "打开命令面板（操作、章节、书签、AI）",
    ),
    "help.entry.toggle_language": (
        "Toggle UI language (English / 简体中文)",
        "切换界面语言（English / 简体中文）",
    ),
    "help.entry.show_help": (
        "Show this keybindings help overlay",
        "显示快捷键与命令帮助面板",
    ),
    "help.entry.quit": ("Quit Aura", "退出 Aura"),
    "help.entry.toggle_view": (
        "Toggle view mode (Markdown text / rendered image)",
        "切换视图模式（Markdown 文本 / 渲染图像）",
    ),
    "help.entry.toggle_layout": (
        "Toggle single-page / two-page spread layout",
        "切换单页 / 双页并排视图",
    ),
    "help.entry.toggle_cover_page": (
        "Toggle solo cover page in spread layout",
        "在双页视图中切换首页单页封面模式",
    ),
    "help.entry.toggle_scroll": (
        "Toggle paginated / continuous scroll mode",
        "切换翻页 / 连续滚动模式",
    ),
    "help.entry.zoom_in": (
        "Zoom in (image) or widen column (text)",
        "放大图像或加宽文本版心",
    ),
    "help.entry.zoom_out": (
        "Zoom out (image) or narrow column (text)",
        "缩小图像或收窄文本版心",
    ),
    "help.entry.zoom_reset": (
        "Reset zoom / text width to default",
        "重置图像缩放或文本宽度为默认值",
    ),
    "help.entry.toggle_fit_mode": (
        "Cycle fit mode (Fit-Page / Fit-Width / Fit-Height) or text width",
        "循环切换图像适应模式（整页 / 适宽 / 适高）或文本宽度",
    ),
    "help.entry.pan_left": ("Pan zoomed page left", "向左平移放大后的页面"),
    "help.entry.pan_right": ("Pan zoomed page right", "向右平移放大后的页面"),
    "help.entry.cycle_image_recolor": (
        "Cycle image recolor filter (none / dark / sepia)",
        "循环切换图像色调滤镜（原色 / 暗色 / 护眼）",
    ),
    "help.entry.search": (
        "Search in document (live, case-sensitive & regex)",
        "文档内搜索（实时匹配、区分大小写与正则）",
    ),
    "help.entry.next_match_or_page": (
        "Next search match (or next page when idle)",
        "跳转到下一处搜索匹配（无搜索时翻至下页）",
    ),
    "help.entry.prev_match": (
        "Previous search match",
        "跳转到上一处搜索匹配",
    ),
    "help.entry.clear_search": (
        "Clear active search highlights",
        "清除当前搜索高亮",
    ),
    "help.entry.jump_back": (
        "Jump back in navigation history",
        "在阅读跳转历史中后退",
    ),
    "help.entry.jump_forward": (
        "Jump forward in navigation history",
        "在阅读跳转历史中前进",
    ),
    "help.entry.toggle_bookmark": (
        "Toggle bookmark on current page",
        "在当前页添加或移除书签",
    ),
    "help.entry.edit_bookmark": (
        "Edit bookmark title, reading note & excerpt / paragraph picker",
        "编辑书签标题、阅读批注及原文段落摘录",
    ),
    "help.entry.show_bookmarks": (
        "Show bookmarks list (e edit, d delete, x export)",
        "打开书签列表（e 编辑, d 删除, x 导出）",
    ),
    "help.entry.yank_selection": (
        "Copy selected text to clipboard",
        "复制选中的文本到剪贴板",
    ),
    "help.entry.export_notes": (
        "Export bookmarks, notes & pinned Q&A to Markdown",
        "导出书签、阅读批注与收藏问答为 Markdown",
    ),
    "help.entry.toggle_ai": (
        "Toggle AI assistant sidebar",
        "显示 / 隐藏 AI 助手侧边栏",
    ),
    "help.entry.ai_new_session": (
        "Start new chat session",
        "新建对话会话",
    ),
    "help.entry.ai_rename_session": (
        "Rename active chat session",
        "重命名当前对话会话",
    ),
    "help.entry.ai_delete_session": (
        "Delete active chat session (when AI focused)",
        "删除当前对话会话（焦点在 AI 栏时）",
    ),
    "help.entry.ai_cycle_scope": (
        "Cycle AI context scope (Book / Chapter / Page)",
        "切换 AI 上下文范围（全书 / 章节 / 当前页）",
    ),
    "help.entry.ai_switch_model": (
        "Switch AI provider / model",
        "切换 AI 服务商 / 模型",
    ),
    "help.entry.ai_jump_citation": (
        "Jump to cited page from latest AI reply",
        "跳转到最新 AI 回复引用的页码",
    ),
    "help.entry.ai_pin_message": (
        "Pin / unpin latest AI answer for Markdown export",
        "收藏 / 取消收藏最新 AI 回答以供导出",
    ),
    "help.entry.ai_clear_chat": (
        "Clear active chat messages",
        "清空当前会话消息",
    ),
    "help.entry.ai_newline": (
        "Insert newline in AI chat input",
        "在 AI 输入框中换行",
    ),
    "help.entry.ai_history_tab": (
        "Prompt history & slash-command completion in AI input",
        "在 AI 输入框中浏览历史提问与补全斜杠命令",
    ),
    "help.entry.slash_summary": (
        "Summarize current page or chapter",
        "总结当前页或当前章节",
    ),
    "help.entry.slash_keypoints": (
        "Extract key takeaways as bullet points",
        "提炼关键要点列表",
    ),
    "help.entry.slash_translate": (
        "Translate content (default: Chinese <-> English)",
        "翻译文档内容（默认：中英互译）",
    ),
    "help.entry.slash_explain": (
        "Explain a concept in document context",
        "结合文档上下文解释指定概念",
    ),
    "help.entry.slash_quiz": (
        "Generate quiz questions with answers",
        "基于内容生成自测题与答案",
    ),
    "help.entry.slash_vision": (
        "Analyze rendered page image (diagrams, formulas, scans)",
        "识别并分析页面渲染图像（图表、公式、扫描页）",
    ),
    "help.entry.slash_model": (
        "Open AI provider / model configuration",
        "打开 AI 服务商与模型配置窗口",
    ),
    "help.entry.slash_theme": (
        "Switch or list UI color themes",
        "切换或列出界面配色主题",
    ),
    "help.entry.slash_lang": (
        "Switch UI language (English / 简体中文)",
        "切换界面语言（English / 简体中文）",
    ),
    # ── Command Palette (`Ctrl+P`) ───────────────────────────────
    "palette.open_file.title": ("Open file", "打开文件"),
    "palette.open_file.help": (
        "Open a PDF, EPUB, MOBI, XPS, or CBZ document (o)",
        "打开 PDF、EPUB、MOBI、XPS 或 CBZ 文档 (o)",
    ),
    "palette.toggle_toc.title": ("Toggle TOC panel", "切换目录侧边栏"),
    "palette.toggle_toc.help": (
        "Show or hide the Table of Contents sidebar (t)",
        "显示或隐藏文档目录侧边栏 (t)",
    ),
    "palette.toggle_ai.title": ("Toggle AI sidebar", "切换 AI 助手侧边栏"),
    "palette.toggle_ai.help": (
        "Show or hide the AI reading assistant sidebar (a)",
        "显示或隐藏 AI 阅读助手侧边栏 (a)",
    ),
    "palette.toggle_view.title": (
        "Toggle view mode (text / image)",
        "切换视图模式（文本 / 图像）",
    ),
    "palette.toggle_view.help": (
        "Switch between Markdown text and rendered page image modes (v)",
        "在 Markdown 文本与渲染图像模式间切换 (v)",
    ),
    "palette.toggle_layout.title": (
        "Toggle two-page spread layout",
        "切换双页并排视图",
    ),
    "palette.toggle_layout.help": (
        "Switch between single-page and two-page spread view (d)",
        "在单页与双页并排视图间切换 (d)",
    ),
    "palette.toggle_cover_page.title": (
        "Toggle spread cover page",
        "切换双页封面模式",
    ),
    "palette.toggle_cover_page.help": (
        "Toggle solo cover page pairing in two-page spread mode (D)",
        "在双页并排模式下切换首页单页封面配对 (D)",
    ),
    "palette.toggle_scroll.title": (
        "Toggle scroll mode (paginated / continuous)",
        "切换滚动模式（翻页 / 连续滚动）",
    ),
    "palette.toggle_scroll.help": (
        "Switch between paginated and continuous scrolling (c)",
        "在分页翻页与连续滚动模式间切换 (c)",
    ),
    "palette.toggle_fit_mode.title": (
        "Cycle fit mode / text width",
        "切换适应模式 / 文本宽度",
    ),
    "palette.toggle_fit_mode.help": (
        "Cycle Fit-Page / Fit-Width / Fit-Height in image mode or comfort/full width (f)",
        "循环切换图像整页/适宽/适高，或切换文本舒适/全宽版心 (f)",
    ),
    "palette.cycle_image_recolor.title": (
        "Cycle image recolor (none / dark / sepia)",
        "切换图像色调（原色 / 暗色 / 护眼）",
    ),
    "palette.cycle_image_recolor.help": (
        "Cycle dark-mode or sepia page image recoloring filter (i)",
        "循环切换页面图像暗色或护眼色调滤镜 (i)",
    ),
    "palette.search.title": ("Search in document", "文档内搜索"),
    "palette.search.help": (
        "Open full-text search dialog with case & regex options (/)",
        "打开支持区分大小写与正则表达式的全文搜索窗口 (/)",
    ),
    "palette.go_to_page.title": ("Go to page", "跳转到指定页码"),
    "palette.go_to_page.help": (
        "Jump directly to a page number (g)",
        "直接输入页码跳转 (g)",
    ),
    "palette.yank_selection.title": ("Copy selected text", "复制选中文本"),
    "palette.yank_selection.help": (
        "Yank active screen selection to clipboard (y)",
        "将屏幕上选中的文本复制到剪贴板 (y)",
    ),
    "palette.toggle_bookmark.title": (
        "Toggle bookmark on current page",
        "切换当前页书签",
    ),
    "palette.toggle_bookmark.help": (
        "Add or remove a bookmark on the current page (m)",
        "在当前页添加或移除书签 (m)",
    ),
    "palette.edit_bookmark.title": (
        "Edit bookmark & reading note",
        "编辑书签与阅读批注",
    ),
    "palette.edit_bookmark.help": (
        "Edit bookmark title, reading note, and excerpt on current page (M)",
        "编辑当前页书签标题、阅读批注及原文摘录 (M)",
    ),
    "palette.show_bookmarks.title": ("Show bookmarks", "查看书签列表"),
    "palette.show_bookmarks.help": (
        "Browse, edit, delete, or export saved bookmarks (B)",
        "浏览、编辑、删除或导出已保存的书签 (B)",
    ),
    "palette.export_notes.title": (
        "Export notes to Markdown",
        "导出笔记为 Markdown",
    ),
    "palette.export_notes.help": (
        "Export bookmarks, excerpts, notes, and pinned Q&A to Markdown (E)",
        "将书签、原文摘录、批注与收藏问答导出为 Markdown (E)",
    ),
    "palette.switch_ai_model.title": ("Switch AI model", "切换 AI 模型"),
    "palette.switch_ai_model.help": (
        "Configure or switch AI provider and model (Ctrl+T / /model)",
        "配置或切换 AI 服务商与模型 (Ctrl+T / /model)",
    ),
    "palette.toggle_language.title": (
        "Switch UI language (English / 简体中文)",
        "切换界面语言（English / 简体中文）",
    ),
    "palette.toggle_language.help": (
        "Toggle interface language between English and Simplified Chinese (L / /lang)",
        "在中英文界面语言之间切换 (L / /lang)",
    ),
    "palette.show_help.title": ("Keybindings help", "快捷键与命令帮助"),
    "palette.show_help.help": (
        "Open categorized keybindings & slash-command cheat sheet (?)",
        "打开分类快捷键与斜杠命令速查面板 (?)",
    ),
    "palette.slash.summary.desc": (
        "Summarize current page or section with AI",
        "使用 AI 总结当前页或章节",
    ),
    "palette.slash.keypoints.desc": (
        "Extract key bullet points from current page with AI",
        "使用 AI 提炼当前页核心要点",
    ),
    "palette.slash.translate.desc": (
        "Translate current page content with AI",
        "使用 AI 翻译当前页内容",
    ),
    "palette.slash.quiz.desc": (
        "Generate study quiz questions & answers with AI",
        "使用 AI 生成自测问答题与答案",
    ),
    "palette.slash.vision.desc": (
        "Analyze rendered page image (formulas, diagrams, scans) with AI",
        "使用 AI 分析页面图像（公式、图表、扫描件）",
    ),
    "palette.slash.entry_title": (
        "AI {cmd} — {desc}",
        "AI {cmd} — {desc}",
    ),
    "palette.slash.entry_help": (
        "Open AI sidebar and run {cmd} on current document",
        "打开 AI 侧边栏并对当前文档运行 {cmd}",
    ),
    "palette.chapter.title": (
        "Chapter: {title} (p.{page})",
        "章节: {title} (p.{page})",
    ),
    "palette.chapter.help": (
        "Jump to TOC section on page {page}",
        "跳转到第 {page} 页的目录章节",
    ),
    "palette.bookmark.untitled": ("Untitled", "无标题"),
    "palette.bookmark.title": (
        "Bookmark: p.{page} — {title}",
        "书签: p.{page} — {title}",
    ),
    "palette.bookmark.help_default": (
        "Jump to bookmarked page {page}",
        "跳转到书签所在第 {page} 页",
    ),
    # ── CLI ──────────────────────────────────────────────────────
    "cli.description": (
        "Aura - TUI PDF Reader with AI",
        "Aura - 带 AI 助手的终端文档阅读器",
    ),
    "cli.arg.lang": (
        "UI language (en or zh; overrides aura.toml)",
        "界面语言（en 或 zh；覆盖 aura.toml 配置）",
    ),
    "cli.error.invalid_lang": (
        "Error: unsupported language '{lang}' (supported: en, zh)",
        "错误: 不支持的语言 '{lang}'（支持: en, zh）",
    ),
}


def t(key: str, **kwargs: Any) -> str:
    """Translate *key* using the active UI language and format ``{placeholders}`` safely."""
    with _LOCK:
        lang = _current_language
        pair = _CATALOG.get(key)
    if pair is None:
        return _safe_format(key, key, kwargs)
    en_str, zh_str = pair
    selected = (zh_str or en_str) if lang == "zh" else en_str
    return _safe_format(selected, en_str, kwargs)


def t_pair(en: str, zh: str, **kwargs: Any) -> str:
    """Inline bilingual helper returning *zh* when ``is_zh()`` else *en*."""
    selected = (zh or en) if is_zh() else en
    return _safe_format(selected, en, kwargs)


def register_translations(entries: Mapping[str, tuple[str, str]]) -> None:
    """Register or override ``(en, zh)`` translation pairs in the active catalog."""
    if not entries:
        return
    with _LOCK:
        for key, pair in entries.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Translation key must be a non-empty string, got {key!r}")
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    f"Translation entry for {key!r} must be a 2-tuple (en, zh), got {pair!r}"
                )
            en_str, zh_str = pair
            _CATALOG[key] = (str(en_str), str(zh_str))


def has_translation(key: str) -> bool:
    """Return ``True`` if *key* exists in the translation catalog."""
    with _LOCK:
        return key in _CATALOG


def get_catalog() -> dict[str, tuple[str, str]]:
    """Return a shallow copy of the translation catalog."""
    with _LOCK:
        return dict(_CATALOG)


__all__ = [
    "LANGUAGE_LABELS",
    "SUPPORTED_LANGUAGES",
    "get_catalog",
    "get_language",
    "has_translation",
    "is_valid_language",
    "is_zh",
    "language_label",
    "normalize_language",
    "parse_language",
    "register_translations",
    "set_language",
    "t",
    "t_pair",
    "toggle_language",
]
