"""Bilingual (en / zh) localization tests for AIService and AISidebar."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Footer, Label, Static

from aura.ai_service import (
    AIService,
    ContextScope,
    TokenUsage,
    parse_slash_command,
)
from aura.config import AIConfig
from aura.i18n import get_language, set_language
from aura.rag import RetrievedChunk
from aura.session import ChatMessage, ChatSession, SessionSummary, serialize_message_sources
from aura.widgets.ai_sidebar import (
    AiMarkdownBubble,
    AISidebar,
    ChatBubble,
    ChatInput,
    CitationBar,
    CompressedSummaryBanner,
    PinChip,
    QuickPrompt,
    SessionItem,
    _CitedLabel,
    _SourcesToggle,
    _StreamingBubble,
    _ToolbarButton,
)


def _plain(widget: Static) -> str:
    """Return rendered plain text of a Static/Label widget after Rich markup parsing."""
    raw = widget.content
    if isinstance(raw, Content):
        return raw.plain
    return Content.from_markup(str(raw)).plain


@pytest.fixture(autouse=True)
def _reset_language():
    """Always reset global UI language back to English before and after every test."""
    set_language("en")
    try:
        yield
    finally:
        set_language("en")


class _I18nSidebarHarness(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.lang_requests: list[str] = []
        self.sent_messages: list[AISidebar.ChatMessageSent] = []
        self.scope_changes: list[ContextScope] = []
        self.theme_requests: list[str] = []
        self.model_requests: int = 0

    def compose(self) -> ComposeResult:
        yield AISidebar()
        yield Footer()

    def on_aisidebar_language_switch_requested(
        self, event: AISidebar.LanguageSwitchRequested
    ) -> None:
        self.lang_requests.append(event.language_arg)

    def on_aisidebar_chat_message_sent(self, event: AISidebar.ChatMessageSent) -> None:
        self.sent_messages.append(event)

    def on_aisidebar_context_scope_changed(self, event: AISidebar.ContextScopeChanged) -> None:
        self.scope_changes.append(event.scope)

    def on_aisidebar_theme_switch_requested(self, event: AISidebar.ThemeSwitchRequested) -> None:
        self.theme_requests.append(event.theme_name)

    def on_aisidebar_model_switch_requested(
        self, _event: AISidebar.ModelSwitchRequested
    ) -> None:
        self.model_requests += 1


class TestLangSlashCommandAndTabCompletion:
    """Tests for /lang slash interception, LanguageSwitchRequested, hints, and Tab completion."""

    def test_lang_slash_interception_variants_without_document(self) -> None:
        async def _run() -> None:
            app = _I18nSidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                hint_label = sidebar.query_one("#slash-hint", Label)

                # Even with no document loaded (_has_document=False, _ready_for_questions=False),
                # /lang must be intercepted locally without blocked hints or LLM dispatch.
                assert sidebar._has_document is False
                assert sidebar._ready_for_questions is False

                chat_input.focus()
                await pilot.pause()

                variants = [
                    ("/lang", ""),
                    ("  /lang   ", ""),
                    ("/lang zh", "zh"),
                    ("/lang en", "en"),
                    ("/lang 中文", "中文"),
                    ("/lang list", "list"),
                    ("/LANG   简体中文  ", "简体中文"),
                ]
                for raw, _expected in variants:
                    chat_input.value = raw
                    await pilot.press("enter")
                    await pilot.pause()
                    assert chat_input.value == ""
                    assert hint_label.display is False

                assert app.lang_requests == ["", "", "zh", "en", "中文", "list", "简体中文"]
                assert app.sent_messages == []
                assert list(sidebar.query(ChatBubble)) == []

                # Up arrow recalls /lang history cleanly
                await pilot.press("up")
                await pilot.pause()
                assert chat_input.value == "/LANG   简体中文"

                # Non-/lang prefix like "/language zh" is NOT intercepted as /lang
                sidebar.update_rag_status("Index ready", ready=True)
                chat_input.value = "/language zh"
                await pilot.press("enter")
                await pilot.pause()
                assert len(app.lang_requests) == len(variants)
                assert len(app.sent_messages) == 1
                assert app.sent_messages[0].text == "/language zh"

        asyncio.run(_run())

    def test_lang_tab_completion_and_localized_slash_hints(self) -> None:
        async def _run() -> None:
            app = _I18nSidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                hint_label = sidebar.query_one("#slash-hint", Label)
                chat_input.focus()
                await pilot.pause()

                # Typing "/" lists all commands including "/lang [zh|en]"
                chat_input.load_text("/")
                chat_input.move_cursor((0, 1))
                await pilot.pause()
                assert hint_label.display is True
                en_all_hints = _plain(hint_label)
                assert "/lang [zh|en] — Switch UI language (en / zh)" in en_all_hints
                assert "/summary — Summarize current page / section" in en_all_hints

                # Live refresh_language() updates open #slash-hint to Chinese immediately
                set_language("zh")
                sidebar.refresh_language()
                await pilot.pause()
                zh_all_hints = _plain(hint_label)
                assert "/lang [zh|en] — 切换界面语言（en / zh）" in zh_all_hints
                assert "/summary — 总结当前页或章节内容" in zh_all_hints

                # Typing "/l" filters hint to /lang and Tab completes to "/lang "
                chat_input.load_text("/l")
                chat_input.move_cursor((0, 2))
                await pilot.pause()
                assert hint_label.display is True
                assert _plain(hint_label).strip() == "/lang [zh|en] — 切换界面语言（en / zh）"

                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/lang "
                assert chat_input.cursor_location == (0, len("/lang "))

                # Typing argument after "/lang " and pressing Enter posts LanguageSwitchRequested
                chat_input.insert("en")
                await pilot.press("enter")
                await pilot.pause()
                assert app.lang_requests == ["en"]

                # Switch back to English and verify hints return to English
                set_language("en")
                sidebar.refresh_language()
                chat_input.load_text("/la")
                chat_input.move_cursor((0, 3))
                await pilot.pause()
                assert "Switch UI language (en / zh)" in str(hint_label.content)
                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/lang "

        asyncio.run(_run())


class TestAISidebarChineseRenderingAndLiveRefresh:
    """Tests for Chinese initial mount and live en <-> zh refresh_language() on AISidebar."""

    def test_initial_chinese_mount_renders_all_chrome_and_quick_prompts_in_zh(self) -> None:
        set_language("zh")

        async def _run() -> None:
            app = _I18nSidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)

                assert sidebar.border_title == "AI 助手"
                assert str(sidebar.query_one("#session-bar", Label).content) == "对话 1 ▾"
                assert str(sidebar.query_one("#session-new-btn", _ToolbarButton).content) == "+新建"
                assert (
                    str(sidebar.query_one("#session-rename-btn", _ToolbarButton).content)
                    == "重命名"
                )
                assert str(sidebar.query_one("#session-del-btn", _ToolbarButton).content) == "删除"
                assert (
                    str(sidebar.query_one("#scope-btn", _ToolbarButton).content)
                    == "范围: 全书 [^S]"
                )
                assert (
                    str(sidebar.query_one("#model-btn", _ToolbarButton).content)
                    == "模型: AI [^T]"
                )
                assert (
                    str(sidebar.query_one("#chat-empty", Label).content)
                    == "输入问题，或点击下方快捷提问:"
                )
                assert (
                    chat_input.placeholder
                    == "向 AI 提问关于本书的内容...（/ 命令，Shift+Enter 换行）"
                )

                # Binding descriptions on AISidebar are localized in Chinese
                descs = {
                    b.id: b.description
                    for bindings in sidebar._bindings.key_to_bindings.values()
                    for b in bindings
                    if b.id
                }
                assert descs["ai_cancel_stream"] == "取消"
                assert descs["ai_clear_chat"] == "清空"
                assert descs["ai_new_session"] == "新会话"
                assert descs["ai_cycle_scope"] == "范围"
                assert descs["ai_pin_message"] == "收藏问答"

                # QuickPrompt renders and emits Chinese prompt text when clicked
                sidebar.update_rag_status("索引已就绪", ready=True)
                qps = list(sidebar.query(QuickPrompt))
                assert len(qps) == 4
                assert "总结这篇文档的核心内容" in qps[0].render()
                qps[0].on_click()
                await pilot.pause()
                assert len(app.sent_messages) == 1
                assert app.sent_messages[0].text == "总结这篇文档的核心内容"

        asyncio.run(_run())

    def test_live_refresh_language_updates_all_mounted_widgets_round_trip(self) -> None:
        sources = [
            RetrievedChunk(
                text="Scaled dot-product attention divides by sqrt(d_k).",
                page_num=3,
                section="Ch 3",
                distance=0.1,
            ),
            RetrievedChunk(
                text="Multi-head attention projects queries and keys.",
                page_num=5,
                section="Ch 3",
                distance=0.2,
            ),
        ]
        session = ChatSession(
            id="sess-live",
            title="Chat 1",
            book_path="/tmp/book.pdf",
            compressed_summary="Earlier turns covered linear algebra.",
            messages=[
                ChatMessage(role="user", content="How does attention work?"),
                ChatMessage(
                    role="assistant",
                    content="See [p.4] and [p.6].",
                    pinned=True,
                    sources=serialize_message_sources(sources),
                ),
                ChatMessage(role="user", content="Interrupted question"),
                ChatMessage(
                    role="assistant",
                    content="Partial reply\n\n*[Cancelled]*",
                    pinned=False,
                ),
            ],
        )
        summaries = [
            SessionSummary(
                id="sess-live",
                title="Chat 1",
                book_path="/tmp/book.pdf",
                message_count=4,
            ),
            SessionSummary(
                id="sess-2",
                title="",
                book_path="/tmp/book.pdf",
                message_count=0,
            ),
            SessionSummary(
                id="sess-custom",
                title="Custom Notes",
                book_path="/tmp/book.pdf",
                message_count=2,
            ),
        ]

        async def _run() -> None:
            app = _I18nSidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                rag_label = sidebar.query_one("#rag-status", Label)
                status_label = sidebar.query_one("#status-line", Label)

                sidebar.update_model_label("gpt-4o-mini")
                sidebar.set_context_scope(ContextScope.CHAPTER)
                sidebar.update_session_bar(session)
                sidebar.refresh_session_list(summaries, active_id="sess-live")
                sidebar.rebuild_chat(session)
                sidebar.update_rag_status("Index ready (42 chunks)", ready=True)
                sidebar.update_context_info(
                    page=3,
                    section="Ch3",
                    compressed=True,
                    token_usage=TokenUsage(100, 50, 150),
                )
                await pilot.pause()

                # Verify initial English state
                assert get_language() == "en"
                assert str(sidebar.query_one("#session-bar", Label).content) == "Chat 1 ▾"
                assert (
                    str(sidebar.query_one("#scope-btn", _ToolbarButton).content)
                    == "Scope: Chapter [^S]"
                )
                assert (
                    str(sidebar.query_one("#model-btn", _ToolbarButton).content)
                    == "Model: gpt-4o-mini [^T]"
                )
                assert str(rag_label.content) == "Index ready (42 chunks)"
                assert chat_input.placeholder == "Ask about the book... (/ for commands)"
                assert str(status_label.content) == "p.4 | Chapter | Ch3 | compressed | 150 tok"

                banner = sidebar.query_one(CompressedSummaryBanner)
                assert (
                    _plain(banner.query_one("#summary-toggle", Static))
                    == "[Earlier conversation summarized] ▸"
                )
                bars = list(sidebar.query(CitationBar))
                assert bars[0].query_one(_CitedLabel).render() == "Cited:"
                assert bars[0].query_one(_SourcesToggle).render() == "Sources (2) ▸"
                assert bars[0].query_one(PinChip).render() == "★ Pinned"
                assert bars[1].query_one(PinChip).render() == "☆ Pin"

                user_bubbles = [
                    b for b in sidebar.query(ChatBubble) if b.has_class("user-msg")
                ]
                assert _plain(user_bubbles[0]) == "You\nHow does attention work?"

                items = list(sidebar.query_one("#session-list", VerticalScroll).query(SessionItem))
                assert "Chat 1 (4 msgs)" in items[0].render()
                assert "New Chat (0 msgs)" in items[1].render()
                assert "Custom Notes (2 msgs)" in items[2].render()

                scope_events_before = len(app.scope_changes)

                # ── Switch LIVE to Chinese (zh) ──
                set_language("zh")
                sidebar.refresh_language()
                await pilot.pause()

                # Must NOT emit spurious ContextScopeChanged during refresh_language
                assert len(app.scope_changes) == scope_events_before

                assert sidebar.border_title == "AI 助手"
                assert str(sidebar.query_one("#session-bar", Label).content) == "对话 1 ▾"
                assert str(sidebar.query_one("#session-new-btn", _ToolbarButton).content) == "+新建"
                assert (
                    str(sidebar.query_one("#session-rename-btn", _ToolbarButton).content)
                    == "重命名"
                )
                assert str(sidebar.query_one("#session-del-btn", _ToolbarButton).content) == "删除"
                assert (
                    str(sidebar.query_one("#scope-btn", _ToolbarButton).content)
                    == "范围: 章节 [^S]"
                )
                assert (
                    str(sidebar.query_one("#model-btn", _ToolbarButton).content)
                    == "模型: gpt-4o-mini [^T]"
                )
                assert str(rag_label.content) == "索引已就绪（42 个片段）"
                assert (
                    chat_input.placeholder
                    == "向 AI 提问关于全书的内容...（输入 / 查看命令）"
                )
                assert str(status_label.content) == "p.4 | 章节 | Ch3 | 已摘要 | 150 tok"

                assert (
                    _plain(banner.query_one("#summary-toggle", Static))
                    == "[早期对话已自动摘要] ▸"
                )
                assert bars[0].query_one(_CitedLabel).render() == "引用:"
                assert bars[0].query_one(_SourcesToggle).render() == "参考片段 (2) ▸"
                assert bars[0].query_one(PinChip).render() == "★ 已收藏"
                assert bars[1].query_one(PinChip).render() == "☆ 收藏"
                assert _plain(user_bubbles[0]) == "你\nHow does attention work?"

                assert "对话 1 (4 条消息)" in items[0].render()
                assert "新对话 (0 条消息)" in items[1].render()
                assert "Custom Notes (2 条消息)" in items[2].render()

                md_bubbles = list(sidebar.query(AiMarkdownBubble))
                assert "*[已取消]*" in getattr(md_bubbles[1], "_markdown", "")

                # ── Switch LIVE back to English (en) ──
                set_language("en")
                sidebar.refresh_language()
                await pilot.pause()

                assert sidebar.border_title == "AI Assistant"
                assert str(sidebar.query_one("#session-bar", Label).content) == "Chat 1 ▾"
                assert str(sidebar.query_one("#session-new-btn", _ToolbarButton).content) == "+New"
                assert (
                    str(sidebar.query_one("#scope-btn", _ToolbarButton).content)
                    == "Scope: Chapter [^S]"
                )
                assert str(rag_label.content) == "Index ready (42 chunks)"
                assert chat_input.placeholder == "Ask about the book... (/ for commands)"
                assert str(status_label.content) == "p.4 | Chapter | Ch3 | compressed | 150 tok"
                assert (
                    _plain(banner.query_one("#summary-toggle", Static))
                    == "[Earlier conversation summarized] ▸"
                )
                assert bars[0].query_one(_CitedLabel).render() == "Cited:"
                assert bars[0].query_one(_SourcesToggle).render() == "Sources (2) ▸"
                assert bars[0].query_one(PinChip).render() == "★ Pinned"
                assert bars[1].query_one(PinChip).render() == "☆ Pin"
                assert _plain(user_bubbles[0]) == "You\nHow does attention work?"
                assert "*[Cancelled]*" in getattr(md_bubbles[1], "_markdown", "")

        asyncio.run(_run())

    def test_rag_states_streaming_cancel_and_error_bubbles_refresh_language(self) -> None:
        async def _run() -> None:
            app = _I18nSidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                rag_label = sidebar.query_one("#rag-status", Label)
                status_label = sidebar.query_one("#status-line", Label)

                # 1) No-session bar + no-doc blocked hint refresh
                sidebar.update_session_bar(None)
                sidebar.show_index_blocked_hint()
                await pilot.pause()
                assert str(sidebar.query_one("#session-bar", Label).content) == "No session ▾"
                blocked_bubble = sidebar.query_one(ChatBubble)
                assert "No document loaded" in str(blocked_bubble.content)

                set_language("zh")
                sidebar.refresh_language()
                await pilot.pause()
                assert str(sidebar.query_one("#session-bar", Label).content) == "无会话 ▾"
                assert "当前未加载文档" in str(blocked_bubble.content)

                # 2) Indexing progress, no_text, failed, and locked states round-trip en <-> zh
                set_language("en")
                sidebar.set_indexing_progress(15, 60)
                assert (
                    str(rag_label.content) == "Indexing 15/60 (Page/Chapter Q&A ready)..."
                )
                assert (
                    chat_input.placeholder == "Ask about the current page... (/ for commands)"
                )
                set_language("zh")
                sidebar.refresh_language()
                assert (
                    str(rag_label.content)
                    == "索引构建中 15/60（当前页/章节问答可用）..."
                )
                assert (
                    chat_input.placeholder
                    == "向 AI 提问关于当前页的内容...（输入 / 查看命令）"
                )

                sidebar.update_rag_status(
                    "No extractable text (current-page mode)",
                    ready=False,
                    allow_questions=True,
                )
                assert str(rag_label.content) == "无可提取文本（当前页模式）"

                sidebar.update_rag_status(
                    "Index failed (current-page mode): timeout",
                    ready=False,
                    allow_questions=True,
                )
                assert str(rag_label.content) == "索引构建失败（当前页模式）: timeout"
                set_language("en")
                sidebar.refresh_language()
                assert str(rag_label.content) == "Index failed (current-page mode): timeout"

                sidebar.update_rag_status("Locked", ready=False, allow_questions=False)
                set_language("zh")
                sidebar.refresh_language()
                assert chat_input.placeholder == "请等待索引构建完成后再提问"

                # 3) Bare /explain validation error bubble localizes and refreshes
                sidebar.update_rag_status("索引已就绪", ready=True)
                chat_input.value = "/explain"
                sidebar._handle_input_submit()
                await pilot.pause()
                err_bubble = sidebar.query_one("ChatBubble.error-msg", ChatBubble)
                assert "错误" in str(err_bubble.content)
                assert "用法: /explain <概念>" in str(err_bubble.content)

                set_language("en")
                sidebar.refresh_language()
                await pilot.pause()
                assert "Error" in str(err_bubble.content)
                assert "Usage: /explain <concept>" in str(err_bubble.content)

                # 4) Streaming status -> 0-token cancel -> mid-stream cancel bubble refresh
                set_language("zh")
                sidebar.begin_ai_response("gpt-4o-mini")
                assert _plain(status_label) == "思考中... 按 Esc 取消"
                sidebar.end_ai_response_cancelled()
                await pilot.pause()
                assert _plain(status_label) == "已取消"

                set_language("en")
                sidebar.refresh_language()
                assert _plain(status_label) == "Cancelled"

                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token("Partial stream output")
                sidebar.end_ai_response_cancelled()
                await pilot.pause()
                stream_bubble = sidebar.query_one(_StreamingBubble)
                assert "[Cancelled]" in str(stream_bubble._tail.content)

                set_language("zh")
                sidebar.refresh_language()
                await pilot.pause()
                assert "[已取消]" in str(stream_bubble._tail.content)

        asyncio.run(_run())


class TestAIServiceI18n:
    """Tests for AIService Chinese reply instruction, slash usage, scope labels, and cancel suffix."""

    def test_system_prompt_injects_chinese_reply_instruction_only_when_zh(self) -> None:
        svc = AIService(AIConfig())
        en_prompt_no_book = svc._build_system_prompt()
        assert "Simplified Chinese" not in en_prompt_no_book
        assert "简体中文" not in en_prompt_no_book

        svc.set_pdf_metadata("paper.pdf", 24, "1. Intro")
        svc.update_location(page=2, section="1. Intro")
        en_prompt_with_book = svc._build_system_prompt()
        assert "Simplified Chinese" not in en_prompt_with_book

        # Switch to Chinese: instruction is appended cleanly
        set_language("zh")
        zh_instruction = (
            "Respond in Simplified Chinese (简体中文) by default "
            "unless the user explicitly requests another language."
        )
        zh_prompt_with_book = svc._build_system_prompt()
        assert zh_prompt_with_book == f"{en_prompt_with_book}\n{zh_instruction}"

        msgs = svc._build_messages("总结本章")
        assert msgs[0].role == "system"
        assert zh_instruction in msgs[0].content

        # Without book metadata in zh mode
        svc_empty = AIService(AIConfig())
        zh_prompt_no_book = svc_empty._build_system_prompt()
        assert zh_prompt_no_book.endswith(f"\n{zh_instruction}")
        assert "\n\nRespond in Simplified Chinese" not in zh_prompt_no_book

        # Switching back to English restores 100% identical prompt
        set_language("en")
        assert svc._build_system_prompt() == en_prompt_with_book
        assert svc_empty._build_system_prompt() == en_prompt_no_book

    def test_scope_labels_explain_validation_and_cancelled_stream_suffix_in_zh(self) -> None:
        assert [s.label for s in ContextScope] == ["Book", "Chapter", "Page"]
        parsed_en = parse_slash_command("/explain")
        assert parsed_en is not None
        assert parsed_en.validation_error == "Usage: /explain <concept>"

        set_language("zh")
        assert [s.label for s in ContextScope] == ["全书", "章节", "当前页"]
        parsed_zh = parse_slash_command("/explain")
        assert parsed_zh is not None
        assert parsed_zh.validation_error == "用法: /explain <概念>"

        # Mid-stream cancellation in zh mode appends *[已取消]* matching AISidebar
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = ChatSession(id="s-zh-cancel", title="Chat 1", book_path="/tmp/book.pdf")
        svc.bind_session(session)

        async def _slow_acompletion(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="半截回答"))]
                )
                await asyncio.sleep(5)

            return _gen()

        async def _run_cancel() -> bool:
            with patch("aura.ai_service.acompletion", side_effect=_slow_acompletion):
                got_token = asyncio.Event()

                async def _consume() -> None:
                    async for _ in svc.stream_response("请解释"):
                        got_token.set()

                task = asyncio.create_task(_consume())
                await got_token.wait()
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    return True
            return False

        assert asyncio.run(_run_cancel()) is True
        assert session.messages == [
            ChatMessage(role="user", content="请解释"),
            ChatMessage(role="assistant", content="半截回答\n\n*[已取消]*"),
        ]
