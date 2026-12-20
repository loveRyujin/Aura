"""Tests for ai_service.py and AISidebar widget behaviors."""

from __future__ import annotations

import asyncio
import inspect
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image
from textual.app import App, ComposeResult
from textual.content import Content
from textual.widgets import Label, Static

import aura.ai_service as ai_service_mod
from aura.ai_service import (
    SLASH_COMMANDS,
    AIService,
    ContextScope,
    ParsedSlashCommand,
    TokenUsage,
    encode_pil_image_data_url,
    expand_slash_command,
    extract_cited_pages,
    linkify_citations,
    parse_citation_href,
    parse_slash_command,
)
from aura.config import AIConfig
from aura.markup import escape_markup
from aura.rag import RetrievedChunk
from aura.session import ChatMessage, ChatSession, SessionManager, SessionSummary
from aura.widgets.ai_sidebar import (
    AiMarkdownBubble,
    AISidebar,
    ChatBubble,
    ChatInput,
    CitationBar,
    CitationChip,
    SessionItem,
    SourcePreviewItem,
    _StreamingBubble,
)


def _fake_completion_result(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _fake_stream_chunks(tokens: list[str], usage=None):
    async def _gen():
        for tok in tokens:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])
        if usage is not None:
            yield SimpleNamespace(choices=[], usage=usage)

    return _gen()


def _make_session(num_rounds: int = 0) -> ChatSession:
    messages: list[ChatMessage] = []
    for i in range(num_rounds):
        messages.append(ChatMessage(role="user", content=f"user-{i}"))
        messages.append(ChatMessage(role="assistant", content=f"assistant-{i}"))
    return ChatSession(
        id="sess-1",
        title="Test Session",
        book_path="/tmp/book.pdf",
        messages=messages,
    )


class TestSlashCommands:
    """Tests for parse_slash_command and expand_slash_command."""

    def test_parse_all_builtin_commands(self):
        expected_page_ctx = {
            "summary": True,
            "keypoints": True,
            "translate": True,
            "explain": False,
            "quiz": True,
            "vision": False,
            "model": False,
            "theme": False,
        }
        assert set(SLASH_COMMANDS.keys()) == set(expected_page_ctx.keys())

        for name, needs_ctx in expected_page_ctx.items():
            raw = (
                f"/{name} some arg"
                if name in ("translate", "explain", "vision", "theme")
                else f"/{name}"
            )
            parsed = parse_slash_command(raw)
            assert isinstance(parsed, ParsedSlashCommand)
            assert parsed.name == name
            assert parsed.needs_page_context is needs_ctx
            assert parsed.needs_vision is (name == "vision")
            assert parsed.is_local is (name in ("model", "theme"))
            if name == "model":
                assert parsed.expanded_prompt == ""
            elif name == "theme":
                assert parsed.expanded_prompt == "some arg"
            else:
                assert parsed.expanded_prompt != ""
            assert expand_slash_command(raw) == parsed.expanded_prompt

    def test_explain_substitutes_args(self):
        parsed = parse_slash_command("/explain gradient descent")
        assert parsed is not None
        assert parsed.name == "explain"
        assert parsed.needs_page_context is False
        assert parsed.expanded_prompt == (
            "Explain the concept of 'gradient descent' based on the current context."
        )
        assert expand_slash_command("/explain gradient descent") == parsed.expanded_prompt

    def test_translate_with_and_without_args(self):
        without_args = parse_slash_command("/translate")
        assert without_args is not None
        assert without_args.needs_page_context is True
        assert without_args.expanded_prompt.endswith("translate to Chinese.")

        with_args = parse_slash_command("/translate into Japanese")
        assert with_args is not None
        assert with_args.expanded_prompt.endswith("into Japanese")

    def test_summary_keypoints_quiz_preserve_optional_args(self):
        for cmd_name, extra in (
            ("summary", "用中文总结"),
            ("keypoints", "focus on trade-offs"),
            ("quiz", "5 hard questions"),
        ):
            bare = parse_slash_command(f"/{cmd_name}")
            assert bare is not None
            assert bare.validation_error is None
            assert "Additional instructions:" not in bare.expanded_prompt

            bare_ws = parse_slash_command(f"/{cmd_name}    ")
            assert bare_ws is not None
            assert "Additional instructions:" not in bare_ws.expanded_prompt

            with_args = parse_slash_command(f"/{cmd_name}   {extra}  ")
            assert with_args is not None
            assert with_args.validation_error is None
            assert with_args.expanded_prompt.startswith(bare.expanded_prompt)
            assert with_args.expanded_prompt.endswith(f"Additional instructions: {extra}")
            assert expand_slash_command(f"/{cmd_name} {extra}") == with_args.expanded_prompt

    def test_bare_explain_returns_validation_error(self):
        for raw in ("/explain", "  /explain   "):
            parsed = parse_slash_command(raw)
            assert parsed is not None
            assert parsed.name == "explain"
            assert parsed.validation_error == "Usage: /explain <concept>"
            assert parsed.expanded_prompt == ""
            assert expand_slash_command(raw) is None

    def test_unknown_commands_return_none(self):
        assert parse_slash_command("/nonexistent") is None
        assert expand_slash_command("/nonexistent") is None
        assert parse_slash_command("/") is None
        assert expand_slash_command("/") is None

    def test_plain_text_returns_none(self):
        for text in ("", "   ", "hello world", "tell me a /summary"):
            assert parse_slash_command(text) is None
            assert expand_slash_command(text) is None


class TestSystemPromptAndMessages:
    """Tests for _build_system_prompt and _build_messages."""

    def test_build_system_prompt_without_book(self):
        svc = AIService(AIConfig())
        prompt = svc._build_system_prompt()
        assert "Book:" not in prompt
        assert "Current page:" not in prompt
        assert "Current section:" not in prompt

    def test_build_system_prompt_includes_metadata_and_location(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata(
            filename="deep_learning.pdf",
            page_count=420,
            toc_outline="1. Introduction\n2. Linear Algebra",
        )
        svc.update_location(page=14, section="2. Linear Algebra")

        prompt = svc._build_system_prompt()
        assert "Book: deep_learning.pdf (420 pages)" in prompt
        assert "Current page: p.15" in prompt
        assert "Current section: 2. Linear Algebra" in prompt
        assert "Table of Contents:\n1. Introduction\n2. Linear Algebra" in prompt

    def test_build_system_prompt_omits_empty_section(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata("notes.pdf", 10, "")
        svc.update_location(page=0, section="")

        prompt = svc._build_system_prompt()
        assert "Book: notes.pdf (10 pages)" in prompt
        assert "Current page: p.1" in prompt
        assert "Current section:" not in prompt

    def test_build_messages_injects_summary_full_active_history_page_and_rag_context(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata("book.pdf", 50, "Ch1")
        svc.update_location(page=2, section="Ch1")

        session = _make_session(num_rounds=5)  # 10 active messages; all unsummarized kept
        session.compressed_summary = "Earlier discussion summary."
        svc.bind_session(session)

        messages = svc._build_messages(
            user_input="What does this mean?",
            rag_context="Chunk A from book.",
            page_context="Full text of page 3.",
        )

        # System prompt + summary + all 10 active history msgs + page_context + rag_context + user_input
        assert messages[0].role == "system"
        assert "Current page: p.3" in messages[0].content

        assert messages[1] == ChatMessage(
            role="system",
            content="Previous conversation summary:\nEarlier discussion summary.",
        )

        active_history = messages[2:12]
        assert active_history == session.messages

        assert messages[12] == ChatMessage(
            role="system",
            content="Current page content (p.3, Ch1):\nFull text of page 3.",
        )
        assert messages[13] == ChatMessage(
            role="system",
            content="Related content from document:\nChunk A from book.",
        )
        assert messages[14] == ChatMessage(
            role="user",
            content="What does this mean?",
        )

    def test_build_messages_page_context_without_section_and_empty_omitted(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata("book.pdf", 10, "")
        svc.update_location(page=1, section="")

        msgs_with_page = svc._build_messages("hi", page_context="Page 2 body")
        assert msgs_with_page[1] == ChatMessage(
            role="system",
            content="Current page content (p.2):\nPage 2 body",
        )

        msgs_without_page = svc._build_messages("hi")
        assert len(msgs_without_page) == 2
        assert all("Current page content" not in m.content for m in msgs_without_page)

    def test_stream_response_passes_page_context_and_records_history(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata("book.pdf", 10, "")
        svc.update_location(page=4, section="Intro")
        session = _make_session(num_rounds=0)
        svc.bind_session(session)

        captured_kwargs = {}

        async def _fake_acompletion(**kwargs):
            captured_kwargs.update(kwargs)
            return _fake_stream_chunks(["Hello", " world"])

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                tokens = [
                    tok
                    async for tok in svc.stream_response(
                        "Summarize",
                        rag_context="RAG text",
                        page_context="Page 5 text",
                    )
                ]
            return tokens

        tokens = asyncio.run(_run())
        assert tokens == ["Hello", " world"]
        sent_messages = captured_kwargs["messages"]
        assert any(
            m["role"] == "system"
            and m["content"] == "Current page content (p.5, Intro):\nPage 5 text"
            for m in sent_messages
        )
        assert any(
            m["role"] == "system" and m["content"] == "Related content from document:\nRAG text"
            for m in sent_messages
        )
        assert session.messages == [
            ChatMessage(role="user", content="Summarize"),
            ChatMessage(role="assistant", content="Hello world"),
        ]
        assert svc._rounds_since_compress == 1

    def test_stream_response_rolls_back_user_message_on_error_and_cancel(self):
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = _make_session(num_rounds=1)
        svc.bind_session(session)
        initial_msgs = list(session.messages)

        # Pre-stream API error rolls back user message
        async def _run_pre_error():
            with patch(
                "aura.ai_service.acompletion",
                AsyncMock(side_effect=RuntimeError("API down")),
            ):
                try:
                    async for _ in svc.stream_response("Question failing early"):
                        pass
                except RuntimeError as exc:
                    return str(exc)
            return ""

        assert asyncio.run(_run_pre_error()) == "API down"
        assert session.messages == initial_msgs

        # Mid-stream error rolls back user message
        async def _mid_error_acompletion(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="partial"))]
                )
                raise RuntimeError("Stream broken")

            return _gen()

        async def _run_mid_error():
            with patch("aura.ai_service.acompletion", side_effect=_mid_error_acompletion):
                try:
                    async for _ in svc.stream_response("Question failing mid-stream"):
                        pass
                except RuntimeError as exc:
                    return str(exc)
            return ""

        assert asyncio.run(_run_mid_error()) == "Stream broken"
        assert session.messages == initial_msgs

        # 0-token cancellation (before first token) rolls back user message
        async def _pre_token_slow_acompletion(**kwargs):
            await asyncio.sleep(5)
            return _fake_stream_chunks(["never"])

        async def _run_zero_token_cancel():
            entered = asyncio.Event()

            async def _gated_acompletion(**kwargs):
                entered.set()
                return await _pre_token_slow_acompletion(**kwargs)

            with patch("aura.ai_service.acompletion", side_effect=_gated_acompletion):

                async def _consume_zero():
                    async for _ in svc.stream_response("Cancelled before first token"):
                        pass

                task = asyncio.create_task(_consume_zero())
                await entered.wait()
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    return True
            return False

        assert asyncio.run(_run_zero_token_cancel()) is True
        assert session.messages == initial_msgs

        # Mid-stream cancellation (after partial tokens) preserves user + partial *[Cancelled]* reply
        async def _slow_acompletion(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="tok1"))]
                )
                await asyncio.sleep(5)

            return _gen()

        async def _run_cancel():
            with patch("aura.ai_service.acompletion", side_effect=_slow_acompletion):
                got_token = asyncio.Event()

                async def _consume():
                    async for _ in svc.stream_response("Cancelled question"):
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
            *initial_msgs,
            ChatMessage(role="user", content="Cancelled question"),
            ChatMessage(role="assistant", content="tok1\n\n*[Cancelled]*"),
        ]


class TestMaybeCompress:
    """Tests for AIService.maybe_compress."""

    def test_returns_false_without_session_or_below_threshold(self):
        svc = AIService(AIConfig())
        assert asyncio.run(svc.maybe_compress()) is False

        session = _make_session(num_rounds=4)
        svc.bind_session(session)

        with patch("aura.ai_service.acompletion", new_callable=AsyncMock) as mock_comp:
            assert asyncio.run(svc.maybe_compress()) is False
            mock_comp.assert_not_called()

        # Exactly keep (6) messages even with >=5 rounds counter should not compress
        session_short = _make_session(num_rounds=3)
        svc.bind_session(session_short)
        svc._rounds_since_compress = 5
        with patch("aura.ai_service.acompletion", new_callable=AsyncMock) as mock_comp:
            assert asyncio.run(svc.maybe_compress()) is False
            mock_comp.assert_not_called()

    def test_compresses_after_five_rounds(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=5)  # 10 messages -> older=4, keep=6
        svc.bind_session(session)
        svc._rounds_since_compress = 5

        mock_comp = AsyncMock(return_value=_fake_completion_result("Condensed summary"))
        with patch("aura.ai_service.acompletion", mock_comp):
            compressed = asyncio.run(svc.maybe_compress())

        assert compressed is True
        assert session.compressed_summary == "Condensed summary"
        assert len(session.messages) == 6
        assert session.messages[0].content == "user-2"
        assert svc._rounds_since_compress == 0
        mock_comp.assert_awaited_once()

    def test_preserves_messages_appended_concurrently_during_compression(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=5)  # 10 messages (user-0..4, assistant-0..4)
        svc.bind_session(session)
        svc._rounds_since_compress = 5

        async def _slow_acompletion(**kwargs):
            await asyncio.sleep(0.01)
            # Simulate a new round arriving while compression is awaiting LLM
            session.messages.append(ChatMessage(role="user", content="concurrent-user"))
            session.messages.append(ChatMessage(role="assistant", content="concurrent-assistant"))
            return _fake_completion_result("Summary before concurrent turn")

        with patch("aura.ai_service.acompletion", side_effect=_slow_acompletion):
            compressed = asyncio.run(svc.maybe_compress())

        assert compressed is True
        assert session.compressed_summary == "Summary before concurrent turn"
        # Kept 6 recent messages (rounds 2..4) + 2 concurrently appended messages
        assert len(session.messages) == 8
        assert [m.content for m in session.messages] == [
            "user-2",
            "assistant-2",
            "user-3",
            "assistant-3",
            "user-4",
            "assistant-4",
            "concurrent-user",
            "concurrent-assistant",
        ]

    def test_concurrent_maybe_compress_calls_serialize_via_lock(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=5)
        svc.bind_session(session)
        svc._rounds_since_compress = 5

        call_count = 0

        async def _slow_acompletion(**kwargs):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.01)
            return _fake_completion_result("Single summary")

        async def _run():
            return await asyncio.gather(svc.maybe_compress(), svc.maybe_compress())

        with patch("aura.ai_service.acompletion", side_effect=_slow_acompletion):
            results = asyncio.run(_run())

        assert sorted(results) == [False, True]
        assert call_count == 1
        assert len(session.messages) == 6

    def test_returns_false_if_session_changes_during_compression(self):
        svc = AIService(AIConfig())
        session_a = _make_session(num_rounds=5)
        session_b = _make_session(num_rounds=1)
        svc.bind_session(session_a)
        svc._rounds_since_compress = 5

        async def _switch_session(**kwargs):
            svc.bind_session(session_b)
            return _fake_completion_result("Stale summary")

        with patch("aura.ai_service.acompletion", side_effect=_switch_session):
            compressed = asyncio.run(svc.maybe_compress())

        assert compressed is False
        assert session_a.compressed_summary == ""
        assert len(session_a.messages) == 10
        assert session_b.compressed_summary == ""

    def test_returns_false_safely_on_api_error(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=5)
        svc.bind_session(session)
        svc._rounds_since_compress = 5

        with patch(
            "aura.ai_service.acompletion",
            AsyncMock(side_effect=RuntimeError("network error")),
        ):
            compressed = asyncio.run(svc.maybe_compress())

        assert compressed is False
        assert session.compressed_summary == ""
        assert len(session.messages) == 10
        assert svc._rounds_since_compress == 5

    def test_second_compression_preserves_prior_summary_context(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=5)
        session.compressed_summary = "First summary: book covers neural networks."
        svc.bind_session(session)
        svc._rounds_since_compress = 5

        captured_prompt = ""

        async def _fake_acompletion(**kwargs):
            nonlocal captured_prompt
            captured_prompt = kwargs["messages"][0]["content"]
            return _fake_completion_result("Combined summary v2")

        with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
            compressed = asyncio.run(svc.maybe_compress())

        assert compressed is True
        assert "Previous summary:\nFirst summary: book covers neural networks." in captured_prompt
        assert "user: user-0" in captured_prompt
        assert session.compressed_summary == "Combined summary v2"


class _SidebarTestApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.sent_messages: list[AISidebar.ChatMessageSent] = []
        self.cited_pages: list[int] = []
        self.scope_changes: list[ContextScope] = []
        self.model_switch_requests: int = 0
        self.delete_session_requests: int = 0
        self.pin_events: list[tuple[int, bool]] = []

    def compose(self) -> ComposeResult:
        yield AISidebar()

    def on_aisidebar_chat_message_sent(self, event: AISidebar.ChatMessageSent) -> None:
        self.sent_messages.append(event)

    def on_aisidebar_citation_clicked(self, event: AISidebar.CitationClicked) -> None:
        self.cited_pages.append(event.page)

    def on_aisidebar_context_scope_changed(self, event: AISidebar.ContextScopeChanged) -> None:
        self.scope_changes.append(event.scope)

    def on_aisidebar_model_switch_requested(self, event: AISidebar.ModelSwitchRequested) -> None:
        self.model_switch_requests += 1

    def on_aisidebar_delete_session_requested(
        self, event: AISidebar.DeleteSessionRequested
    ) -> None:
        self.delete_session_requests += 1

    def on_aisidebar_message_pin_toggled(self, event: AISidebar.MessagePinToggled) -> None:
        self.pin_events.append((event.message_index, event.pinned))


class TestAISidebar:
    """Tests for AISidebar markup escaping, streaming throttle, and RAG fallback."""

    def test_update_rag_status_fallback_and_ready_states(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test():
                sidebar = app.query_one(AISidebar)
                input_w = sidebar.query_one("#ai-input", ChatInput)
                rag_label = sidebar.query_one("#rag-status", Label)

                # Non-blocking indexing state (#ai-input stays enabled while indexing!)
                sidebar.update_rag_status("Building index...", ready=False)
                assert input_w.disabled is False
                assert input_w.placeholder == "Ask about the current page... (/ for commands)"
                assert sidebar.is_indexing is True
                assert sidebar._ready_for_questions is True
                assert "Page/Chapter Q&A ready" in str(rag_label.content)
                assert not rag_label.has_class("ready")

                # Explicit allow_questions=False still disables input when requested
                sidebar.update_rag_status("Locked", ready=False, allow_questions=False)
                assert input_w.disabled is True
                assert input_w.placeholder == "Wait for indexing to finish before asking questions"
                assert sidebar.is_indexing is False
                assert sidebar._ready_for_questions is False

                # Fallback mode (index unavailable, allow page questions)
                sidebar.update_rag_status("Index unavailable", ready=False, allow_questions=True)
                assert input_w.disabled is False
                assert input_w.placeholder == "Ask about the current page... (/ for commands)"
                assert sidebar.is_indexing is False
                assert sidebar._ready_for_questions is True
                assert not rag_label.has_class("ready")

                # Ready mode
                sidebar.update_rag_status("Ready", ready=True)
                assert input_w.disabled is False
                assert input_w.placeholder == "Ask about the book... (/ for commands)"
                assert sidebar.is_indexing is False
                assert sidebar._ready_for_questions is True
                assert rag_label.has_class("ready")

                # Active streaming disables #ai-input until streaming finishes
                sidebar.begin_ai_response("gpt-4o-mini")
                assert input_w.disabled is True
                sidebar.end_ai_response()
                assert input_w.disabled is False

        asyncio.run(_run())

    def test_submit_preserves_raw_text_for_slash_command(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_rag_status("Fallback", ready=False, allow_questions=True)
                input_w = sidebar.query_one("#ai-input", ChatInput)
                input_w.value = "/summary"
                sidebar._handle_input_submit()
                await pilot.pause()

                assert len(app.sent_messages) == 1
                msg = app.sent_messages[0]
                assert msg.raw_text == "/summary"
                assert msg.text == ("Please provide a concise summary of the following content.")

        asyncio.run(_run())

    def test_rich_markup_escaping_and_throttled_streaming(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                evil = "[bold red]bad[/] [unclosed"

                # Session bar & SessionItem
                session = ChatSession(
                    id="s1",
                    title=evil,
                    book_path="/tmp/book.pdf",
                    messages=[ChatMessage(role="user", content=evil)],
                )
                sidebar.update_session_bar(session)
                await pilot.pause()
                sbar = sidebar.query_one("#session-bar", Label)
                assert sbar.region.right <= sidebar.region.right
                item = SessionItem(session, is_active=True)
                rendered = item.render()
                assert "\\[bold red]" in rendered
                assert evil[:30] in Content.from_markup(rendered).plain

                # Rebuild chat & append user message
                sidebar.rebuild_chat(session)
                sidebar.append_user_message(evil)
                bubbles = list(sidebar.query(ChatBubble))
                assert len(bubbles) == 2

                # Throttled streaming + escaping in model_name and tokens
                sidebar.begin_ai_response(model_name="model/[v1]")
                sidebar.append_ai_token("[tag]")
                sidebar.append_ai_token(" and [/]")
                assert sidebar._stream_flush_pending is True
                await asyncio.sleep(0.08)
                await pilot.pause()
                assert sidebar._stream_flush_pending is False

                # Cancel with remaining un-flushed token
                sidebar.append_ai_token(" tail[x]")
                assert sidebar._stream_flush_pending is True
                sidebar.end_ai_response_cancelled()
                assert sidebar._stream_flush_pending is False
                assert sidebar._streaming is False

                # Normal completion flushes to AiMarkdownBubble and resets state
                sidebar.begin_ai_response(model_name="model/[v2]")
                sidebar.append_ai_token("# Heading\nBody [1]")
                sidebar.end_ai_response()
                assert sidebar._stream_flush_pending is False
                assert sidebar._streaming is False
                assert len(list(sidebar.query(AiMarkdownBubble))) == 1

                # Error bubble escapes markup and resets state
                sidebar.begin_ai_response(model_name="model")
                sidebar.append_ai_token("partial")
                sidebar.show_error(evil)
                assert sidebar._stream_flush_pending is False
                assert sidebar._streaming is False

        asyncio.run(_run())


class TestPhase3AIService:
    """Tests for citations, vision multimodal payloads, and token usage tracking."""

    def test_citation_extraction_linkify_and_href_parsing(self):
        md = (
            "As shown in [p.12] and [p. 3], ignore [p.0], inline `[p.99]`, "
            "and existing [p.7](https://example.com).\n"
            "```python\n# not a citation [p.44]\n```\n"
            "Second mention [p.12]."
        )
        assert extract_cited_pages(md) == [11, 2]
        assert extract_cited_pages(md, max_page=10) == [2]

        linked = linkify_citations(md)
        assert "[p.12](aura://page/12)" in linked
        assert "[p.3](aura://page/3)" in linked
        assert "`[p.99]`" in linked
        assert "[p.44]" in linked
        assert "[p.44](aura://page/44)" not in linked
        assert "[p.7](https://example.com)" in linked

        assert parse_citation_href("aura://page/12") == 11
        assert parse_citation_href("aura://page/0") is None
        assert parse_citation_href("https://example.com") is None

        # Ranges, en-dashes, pp. prefix, comma lists, oversized spans, and max_page bounds
        range_md = (
            "Ranges [p.12-14], [p.16–17], [pp. 19-20], lists [pp. 22, 25] and [p.27, p.29], "
            "oversized [p.40-100], and hallucinated [p.9999]."
        )
        assert extract_cited_pages(range_md, max_page=50) == [
            11,
            12,
            13,
            15,
            16,
            18,
            19,
            21,
            24,
            26,
            28,
            39,
        ]
        linked_ranges = linkify_citations(range_md, max_page=50)
        assert "[p.12-14](aura://page/12)" in linked_ranges
        assert "[p.16-17](aura://page/16)" in linked_ranges
        assert "[p.19-20](aura://page/19)" in linked_ranges
        assert "[p.22](aura://page/22), [p.25](aura://page/25)" in linked_ranges
        assert "[p.27](aura://page/27), [p.29](aura://page/29)" in linked_ranges
        assert "[p.9999]" in linked_ranges
        assert "aura://page/9999" not in linked_ranges

    def test_vision_payload_usage_tracking_and_stream_options_fallback(self):
        img = Image.new("RGB", (32, 32), (10, 20, 30))
        data_url = encode_pil_image_data_url(img)
        assert data_url.startswith("data:image/png;base64,")

        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = _make_session(num_rounds=0)
        svc.bind_session(session)

        seen_calls: list[dict] = []

        async def _fake_acompletion(**kwargs):
            seen_calls.append(dict(kwargs))
            if "stream_options" in kwargs:
                raise TypeError("unexpected keyword argument 'stream_options'")
            return _fake_stream_chunks(
                ["Formula", " clear"],
                usage={"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            )

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                return [
                    tok
                    async for tok in svc.stream_response(
                        "Analyze the equation",
                        image_data_url=data_url,
                    )
                ]

        tokens = asyncio.run(_run())
        assert tokens == ["Formula", " clear"]
        assert len(seen_calls) == 2
        assert "stream_options" not in seen_calls[-1]
        last_msg = seen_calls[-1]["messages"][-1]
        assert last_msg["role"] == "user"
        assert isinstance(last_msg["content"], list)
        assert last_msg["content"][0] == {"type": "text", "text": "Analyze the equation"}
        assert last_msg["content"][1] == {"type": "image_url", "image_url": {"url": data_url}}
        # Session persists plain text only
        assert session.messages[0] == ChatMessage(role="user", content="Analyze the equation")
        assert svc.last_usage == TokenUsage(120, 30, 150, estimated=False)
        assert svc.session_usage.total_tokens == 150
        assert svc.session_usage.format_compact() == "150 tok"

    def test_usage_fallback_estimation_and_k_formatting(self):
        svc = AIService(AIConfig(provider="ollama", model="llama3"))

        async def _fake_acompletion(**kwargs):
            return _fake_stream_chunks(["x" * 40])

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                return [tok async for tok in svc.stream_response("hello world")]

        asyncio.run(_run())
        assert svc.last_usage.estimated is True
        assert svc.last_usage.total_tokens > 0
        assert svc.last_usage.format_compact().startswith("~")

        big = TokenUsage(prompt_tokens=800, completion_tokens=700, total_tokens=1500)
        assert big.format_compact() == "1.5k tok"


class TestPhase3AISidebar:
    """Tests for CitationBar, markdown links, scope cycling, and ChatInput."""

    def test_citations_sources_preview_and_markdown_link_jump(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                sources = [
                    RetrievedChunk(
                        text="Gradient descent snippet", page_num=3, section="Ch2", distance=0.1
                    ),
                    RetrievedChunk(
                        text="Backprop snippet", page_num=6, section="Ch3", distance=0.2
                    ),
                ]
                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token("See [p.4] and [p.7].")
                sidebar.end_ai_response(sources=sources)
                await pilot.pause()

                bar = sidebar.query_one(CitationBar)
                chips = list(bar.query(CitationChip))
                assert [c._page for c in chips] == [3, 6]
                source_items = list(bar.query(SourcePreviewItem))
                assert len(source_items) == 2

                # Clicking chip emits CitationClicked
                chips[0].on_click()
                await pilot.pause()
                assert app.cited_pages[-1] == 3

                # Ctrl+G / jump_citation cycles through cited pages
                sidebar.action_jump_citation()
                sidebar.action_jump_citation()
                await pilot.pause()
                assert app.cited_pages[-2:] == [3, 6]

                # Clicking an aura://page/N link inside AiMarkdownBubble emits CitationClicked
                md_bubble = sidebar.query_one(AiMarkdownBubble)
                md_child = md_bubble.children[0]
                await pilot.click(md_child, offset=(6, 0))
                await pilot.pause()
                assert 3 in app.cited_pages

        asyncio.run(_run())

    def test_chat_input_multiline_history_and_scope_model_controls(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_rag_status("Ready", ready=True)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                chat_input.focus()
                await pilot.pause()

                # Scope cycling
                assert sidebar.context_scope == ContextScope.BOOK
                sidebar.action_cycle_scope()
                assert sidebar.context_scope == ContextScope.CHAPTER
                sidebar.action_cycle_scope()
                assert sidebar.context_scope == ContextScope.PAGE
                sidebar.action_cycle_scope()
                assert sidebar.context_scope == ContextScope.BOOK
                await pilot.pause()
                assert app.scope_changes == [
                    ContextScope.CHAPTER,
                    ContextScope.PAGE,
                    ContextScope.BOOK,
                ]

                # /model works even when input is handled locally
                chat_input.value = "/model"
                await pilot.press("enter")
                await pilot.pause()
                assert app.model_switch_requests == 1

                # Multi-line input with Ctrl+J and Enter to submit
                chat_input.value = "First line"
                chat_input.move_cursor((0, len("First line")))
                await pilot.press("ctrl+j")
                chat_input.insert("Second line")
                assert chat_input.value == "First line\nSecond line"
                await pilot.press("enter")
                await pilot.pause()
                assert app.sent_messages[-1].text == "First line\nSecond line"

                # Submit a second single-line prompt
                chat_input.value = "Second question"
                chat_input.move_cursor((0, len("Second question")))
                await pilot.press("enter")
                await pilot.pause()

                # Up/Down cycles prompt history while preserving unsent draft
                chat_input.value = "Unsent draft"
                chat_input.move_cursor((0, 0))
                await pilot.press("up")
                assert chat_input.value == "Second question"
                await pilot.press("up")
                assert chat_input.value == "First line\nSecond line"
                # Cursor starts on line 0 when recalled so Up/Down behaves consistently
                await pilot.press("down")
                assert chat_input.cursor_location[0] == 1
                await pilot.press("down")
                assert chat_input.value == "Second question"
                await pilot.press("down")
                assert chat_input.value == "Unsent draft"

        asyncio.run(_run())

    def test_stream_isolation_and_compress_preserves_pinned_qa(self):
        # Mid-stream session switch must not write old reply into new session
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        sess_a = _make_session(num_rounds=0)
        sess_b = _make_session(num_rounds=0)
        svc.bind_session(sess_a)

        async def _switching_acompletion(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="Old "))]
                )
                svc.bind_session(sess_b)
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="reply"))]
                )

            return _gen()

        async def _run_stream():
            with patch("aura.ai_service.acompletion", side_effect=_switching_acompletion):
                return [tok async for tok in svc.stream_response("Question A")]

        tokens = asyncio.run(_run_stream())
        assert tokens == ["Old ", "reply"]
        assert len(sess_a.messages) == 1  # user prompt only; assistant not appended after switch
        assert sess_b.messages == []

        # maybe_compress retains pinned assistant answers + preceding user prompts from older rounds
        sess_c = _make_session(num_rounds=5)  # 10 msgs -> older_count=4
        sess_c.messages[1].pinned = True
        svc.bind_session(sess_c)
        svc._rounds_since_compress = 5
        mock_comp = AsyncMock(return_value=_fake_completion_result("Summary keeping pins"))
        with patch("aura.ai_service.acompletion", mock_comp):
            assert asyncio.run(svc.maybe_compress()) is True
        assert sess_c.messages[0] == ChatMessage(role="user", content="user-0")
        assert sess_c.messages[1] == ChatMessage(
            role="assistant", content="assistant-0", pinned=True
        )
        assert [m.content for m in sess_c.messages] == [
            "user-0",
            "assistant-0",
            "user-2",
            "assistant-2",
            "user-3",
            "assistant-3",
            "user-4",
            "assistant-4",
        ]

    def test_ctrl_d_deletes_session_over_text_area_and_pin_event_stores_state(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                chat_input.focus()
                chat_input.value = "abc"
                chat_input.move_cursor((0, 0))
                await pilot.pause()

                await pilot.press("ctrl+d")
                await pilot.pause()
                assert app.delete_session_requests == 1
                assert chat_input.value == "abc"

                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token("Pinned reply")
                sidebar.end_ai_response(message_index=1, pinned=False)
                await pilot.pause()
                sidebar.action_pin_last_message()
                await pilot.pause()
                assert app.pin_events == [(1, True)]

        asyncio.run(_run())

    def test_rag_status_escapes_markup_and_no_doc_blocked_hint(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                input_w = sidebar.query_one("#ai-input", ChatInput)

                # Before any document is opened, blocked submit explains no document is loaded
                assert sidebar._has_document is False
                input_w.value = "Hello?"
                sidebar._handle_input_submit()
                await pilot.pause()
                bubbles = list(sidebar.query(ChatBubble))
                assert len(bubbles) == 1
                assert "No document loaded. Press 'o' to open a document first." in str(
                    bubbles[0].content
                )

                # Brackets / closing tags in error message do not raise MarkupError
                sidebar.update_rag_status(
                    "Index failed (current-page mode): [red][/v1/embeddings]",
                    ready=False,
                    allow_questions=True,
                )
                await pilot.pause()
                assert sidebar._has_document is True
                rag_label = sidebar.query_one("#rag-status", Label)
                assert "[/v1/embeddings]" in str(rag_label.content)

                # Once a document is loaded and indexing is in progress, blocked hint says indexing
                sidebar.update_rag_status("Building index...", ready=False)
                sidebar.show_index_blocked_hint()
                await pilot.pause()
                bubbles = list(sidebar.query(ChatBubble))
                assert "still being built" in str(bubbles[-1].content)

        asyncio.run(_run())

    def test_toggle_message_pin_rejects_non_assistant_message(self, tmp_path):
        mgr = SessionManager(base_dir=tmp_path / "sessions")
        session = mgr.create_session("/tmp/book.pdf", "Pin Test")
        session.messages.extend(
            [
                ChatMessage(role="user", content="Question"),
                ChatMessage(role="assistant", content="Answer"),
            ]
        )
        mgr.save_session(session)

        assert mgr.toggle_message_pin(session, 0) is None
        assert session.messages[0].pinned is False
        assert mgr.toggle_message_pin(session, 1) is True
        assert session.messages[1].pinned is True


class TestAuditAIOptimizations:
    """Focused tests for A1, A2, A4, A5, A8, A9, and A12 audit changes."""

    def test_lazy_litellm_import_keeps_litellm_out_of_startup(self):
        assert inspect.iscoroutinefunction(ai_service_mod.acompletion)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, aura.app; assert 'litellm' not in sys.modules",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_stream_options_latch_reset_and_generic_error_guard(self):
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        seen_calls: list[dict] = []

        async def _reject_stream_options(**kwargs):
            seen_calls.append(dict(kwargs))
            if "stream_options" in kwargs:
                raise TypeError("unexpected keyword argument 'stream_options'")
            return _fake_stream_chunks(["ok"])

        async def _run_latch():
            with patch("aura.ai_service.acompletion", side_effect=_reject_stream_options):
                _ = [tok async for tok in svc.stream_response("turn 1")]
                assert len(seen_calls) == 2
                assert "stream_options" in seen_calls[0]
                assert "stream_options" not in seen_calls[1]

                # Turn 2 skips stream_options immediately (1 call, no failed retry)
                _ = [tok async for tok in svc.stream_response("turn 2")]
                assert len(seen_calls) == 3
                assert "stream_options" not in seen_calls[2]

                # update_config resets the latch so the new config tries stream_options again
                svc.update_config(AIConfig(provider="openai", model="gpt-4o", api_key="sk-test"))
                _ = [tok async for tok in svc.stream_response("turn 3")]
                assert len(seen_calls) == 5
                assert "stream_options" in seen_calls[3]
                assert "stream_options" not in seen_calls[4]

        asyncio.run(_run_latch())

        # Generic "unsupported" error retries once WITHOUT latching False
        svc2 = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        calls2: list[dict] = []

        async def _generic_unsupported(**kwargs):
            calls2.append(dict(kwargs))
            if "stream_options" in kwargs:
                raise RuntimeError("unsupported feature for this route")
            return _fake_stream_chunks(["ok"])

        async def _run_generic():
            with patch("aura.ai_service.acompletion", side_effect=_generic_unsupported):
                _ = [tok async for tok in svc2.stream_response("q1")]
                assert svc2._stream_options_supported is True
                _ = [tok async for tok in svc2.stream_response("q2")]
                assert len(calls2) == 4
                assert "stream_options" in calls2[2]

        asyncio.run(_run_generic())

    def test_clear_all_resets_rounds_since_compress_and_usage(self):
        svc = AIService(AIConfig())
        session = _make_session(num_rounds=2)
        svc.bind_session(session)
        svc._rounds_since_compress = 5
        svc._last_usage = TokenUsage(10, 20, 30)
        svc._session_usage = TokenUsage(100, 200, 300)

        svc.clear_all()
        assert svc._session is None
        assert svc._rounds_since_compress == 0
        assert svc.last_usage.total_tokens == 0
        assert svc.session_usage.total_tokens == 0

    def test_streaming_bubble_freeze_extreme_line_and_cancelled_cleanup(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)

                # Multi-line stream >1600 chars freezes on newline boundaries
                sidebar.begin_ai_response("model/[v1]")
                line = "Paragraph text with [brackets] and trailing \\\n"
                sidebar.append_ai_token(line * 45)  # ~2070 chars
                await asyncio.sleep(0.12)
                await pilot.pause()

                stream_bubbles = list(sidebar.query(_StreamingBubble))
                assert len(stream_bubbles) == 1
                assert len(list(stream_bubbles[0].query(Static))) >= 2

                # Cancel with un-flushed tail appends [Cancelled] and keeps bubble until cleared
                sidebar.append_ai_token("final pending [tag]")
                sidebar.end_ai_response_cancelled()
                await pilot.pause()
                assert sidebar._streaming is False
                assert len(list(sidebar.query(_StreamingBubble))) == 1
                tail_text = str(stream_bubbles[0]._tail.content)
                assert "final pending [tag]" in tail_text
                assert "[Cancelled]" in tail_text

                # action_clear_chat must remove cancelled _StreamingBubble (no leak)
                sidebar.action_clear_chat()
                await pilot.pause()
                assert list(sidebar.query(_StreamingBubble)) == []

                # rebuild_chat must also remove cancelled _StreamingBubble (no leak)
                sidebar.begin_ai_response("model")
                sidebar.append_ai_token("partial")
                sidebar.end_ai_response_cancelled()
                await pilot.pause()
                assert len(list(sidebar.query(_StreamingBubble))) == 1

                sidebar.rebuild_chat(_make_session(num_rounds=1))
                await pilot.pause()
                assert list(sidebar.query(_StreamingBubble)) == []

                # Extreme unbroken single line (>8 KB) falls back to splitting without hanging
                sidebar.begin_ai_response("model")
                sidebar.append_ai_token(("word " * 2000).strip())  # ~10 KB, no '\n'
                await asyncio.sleep(0.12)
                await pilot.pause()
                sb_extreme = sidebar.query_one(_StreamingBubble)
                assert len(list(sb_extreme.query(Static))) >= 2
                sidebar.end_ai_response()
                await pilot.pause()
                assert list(sidebar.query(_StreamingBubble)) == []

        asyncio.run(_run())

    def test_session_summary_item_and_citation_bar_empty_sources(self):
        assert "\\[bold]" in escape_markup("[bold]hi[/]")

        summary = SessionSummary(
            id="sum-1",
            title="[bold]Study[/]",
            book_path="/tmp/book.pdf",
            message_count=7,
            updated_at="2026-01-01T00:00:00+00:00",
        )
        item = SessionItem(summary, is_active=True)
        rendered = item.render()
        assert "\\[bold]Study" in rendered
        assert "(7 msgs)" in rendered

        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.refresh_session_list([summary], active_id="sum-1")
                await pilot.pause()
                items = list(sidebar.query(SessionItem))
                assert len(items) == 1

                # CitationBar without sources omits empty #source-list container
                sidebar.begin_ai_response("m")
                sidebar.append_ai_token("See [p.2].")
                sidebar.end_ai_response(sources=[], message_index=1)
                await pilot.pause()
                bar = sidebar.query_one(CitationBar)
                assert list(bar.query("#source-list")) == []

        asyncio.run(_run())

    def test_l4_new_session_blocked_while_streaming(self):
        new_requests: list[AISidebar.NewSessionRequested] = []

        class _SpyApp(_SidebarTestApp):
            def on_aisidebar_new_session_requested(
                self, event: AISidebar.NewSessionRequested
            ) -> None:
                new_requests.append(event)

        async def _run():
            app = _SpyApp()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.begin_ai_response("model")
                assert sidebar._streaming is True

                sidebar.action_new_session()
                await pilot.click("#session-new-btn")
                await pilot.pause()
                assert new_requests == []

                sidebar.end_ai_response()
                await pilot.pause()
                assert sidebar._streaming is False
                sidebar.action_new_session()
                await pilot.pause()
                assert len(new_requests) == 1

        asyncio.run(_run())
