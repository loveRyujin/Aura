"""Tests for ai_service.py and AISidebar widget behaviors."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from textual.app import App, ComposeResult
from textual.content import Content
from textual.widgets import Input, Label

from aura.ai_service import (
    SLASH_COMMANDS,
    AIService,
    ParsedSlashCommand,
    expand_slash_command,
    parse_slash_command,
)
from aura.config import AIConfig
from aura.session import ChatMessage, ChatSession
from aura.widgets.ai_sidebar import (
    AiMarkdownBubble,
    AISidebar,
    ChatBubble,
    SessionItem,
)


def _fake_completion_result(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _fake_stream_chunks(tokens: list[str]):
    async def _gen():
        for tok in tokens:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))]
            )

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
        }
        assert set(SLASH_COMMANDS.keys()) == set(expected_page_ctx.keys())

        for name, needs_ctx in expected_page_ctx.items():
            raw = f"/{name} some arg" if name in ("translate", "explain") else f"/{name}"
            parsed = parse_slash_command(raw)
            assert isinstance(parsed, ParsedSlashCommand)
            assert parsed.name == name
            assert parsed.needs_page_context is needs_ctx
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

    def test_build_messages_injects_summary_window_page_and_rag_context(self):
        svc = AIService(AIConfig())
        svc.set_pdf_metadata("book.pdf", 50, "Ch1")
        svc.update_location(page=2, section="Ch1")

        session = _make_session(num_rounds=5)  # 10 messages; window keeps last 6
        session.compressed_summary = "Earlier discussion summary."
        svc.bind_session(session)

        messages = svc._build_messages(
            user_input="What does this mean?",
            rag_context="Chunk A from book.",
            page_context="Full text of page 3.",
        )

        # System prompt + summary + 6 recent + page_context + rag_context + user_input
        assert messages[0].role == "system"
        assert "Current page: p.3" in messages[0].content

        assert messages[1] == ChatMessage(
            role="system",
            content="Previous conversation summary:\nEarlier discussion summary.",
        )

        recent = messages[2:8]
        assert recent == session.messages[-6:]

        assert messages[8] == ChatMessage(
            role="system",
            content="Current page content (p.3, Ch1):\nFull text of page 3.",
        )
        assert messages[9] == ChatMessage(
            role="system",
            content="Related content from document:\nChunk A from book.",
        )
        assert messages[10] == ChatMessage(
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
            m["role"] == "system"
            and m["content"] == "Related content from document:\nRAG text"
            for m in sent_messages
        )
        assert session.messages == [
            ChatMessage(role="user", content="Summarize"),
            ChatMessage(role="assistant", content="Hello world"),
        ]
        assert svc._rounds_since_compress == 1


class TestMaybeCompress:
    """Tests for AIService.maybe_compress."""

    def test_returns_false_without_session_or_below_threshold(self):
        svc = AIService(AIConfig())
        assert asyncio.run(svc.maybe_compress()) is False

        session = _make_session(num_rounds=5)
        svc.bind_session(session)
        svc._rounds_since_compress = 4

        with patch("aura.ai_service.acompletion", new_callable=AsyncMock) as mock_comp:
            assert asyncio.run(svc.maybe_compress()) is False
            mock_comp.assert_not_called()

        # Exactly keep (6) messages even with >=5 rounds should not compress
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
            session.messages.append(
                ChatMessage(role="assistant", content="concurrent-assistant")
            )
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


class _SidebarTestApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.sent_messages: list[AISidebar.ChatMessageSent] = []

    def compose(self) -> ComposeResult:
        yield AISidebar()

    def on_aisidebar_chat_message_sent(
        self, event: AISidebar.ChatMessageSent
    ) -> None:
        self.sent_messages.append(event)


class TestAISidebar:
    """Tests for AISidebar markup escaping, streaming throttle, and RAG fallback."""

    def test_update_rag_status_fallback_and_ready_states(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test():
                sidebar = app.query_one(AISidebar)
                input_w = sidebar.query_one("#ai-input", Input)
                rag_label = sidebar.query_one("#rag-status", Label)

                # Blocked state
                sidebar.update_rag_status("Building index...", ready=False)
                assert input_w.disabled is True
                assert (
                    input_w.placeholder
                    == "Wait for indexing to finish before asking questions"
                )
                assert sidebar._ready_for_questions is False
                assert not rag_label.has_class("ready")

                # Fallback mode (index unavailable/building, allow page questions)
                sidebar.update_rag_status(
                    "Index unavailable", ready=False, allow_questions=True
                )
                assert input_w.disabled is False
                assert (
                    input_w.placeholder
                    == "Ask about the current page... (/ for commands)"
                )
                assert sidebar._ready_for_questions is True
                assert not rag_label.has_class("ready")

                # Ready mode
                sidebar.update_rag_status("Ready", ready=True)
                assert input_w.disabled is False
                assert (
                    input_w.placeholder == "Ask about the book... (/ for commands)"
                )
                assert sidebar._ready_for_questions is True
                assert rag_label.has_class("ready")

        asyncio.run(_run())

    def test_submit_preserves_raw_text_for_slash_command(self):
        async def _run():
            app = _SidebarTestApp()
            async with app.run_test() as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_rag_status(
                    "Fallback", ready=False, allow_questions=True
                )
                input_w = sidebar.query_one("#ai-input", Input)
                input_w.value = "/summary"
                sidebar._handle_input_submit()
                await pilot.pause()

                assert len(app.sent_messages) == 1
                msg = app.sent_messages[0]
                assert msg.raw_text == "/summary"
                assert msg.text == (
                    "Please provide a concise summary of the following content."
                )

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
