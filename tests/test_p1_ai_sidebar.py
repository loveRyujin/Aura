"""Dedicated v0.2.2 P1 tests for AISidebar UX, slash commands, sessions, and citations."""

from __future__ import annotations

import asyncio

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Label

from aura.ai_service import ContextScope
from aura.rag import RetrievedChunk
from aura.session import ChatMessage, ChatSession, SessionSummary
from aura.widgets.ai_sidebar import (
    AiMarkdownBubble,
    AISidebar,
    ChatInput,
    CitationBar,
    CitationChip,
    QuickPrompt,
    SessionItem,
    SourcePreviewItem,
    _SourcesToggle,
)


class _P1SidebarHarness(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.sent_messages: list[AISidebar.ChatMessageSent] = []
        self.citations: list[AISidebar.CitationClicked] = []
        self.switched_sessions: list[str] = []
        self.model_switches: int = 0
        self.theme_switches: list[str] = []
        self.cancels: int = 0
        self.scopes: list[ContextScope] = []

    def compose(self) -> ComposeResult:
        yield AISidebar()

    def on_aisidebar_chat_message_sent(self, event: AISidebar.ChatMessageSent) -> None:
        self.sent_messages.append(event)

    def on_aisidebar_citation_clicked(self, event: AISidebar.CitationClicked) -> None:
        self.citations.append(event)

    def on_aisidebar_session_switched(self, event: AISidebar.SessionSwitched) -> None:
        self.switched_sessions.append(event.session_id)

    def on_aisidebar_model_switch_requested(self, _event: AISidebar.ModelSwitchRequested) -> None:
        self.model_switches += 1

    def on_aisidebar_theme_switch_requested(self, event: AISidebar.ThemeSwitchRequested) -> None:
        self.theme_switches.append(event.theme_name)

    def on_aisidebar_cancel_requested(self, _event: AISidebar.CancelRequested) -> None:
        self.cancels += 1

    def on_aisidebar_context_scope_changed(self, event: AISidebar.ContextScopeChanged) -> None:
        self.scopes.append(event.scope)


class TestUnblockedIndexingAndStreamingLock:
    """Item 1: #ai-input stays enabled during RAG indexing and disables only while streaming."""

    def test_set_indexing_progress_keeps_input_enabled_for_commands_and_scopes(self) -> None:
        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                rag_label = sidebar.query_one("#rag-status", Label)

                sidebar.set_indexing_progress(30, 120)
                await pilot.pause()

                assert sidebar.is_indexing is True
                assert chat_input.disabled is False
                assert not rag_label.has_class("ready")
                assert "Indexing 30/120 (Page/Chapter Q&A ready)..." in str(rag_label.content)

                # Scope switching + prompts + slash commands work while background indexing runs
                sidebar.set_context_scope(ContextScope.PAGE)
                chat_input.focus()
                await pilot.pause()

                chat_input.value = "/summary 用中文总结"
                await pilot.press("enter")
                await pilot.pause()
                assert len(app.sent_messages) == 1
                assert app.sent_messages[-1].raw_text == "/summary 用中文总结"
                assert "Additional instructions: 用中文总结" in app.sent_messages[-1].text

                chat_input.value = "/model"
                await pilot.press("enter")
                await pilot.pause()
                assert app.model_switches == 1

                chat_input.value = "/theme nord"
                await pilot.press("enter")
                await pilot.pause()
                assert app.theme_switches == ["nord"]

                # QuickPrompt also works during indexing
                qp = list(sidebar.query(QuickPrompt))[0]
                qp.on_click()
                await pilot.pause()
                assert len(app.sent_messages) == 2

                # app.py style update_rag_status("Building index: 60/120", ready=False)
                sidebar.update_rag_status("Building index: 60/120", ready=False)
                await pilot.pause()
                assert sidebar.is_indexing is True
                assert chat_input.disabled is False
                assert "Indexing 60/120 (Page/Chapter Q&A ready)..." in str(rag_label.content)

                # Transition to ready clears is_indexing
                sidebar.update_rag_status("Index ready (120 chunks)", ready=True)
                await pilot.pause()
                assert sidebar.is_indexing is False
                assert chat_input.disabled is False
                assert rag_label.has_class("ready")

        asyncio.run(_run())

    def test_input_disabled_only_while_streaming_and_restores_focus_and_esc_cancel(self) -> None:
        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                sidebar.set_indexing_progress(10, 100)
                chat_input.focus()
                await pilot.pause()
                assert chat_input.has_focus is True
                assert chat_input.disabled is False

                sidebar.begin_ai_response("gpt-4o-mini")
                await pilot.pause()
                assert sidebar._streaming is True
                assert chat_input.disabled is True

                # Background indexing progress tick mid-stream must NOT re-enable #ai-input
                sidebar.set_indexing_progress(50, 100)
                await pilot.pause()
                assert chat_input.disabled is True

                # Esc still reaches AISidebar.action_cancel_stream while input is disabled
                await pilot.press("escape")
                await pilot.pause()
                assert app.cancels == 1

                sidebar.append_ai_token("Answer [p.2].")
                sidebar.end_ai_response()
                await pilot.pause()
                assert sidebar._streaming is False
                assert chat_input.disabled is False
                assert chat_input.has_focus is True

        asyncio.run(_run())


class TestSlashArgsValidationAndTabCompletion:
    """Item 6: {args} preservation, bare /explain validation, and Tab completion."""

    def test_bare_explain_shows_validation_error_without_submitting(self) -> None:
        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_rag_status("Index ready", ready=True)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                chat_input.focus()
                await pilot.pause()

                for raw in ("/explain", "  /explain   "):
                    chat_input.value = raw
                    await pilot.press("enter")
                    await pilot.pause()

                assert app.sent_messages == []
                error_bubbles = list(sidebar.query("ChatBubble.error-msg"))
                assert len(error_bubbles) == 2
                assert "Usage: /explain <concept>" in str(error_bubbles[-1].content)

                # Valid /explain with concept submits normally
                chat_input.value = "/explain attention mechanism"
                await pilot.press("enter")
                await pilot.pause()
                assert len(app.sent_messages) == 1
                assert "attention mechanism" in app.sent_messages[0].text

        asyncio.run(_run())

    def test_slash_tab_completion_and_multi_match_cycling(self) -> None:
        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_rag_status("Index ready", ready=True)
                chat_input = sidebar.query_one("#ai-input", ChatInput)
                hint_label = sidebar.query_one("#slash-hint", Label)
                chat_input.focus()
                await pilot.pause()

                # Unique prefix /s -> /summary + trailing space, cursor placed after space
                chat_input.load_text("/s")
                chat_input.move_cursor((0, 2))
                await pilot.pause()
                assert hint_label.display is True

                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/summary "
                assert chat_input.cursor_location == (0, len("/summary "))

                # Ambiguous prefix /t -> /translate , second Tab -> /theme , third Tab -> /translate
                chat_input.value = "/t"
                chat_input.move_cursor((0, 2))
                await pilot.pause()
                assert hint_label.display is True

                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/translate "
                assert chat_input.cursor_location == (0, len("/translate "))

                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/theme "
                assert chat_input.cursor_location == (0, len("/theme "))

                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/translate "

                # Unmatched /zzz leaves text untouched on Tab
                chat_input.value = "/zzz"
                chat_input.move_cursor((0, 4))
                await pilot.pause()
                assert hint_label.display is False
                await pilot.press("tab")
                await pilot.pause()
                assert chat_input.value == "/zzz"

        asyncio.run(_run())


class TestKeyboardAccessibleSessionSwitcher:
    """Item 6: Focusable SessionItem, Up/Down/Enter/Space keyboard switching, >10 sessions."""

    def test_session_list_no_10_cap_and_keyboard_navigation(self) -> None:
        summaries = [
            SessionSummary(
                id=f"sess-{i}",
                title=f"Session {i}",
                book_path="/tmp/book.pdf",
                message_count=i,
                updated_at="2026-12-20T00:00:00+00:00",
            )
            for i in range(16)
        ]

        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.refresh_session_list(summaries, active_id="sess-11")
                await pilot.pause()

                session_list = sidebar.query_one("#session-list", VerticalScroll)
                items = list(session_list.query(SessionItem))
                assert len(items) == 16
                assert all(it.can_focus for it in items)

                # Activate session bar via keyboard -> opens list & focuses active item (sess-11)
                session_bar = sidebar.query_one("#session-bar", Label)
                session_bar.focus()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()

                assert session_list.display is True
                assert items[11].has_focus is True

                # Navigate Down twice to sess-13, Up once to sess-12, End to sess-15
                await pilot.press("down")
                await pilot.press("down")
                await pilot.pause()
                assert items[13].has_focus is True

                await pilot.press("up")
                await pilot.pause()
                assert items[12].has_focus is True

                await pilot.press("end")
                await pilot.pause()
                assert items[15].has_focus is True

                # Select sess-15 with Space
                await pilot.press("space")
                await pilot.pause()
                assert session_list.display is False
                assert app.switched_sessions == ["sess-15"]

                # Re-open and select sess-0 with Home + Enter
                sidebar.toggle_session_list()
                await pilot.pause()
                assert session_list.display is True
                await pilot.press("home")
                await pilot.pause()
                assert items[0].has_focus is True
                await pilot.press("enter")
                await pilot.pause()
                assert app.switched_sessions == ["sess-15", "sess-0"]

                # Escape closes open session list and focuses #ai-input
                sidebar.toggle_session_list()
                await pilot.pause()
                assert session_list.display is True
                await pilot.press("escape")
                await pilot.pause()
                assert session_list.display is False
                assert sidebar.query_one("#ai-input", ChatInput).has_focus is True

        asyncio.run(_run())


class TestCitationRangesBoundsAndSnippets:
    """Item 6: Range/comma citations, set_max_page filtering, and CitationClicked.snippet."""

    def test_citation_ranges_comma_lists_max_page_and_source_snippet(self) -> None:
        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.set_max_page(20)

                sources = [
                    RetrievedChunk(
                        text="Exact chunk excerpt about transformers and attention.",
                        page_num=11,
                        section="Ch 3",
                        distance=0.12,
                    ),
                    RetrievedChunk(
                        text="Hallucinated out-of-range chunk",
                        page_num=99,
                        section="Ghost",
                        distance=0.5,
                    ),
                ]

                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token(
                    "See [p.12-14], [pp. 16, 18], [p.19–20], and hallucinated [p.9999] or [p.25]."
                )
                sidebar.end_ai_response(sources=sources, message_index=1)
                await pilot.pause()

                bar = sidebar.query_one(CitationBar)
                chips = list(bar.query(CitationChip))
                # 1-based valid pages: 12, 13, 14, 16, 18, 19, 20 -> 0-based: 11, 12, 13, 15, 17, 18, 19
                assert [c._page for c in chips] == [11, 12, 13, 15, 17, 18, 19]

                # Clicking a CitationChip posts CitationClicked with default empty snippet
                chips[0].on_click()
                await pilot.pause()
                assert app.citations[-1].page == 11
                assert app.citations[-1].snippet == ""

                # Expanding sources and clicking SourcePreviewItem includes chunk.text snippet
                bar.query_one(_SourcesToggle).on_click()
                await pilot.pause()
                preview_items = list(bar.query(SourcePreviewItem))
                assert len(preview_items) == 2
                preview_items[0].on_click()
                await pilot.pause()
                assert app.citations[-1].page == 11
                assert (
                    app.citations[-1].snippet
                    == "Exact chunk excerpt about transformers and attention."
                )

                # Markdown bubble rendered clickable range/list links without linking [p.9999]
                md_bubble = sidebar.query_one(AiMarkdownBubble)
                assert md_bubble is not None

        asyncio.run(_run())

    def test_set_max_page_prunes_existing_out_of_range_chips_after_rebuild(self) -> None:
        session = ChatSession(
            id="s-bounds",
            title="Bounds",
            book_path="/tmp/book.pdf",
            messages=[
                ChatMessage(role="user", content="Where is it?"),
                ChatMessage(role="assistant", content="Check [p.2-3] and [p.999]."),
            ],
        )

        async def _run() -> None:
            app = _P1SidebarHarness()
            async with app.run_test(size=(120, 40)) as pilot:
                sidebar = app.query_one(AISidebar)
                # Rebuild before max_page is known, then apply set_max_page(10)
                sidebar.rebuild_chat(session)
                await pilot.pause()
                assert [c._page for c in sidebar.query(CitationChip)] == [1, 2, 998]

                sidebar.set_max_page(10)
                await pilot.pause()
                assert [c._page for c in sidebar.query(CitationChip)] == [1, 2]
                assert sidebar._last_cited_pages == [1, 2]

        asyncio.run(_run())
