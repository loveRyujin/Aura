"""Regression tests for v0.2.1 P0 Item 5: multi-turn history, compression sources/banner, and cancel sync."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
from textual.app import App, ComposeResult
from textual.widgets import Label, Static

from aura.ai_service import AIService
from aura.app import AuraApp
from aura.config import AIConfig, AppConfig, EmbeddingConfig
from aura.rag import RetrievedChunk
from aura.session import ChatMessage, ChatSession, SessionManager, serialize_message_sources
from aura.storage import AuraDatabase
from aura.widgets.ai_sidebar import (
    AiMarkdownBubble,
    AISidebar,
    ChatBubble,
    ChatInput,
    CitationBar,
    CompressedSummaryBanner,
    PinChip,
    SourcePreviewItem,
    _SourcesToggle,
    _StreamingBubble,
)


def _fake_completion_result(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _fake_stream_chunks(tokens: list[str]):
    async def _gen():
        for tok in tokens:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])

    return _gen()


def _create_pdf(path: Path, pages: int = 6) -> Path:
    doc = pymupdf.open()
    for idx in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {idx + 1} content about neural attention.")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setattr("aura.storage._DEFAULT_DB_PATH", tmp_path / "aura.db")
    monkeypatch.setattr("aura.storage._LEGACY_DIR", tmp_path / "legacy")
    monkeypatch.setattr("aura.bookmarks._DEFAULT_PATH", tmp_path / "bookmarks.json")
    monkeypatch.setattr("aura.recent_files._DEFAULT_PATH", tmp_path / "recent.json")
    monkeypatch.setattr("aura.session._DEFAULT_DIR", tmp_path / "sessions")
    monkeypatch.setattr("aura.rag._INDEX_DIR", tmp_path / "indexes")
    monkeypatch.setattr("aura.config.USER_CONFIG_PATH", tmp_path / "aura.toml")
    monkeypatch.setattr("aura.config.DEFAULT_CONFIG_PATHS", [tmp_path / "aura.toml"])
    return tmp_path


class _StandaloneSidebarApp(App):
    def __init__(self) -> None:
        super().__init__()
        self.cited_pages: list[int] = []
        self.cancel_requests: int = 0

    def compose(self) -> ComposeResult:
        yield AISidebar()

    def on_aisidebar_citation_clicked(self, event: AISidebar.CitationClicked) -> None:
        self.cited_pages.append(event.page)

    def on_aisidebar_cancel_requested(self, event: AISidebar.CancelRequested) -> None:
        self.cancel_requests += 1


class TestP0MultiTurnHistoryAndCompression:
    """Verify zero turn-drop before compression, reload-resilient threshold, and lock safety."""

    def test_zero_turn_drop_across_rounds_and_session_reload_before_compression(self):
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = ChatSession(id="s1", title="Chat 1", book_path="/tmp/book.pdf")
        svc.bind_session(session)

        sent_prompts: list[list[dict]] = []

        async def _fake_acompletion(**kwargs):
            if kwargs.get("stream"):
                sent_prompts.append(list(kwargs["messages"]))
                turn_no = len(sent_prompts)
                return _fake_stream_chunks([f"answer-{turn_no}"])
            return _fake_completion_result("Summary of turns 1 and 2.")

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                # Turns 1..4: below threshold (4 rounds), no compression yet
                for turn in range(1, 5):
                    _ = [tok async for tok in svc.stream_response(f"question-{turn}")]
                    assert await svc.maybe_compress() is False

                # Simulate app restart / session switch resetting _rounds_since_compress to 0!
                svc.bind_session(session)
                assert svc._rounds_since_compress == 0

                # Turn 5: MUST receive ALL 8 prior messages (questions 1..4 + answers 1..4)!
                _ = [tok async for tok in svc.stream_response("question-5")]
                turn5_msgs = sent_prompts[-1]
                turn5_contents = [m["content"] for m in turn5_msgs]
                for turn in range(1, 5):
                    assert f"question-{turn}" in turn5_contents
                    assert f"answer-{turn}" in turn5_contents
                assert turn5_contents[-1] == "question-5"

                # Even though _rounds_since_compress is only 1 after reload, 5 unpinned rounds
                # in session.messages MUST trigger compression!
                assert await svc.maybe_compress() is True
                assert session.compressed_summary == "Summary of turns 1 and 2."
                assert len(session.messages) == 6
                assert [m.content for m in session.messages] == [
                    "question-3",
                    "answer-3",
                    "question-4",
                    "answer-4",
                    "question-5",
                    "answer-5",
                ]

        asyncio.run(_run())

    def test_preserved_pinned_messages_remain_in_prompt_and_do_not_cause_premature_recompress(self):
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = ChatSession(id="s-pin", title="Pinned", book_path="/tmp/book.pdf")
        for idx in range(5):
            session.messages.append(ChatMessage(role="user", content=f"q-{idx}"))
            session.messages.append(
                ChatMessage(role="assistant", content=f"a-{idx}", pinned=(idx == 0))
            )
        svc.bind_session(session)

        summary_prompts: list[str] = []

        async def _fake_acompletion(**kwargs):
            if not kwargs.get("stream"):
                summary_prompts.append(kwargs["messages"][0]["content"])
                return _fake_completion_result(f"Summary #{len(summary_prompts)}")
            return _fake_stream_chunks(["reply"])

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                # First compression (fresh reload with _rounds_since_compress == 0)
                assert await svc.maybe_compress() is True
                assert len(summary_prompts) == 1
                # Kept: pinned pair (q-0, a-0) + 3 recent rounds (q-2..a-4) = 8 messages
                assert len(session.messages) == 8
                assert session.messages[0].content == "q-0"
                assert session.messages[1].content == "a-0"

                # _build_messages MUST still include preserved pinned q-0/a-0 AND recent q-2..a-4!
                built = svc._build_messages("next question")
                built_contents = [m.content for m in built]
                for expected in ("q-0", "a-0", "q-2", "a-2", "q-3", "a-3", "q-4", "a-4"):
                    assert expected in built_contents

                # Adding 1 new unpinned turn (4 unpinned rounds total + 1 preserved pinned pair = 10 msgs)
                # must NOT prematurely trigger compression #2 after a session reload!
                session.messages.append(ChatMessage(role="user", content="q-5"))
                session.messages.append(ChatMessage(role="assistant", content="a-5"))
                svc.bind_session(session)
                assert await svc.maybe_compress() is False
                assert len(summary_prompts) == 1

                # Adding 5th unpinned turn (q-6, a-6) DOES trigger compression #2,
                # and does NOT re-summarize leading already-preserved pinned q-0/a-0!
                session.messages.append(ChatMessage(role="user", content="q-6"))
                session.messages.append(ChatMessage(role="assistant", content="a-6"))
                assert await svc.maybe_compress() is True
                assert len(summary_prompts) == 2
                assert "q-0" not in summary_prompts[1]
                assert "q-2" in summary_prompts[1]
                assert [m.content for m in session.messages] == [
                    "q-0",
                    "a-0",
                    "q-4",
                    "a-4",
                    "q-5",
                    "a-5",
                    "q-6",
                    "a-6",
                ]

        asyncio.run(_run())

    def test_concurrent_compress_and_stream_serialize_safely_via_compress_lock(self):
        svc = AIService(AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"))
        session = ChatSession(id="s-lock", title="Lock", book_path="/tmp/book.pdf")
        for idx in range(5):
            session.messages.append(ChatMessage(role="user", content=f"q-{idx}"))
            session.messages.append(ChatMessage(role="assistant", content=f"a-{idx}"))
        svc.bind_session(session)

        compress_started = asyncio.Event()
        release_compress = asyncio.Event()
        stream_seen_messages: list[dict] = []

        async def _fake_acompletion(**kwargs):
            if not kwargs.get("stream"):
                compress_started.set()
                await release_compress.wait()
                return _fake_completion_result("Compressed turns 0-1")
            stream_seen_messages.extend(kwargs["messages"])
            return _fake_stream_chunks(["turn-5-answer"])

        async def _run():
            with patch("aura.ai_service.acompletion", side_effect=_fake_acompletion):
                compress_task = asyncio.create_task(svc.maybe_compress())
                await compress_started.wait()

                async def _consume_turn():
                    return [tok async for tok in svc.stream_response("q-5")]

                stream_task = asyncio.create_task(_consume_turn())
                await asyncio.sleep(0.02)
                release_compress.set()

                compressed, tokens = await asyncio.gather(compress_task, stream_task)
                assert compressed is True
                assert tokens == ["turn-5-answer"]

            # Turn 5 waited for compression to commit, saw the compressed summary, and appended cleanly
            assert any(
                "Compressed turns 0-1" in m["content"]
                for m in stream_seen_messages
                if m["role"] == "system"
            )
            assert [m.content for m in session.messages] == [
                "q-2",
                "a-2",
                "q-3",
                "a-3",
                "q-4",
                "a-4",
                "q-5",
                "turn-5-answer",
            ]

        asyncio.run(_run())


class TestP0SourcesPersistenceAndSummaryBanner:
    """Verify Sources (N) ▸ survives compression & reload and summary banner renders cleanly."""

    def test_sidebar_end_ai_response_persists_sources_and_rebuild_restores_sources_and_banner(self):
        chunks = [
            RetrievedChunk(
                text="Scaled dot-product attention divides by sqrt(d_k).",
                page_num=3,
                section="3.2 [Attention]",
                distance=0.08,
            ),
            RetrievedChunk(
                text="Positional encodings inject token order.",
                page_num=5,
                section="3.5 Positional",
                distance=0.14,
            ),
        ]
        session = ChatSession(
            id="s-src",
            title="Chat 1",
            book_path="/tmp/book.pdf",
            messages=[
                ChatMessage(role="user", content="How does attention work?"),
                ChatMessage(role="assistant", content="It scales by sqrt(d_k) [p.4]."),
            ],
            compressed_summary="Earlier summary mentioning [p.2] and [brackets].",
        )

        async def _run():
            app = _StandaloneSidebarApp()
            async with app.run_test(size=(100, 36)) as pilot:
                sidebar = app.query_one(AISidebar)
                sidebar.update_session_bar(session)

                sidebar.append_user_message("How does attention work?")
                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token("It scales by sqrt(d_k) [p.4].")
                sidebar.end_ai_response(sources=chunks, message_index=1, pinned=False)
                await pilot.pause()

                # end_ai_response populated session.messages[1].sources immediately
                assert session.messages[1].sources == serialize_message_sources(chunks)

                # Simulate post-compression or session-switch rebuild_chat(session)
                sidebar.rebuild_chat(session)
                await pilot.pause()

                # 1) CompressedSummaryBanner is mounted at top and expands/collapses on click
                banner = sidebar.query_one(CompressedSummaryBanner)
                assert banner.expanded is False
                toggle_static = banner.query_one("#summary-toggle", Static)
                body_static = banner.query_one("#summary-body", Static)
                assert "[Earlier conversation summarized]" in str(toggle_static.content)
                assert body_static.display is False

                await pilot.click(toggle_static)
                await pilot.pause()
                assert banner.expanded is True
                assert body_static.display is True
                assert "Earlier summary" in str(body_static.content)

                # 2) CitationBar still has Sources (2) ▸ and expandable SourcePreviewItems!
                bar = sidebar.query_one(CitationBar)
                src_toggle = bar.query_one(_SourcesToggle)
                assert src_toggle.render() == "Sources (2) ▸"
                preview_items = list(bar.query(SourcePreviewItem))
                assert len(preview_items) == 2

                await pilot.click(src_toggle)
                await pilot.pause()
                assert src_toggle.render() == "Sources (2) ▾"
                assert bar.query_one("#source-list").display is True

                preview_items[1].on_click()
                await pilot.pause()
                assert app.cited_pages[-1] == 5

                # 3) Clearing chat removes CompressedSummaryBanner cleanly
                sidebar.action_clear_chat()
                await pilot.pause()
                assert list(sidebar.query(CompressedSummaryBanner)) == []

        asyncio.run(_run())

    def test_end_to_end_app_stream_compression_and_reload_preserves_sources_and_banner(
        self, isolated_env: Path
    ):
        pdf_path = _create_pdf(isolated_env / "paper.pdf", pages=6)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )
        retrieved = [
            RetrievedChunk(
                text="Transformer architecture chunk on page 4",
                page_num=3,
                section="Architecture",
                distance=0.05,
            ),
            RetrievedChunk(
                text="Decoder masking chunk on page 6",
                page_num=5,
                section="Decoder",
                distance=0.12,
            ),
        ]

        async def _fake_acompletion(**kwargs):
            if kwargs.get("stream"):
                return _fake_stream_chunks(["Answer citing [p.4]."])
            return _fake_completion_result("Summarized rounds 1-2 cleanly.")

        async def _run():
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=6
                    ),
                ),
                patch("aura.rag.RAGService.has_index_async", AsyncMock(return_value=True)),
                patch("aura.rag.RAGService.retrieve", AsyncMock(return_value=retrieved)),
                patch("aura.ai_service.acompletion", side_effect=_fake_acompletion),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(120, 36)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    # Seed 4 prior rounds on the active session (simulating reloaded session!)
                    session = app._session_mgr.active_session
                    assert session is not None
                    for idx in range(4):
                        session.messages.append(ChatMessage(role="user", content=f"Old Q{idx}"))
                        session.messages.append(
                            ChatMessage(
                                role="assistant",
                                content=f"Old A{idx}",
                                sources=serialize_message_sources(retrieved[:1]),
                            )
                        )
                    app._session_mgr.save_session(session)
                    app._activate_session(session)
                    await pilot.pause()

                    # Open AI sidebar and send Round 5 -> triggers compression + rebuild_chat!
                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    ai_input.value = "Round 5 question?"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    # Compression ran, saved to DB, and called rebuild_chat(session)
                    assert session.compressed_summary == "Summarized rounds 1-2 cleanly."
                    assert len(session.messages) == 6
                    banners = list(sidebar.query(CompressedSummaryBanner))
                    assert len(banners) == 1

                    # Latest CitationBar STILL has Sources (2) ▸ after post-compression rebuild_chat!
                    bars = list(sidebar.query(CitationBar))
                    assert len(bars) == 3
                    latest_toggle = bars[-1].query_one(_SourcesToggle)
                    assert latest_toggle.render() == "Sources (2) ▸"
                    assert len(list(bars[-1].query(SourcePreviewItem))) == 2

                # Reload from SQLite in a fresh SessionManager -> sources & summary persisted on disk!
                check_db = AuraDatabase(isolated_env / "aura.db", auto_migrate_legacy=False)
                try:
                    reloaded = SessionManager(db=check_db).get_session(session.id)
                    assert reloaded is not None
                    assert reloaded.compressed_summary == "Summarized rounds 1-2 cleanly."
                    assert len(reloaded.messages) == 6
                    assert reloaded.messages[-1].sources == serialize_message_sources(retrieved)
                finally:
                    check_db.close()

        asyncio.run(_run())


class TestP0CancelledStreamSync:
    """Verify 0-token and mid-stream Esc cancellations keep UI widgets and session.messages 1:1."""

    def test_standalone_sidebar_zero_token_cancel_preserves_prior_turns_and_is_idempotent(self):
        async def _run():
            app = _StandaloneSidebarApp()
            async with app.run_test(size=(100, 32)) as pilot:
                sidebar = app.query_one(AISidebar)

                # Turn 1 completes normally
                sidebar.append_user_message("Completed question")
                sidebar.begin_ai_response("gpt-4o-mini")
                sidebar.append_ai_token("Completed answer.")
                sidebar.end_ai_response(message_index=1, pinned=False)
                await pilot.pause()
                assert len(list(sidebar.query(ChatBubble))) == 1
                assert len(list(sidebar.query(AiMarkdownBubble))) == 1

                # Turn 2 cancelled before any tokens arrive -> removes ONLY Turn 2's user + streaming bubble
                sidebar.append_user_message("Transient cancelled question")
                sidebar.begin_ai_response("gpt-4o-mini")
                assert len(list(sidebar.query(ChatBubble))) == 2
                assert len(list(sidebar.query(_StreamingBubble))) == 1

                sidebar.end_ai_response_cancelled()
                # Second call is an idempotent no-op (must NOT remove Turn 1!)
                sidebar.end_ai_response_cancelled()
                await pilot.pause()

                remaining_user_bubbles = list(sidebar.query(ChatBubble))
                assert len(remaining_user_bubbles) == 1
                assert "Completed question" in str(remaining_user_bubbles[0].content)
                assert list(sidebar.query(_StreamingBubble)) == []
                assert len(list(sidebar.query(AiMarkdownBubble))) == 1
                assert sidebar.query_one("#chat-empty", Label).display is False
                assert "Cancelled" in str(sidebar.query_one("#status-line", Label).content)

        asyncio.run(_run())

    def test_zero_token_and_mid_stream_cancel_ui_and_session_sync_in_app(self, isolated_env: Path):
        pdf_path = _create_pdf(isolated_env / "cancel.pdf", pages=3)
        config = AppConfig(
            ai=AIConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test"),
            embedding=EmbeddingConfig(dimension=3),
        )

        zero_tok_entered = asyncio.Event()
        mid_tok_yielded = asyncio.Event()
        mode = "zero"

        async def _controlled_acompletion(**kwargs):
            if mode == "zero":
                zero_tok_entered.set()
                await asyncio.sleep(10)
                return _fake_stream_chunks(["never"])
            if mode == "mid":

                async def _mid_gen():
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial answer"))]
                    )
                    mid_tok_yielded.set()
                    await asyncio.sleep(10)

                return _mid_gen()
            return _fake_stream_chunks(["Final complete answer [p.2]."])

        async def _run():
            nonlocal mode
            with (
                patch(
                    "aura.rag.RAGService.get_index_status",
                    return_value=SimpleNamespace(
                        exists=True, ready=True, stale=False, chunk_count=3
                    ),
                ),
                patch("aura.rag.RAGService.has_index_async", AsyncMock(return_value=False)),
                patch("aura.ai_service.acompletion", side_effect=_controlled_acompletion),
            ):
                app = AuraApp(file_path=pdf_path, config=config)
                async with app.run_test(size=(120, 36)) as pilot:
                    if app._open_worker:
                        await app._open_worker.wait()
                    await pilot.pause()

                    await pilot.press("a")
                    await pilot.pause()
                    sidebar = app.query_one(AISidebar)
                    ai_input = sidebar.query_one("#ai-input", ChatInput)
                    session = app._session_mgr.active_session
                    assert session is not None

                    # 1) 0-token Esc cancel: both session.messages AND UI bubbles roll back to empty!
                    mode = "zero"
                    ai_input.value = "Aborted before first token"
                    sidebar._handle_input_submit()
                    await zero_tok_entered.wait()
                    await pilot.pause()

                    await pilot.press("escape")
                    await pilot.pause()
                    await asyncio.sleep(0.05)
                    await pilot.pause()

                    assert session.messages == []
                    assert list(sidebar.query(".user-msg")) == []
                    assert list(sidebar.query(_StreamingBubble)) == []
                    assert sidebar.query_one("#chat-empty", Label).display is True

                    # 2) Mid-stream Esc cancel: partial answer + *[Cancelled]* kept in BOTH UI and session!
                    mode = "mid"
                    ai_input.value = "Interrupted mid-stream"
                    sidebar._handle_input_submit()
                    await mid_tok_yielded.wait()
                    await pilot.pause()

                    await pilot.press("escape")
                    await pilot.pause()
                    await asyncio.sleep(0.05)
                    await pilot.pause()

                    assert session.messages == [
                        ChatMessage(role="user", content="Interrupted mid-stream"),
                        ChatMessage(role="assistant", content="Partial answer\n\n*[Cancelled]*"),
                    ]
                    assert len(list(sidebar.query(".user-msg"))) == 1
                    assert len(list(sidebar.query(_StreamingBubble))) == 1

                    # 3) Follow-up complete turn: message_index aligns 1:1 (index 3) for pinning & rebuild!
                    mode = "complete"
                    ai_input.value = "Follow-up question"
                    sidebar._handle_input_submit()
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                    assert len(session.messages) == 4
                    pin_chip = sidebar.query_one(PinChip)
                    pin_chip.on_click()
                    await pilot.pause()
                    assert session.messages[3].pinned is True
                    assert session.messages[1].pinned is False

                    # Rebuilding chat preserves all 4 messages (2 user + 2 assistant markdown bubbles)
                    sidebar.rebuild_chat(session)
                    await pilot.pause()
                    assert len(list(sidebar.query(".user-msg"))) == 2
                    assert len(list(sidebar.query(AiMarkdownBubble))) == 2

        asyncio.run(_run())
