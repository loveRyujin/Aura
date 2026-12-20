"""AI service layer — structured prompts, context compression, slash commands."""

from __future__ import annotations

import asyncio
import base64
import io
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from aura.config import AIConfig
from aura.i18n import is_zh, t
from aura.session import ChatMessage, ChatSession, serialize_message_sources

_litellm_acompletion: Callable[..., Awaitable[Any]] | None = None


def _load_litellm_acompletion() -> Callable[..., Awaitable[Any]]:
    global _litellm_acompletion
    if _litellm_acompletion is None:
        from litellm import acompletion as litellm_acompletion

        _litellm_acompletion = litellm_acompletion
    return _litellm_acompletion


async def acompletion(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ``litellm.acompletion`` to avoid importing LiteLLM at startup."""
    fn = _litellm_acompletion
    if fn is None:
        fn = await asyncio.to_thread(_load_litellm_acompletion)
    return await fn(*args, **kwargs)


# ── Dynamic system prompt ────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are Aura, an intelligent PDF reading assistant.
The user is reading a PDF document and may ask you to summarize, \
extract key points, translate, or answer questions about the content.
Be concise, accurate, and helpful.
When given document excerpts as context, base your answers on that content.
When referencing document excerpts, cite the page number inline using [p.N] (e.g. [p.12]).
{metadata}"""


_ZH_REPLY_INSTRUCTION = (
    "Respond in Simplified Chinese (简体中文) by default "
    "unless the user explicitly requests another language."
)


class ContextScope(StrEnum):
    BOOK = "book"
    CHAPTER = "chapter"
    PAGE = "page"

    @property
    def label(self) -> str:
        return t(_SCOPE_LABEL_KEYS[self])

    def next(self) -> ContextScope:
        idx = _SCOPE_ORDER.index(self)
        return _SCOPE_ORDER[(idx + 1) % len(_SCOPE_ORDER)]


_SCOPE_ORDER = (ContextScope.BOOK, ContextScope.CHAPTER, ContextScope.PAGE)
_SCOPE_LABELS = {
    ContextScope.BOOK: "Book",
    ContextScope.CHAPTER: "Chapter",
    ContextScope.PAGE: "Page",
}
_SCOPE_LABEL_KEYS = {
    ContextScope.BOOK: "ai.scope.book",
    ContextScope.CHAPTER: "ai.scope.chapter",
    ContextScope.PAGE: "ai.scope.page",
}


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.estimated = self.estimated or other.estimated

    def format_compact(self) -> str:
        if self.total_tokens <= 0:
            return ""
        prefix = "~" if self.estimated else ""
        if self.total_tokens >= 1000:
            return f"{prefix}{self.total_tokens / 1000:.1f}k tok"
        return f"{prefix}{self.total_tokens} tok"


_MAX_CITATION_RANGE_SPAN = 20
_CITATION_SEGMENT_PATTERN = r"(?:pp?\.?\s*)?\d+(?:\s*[-–—]\s*(?:pp?\.?\s*)?\d+)?"
_CODE_OR_CITATION_RE = re.compile(
    rf"(```[\s\S]*?```|`[^`\n]*`|\[pp?\.?\s*(\d+(?:\s*[-–—]\s*(?:pp?\.?\s*)?\d+)?(?:\s*,\s*{_CITATION_SEGMENT_PATTERN})*)\](?!\())",
    re.IGNORECASE,
)
_CITATION_RANGE_SPLIT_RE = re.compile(r"\s*[-–—]\s*")
_CITATION_PAGE_PREFIX_RE = re.compile(r"^pp?\.?\s*", re.IGNORECASE)
_CITATION_HREF_RE = re.compile(r"aura://page/(\d+)")


def _is_page_in_bounds(page_0based: int, max_page: int | None) -> bool:
    if page_0based < 0:
        return False
    if max_page is not None and max_page > 0 and page_0based >= max_page:
        return False
    return True


def _parse_citation_segment(segment: str) -> tuple[int, int] | None:
    """Parse a single ``12`` or ``12-14`` / ``p.12–14`` segment into 1-based ``(start, end)``."""
    cleaned = _CITATION_PAGE_PREFIX_RE.sub("", segment.strip())
    if not cleaned:
        return None
    parts = _CITATION_RANGE_SPLIT_RE.split(cleaned, maxsplit=1)
    start_str = _CITATION_PAGE_PREFIX_RE.sub("", parts[0].strip())
    if not start_str.isdigit():
        return None
    start_1 = int(start_str)
    if len(parts) == 1:
        return (start_1, start_1)
    end_str = _CITATION_PAGE_PREFIX_RE.sub("", parts[1].strip())
    if not end_str.isdigit():
        return None
    end_1 = int(end_str)
    return (start_1, end_1)


def _expand_citation_spec_0based(spec: str, max_page: int | None = None) -> list[int]:
    """Expand a matched citation body (e.g. ``12-14`` or ``12, p.15``) into 0-based pages."""
    pages: list[int] = []
    for raw_seg in spec.split(","):
        parsed = _parse_citation_segment(raw_seg)
        if parsed is None:
            continue
        start_1, end_1 = parsed
        if start_1 < 1:
            continue
        if end_1 < start_1:
            candidates_1based = [start_1] + ([end_1] if end_1 >= 1 else [])
        elif end_1 - start_1 <= _MAX_CITATION_RANGE_SPAN:
            candidates_1based = list(range(start_1, end_1 + 1))
        else:
            candidates_1based = [start_1]
        for p1 in candidates_1based:
            p0 = p1 - 1
            if _is_page_in_bounds(p0, max_page):
                pages.append(p0)
    return pages


def extract_cited_pages(text: str, max_page: int | None = None) -> list[int]:
    """Extract unique 0-indexed page numbers from ``[p.N]`` / ``[p.A-B]`` / ``[pp. A, B]`` citations."""
    pages: list[int] = []
    seen: set[int] = set()
    for match in _CODE_OR_CITATION_RE.finditer(text):
        spec = match.group(2)
        if not spec:
            continue
        for page_0based in _expand_citation_spec_0based(spec, max_page=max_page):
            if page_0based not in seen:
                seen.add(page_0based)
                pages.append(page_0based)
    return pages


def linkify_citations(text: str, max_page: int | None = None) -> str:
    """Convert inline ``[p.N]``, ``[p.A-B]``, and ``[pp. A, B]`` citations into ``aura://page/N`` links."""

    def _replace(match: re.Match[str]) -> str:
        spec = match.group(2)
        if not spec:
            return match.group(0)
        raw_segments = [seg.strip() for seg in spec.split(",") if seg.strip()]
        rendered_parts: list[str] = []
        any_linked = False
        for seg in raw_segments:
            parsed = _parse_citation_segment(seg)
            if parsed is None:
                return match.group(0)
            start_1, end_1 = parsed
            if start_1 < 1:
                return match.group(0)
            start_0 = start_1 - 1
            if start_1 == end_1:
                label = f"p.{start_1}"
            else:
                label = f"p.{start_1}-{end_1}"
            if _is_page_in_bounds(start_0, max_page):
                rendered_parts.append(f"[{label}](aura://page/{start_1})")
                any_linked = True
            else:
                rendered_parts.append(f"[{label}]")
        if not any_linked:
            return match.group(0)
        return ", ".join(rendered_parts)

    return _CODE_OR_CITATION_RE.sub(_replace, text)


def parse_citation_href(href: str) -> int | None:
    """Parse an ``aura://page/<1-based>`` href into a 0-indexed page number."""
    match = _CITATION_HREF_RE.fullmatch(href.strip())
    if not match:
        return None
    page_1based = int(match.group(1))
    if page_1based < 1:
        return None
    return page_1based - 1


def encode_pil_image_data_url(image: Any) -> str:
    """Encode a PIL Image as a base64 PNG data URL for multimodal requests."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _usage_from_obj(usage_obj: Any) -> TokenUsage | None:
    if isinstance(usage_obj, dict):
        prompt = int(usage_obj.get("prompt_tokens") or 0)
        completion = int(usage_obj.get("completion_tokens") or 0)
        total = int(usage_obj.get("total_tokens") or (prompt + completion))
    else:
        prompt = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total = int(getattr(usage_obj, "total_tokens", 0) or (prompt + completion))
    if prompt == 0 and completion == 0 and total == 0:
        return None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        estimated=False,
    )


def _is_unsupported_param_error(exc: Exception) -> bool:
    if isinstance(exc, TypeError):
        return True
    msg = str(exc).lower()
    return "stream_options" in msg or "unsupported" in msg


@dataclass
class PDFMetadata:
    filename: str = ""
    page_count: int = 0
    toc_outline: str = ""
    current_section: str = ""
    current_page: int = 0


# ── Slash commands ───────────────────────────────────────────────


@dataclass
class SlashCommand:
    name: str
    description: str
    prompt_template: str
    needs_page_context: bool = False
    needs_vision: bool = False
    is_local: bool = False
    accepts_extra_instructions: bool = False
    requires_args: bool = False
    usage: str = ""


@dataclass
class ParsedSlashCommand:
    name: str
    expanded_prompt: str
    needs_page_context: bool
    needs_vision: bool = False
    is_local: bool = False
    validation_error: str | None = None


SlashCommandResult = ParsedSlashCommand


SLASH_COMMANDS: dict[str, SlashCommand] = {
    "summary": SlashCommand(
        name="summary",
        description="Summarize current page / section",
        prompt_template="Please provide a concise summary of the following content.",
        needs_page_context=True,
        accepts_extra_instructions=True,
    ),
    "keypoints": SlashCommand(
        name="keypoints",
        description="Extract key bullet points",
        prompt_template=(
            "Extract the key points from the following content as a bullet-point list."
        ),
        needs_page_context=True,
        accepts_extra_instructions=True,
    ),
    "translate": SlashCommand(
        name="translate",
        description="Translate content (default: zh↔en)",
        prompt_template=(
            "Translate the following content. "
            "If it is in Chinese, translate to English; if in English, translate to Chinese. "
            "{args}"
        ),
        needs_page_context=True,
    ),
    "explain": SlashCommand(
        name="explain",
        description="Explain a concept in context",
        prompt_template="Explain the concept of '{args}' based on the current context.",
        needs_page_context=False,
        requires_args=True,
        usage="Usage: /explain <concept>",
    ),
    "quiz": SlashCommand(
        name="quiz",
        description="Generate quiz questions",
        prompt_template=(
            "Generate 3-5 quiz questions (with answers) based on the following content."
        ),
        needs_page_context=True,
        accepts_extra_instructions=True,
    ),
    "vision": SlashCommand(
        name="vision",
        description="Analyze current page image (formulas, diagrams, scans)",
        prompt_template=("Analyze the attached image of the current document page. {args}"),
        needs_page_context=False,
        needs_vision=True,
    ),
    "model": SlashCommand(
        name="model",
        description="Switch AI provider / model",
        prompt_template="",
        needs_page_context=False,
        is_local=True,
    ),
    "theme": SlashCommand(
        name="theme",
        description="Switch UI theme (e.g. /theme nord, /theme list)",
        prompt_template="{args}",
        needs_page_context=False,
        is_local=True,
    ),
}


def parse_slash_command(raw_input: str) -> ParsedSlashCommand | None:
    """If *raw_input* starts with ``/cmd``, return parsed command details; else None."""
    stripped = raw_input.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(maxsplit=1)
    cmd_name = parts[0][1:]
    args = parts[1].strip() if len(parts) > 1 else ""
    cmd = SLASH_COMMANDS.get(cmd_name)
    if not cmd:
        return None
    if cmd.requires_args and not args:
        if cmd.name == "explain":
            validation_err = t("ai.slash.explain.usage")
        elif cmd.usage:
            validation_err = cmd.usage
        else:
            validation_err = t("ai.slash.usage_generic", name=cmd.name)
        return ParsedSlashCommand(
            name=cmd.name,
            expanded_prompt="",
            needs_page_context=cmd.needs_page_context,
            needs_vision=cmd.needs_vision,
            is_local=cmd.is_local,
            validation_error=validation_err,
        )
    expanded = cmd.prompt_template.replace("{args}", args).strip()
    if args and cmd.accepts_extra_instructions:
        expanded = f"{expanded}\n\nAdditional instructions: {args}"
    return ParsedSlashCommand(
        name=cmd.name,
        expanded_prompt=expanded,
        needs_page_context=cmd.needs_page_context,
        needs_vision=cmd.needs_vision,
        is_local=cmd.is_local,
    )


def expand_slash_command(raw_input: str) -> str | None:
    """If *raw_input* starts with ``/cmd``, return expanded prompt; else None."""
    parsed = parse_slash_command(raw_input)
    if parsed is None or parsed.validation_error:
        return None
    return parsed.expanded_prompt


# ── Compression prompt ───────────────────────────────────────────

_COMPRESS_PROMPT = (
    "Summarize the following conversation between a user and an AI assistant "
    "about a PDF document. Preserve key facts, decisions, and context needed "
    "to continue the conversation. Be concise (under 500 words).\n\n"
)

_RECENT_ROUNDS = 3
_COMPRESS_THRESHOLD_ROUNDS = 5
_CANCELLED_SUFFIX = "\n\n*[Cancelled]*"


def _cancelled_suffix() -> str:
    return f"\n\n*{t('ai.cancelled_badge')}*"


def _pinned_message_indices(messages: Sequence[ChatMessage]) -> set[int]:
    """Return indices of pinned assistant answers and their preceding user prompts."""
    keep_indices: set[int] = set()
    for idx, msg in enumerate(messages):
        if msg.role == "assistant" and msg.pinned:
            keep_indices.add(idx)
            if idx > 0 and messages[idx - 1].role == "user":
                keep_indices.add(idx - 1)
    return keep_indices


# ── AI Service ───────────────────────────────────────────────────


class AIService:
    """Manages AI conversations with structured prompts and compression."""

    def __init__(self, config: AIConfig) -> None:
        self._config = config
        self._metadata = PDFMetadata()
        self._session: ChatSession | None = None
        self._rounds_since_compress: int = 0
        self._compress_lock = asyncio.Lock()
        self._last_usage = TokenUsage()
        self._session_usage = TokenUsage()
        self._stream_options_supported: bool = True

    # ── Session & config ─────────────────────────────────────────

    def update_config(self, config: AIConfig) -> None:
        self._config = config
        self._stream_options_supported = True

    @property
    def model_name(self) -> str:
        return self._config.resolved_model

    @property
    def last_usage(self) -> TokenUsage:
        return self._last_usage

    @property
    def session_usage(self) -> TokenUsage:
        return self._session_usage

    def reset_session_stats(self) -> None:
        """Reset per-session compression and token usage counters."""
        self._rounds_since_compress = 0
        self._last_usage = TokenUsage()
        self._session_usage = TokenUsage()

    def bind_session(self, session: ChatSession) -> None:
        self._session = session
        self.reset_session_stats()

    @property
    def history(self) -> list[ChatMessage]:
        return self._session.messages if self._session else []

    # ── PDF metadata ─────────────────────────────────────────────

    def set_pdf_metadata(
        self,
        filename: str,
        page_count: int,
        toc_outline: str,
    ) -> None:
        self._metadata = PDFMetadata(
            filename=filename,
            page_count=page_count,
            toc_outline=toc_outline,
        )

    def update_location(self, page: int, section: str) -> None:
        self._metadata.current_page = page
        self._metadata.current_section = section

    def clear_all(self) -> None:
        self._metadata = PDFMetadata()
        self._session = None
        self.reset_session_stats()

    # ── Streaming response ───────────────────────────────────────

    async def stream_response(
        self,
        user_input: str,
        rag_context: str = "",
        page_context: str = "",
        image_data_url: str = "",
        page_context_label: str = "",
        *,
        sources: Sequence[Any] | None = None,
    ) -> AsyncIterator[str]:
        """Stream an AI response token by token."""
        async with self._compress_lock:
            target_session = self._session
            messages = self._build_messages(
                user_input,
                rag_context=rag_context,
                page_context=page_context,
                page_context_label=page_context_label,
            )
            prompt_chars = sum(len(m.content) for m in messages)

            user_msg: ChatMessage | None = None
            if target_session is not None:
                user_msg = ChatMessage(role="user", content=user_input)
                target_session.messages.append(user_msg)

        def _rollback_user_msg() -> None:
            if target_session is None or user_msg is None:
                return
            for idx in range(len(target_session.messages) - 1, -1, -1):
                if target_session.messages[idx] is user_msg:
                    target_session.messages.pop(idx)
                    break

        api_messages: list[dict[str, Any]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]
        if image_data_url:
            api_messages[-1] = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_input},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }

        kwargs = self._completion_kwargs(
            api_messages,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            stream=True,
        )
        if self._stream_options_supported and self._config.provider != "ollama":
            kwargs["stream_options"] = {"include_usage": True}

        full_response: list[str] = []
        captured_usage: TokenUsage | None = None
        try:
            try:
                response = await acompletion(**kwargs)
            except Exception as exc:
                if "stream_options" in kwargs and _is_unsupported_param_error(exc):
                    if isinstance(exc, TypeError) or "stream_options" in str(exc).lower():
                        self._stream_options_supported = False
                    kwargs.pop("stream_options", None)
                    response = await acompletion(**kwargs)
                else:
                    raise

            async for chunk in response:
                usage_obj = getattr(chunk, "usage", None)
                if usage_obj is not None:
                    parsed_usage = _usage_from_obj(usage_obj)
                    if parsed_usage is not None:
                        captured_usage = parsed_usage
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                delta = getattr(delta_obj, "content", None) if delta_obj is not None else None
                if delta:
                    full_response.append(delta)
                    yield delta
        except asyncio.CancelledError:
            partial_text = "".join(full_response)
            async with self._compress_lock:
                if partial_text and target_session is not None and self._session is target_session:
                    assistant_msg = ChatMessage(
                        role="assistant",
                        content=f"{partial_text}{_cancelled_suffix()}",
                        sources=serialize_message_sources(sources),
                    )
                    target_session.messages.append(assistant_msg)
                    self._rounds_since_compress += 1
                    if captured_usage is not None:
                        turn_usage = captured_usage
                    else:
                        est_prompt = max(1, prompt_chars // 4)
                        est_completion = max(1, len(partial_text) // 4)
                        turn_usage = TokenUsage(
                            prompt_tokens=est_prompt,
                            completion_tokens=est_completion,
                            total_tokens=est_prompt + est_completion,
                            estimated=True,
                        )
                    self._last_usage = turn_usage
                    self._session_usage.add(turn_usage)
                else:
                    _rollback_user_msg()
            raise
        except Exception:
            async with self._compress_lock:
                _rollback_user_msg()
            raise

        assistant_text = "".join(full_response)
        assistant_msg = ChatMessage(
            role="assistant",
            content=assistant_text,
            sources=serialize_message_sources(sources),
        )
        async with self._compress_lock:
            if target_session is not None and self._session is target_session:
                target_session.messages.append(assistant_msg)
                self._rounds_since_compress += 1

            if captured_usage is not None:
                turn_usage = captured_usage
            else:
                est_prompt = max(1, prompt_chars // 4)
                est_completion = max(1, len(assistant_text) // 4) if assistant_text else 0
                turn_usage = TokenUsage(
                    prompt_tokens=est_prompt,
                    completion_tokens=est_completion,
                    total_tokens=est_prompt + est_completion,
                    estimated=True,
                )
            if target_session is None or self._session is target_session:
                self._last_usage = turn_usage
                self._session_usage.add(turn_usage)

    # ── Context compression ──────────────────────────────────────

    async def maybe_compress(self) -> bool:
        """Compress history if unsummarized/unpinned rounds reach threshold."""
        async with self._compress_lock:
            session = self._session
            if not session:
                return False

            completed_len = len(session.messages)
            while completed_len > 0 and session.messages[completed_len - 1].role == "user":
                completed_len -= 1

            keep = _RECENT_ROUNDS * 2
            if completed_len <= keep:
                return False

            completed = session.messages[:completed_len]
            all_pinned = _pinned_message_indices(completed)
            unpinned_msg_count = completed_len - len(all_pinned)
            unpinned_assistant_count = sum(
                1
                for idx, msg in enumerate(completed)
                if idx not in all_pinned and msg.role == "assistant"
            )
            unpinned_rounds = max(unpinned_assistant_count, unpinned_msg_count // 2)
            total_rounds = completed_len // 2
            has_summary = bool(session.compressed_summary.strip())

            should_compress = (
                unpinned_rounds >= _COMPRESS_THRESHOLD_ROUNDS
                or self._rounds_since_compress >= _COMPRESS_THRESHOLD_ROUNDS
                or (not has_summary and total_rounds >= _COMPRESS_THRESHOLD_ROUNDS)
            )
            if not should_compress:
                return False

            older_count = completed_len - keep
            if (
                older_count > 0
                and completed[older_count].role == "assistant"
                and completed[older_count - 1].role == "user"
            ):
                older_count -= 1
            if older_count <= 0:
                return False

            older = completed[:older_count]
            keep_indices = _pinned_message_indices(older)
            if len(keep_indices) >= len(older):
                return False

            if has_summary:
                first_unpinned = next(idx for idx in range(len(older)) if idx not in keep_indices)
                to_summarize = older[first_unpinned:]
            else:
                to_summarize = older

            conversation_text = "\n".join(f"{m.role}: {m.content}" for m in to_summarize)
            if has_summary:
                conversation_text = (
                    f"Previous summary:\n{session.compressed_summary}\n\n{conversation_text}"
                )

            try:
                kwargs = self._completion_kwargs(
                    [
                        {
                            "role": "user",
                            "content": _COMPRESS_PROMPT + conversation_text,
                        }
                    ],
                    temperature=0.3,
                    max_tokens=1024,
                    stream=False,
                )

                result = await acompletion(**kwargs)
                summary = result.choices[0].message.content or ""
            except Exception:
                return False

            if not summary.strip():
                return False

            if self._session is not session or len(session.messages) < older_count:
                return False

            preserved_pinned = [older[idx] for idx in sorted(keep_indices)]

            session.compressed_summary = summary
            session.messages = preserved_pinned + session.messages[older_count:]
            self._rounds_since_compress = 0
            return True

    # ── Internal ─────────────────────────────────────────────────

    def _completion_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._config.resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        api_key = self._config.resolved_api_key
        if api_key:
            kwargs["api_key"] = api_key
        api_base = self._config.resolved_api_base
        if api_base:
            kwargs["api_base"] = api_base
        return kwargs

    def _build_system_prompt(self) -> str:
        m = self._metadata
        parts: list[str] = []
        if m.filename:
            parts.append(f"\nBook: {m.filename} ({m.page_count} pages)")
            parts.append(f"Current page: p.{m.current_page + 1}")
            if m.current_section:
                parts.append(f"Current section: {m.current_section}")
        if m.toc_outline:
            parts.append(f"Table of Contents:\n{m.toc_outline}")
        metadata_block = "\n".join(parts)
        prompt = _SYSTEM_TEMPLATE.format(metadata=metadata_block)
        if is_zh():
            base = prompt.rstrip("\n")
            return f"{base}\n{_ZH_REPLY_INSTRUCTION}"
        return prompt

    def _build_messages(
        self,
        user_input: str,
        rag_context: str = "",
        page_context: str = "",
        page_context_label: str = "",
    ) -> list[ChatMessage]:
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=self._build_system_prompt())
        ]

        if self._session and self._session.compressed_summary:
            messages.append(
                ChatMessage(
                    role="system",
                    content=f"Previous conversation summary:\n{self._session.compressed_summary}",
                )
            )

        if self.history:
            messages.extend(self.history)

        if page_context:
            m = self._metadata
            if page_context_label:
                header = page_context_label
            else:
                section_suffix = f", {m.current_section}" if m.current_section else ""
                header = f"Current page content (p.{m.current_page + 1}{section_suffix})"
            messages.append(
                ChatMessage(
                    role="system",
                    content=f"{header}:\n{page_context}",
                )
            )

        if rag_context:
            messages.append(
                ChatMessage(
                    role="system",
                    content=f"Related content from document:\n{rag_context}",
                )
            )

        messages.append(ChatMessage(role="user", content=user_input))
        return messages
