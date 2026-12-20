"""Document chunker — splits PDF pages into semantically meaningful chunks."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from aura.pdf_engine import PDFEngine

CHUNKER_VERSION = "2"

_BLOCK_EXTRACT_FLAGS = pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_DEHYPHENATE

_SOFT_HYPHEN_WRAP_RE = re.compile(r"\xad[ \t]*\r?\n[ \t]*")
_DIGIT_PREFIX_WRAP_RE = re.compile(
    r"([0-9][0-9A-Za-z]*)[ \t]*[-‐][ \t]*\r?\n[ \t]*([0-9A-Za-z]+)"
)
_DIGIT_SUFFIX_WRAP_RE = re.compile(
    r"([A-Za-z]+)[ \t]*[-‐][ \t]*\r?\n[ \t]*([0-9][0-9A-Za-z]*)"
)
_LOWER_WORD_WRAP_RE = re.compile(r"(?<=[A-Za-z])[-‐][ \t]*\r?\n[ \t]*(?=[a-z])")
_UPPER_WORD_WRAP_RE = re.compile(r"(?<=[A-Z]{2})[-‐][ \t]*\r?\n[ \t]*(?=[A-Z]{2})")

_SENTENCE_BOUNDARY_RE = re.compile(
    r"([。！？；]+(?:[”’」』）\)]*)?)([ \t]*\r?\n[ \t]*|[ \t]*)"
    r"|(?<!\bFig)(?<!\bEq)(?<!\bSec)(?<!\bCh)(?<!\bDr)(?<!\bMr)(?<!\bMs)"
    r"(?<!\bvs)(?<!\bcf)(?<!\bNo)(?<!\bpp)(?<!\bp)(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)"
    r"([.!?;]+(?:[\"')\]}]*))([ \t]*\r?\n[ \t]*|[ \t]+)"
)
_LINE_BREAK_RE = re.compile(r"\r?\n+")
_CLAUSE_BOUNDARY_RE = re.compile(r"([，、：])([ \t]*)|([,:])([ \t]+)")
_WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass
class Chunk:
    text: str
    page_num: int
    section: str
    chunk_index: int


def _is_non_cjk_word_char(ch: str) -> bool:
    return ch.isalnum() and ord(ch) < 0x3000


def _dehyphenate_block(text: str) -> str:
    """Rejoin words hyphenated across PDF line wraps without breaking equations or compounds."""
    text = _SOFT_HYPHEN_WRAP_RE.sub("", text)
    text = _DIGIT_PREFIX_WRAP_RE.sub(r"\1-\2", text)
    text = _DIGIT_SUFFIX_WRAP_RE.sub(r"\1-\2", text)
    text = _LOWER_WORD_WRAP_RE.sub("", text)
    text = _UPPER_WORD_WRAP_RE.sub("", text)
    return text


def _extract_page_blocks(page: pymupdf.Page) -> list[str]:
    """Extract clean text paragraph blocks from a PyMuPDF page."""
    raw_blocks = page.get_text("blocks", flags=_BLOCK_EXTRACT_FLAGS)
    paragraphs: list[str] = []
    for block in raw_blocks:
        if len(block) < 7 or block[6] != 0 or not isinstance(block[4], str):
            continue
        dehyphenated = _dehyphenate_block(block[4])
        cleaned = "\n".join(line.rstrip() for line in dehyphenated.splitlines()).strip("\r\n")
        if not cleaned.strip():
            continue
        for part in re.split(r"\n{2,}", cleaned):
            trimmed = part.strip("\r\n")
            if trimmed.strip():
                paragraphs.append(trimmed)
    return paragraphs


def _overlap_tail(text: str, overlap: int) -> str:
    """Extract a trailing overlap suffix up to *overlap* chars, avoiding mid-word cuts."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text

    start = len(text) - overlap
    window = text[start:]

    if _is_non_cjk_word_char(text[start - 1]) and _is_non_cjk_word_char(window[0]):
        ws_match = re.search(r"\s+", window)
        if ws_match is not None and ws_match.end() < len(window):
            snapped = window[ws_match.end() :]
            if snapped.strip():
                return snapped

    if window[0].isspace():
        stripped = window.lstrip()
        if stripped:
            return stripped
    return window


def _has_cjk(text: str) -> bool:
    return any(0x3400 <= ord(ch) <= 0x9FFF for ch in text)


def chunk_document(
    engine: PDFEngine,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
    cancel_event: threading.Event | None = None,
) -> list[Chunk]:
    """Split every page of *engine* into overlapping text chunks."""
    chunks: list[Chunk] = []
    idx = 0
    carry_tail = ""
    carry_section: str | None = None

    def _process_page(page_num: int, paragraphs: list[str]) -> None:
        nonlocal idx, carry_tail, carry_section
        section = engine.get_section_for_page(page_num)
        if carry_section is not None and section != carry_section:
            carry_tail = ""

        if not paragraphs:
            if carry_section is not None and section != carry_section:
                carry_section = section
            return

        carry_section = section
        page_own_text = "\n\n".join(paragraphs)

        seed = ""
        if carry_tail and chunk_overlap > 0:
            seed_budget = min(chunk_overlap, len(page_own_text))
            min_budget = 1 if _has_cjk(page_own_text) else 4
            if seed_budget >= min_budget:
                seed = _overlap_tail(carry_tail, seed_budget)

        page_chunks = _merge_and_split(
            paragraphs,
            chunk_size,
            chunk_overlap,
            initial_overlap=seed,
        )
        for text in page_chunks:
            chunks.append(
                Chunk(
                    text=text,
                    page_num=page_num,
                    section=section,
                    chunk_index=idx,
                )
            )
            idx += 1

        if chunk_overlap <= 0:
            carry_tail = ""
        elif len(page_own_text) >= chunk_overlap:
            carry_tail = _overlap_tail(page_own_text, chunk_overlap)
        else:
            combined = f"{carry_tail}\n\n{page_own_text}" if carry_tail else page_own_text
            carry_tail = _overlap_tail(combined, chunk_overlap)

    raw_doc = getattr(engine, "_doc", None)
    engine_path = getattr(engine, "path", None)
    if isinstance(engine, PDFEngine) or (
        raw_doc is not None and engine_path is not None and Path(str(engine_path)).exists()
    ):
        with pymupdf.open(str(engine.path)) as doc:
            for page_num in range(len(doc)):
                if cancel_event is not None and cancel_event.is_set():
                    return []
                _process_page(page_num, _extract_page_blocks(doc[page_num]))
    elif isinstance(raw_doc, pymupdf.Document):
        doc_lock = getattr(engine, "_doc_lock", None)
        for page_num in range(len(raw_doc)):
            if cancel_event is not None and cancel_event.is_set():
                return []
            if doc_lock is not None:
                with doc_lock:
                    blocks = _extract_page_blocks(raw_doc[page_num])
            else:
                blocks = _extract_page_blocks(raw_doc[page_num])
            _process_page(page_num, blocks)
    else:
        for page_num in range(engine.page_count):
            if cancel_event is not None and cancel_event.is_set():
                return []
            _process_page(page_num, _split_paragraphs(engine.get_page_markdown(page_num)))

    return chunks


def _split_paragraphs(text: str) -> list[str]:
    """Split text on double-newlines, dropping empty fragments."""
    raw = text.split("\n\n")
    return [p.strip() for p in raw if p.strip()]


def _split_by_sentences(text: str) -> list[tuple[str, str]]:
    """Split *text* into (sentence, trailing_separator) pairs."""
    pieces: list[tuple[str, str]] = []
    pos = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        if match.group(1) is not None:
            end_punct = match.end(1)
            raw_sep = match.group(2) or ""
        else:
            end_punct = match.end(3)
            raw_sep = match.group(4) or ""
        segment = text[pos:end_punct]
        sep = "\n" if "\n" in raw_sep else (" " if raw_sep else "")
        if segment.strip():
            pieces.append((segment, sep))
        pos = match.end()

    remainder = text[pos:]
    if remainder.strip():
        pieces.append((remainder, ""))
    return pieces


def _split_by_lines(text: str, trailing_sep: str) -> list[tuple[str, str]]:
    """Split *text* on newline boundaries, preserving '\\n' separators."""
    parts = [line for line in _LINE_BREAK_RE.split(text) if line.strip()]
    if not parts:
        return []
    return [(part, "\n" if i + 1 < len(parts) else trailing_sep) for i, part in enumerate(parts)]


def _split_by_clauses_or_words(text: str, trailing_sep: str) -> list[tuple[str, str]]:
    """Split a single long line along clause punctuation or whitespace boundaries."""
    clauses: list[tuple[str, str]] = []
    pos = 0
    for match in _CLAUSE_BOUNDARY_RE.finditer(text):
        if match.group(1) is not None:
            end_punct = match.end(1)
            raw_sep = match.group(2) or ""
        else:
            end_punct = match.end(3)
            raw_sep = match.group(4) or ""
        seg = text[pos:end_punct]
        if seg.strip():
            clauses.append((seg, " " if raw_sep else ""))
        pos = match.end()
    rem = text[pos:]
    if rem.strip():
        clauses.append((rem, trailing_sep))

    if len(clauses) > 1:
        return clauses

    words = [w for w in _WHITESPACE_RE.split(text) if w]
    if not words:
        return []
    return [(word, " " if i + 1 < len(words) else trailing_sep) for i, word in enumerate(words)]


def _decompose_oversized(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, str, bool]]:
    """Decompose *text* into atomic (unit, sep, pre_overlapped) tuples each <= chunk_size."""
    units: list[tuple[str, str, bool]] = []

    def _refine_line(line: str, sep: str) -> None:
        if len(line) <= chunk_size:
            units.append((line, sep, False))
            return
        sub_items = _split_by_clauses_or_words(line, sep)
        if len(sub_items) == 1 and len(sub_items[0][0]) > chunk_size:
            windows = _sliding_window(sub_items[0][0], chunk_size, overlap)
            for idx_w, win in enumerate(windows):
                units.append((win, sep if idx_w + 1 == len(windows) else "", True))
            return
        for item_text, item_sep in sub_items:
            if len(item_text) <= chunk_size:
                units.append((item_text, item_sep, False))
            else:
                # Clause was still > chunk_size: break by words, then character window
                words = [w for w in _WHITESPACE_RE.split(item_text) if w]
                if len(words) <= 1:
                    windows = _sliding_window(item_text, chunk_size, overlap)
                    for idx_w, win in enumerate(windows):
                        units.append((win, item_sep if idx_w + 1 == len(windows) else "", True))
                else:
                    for idx_word, word in enumerate(words):
                        w_sep = " " if idx_word + 1 < len(words) else item_sep
                        if len(word) <= chunk_size:
                            units.append((word, w_sep, False))
                        else:
                            windows = _sliding_window(word, chunk_size, overlap)
                            for idx_w, win in enumerate(windows):
                                units.append(
                                    (win, w_sep if idx_w + 1 == len(windows) else "", True)
                                )

    sentences = _split_by_sentences(text)
    if not sentences:
        return []

    for sent_text, sent_sep in sentences:
        if len(sent_text) <= chunk_size:
            units.append((sent_text, sent_sep, False))
        else:
            for line_text, line_sep in _split_by_lines(sent_text, sent_sep):
                _refine_line(line_text, line_sep)

    return units


def _join_unit_slice(units: list[tuple[str, str, bool]], start: int, end_excl: int) -> str:
    """Reconstruct exact string for units[start:end_excl]."""
    if start >= end_excl:
        return ""
    parts: list[str] = []
    for k in range(start, end_excl - 1):
        parts.append(units[k][0])
        parts.append(units[k][1])
    parts.append(units[end_excl - 1][0])
    return "".join(parts)


def _split_oversized_paragraph(
    text: str,
    chunk_size: int,
    overlap: int,
    *,
    initial_overlap: str = "",
) -> list[str]:
    """Split a paragraph larger than *chunk_size* along sentence/line/word boundaries."""
    if not text.strip():
        return []

    units = _decompose_oversized(text, chunk_size, overlap)
    if not units:
        return []

    results: list[str] = []
    n = len(units)
    i = 0
    carry_prefix = initial_overlap
    carry_sep = "\n\n" if initial_overlap else ""

    while i < n:
        unit_text, unit_sep, is_pre_overlapped = units[i]
        if is_pre_overlapped:
            if carry_prefix and len(carry_prefix) + len(carry_sep) + len(unit_text) <= chunk_size:
                merged = f"{carry_prefix}{carry_sep}{unit_text}".strip()
                if merged:
                    results.append(merged)
            elif unit_text.strip():
                results.append(unit_text.strip())
            carry_prefix = ""
            carry_sep = ""
            i += 1
            continue

        if carry_prefix and len(carry_prefix) + len(carry_sep) + len(unit_text) <= chunk_size:
            acc = f"{carry_prefix}{carry_sep}{unit_text}"
        else:
            acc = unit_text
        carry_prefix = ""
        carry_sep = ""

        last_sep = unit_sep
        j = i + 1
        while j < n and not units[j][2]:
            next_text, next_sep, _ = units[j]
            if len(acc) + len(last_sep) + len(next_text) > chunk_size:
                break
            acc = f"{acc}{last_sep}{next_text}"
            last_sep = next_sep
            j += 1

        if acc.strip():
            results.append(acc.strip())
        if j >= n:
            break

        if overlap <= 0:
            i = j
            continue

        # Carry trailing whole units within overlap budget while guaranteeing i advances
        best_k = j
        sep_into_next = units[j - 1][1]
        next_unit_len = len(units[j][0])
        for k in range(j - 1, i, -1):
            tail_str = _join_unit_slice(units, k, j)
            if len(tail_str) > overlap:
                break
            if len(tail_str) + len(sep_into_next) + next_unit_len <= chunk_size:
                best_k = k

        if best_k < j:
            i = best_k
        else:
            tail = _overlap_tail(units[j - 1][0], overlap)
            sep = units[j - 1][1] or " "
            if tail and len(tail) + len(sep) + next_unit_len <= chunk_size:
                carry_prefix = tail
                carry_sep = sep
            i = j

    return results


def _merge_and_split(
    paragraphs: list[str],
    chunk_size: int,
    overlap: int,
    *,
    initial_overlap: str = "",
) -> list[str]:
    """Merge small paragraphs up to *chunk_size*; split oversized ones cleanly."""
    clean_paras = [p for p in paragraphs if p and p.strip()]
    if not clean_paras:
        return []

    results: list[str] = []
    buffer: list[str] = []
    buf_len = 0
    buffer_has_new = False

    if initial_overlap:
        buffer = [initial_overlap]
        buf_len = len(initial_overlap)

    for idx_p, para in enumerate(clean_paras):
        if len(para) > chunk_size:
            pending_seed = ""
            if buffer:
                if buffer_has_new:
                    flushed = "\n\n".join(buffer)
                    results.append(flushed)
                    pending_seed = _overlap_tail(flushed, overlap) if overlap > 0 else ""
                else:
                    pending_seed = buffer[0]
                buffer = []
                buf_len = 0
                buffer_has_new = False

            sub_chunks = _split_oversized_paragraph(
                para,
                chunk_size,
                overlap,
                initial_overlap=pending_seed,
            )
            results.extend(sub_chunks)

            if overlap > 0 and sub_chunks and idx_p + 1 < len(clean_paras):
                post_seed = _overlap_tail(sub_chunks[-1], overlap)
                if post_seed:
                    buffer = [post_seed]
                    buf_len = len(post_seed)
                    buffer_has_new = False
            continue

        candidate_len = buf_len + len(para) + (2 if buffer else 0)
        if candidate_len > chunk_size and buffer:
            if buffer_has_new:
                flushed = "\n\n".join(buffer)
                results.append(flushed)
                seed = _overlap_tail(buffer[-1], overlap) if overlap > 0 else ""
                if seed and len(seed) + len(para) + 2 <= chunk_size:
                    buffer = [seed]
                    buf_len = len(seed)
                else:
                    buffer = []
                    buf_len = 0
                buffer_has_new = False
            else:
                # buffer holds only initial_overlap and doesn't fit cleanly with para
                max_seed = chunk_size - len(para) - 2
                trimmed = _overlap_tail(buffer[0], max_seed) if max_seed >= 4 else ""
                if trimmed and len(trimmed) + len(para) + 2 <= chunk_size:
                    buffer = [trimmed]
                    buf_len = len(trimmed)
                else:
                    buffer = []
                    buf_len = 0
                buffer_has_new = False

        buffer.append(para)
        buf_len += len(para) + (2 if len(buffer) > 1 else 0)
        buffer_has_new = True

    if buffer and buffer_has_new:
        results.append("\n\n".join(buffer))

    return results


def _sliding_window(text: str, size: int, overlap: int) -> list[str]:
    """Break a long string into overlapping windows."""
    step = max(size - overlap, 1)
    parts: list[str] = []
    for start in range(0, len(text), step):
        segment = text[start : start + size]
        if segment.strip():
            parts.append(segment.strip())
        if start + size >= len(text):
            break
    return parts
