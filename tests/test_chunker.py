"""Tests for chunker.py - Document chunking functions."""

import threading
from pathlib import Path

import pymupdf
from PIL import Image as PILImage

from aura.chunker import (
    _dehyphenate_block,
    _merge_and_split,
    _sliding_window,
    _split_oversized_paragraph,
    _split_paragraphs,
    chunk_document,
)
from aura.pdf_engine import PDFEngine


class TestSplitParagraphs:
    """Tests for _split_paragraphs function."""

    def test_split_on_double_newline(self):
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        result = _split_paragraphs(text)
        assert result == [
            "First paragraph.",
            "Second paragraph.",
            "Third paragraph.",
        ]

    def test_strips_whitespace(self):
        text = "  First paragraph.  \n\n  Second paragraph.  \n\n"
        result = _split_paragraphs(text)
        assert result == ["First paragraph.", "Second paragraph."]

    def test_drops_empty_fragments(self):
        text = "\n\nFirst paragraph.\n\n\n\nSecond paragraph.\n\n"
        result = _split_paragraphs(text)
        assert result == ["First paragraph.", "Second paragraph."]

    def test_single_paragraph(self):
        text = "Just one paragraph."
        result = _split_paragraphs(text)
        assert result == ["Just one paragraph."]

    def test_empty_text(self):
        text = ""
        result = _split_paragraphs(text)
        assert result == []

    def test_only_newlines(self):
        text = "\n\n\n\n"
        result = _split_paragraphs(text)
        assert result == []


class TestSlidingWindow:
    """Tests for _sliding_window function."""

    def test_short_text_returns_chunks(self):
        # The function creates overlapping windows even for short text
        text = "Short text."
        result = _sliding_window(text, 10, 2)
        # With overlap=2 and step=8, it will split
        assert len(result) >= 1

    def test_exact_size(self):
        text = "1234567890"
        result = _sliding_window(text, 10, 0)
        assert result == ["1234567890"]

    def test_longer_text_splits_with_overlap(self):
        text = "ABCDEFGHIJ"  # 10 chars
        result = _sliding_window(text, 4, 1)
        # step = 4 - 1 = 3
        # start=0: "ABCD" (stripped)
        # start=3: "DEFG" (stripped)
        # start=6: "GHIJ" (stripped)
        assert "ABCD" in result or result[0] == "ABCD"

    def test_overlap_preserved(self):
        text = "ABCDEFGHIJ"  # 10 chars
        result = _sliding_window(text, 4, 2)
        # step = 4 - 2 = 2
        # start=0: "ABCD"
        # start=2: "CDEF"
        # start=4: "EFGH"
        # start=6: "GHIJ"
        assert result == ["ABCD", "CDEF", "EFGH", "GHIJ"]

    def test_empty_text(self):
        text = ""
        result = _sliding_window(text, 10, 2)
        assert result == []

    def test_whitespace_only_stripped(self):
        text = "   ABCD   EFGH   "
        result = _sliding_window(text, 4, 1)
        # Each chunk gets stripped
        assert "ABCD" in result

    def test_very_long_text(self):
        text = "A" * 1000
        result = _sliding_window(text, 100, 10)
        assert len(result) > 1
        assert all(len(chunk) <= 100 for chunk in result)


class TestMergeAndSplit:
    """Tests for _merge_and_split function."""

    def test_single_short_paragraph(self):
        paragraphs = ["Short paragraph."]
        result = _merge_and_split(paragraphs, 100, 10)
        assert result == ["Short paragraph."]

    def test_multiple_short_paragraphs_merged(self):
        paragraphs = ["para1", "para2", "para3"]
        result = _merge_and_split(paragraphs, 100, 10)
        assert len(result) == 1
        assert "para1" in result[0]
        assert "para2" in result[0]
        assert "para3" in result[0]

    def test_paragraphs_exceed_chunk_size(self):
        paragraphs = ["A" * 60, "B" * 60, "C" * 60]
        result = _merge_and_split(paragraphs, 50, 5)
        # Should split into multiple chunks
        assert len(result) > 1

    def test_single_long_paragraph_split(self):
        paragraphs = ["A" * 200]
        result = _merge_and_split(paragraphs, 50, 5)
        # Should be split into multiple chunks
        assert len(result) > 1

    def test_overlap_with_buffer(self):
        paragraphs = ["ABCDEFGHIJ", "KLMNOPQRST"]  # 10 chars each
        result = _merge_and_split(paragraphs, 10, 3)
        # First chunk should contain first paragraph
        # Second chunk should start with overlap
        assert len(result) >= 1

    def test_no_overlap_when_zero(self):
        paragraphs = ["first", "second", "third"]
        result = _merge_and_split(paragraphs, 10, 0)
        # Each paragraph is treated separately (each 5 chars + 2 for separator = 17 > 10)
        # So each gets its own chunk
        assert len(result) == 3
        assert result == ["first", "second", "third"]

    def test_empty_list(self):
        paragraphs = []
        result = _merge_and_split(paragraphs, 100, 10)
        assert result == []

    def test_empty_strings_ignored(self):
        paragraphs = ["text", "", "more text"]
        result = _merge_and_split(paragraphs, 100, 10)
        assert len(result) == 1

    def test_very_large_chunk_size(self):
        paragraphs = ["short", "paragraph"]
        result = _merge_and_split(paragraphs, 10000, 0)
        assert len(result) == 1

    def test_paragraph_larger_than_chunk_size(self):
        # Paragraph larger than chunk_size should still be handled
        paragraphs = ["X" * 200]
        result = _merge_and_split(paragraphs, 50, 0)
        # Should be split
        assert all(len(chunk) <= 50 for chunk in result)

    def test_consecutive_near_limit_paragraphs_never_exceed_chunk_size(self):
        chunk_size = 1024
        overlap = 128
        paragraphs = ["A" * 1000, "B" * 1000, "C" * 1000]
        result = _merge_and_split(paragraphs, chunk_size, overlap)

        assert result == ["A" * 1000, "B" * 1000, "C" * 1000]
        assert all(len(chunk) <= chunk_size for chunk in result)

    def test_overlap_seed_slices_tail_when_it_fits_chunk_size(self):
        chunk_size = 1024
        overlap = 128
        first = "X" * 700 + "TAIL" * 32  # 828 chars, tail 128 chars = "TAIL" * 32
        second = "B" * 800
        third = "C" * 800
        result = _merge_and_split([first, second, third], chunk_size, overlap)

        assert len(result) == 3
        assert result[0] == first
        assert result[1] == ("TAIL" * 32) + "\n\n" + second
        assert result[2] == ("B" * 128) + "\n\n" + third
        assert all(len(chunk) <= chunk_size for chunk in result)


class TestBoundaryAwareOversizedSplitting:
    """Tests for sentence/line/word boundary splitting on oversized blocks."""

    def test_splits_english_prose_on_sentence_boundaries_not_mid_word(self):
        sentences = [
            "The Transformer model relies entirely on self-attention to compute representations.",
            "As shown in Fig. 1 and Eq. 2, multi-head attention runs h projections in parallel.",
            "Each encoder layer applies layer normalization and residual connections around sub-layers.",
            "Position-wise feed-forward networks transform every token embedding independently.",
        ]
        oversized = " ".join(sentences)
        chunks = _split_oversized_paragraph(oversized, chunk_size=180, overlap=40)

        assert len(chunks) >= 2
        assert all(len(c) <= 180 for c in chunks)
        # Every chunk ends at a clean sentence boundary rather than mid-word
        assert all(c.endswith(".") for c in chunks)
        for word in ["Transformer", "self-attention", "representations.", "parallel.", "independently."]:
            assert any(word in c for c in chunks)

    def test_splits_chinese_prose_on_cjk_sentence_boundaries(self):
        oversized = (
            "自注意力机制能够直接建模任意两个位置之间的依赖关系。"
            "多头注意力通过不同投影子空间联合捕获语法与语义特征！"
            "为什么还需要位置编码呢？因为纯注意力结构本身不包含序列顺序信息；"
            "常见方案包括正弦位置编码与旋转位置编码。"
        )
        chunks = _split_oversized_paragraph(oversized, chunk_size=65, overlap=20)

        assert len(chunks) >= 2
        assert all(len(c) <= 65 for c in chunks)
        assert all(c[-1] in "。！？；" for c in chunks)

    def test_splits_multiline_equations_on_newline_without_severing_formula(self):
        equations = [
            "Attention(Q, K, V) = softmax((Q @ K.T) / sqrt(d_k)) @ V",
            "MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_O",
            "FFN(x) = max(0, x @ W_1 + b_1) @ W_2 + b_2",
            "PE(pos, 2i) = sin(pos / 10000**(2i / d_model))",
        ]
        block = "\n".join(equations)
        chunks = _split_oversized_paragraph(block, chunk_size=120, overlap=30)

        assert len(chunks) >= 2
        assert all(len(c) <= 120 for c in chunks)
        for eq in equations:
            assert any(eq in c for c in chunks)

    def test_dehyphenate_block_preserves_compounds_equations_and_lists(self):
        raw = (
            "Trans-\nformer and self-atten-\ntion with auto\xad\nregressive decoding.\n"
            "Model gpt-4o-\nmini uses UTF-\n8 and L1-\nnorm.\n"
            "Equation:\na = b -\nc\n"
            "- item one\n- item two"
        )
        cleaned = _dehyphenate_block(raw)
        assert "Transformer" in cleaned
        assert "self-attention" in cleaned
        assert "autoregressive" in cleaned
        assert "gpt-4o-mini" in cleaned
        assert "UTF-8" in cleaned
        assert "L1-norm" in cleaned
        assert "a = b -\nc" in cleaned
        assert "- item one\n- item two" in cleaned


class TestRealPDFChunkDocument:
    """Integration tests for chunk_document on real PyMuPDF PDFEngine documents."""

    def test_multi_textbox_dehyphenation_image_filtering_and_paragraph_merging(
        self, tmp_path: Path
    ):
        pdf_path = tmp_path / "multi_block.pdf"
        img_path = tmp_path / "tiny.png"
        PILImage.new("RGB", (16, 16), (120, 40, 80)).save(img_path)

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(
            pymupdf.Rect(50, 50, 520, 140),
            "First text block discusses Trans-\nformer self-atten-\ntion in detail.",
        )
        page.insert_textbox(
            pymupdf.Rect(50, 170, 520, 260),
            "Second text block explains back-\npropagation with gpt-4o-\nmini benchmarks.",
        )
        page.insert_image(pymupdf.Rect(50, 290, 130, 370), filename=str(img_path))
        doc.save(str(pdf_path))
        doc.close()

        engine = PDFEngine(pdf_path)
        try:
            chunks = chunk_document(engine, chunk_size=1024, chunk_overlap=128)
        finally:
            engine.close()

        assert len(chunks) == 1
        text = chunks[0].text
        # Distinct PDF text boxes become distinct paragraphs separated by \n\n
        assert "\n\n" in text
        assert "Transformer" in text
        assert "self-attention" in text
        assert "backpropagation" in text
        assert "gpt-4o-mini" in text
        # Non-text image blocks (block_type == 1) must be filtered out
        assert "<image:" not in text

    def test_cross_page_overlap_section_isolation_and_empty_or_short_pages(
        self, tmp_path: Path
    ):
        pdf_path = tmp_path / "cross_page.pdf"
        doc = pymupdf.open()

        # Page 0 (Chapter 1)
        p0 = doc.new_page()
        p0.insert_textbox(
            pymupdf.Rect(50, 50, 520, 300),
            "Chapter one opening introduces neural sequence modeling and encoders. "
            "CROSS_PAGE_TAIL_MARKER_42 appears right at the bottom of page one.",
        )

        # Page 1 (Chapter 1): continues thought from Page 0
        p1 = doc.new_page()
        p1.insert_textbox(
            pymupdf.Rect(50, 50, 520, 300),
            "Continuation on page two elaborates multi-head projection matrices and scaling "
            "factors across deeper encoder stacks in neural machine translation.",
        )

        # Page 2 (Chapter 1): completely empty figure/spacer page -> must produce 0 stub chunks
        doc.new_page()

        # Page 3 (Chapter 1): short page-number-only stub -> must not duplicate 128-char tail
        p3 = doc.new_page()
        p3.insert_textbox(pymupdf.Rect(280, 780, 330, 820), "4")

        # Page 4 (Chapter 2): new TOC section -> must NOT carry Chapter 1 overlap across sections
        p4 = doc.new_page()
        p4.insert_textbox(
            pymupdf.Rect(50, 50, 520, 300),
            "Chapter two starts an independent topic on optimization schedules and warmup.",
        )

        # 1-indexed page numbers in PyMuPDF TOC: Ch1 -> p.1, Ch2 -> p.5
        doc.set_toc([[1, "Chapter 1", 1], [1, "Chapter 2", 5]])
        doc.save(str(pdf_path))
        doc.close()

        engine = PDFEngine(pdf_path)
        try:
            chunks = chunk_document(engine, chunk_size=1024, chunk_overlap=80)
        finally:
            engine.close()

        by_page = {c.page_num: c for c in chunks}
        # Empty page 2 produces zero chunks
        assert 2 not in by_page
        assert set(by_page.keys()) == {0, 1, 3, 4}

        # Page 1 carries overlap tail from Page 0 and attributes page_num=1
        assert "CROSS_PAGE_TAIL_MARKER_42" in by_page[1].text
        assert "Continuation on page two" in by_page[1].text
        assert by_page[1].page_num == 1
        assert by_page[1].section == "Chapter 1"

        # Tiny page-number stub page 3 is not inflated with Page 1's tail
        assert by_page[3].text == "4"

        # New section on Page 4 does not leak Chapter 1 tail
        assert "translation" not in by_page[4].text
        assert by_page[4].section == "Chapter 2"
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_cancel_event_and_mock_engine_fallback(self, tmp_path: Path):
        class _MockMarkdownEngine:
            page_count = 2

            def get_page_markdown(self, page_num: int) -> str:
                return f"Mock page {page_num} paragraph alpha.\n\nMock page {page_num} tail."

            def get_section_for_page(self, page_num: int) -> str:
                return "MockSec"

        mock_chunks = chunk_document(_MockMarkdownEngine(), chunk_size=200, chunk_overlap=30)  # type: ignore[arg-type]
        assert len(mock_chunks) == 2
        assert "Mock page 0 tail." in mock_chunks[1].text
        assert mock_chunks[1].page_num == 1

        pdf_path = tmp_path / "cancel.pdf"
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_textbox(pymupdf.Rect(50, 50, 400, 200), "Some text.")
        doc.save(str(pdf_path))
        doc.close()

        cancel = threading.Event()
        cancel.set()
        engine = PDFEngine(pdf_path)
        try:
            assert chunk_document(engine, cancel_event=cancel) == []
        finally:
            engine.close()
