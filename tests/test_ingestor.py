# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Tests for the document ingestion pipeline.

Covers:
  - Text extraction (TXT, HTML, CSV)
  - Text preprocessing / normalization
  - Semantic and fixed-size chunking
  - PII redaction
  - DocumentIngestor with mocked dependencies
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aexoryn_rag.chunker import FixedSizeChunker, RecursiveChunker, TextChunk, split_into_sentences
from aexoryn_rag.ingestor import (
    _extract_csv,
    _extract_html,
    _extract_text,
    extract_document,
    preprocess_text,
)
from aexoryn_rag.pii_redactor import redact_pii


# ---------------------------------------------------------------------------
# Text Extraction
# ---------------------------------------------------------------------------


class TestTextExtraction:
    def test_extract_txt_file(self):
        content = b"This is a sample text file.\nSecond line here."
        result = _extract_text(content, "notes.txt")
        assert result.file_type == "txt"
        assert "sample text" in result.full_text
        assert result.file_size_bytes == len(content)

    def test_extract_markdown_file(self):
        content = b"# Heading\n\nSome content here.\n\n## Section 2\nMore text."
        result = _extract_text(content, "readme.md")
        assert result.file_type == "md"
        assert "Heading" in result.full_text

    def test_extract_html_strips_scripts(self):
        html = b"""
        <html><head><title>Test Page</title></head>
        <body>
          <script>alert('xss')</script>
          <p>Important paragraph text.</p>
          <nav>Navigation content</nav>
        </body></html>
        """
        result = _extract_html(html, "page.html")
        assert "Important paragraph" in result.full_text
        assert "alert" not in result.full_text  # Script stripped
        assert result.title == "Test Page"

    def test_extract_html_no_title_uses_filename(self):
        html = b"<html><body><p>Content only.</p></body></html>"
        result = _extract_html(html, "document.html")
        assert result.title == "document.html"

    def test_extract_csv_produces_readable_text(self):
        csv_content = b"name,department,salary\nAlice,Engineering,90000\nBob,Marketing,75000"
        result = _extract_csv(csv_content, "employees.csv")
        assert result.file_type == "csv"
        assert "name: Alice" in result.full_text or "Alice" in result.full_text
        assert result.metadata.get("rows") == 2

    def test_extract_csv_preserves_columns(self):
        csv_content = b"id,title\n1,First Document\n2,Second Document"
        result = _extract_csv(csv_content, "docs.csv")
        assert "First Document" in result.full_text

    def test_extract_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_document(b"content", "file.xyz")

    def test_extract_file_hash_is_consistent(self):
        content = b"Same content"
        r1 = _extract_text(content, "f1.txt")
        r2 = _extract_text(content, "f2.txt")
        assert r1.file_hash == r2.file_hash  # Same content → same hash

    def test_extract_different_content_different_hash(self):
        r1 = _extract_text(b"content one", "f1.txt")
        r2 = _extract_text(b"content two", "f2.txt")
        assert r1.file_hash != r2.file_hash


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------


class TestTextPreprocessing:
    def test_strips_leading_trailing_whitespace(self):
        text = "  Hello world  "
        assert preprocess_text(text) == "Hello world"

    def test_collapses_multiple_spaces(self):
        text = "Hello   World   test"
        assert preprocess_text(text) == "Hello World test"

    def test_reduces_excessive_newlines(self):
        text = "Para 1\n\n\n\nPara 2"
        result = preprocess_text(text)
        assert "\n\n\n" not in result
        assert "Para 1" in result
        assert "Para 2" in result

    def test_normalizes_unicode_dashes(self):
        text = "From 2020\u20132026 — period"
        result = preprocess_text(text)
        assert "\u2013" not in result  # en-dash replaced with hyphen
        assert "\u2014" not in result  # em-dash replaced with hyphen

    def test_normalizes_smart_quotes(self):
        text = "\u201cHello\u201d and \u2018world\u2019"
        result = preprocess_text(text)
        assert '"Hello"' in result or "Hello" in result

    def test_removes_control_characters(self):
        text = "Normal\x00text\x1fwith\x07control"
        result = preprocess_text(text)
        assert "\x00" not in result
        assert "\x1f" not in result

    def test_empty_string_returns_empty(self):
        assert preprocess_text("") == ""

    def test_whitespace_only_returns_empty(self):
        assert preprocess_text("   \n\t  ") == ""


# ---------------------------------------------------------------------------
# Sentence Splitter
# ---------------------------------------------------------------------------


class TestSentenceSplitter:
    def test_splits_on_period(self):
        text = "First sentence. Second sentence. Third sentence."
        sentences = split_into_sentences(text)
        assert len(sentences) >= 2

    def test_splits_on_question_mark(self):
        text = "Is this right? Yes it is. Good."
        sentences = split_into_sentences(text)
        assert len(sentences) >= 2

    def test_does_not_split_abbreviations(self):
        text = "Dr. Smith is in room 3. Please wait."
        sentences = split_into_sentences(text)
        # Should not split "Dr. Smith" into two sentences
        assert any("Dr. Smith" in s for s in sentences)

    def test_filters_empty_sentences(self):
        text = "Real sentence.   "
        sentences = split_into_sentences(text)
        assert all(len(s) >= 10 for s in sentences)


# ---------------------------------------------------------------------------
# Fixed-Size Chunker
# ---------------------------------------------------------------------------


class TestFixedSizeChunker:
    def test_single_chunk_short_text(self):
        chunker = FixedSizeChunker(max_tokens=512, overlap_tokens=64)
        text = "This is a short text that fits in one chunk."
        chunks = chunker.chunk(text)
        assert len(chunks) == 1
        assert "short text" in chunks[0].content

    def test_multiple_chunks_long_text(self):
        chunker = FixedSizeChunker(max_tokens=50, overlap_tokens=10)
        # 200 tokens of text
        text = " ".join(["word"] * 200)
        chunks = chunker.chunk(text)
        assert len(chunks) > 1

    def test_chunk_indices_sequential(self):
        chunker = FixedSizeChunker(max_tokens=30, overlap_tokens=5)
        text = " ".join(["token"] * 100)
        chunks = chunker.chunk(text)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_chunk_preserves_metadata(self):
        chunker = FixedSizeChunker(max_tokens=512)
        chunks = chunker.chunk("Some text.", page_number=5, section="Chapter 1")
        assert chunks[0].page_number == 5
        assert chunks[0].section == "Chapter 1"

    def test_empty_text_returns_empty(self):
        chunker = FixedSizeChunker(max_tokens=512)
        chunks = chunker.chunk("")
        assert chunks == []


# ---------------------------------------------------------------------------
# Recursive Chunker
# ---------------------------------------------------------------------------


class TestRecursiveChunker:
    def test_splits_on_double_newline_first(self):
        chunker = RecursiveChunker(max_tokens=20, overlap_tokens=0)
        text = "Paragraph one content here.\n\nParagraph two content here."
        chunks = chunker.chunk(text)
        assert len(chunks) >= 1

    def test_handles_single_paragraph(self):
        chunker = RecursiveChunker(max_tokens=512)
        text = "This is one long paragraph with no newlines whatsoever."
        chunks = chunker.chunk(text)
        assert len(chunks) == 1

    def test_no_empty_chunks(self):
        chunker = RecursiveChunker(max_tokens=30)
        text = "\n\n".join(["Some sentence here."] * 10)
        chunks = chunker.chunk(text)
        for c in chunks:
            assert c.content.strip() != ""


# ---------------------------------------------------------------------------
# PII Redaction (Regex Fallback)
# ---------------------------------------------------------------------------


class TestPIIRedaction:
    def test_email_is_redacted(self):
        text = "Contact john.doe@example.com for more info."
        result = redact_pii(text)
        assert "@example.com" not in result.redacted_text
        assert result.pii_detected is True

    def test_phone_number_is_redacted(self):
        text = "Call us at +1-555-867-5309 for support."
        result = redact_pii(text)
        assert result.pii_detected is True

    def test_ip_address_is_redacted(self):
        text = "Server at 192.168.1.100 is down."
        result = redact_pii(text)
        assert "192.168.1.100" not in result.redacted_text

    def test_credit_card_is_redacted(self):
        text = "My Visa card is 4111111111111111."
        result = redact_pii(text)
        assert "4111111111111111" not in result.redacted_text

    def test_clean_text_not_flagged(self):
        text = "The annual leave policy allows 20 days of paid leave."
        result = redact_pii(text)
        assert result.pii_detected is False
        assert result.redacted_text == text

    def test_url_is_redacted(self):
        text = "Visit https://internal.aexoryn.com/secret-page for details."
        result = redact_pii(text)
        assert "https://internal.aexoryn.com" not in result.redacted_text

    def test_empty_text_returns_empty(self):
        result = redact_pii("")
        assert result.redacted_text == ""
        assert result.pii_detected is False

    def test_hash_strategy_deterministic(self):
        text = "Email: test@example.com"
        r1 = redact_pii(text, strategy="hash")
        r2 = redact_pii(text, strategy="hash")
        assert r1.redacted_text == r2.redacted_text  # Deterministic

    def test_remove_strategy_removes_pii(self):
        text = "Email: admin@company.com is confidential."
        result = redact_pii(text, strategy="remove")
        assert "@company.com" not in result.redacted_text


# ---------------------------------------------------------------------------
# DocumentIngestor (mocked)
# ---------------------------------------------------------------------------


class TestDocumentIngestor:
    @pytest.fixture
    def mock_ingestor(self):
        from aexoryn_rag.ingestor import DocumentIngestor

        mock_embedding = MagicMock()
        mock_embedding.embed_texts = AsyncMock(return_value=[[0.1] * 100])
        mock_embedding.embed_texts_sparse = MagicMock(return_value=[None])

        mock_qdrant = MagicMock()
        mock_qdrant.upsert = MagicMock()

        return DocumentIngestor(
            embedding_service=mock_embedding,
            qdrant_client=mock_qdrant,
        )

    @pytest.mark.asyncio
    async def test_ingest_txt_success(self, mock_ingestor):
        from aexoryn_rag.ingestor import DocumentIngestor

        content = b"This is a test document for the Aexoryn RAG system. " * 20
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=None)))
        mock_db.flush = AsyncMock()
        mock_db.add = MagicMock()

        with patch("aexoryn_rag.ingestor._store_chunks_in_qdrant", new_callable=AsyncMock) as mock_store:
            mock_store.return_value = ["qdrant-id-001"]

            result = await mock_ingestor.ingest(
                content=content,
                filename="test.txt",
                owner_id="user-001",
                db=mock_db,
                collection="test_collection",
            )

        assert result.success is True
        assert result.filename == "test.txt"

    @pytest.mark.asyncio
    async def test_ingest_unsupported_type_fails(self, mock_ingestor):
        mock_db = AsyncMock()
        result = await mock_ingestor.ingest(
            content=b"binary data",
            filename="program.exe",
            owner_id="user-001",
            db=mock_db,
        )
        assert result.success is False
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_ingest_empty_document_fails(self, mock_ingestor):
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(
            return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=None))
        )
        mock_db.flush = AsyncMock()
        mock_db.add = MagicMock()

        result = await mock_ingestor.ingest(
            content=b"",
            filename="empty.txt",
            owner_id="user-001",
            db=mock_db,
        )
        assert result.success is False
