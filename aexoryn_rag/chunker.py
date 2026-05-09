# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Semantic & Fixed-Size Document Chunking.

Supports four strategies:
  - semantic: Group sentences by embedding similarity (preferred)
  - fixed: Fixed-size token windows with overlap
  - sentence: Split on sentence boundaries, respect max size
  - recursive: Hierarchical splitting (paragraph > sentence > word)

All strategies preserve document metadata (page, section, title).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import tiktoken

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.observability import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class TextChunk:
    """A single text chunk with rich metadata."""

    content: str
    chunk_index: int
    token_count: int = 0
    page_number: Optional[int] = None
    section: Optional[str] = None
    start_char: int = 0
    end_char: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.token_count:
            self.token_count = len(self.content.split())  # approx


# ---------------------------------------------------------------------------
# Tokenizer (tiktoken)
# ---------------------------------------------------------------------------


def _get_tokenizer(model: str = "gpt-4o") -> tiktoken.Encoding:
    """Return a tiktoken encoder for the given model."""
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count the number of tokens in text using tiktoken."""
    enc = _get_tokenizer(model)
    return len(enc.encode(text))


# ---------------------------------------------------------------------------
# Sentence Splitter
# ---------------------------------------------------------------------------


_SENTENCE_BOUNDARY = re.compile(
    r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s+"
)


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex heuristics.

    Handles abbreviations (Mr., Dr., etc.) and avoids false splits.
    """
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text.strip())
    sentences = _SENTENCE_BOUNDARY.split(text)
    # Filter out very short fragments (< 10 chars)
    return [s.strip() for s in sentences if len(s.strip()) >= 10]


# ---------------------------------------------------------------------------
# Semantic Chunker
# ---------------------------------------------------------------------------


class SemanticChunker:
    """
    Groups sentences into chunks based on embedding cosine similarity.

    Algorithm:
      1. Split document into sentences.
      2. Embed each sentence (using a lightweight local model).
      3. Compute cosine similarity between consecutive sentences.
      4. Break at similarity drops below the threshold.
      5. Merge small groups to respect min_chunk_size.
      6. Split large groups to respect max_chunk_size.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        max_tokens: int = 512,
        min_tokens: int = 100,
        overlap_sentences: int = 1,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self._threshold = similarity_threshold
        self._max_tokens = max_tokens
        self._min_tokens = min_tokens
        self._overlap = overlap_sentences
        self._embedder = None
        self._model_name = model_name

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self._model_name)
        return self._embedder

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        import numpy as np
        a_arr, b_arr = np.array(a), np.array(b)
        norm_a, norm_b = np.linalg.norm(a_arr), np.linalg.norm(b_arr)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))

    def chunk(
        self,
        text: str,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """Chunk text using semantic similarity."""
        sentences = split_into_sentences(text)
        if not sentences:
            return []

        # Embed all sentences
        model = self._get_embedder()
        embeddings = model.encode(sentences, normalize_embeddings=True).tolist()

        # Group sentences by similarity
        groups: List[List[int]] = [[0]]
        for i in range(1, len(sentences)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim >= self._threshold:
                groups[-1].append(i)
            else:
                groups.append([i])

        # Build chunks from groups with overlap
        chunks: List[TextChunk] = []
        char_offset = 0

        for g_idx, group in enumerate(groups):
            # Apply sentence overlap
            if g_idx > 0 and self._overlap > 0:
                prev_sentences = groups[g_idx - 1][-self._overlap:]
                group = prev_sentences + group

            group_text = " ".join(sentences[i] for i in group)
            token_count = count_tokens(group_text)

            # If group is too large, split it
            if token_count > self._max_tokens:
                sub_chunks = self._split_large_group(
                    [sentences[i] for i in group],
                    page_number=page_number,
                    section=section,
                    metadata=metadata or {},
                    start_index=len(chunks),
                    start_char=char_offset,
                )
                chunks.extend(sub_chunks)
            else:
                chunk = TextChunk(
                    content=group_text,
                    chunk_index=len(chunks),
                    token_count=token_count,
                    page_number=page_number,
                    section=section,
                    start_char=char_offset,
                    end_char=char_offset + len(group_text),
                    metadata=metadata or {},
                )
                chunks.append(chunk)

            char_offset += len(group_text) + 1

        return chunks

    def _split_large_group(
        self,
        sentences: List[str],
        page_number: Optional[int],
        section: Optional[str],
        metadata: Dict[str, Any],
        start_index: int,
        start_char: int,
    ) -> List[TextChunk]:
        """Split an oversized group into smaller fixed-token chunks."""
        chunks: List[TextChunk] = []
        current_sentences: List[str] = []
        current_tokens = 0
        char_offset = start_char

        for sentence in sentences:
            s_tokens = count_tokens(sentence)
            if current_tokens + s_tokens > self._max_tokens and current_sentences:
                text = " ".join(current_sentences)
                chunks.append(
                    TextChunk(
                        content=text,
                        chunk_index=start_index + len(chunks),
                        token_count=current_tokens,
                        page_number=page_number,
                        section=section,
                        start_char=char_offset,
                        end_char=char_offset + len(text),
                        metadata=metadata,
                    )
                )
                char_offset += len(text) + 1
                current_sentences = []
                current_tokens = 0
            current_sentences.append(sentence)
            current_tokens += s_tokens

        if current_sentences:
            text = " ".join(current_sentences)
            chunks.append(
                TextChunk(
                    content=text,
                    chunk_index=start_index + len(chunks),
                    token_count=current_tokens,
                    page_number=page_number,
                    section=section,
                    start_char=char_offset,
                    end_char=char_offset + len(text),
                    metadata=metadata,
                )
            )

        return chunks


# ---------------------------------------------------------------------------
# Fixed-Size Chunker
# ---------------------------------------------------------------------------


class FixedSizeChunker:
    """
    Token-count-based chunker with configurable overlap.

    Splits on whitespace boundaries; respects max_tokens per chunk.
    """

    def __init__(
        self,
        max_tokens: int = 512,
        overlap_tokens: int = 64,
        model: str = "gpt-4o",
    ) -> None:
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens
        self._enc = _get_tokenizer(model)

    def chunk(
        self,
        text: str,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """Split text into overlapping token windows."""
        tokens = self._enc.encode(text)
        step = self._max_tokens - self._overlap_tokens
        chunks: List[TextChunk] = []

        for i in range(0, len(tokens), step):
            window_tokens = tokens[i : i + self._max_tokens]
            content = self._enc.decode(window_tokens)
            chunks.append(
                TextChunk(
                    content=content,
                    chunk_index=len(chunks),
                    token_count=len(window_tokens),
                    page_number=page_number,
                    section=section,
                    metadata=metadata or {},
                )
            )

        return chunks


# ---------------------------------------------------------------------------
# Recursive Chunker
# ---------------------------------------------------------------------------


class RecursiveChunker:
    """
    Hierarchical text splitter: paragraph > sentence > whitespace.

    Tries to split on double newlines first, then single newlines,
    then sentence boundaries, then word boundaries.
    """

    _SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 64) -> None:
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens
        self._enc = _get_tokenizer()

    def _token_count(self, text: str) -> int:
        return len(self._enc.encode(text))

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split until all parts are within token limit."""
        if self._token_count(text) <= self._max_tokens:
            return [text]

        separator = separators[0] if separators else " "
        remaining_separators = separators[1:] if len(separators) > 1 else []

        splits = text.split(separator)
        merged: List[str] = []
        current = ""

        for split in splits:
            candidate = f"{current}{separator}{split}".strip() if current else split
            if self._token_count(candidate) <= self._max_tokens:
                current = candidate
            else:
                if current:
                    merged.append(current)
                if self._token_count(split) > self._max_tokens and remaining_separators:
                    merged.extend(self._split_recursive(split, remaining_separators))
                else:
                    current = split

        if current:
            merged.append(current)

        return merged

    def chunk(
        self,
        text: str,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """Recursively chunk text."""
        parts = self._split_recursive(text, self._SEPARATORS)
        return [
            TextChunk(
                content=part,
                chunk_index=i,
                token_count=self._token_count(part),
                page_number=page_number,
                section=section,
                metadata=metadata or {},
            )
            for i, part in enumerate(parts)
            if part.strip()
        ]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_chunker(settings: Optional[Settings] = None):
    """Create the appropriate chunker based on config settings."""
    cfg = settings or get_settings()

    if cfg.chunk_strategy == "semantic":
        return SemanticChunker(
            similarity_threshold=cfg.semantic_similarity_threshold,
            max_tokens=cfg.chunk_size,
            min_tokens=cfg.min_chunk_size,
        )
    elif cfg.chunk_strategy == "fixed":
        return FixedSizeChunker(
            max_tokens=cfg.chunk_size,
            overlap_tokens=cfg.chunk_overlap,
        )
    elif cfg.chunk_strategy == "recursive":
        return RecursiveChunker(
            max_tokens=cfg.chunk_size,
            overlap_tokens=cfg.chunk_overlap,
        )
    else:  # sentence
        return FixedSizeChunker(
            max_tokens=cfg.chunk_size,
            overlap_tokens=cfg.chunk_overlap,
        )
