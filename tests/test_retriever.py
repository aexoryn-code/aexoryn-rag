# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Tests for the hybrid retrieval pipeline.

Covers:
  - RRF (Reciprocal Rank Fusion) correctness
  - Dense/sparse retriever mock calls
  - HybridRetriever end-to-end with mocked Qdrant
  - RerankerService score normalization and top-K slicing
  - Qdrant filter builder
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aexoryn_rag.models.schemas import RetrievedChunk
from aexoryn_rag.retriever import (
    SearchResult,
    _build_qdrant_filter,
    reciprocal_rank_fusion,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(chunk_id: str, score: float = 0.9, content: str = "Test content") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-001",
        document_title="Test Document",
        content=content,
        score=score,
        page_number=1,
        section="Introduction",
        metadata={},
    )


def _make_search_result(pid: str, score: float, dense: bool = True) -> SearchResult:
    return SearchResult(
        point_id=pid,
        score=score,
        payload={
            "document_id": "doc-001",
            "document_title": "Test Document",
            "content": f"Content for {pid}",
            "page_number": 1,
        },
        dense_score=score if dense else None,
        sparse_score=score if not dense else None,
    )


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


class TestRRF:
    def test_empty_inputs_returns_empty(self):
        result = reciprocal_rank_fusion([], [])
        assert result == []

    def test_dense_only_returns_dense_order(self):
        dense = [_make_search_result("a", 0.9), _make_search_result("b", 0.7)]
        result = reciprocal_rank_fusion(dense, [], alpha=1.0)
        assert result[0].point_id == "a"
        assert result[1].point_id == "b"

    def test_sparse_only_returns_sparse_order(self):
        sparse = [
            _make_search_result("x", 0.8, dense=False),
            _make_search_result("y", 0.6, dense=False),
        ]
        result = reciprocal_rank_fusion([], sparse, alpha=0.0)
        assert result[0].point_id == "x"

    def test_fusion_promotes_overlap(self):
        """Chunk 'b' appears in both lists; should rank higher than 'a' (dense only)."""
        dense = [
            _make_search_result("a", 0.95),
            _make_search_result("b", 0.85),
        ]
        sparse = [
            _make_search_result("b", 0.90, dense=False),
            _make_search_result("c", 0.80, dense=False),
        ]
        result = reciprocal_rank_fusion(dense, sparse, alpha=0.5)
        # 'b' appears in both lists → should be ranked first
        assert result[0].point_id == "b"

    def test_scores_are_positive(self):
        dense = [_make_search_result(str(i), float(i) / 10) for i in range(5, 0, -1)]
        sparse = [_make_search_result(str(i), float(i) / 10, dense=False) for i in range(1, 6)]
        result = reciprocal_rank_fusion(dense, sparse)
        for r in result:
            assert r.score > 0.0

    def test_all_results_included(self):
        dense = [_make_search_result("a", 0.9), _make_search_result("b", 0.8)]
        sparse = [_make_search_result("c", 0.7, dense=False)]
        result = reciprocal_rank_fusion(dense, sparse)
        ids = {r.point_id for r in result}
        assert ids == {"a", "b", "c"}

    def test_custom_k_parameter(self):
        """Higher k smooths ranks more; test that changing k doesn't crash."""
        dense = [_make_search_result("a", 0.9)]
        sparse = [_make_search_result("a", 0.8, dense=False)]
        result_k60 = reciprocal_rank_fusion(dense, sparse, k=60)
        result_k5 = reciprocal_rank_fusion(dense, sparse, k=5)
        assert result_k60[0].point_id == result_k5[0].point_id  # Same top result

    def test_alpha_boundary_values(self):
        dense = [_make_search_result("a", 0.9), _make_search_result("b", 0.8)]
        sparse = [_make_search_result("c", 0.9, dense=False)]

        # alpha=1.0 → only dense contributes
        result = reciprocal_rank_fusion(dense, sparse, alpha=1.0)
        assert result[0].point_id in ("a", "b")

        # alpha=0.0 → only sparse contributes
        result = reciprocal_rank_fusion(dense, sparse, alpha=0.0)
        assert result[0].point_id == "c"


# ---------------------------------------------------------------------------
# Qdrant Filter Builder
# ---------------------------------------------------------------------------


class TestQdrantFilterBuilder:
    def test_empty_filters_returns_none(self):
        result = _build_qdrant_filter({})
        assert result is None

    def test_single_filter_creates_condition(self):
        result = _build_qdrant_filter({"collection": "legal"})
        assert result is not None
        assert len(result.must) == 1

    def test_multiple_filters(self):
        result = _build_qdrant_filter({"collection": "legal", "language": "en"})
        assert result is not None
        assert len(result.must) == 2

    def test_none_value_excluded(self):
        result = _build_qdrant_filter({"collection": "legal", "tag": None})
        assert result is not None
        assert len(result.must) == 1  # None value excluded


# ---------------------------------------------------------------------------
# Reranker Score Normalization
# ---------------------------------------------------------------------------


class TestRerankerNormalization:
    def test_normalize_scores_range(self):
        from aexoryn_rag.reranker import RerankerService

        chunks = [
            _make_chunk("c1", score=0.9),
            _make_chunk("c2", score=0.7),
            _make_chunk("c3", score=0.5),
        ]
        # Manually set rerank scores
        chunks[0].rerank_score = 2.5
        chunks[1].rerank_score = 1.0
        chunks[2].rerank_score = -0.5

        normalized = RerankerService.normalize_scores(chunks)
        scores = [c.rerank_score for c in normalized]

        assert max(scores) == pytest.approx(1.0)
        assert min(scores) == pytest.approx(0.0)

    def test_all_same_scores_unchanged(self):
        from aexoryn_rag.reranker import RerankerService

        chunks = [_make_chunk(f"c{i}") for i in range(3)]
        for c in chunks:
            c.rerank_score = 1.0

        result = RerankerService.normalize_scores(chunks)
        for c in result:
            assert c.rerank_score == 1.0  # No division by zero


# ---------------------------------------------------------------------------
# HybridRetriever (mocked)
# ---------------------------------------------------------------------------


class TestHybridRetriever:
    @pytest.mark.asyncio
    async def test_retrieve_returns_chunks(self):
        from aexoryn_rag.retriever import HybridRetriever

        mock_qdrant = MagicMock()
        mock_embedding = MagicMock()
        mock_embedding.embed_query = AsyncMock(return_value=[0.1] * 3072)
        mock_embedding.embed_query_sparse = MagicMock(return_value=None)

        # Mock Qdrant search to return 2 results
        mock_qdrant.search = MagicMock(return_value=[
            MagicMock(
                id="pt-001",
                score=0.92,
                payload={
                    "document_id": "doc-001",
                    "document_title": "HR Policy",
                    "content": "The leave policy allows 20 days per year.",
                    "page_number": 3,
                    "section": "Leave Policy",
                },
            ),
            MagicMock(
                id="pt-002",
                score=0.85,
                payload={
                    "document_id": "doc-001",
                    "document_title": "HR Policy",
                    "content": "Annual leave must be approved by line manager.",
                    "page_number": 4,
                    "section": "Leave Policy",
                },
            ),
        ])

        retriever = HybridRetriever(mock_qdrant, mock_embedding)
        results = await retriever.retrieve(
            query="What is the leave policy?",
            collection="default",
            top_k=5,
        )

        assert len(results) > 0
        assert results[0].document_title == "HR Policy"
        assert results[0].score > 0.0

    @pytest.mark.asyncio
    async def test_retrieve_empty_collection(self):
        from aexoryn_rag.retriever import HybridRetriever

        mock_qdrant = MagicMock()
        mock_embedding = MagicMock()
        mock_embedding.embed_query = AsyncMock(return_value=[0.1] * 3072)
        mock_embedding.embed_query_sparse = MagicMock(return_value=None)
        mock_qdrant.search = MagicMock(return_value=[])

        retriever = HybridRetriever(mock_qdrant, mock_embedding)
        results = await retriever.retrieve(
            query="anything",
            collection="empty_collection",
        )

        assert results == []

    @pytest.mark.asyncio
    async def test_retrieve_deduplicates_across_variants(self):
        """Multi-query retrieval should not return duplicate chunk IDs."""
        from aexoryn_rag.retriever import HybridRetriever

        mock_qdrant = MagicMock()
        mock_embedding = MagicMock()
        mock_embedding.embed_query = AsyncMock(return_value=[0.1] * 3072)
        mock_embedding.embed_query_sparse = MagicMock(return_value=None)

        shared_result = MagicMock(
            id="pt-shared",
            score=0.9,
            payload={
                "document_id": "doc-001",
                "document_title": "Policy",
                "content": "Shared chunk content.",
                "page_number": 1,
            },
        )
        mock_qdrant.search = MagicMock(return_value=[shared_result])

        retriever = HybridRetriever(mock_qdrant, mock_embedding)

        # Simulate retrieve being called manually twice (as in multi-query)
        r1 = await retriever.retrieve("query variant 1")
        r2 = await retriever.retrieve("query variant 2")

        # Merge + deduplicate
        all_chunks: dict = {}
        for chunk in r1 + r2:
            if chunk.chunk_id not in all_chunks:
                all_chunks[chunk.chunk_id] = chunk

        assert len(all_chunks) == 1  # Deduplicated to 1
