# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Hybrid Retrieval Engine.

Implements dense (vector similarity) + sparse (BM25) retrieval
with Reciprocal Rank Fusion (RRF) for result merging.

Architecture:
  Query → Dense Embed → Qdrant dense search ─┐
  Query → Sparse Embed → Qdrant sparse search ─┤→ RRF Fusion → Ranked Chunks
                                               ┘
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.embedder import EmbeddingService
from aexoryn_rag.observability import Timer, get_logger
from aexoryn_rag.models.schemas import RetrievedChunk

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Qdrant Collection Manager
# ---------------------------------------------------------------------------


class CollectionManager:
    """
    Manages Qdrant collection lifecycle (create, recreate, info).

    Handles both dense and sparse named vectors.
    """

    def __init__(self, qdrant_client, settings: Optional[Settings] = None) -> None:
        self._client = qdrant_client
        self._settings = settings or get_settings()

    def ensure_collection(
        self,
        collection_name: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> None:
        """
        Create the Qdrant collection if it does not already exist.

        Uses named vectors: 'dense' (cosine) and 'sparse' (dot).
        """
        from qdrant_client.models import (
            Distance,
            SparseIndexParams,
            SparseVectorParams,
            VectorParams,
            VectorsConfig,
        )

        col = collection_name or self._settings.qdrant_collection
        dims = dimensions or self._settings.embedding_dimensions

        existing = [c.name for c in self._client.get_collections().collections]
        if col in existing:
            logger.debug("collection_already_exists", collection=col)
            return

        self._client.create_collection(
            collection_name=col,
            vectors_config={
                self._settings.qdrant_dense_vector_name: VectorParams(
                    size=dims,
                    distance=Distance.COSINE,
                    on_disk=False,
                )
            },
            sparse_vectors_config={
                self._settings.qdrant_sparse_vector_name: SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )
        logger.info(
            "collection_created",
            collection=col,
            dimensions=dims,
        )

    def collection_info(self, collection_name: str) -> Dict[str, Any]:
        """Return basic collection statistics."""
        try:
            info = self._client.get_collection(collection_name)
            return {
                "name": collection_name,
                "vectors_count": info.vectors_count or 0,
                "points_count": info.points_count or 0,
                "status": str(info.status),
                "disk_data_size": getattr(info.config, "disk_data_size", 0),
            }
        except Exception:
            return {"name": collection_name, "error": "not_found"}

    def list_collections(self) -> List[str]:
        return [c.name for c in self._client.get_collections().collections]

    def delete_collection(self, collection_name: str) -> bool:
        try:
            self._client.delete_collection(collection_name)
            logger.info("collection_deleted", collection=collection_name)
            return True
        except Exception as exc:
            logger.error("collection_delete_failed", collection=collection_name, error=str(exc))
            return False


# ---------------------------------------------------------------------------
# Search Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """A single candidate from dense or sparse search."""

    point_id: str
    score: float
    payload: Dict[str, Any] = field(default_factory=dict)
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None


# ---------------------------------------------------------------------------
# Dense Retriever
# ---------------------------------------------------------------------------


class DenseRetriever:
    """Performs vector similarity search in Qdrant using dense embeddings."""

    def __init__(
        self,
        qdrant_client,
        embedding_service: EmbeddingService,
        settings: Optional[Settings] = None,
    ) -> None:
        self._client = qdrant_client
        self._embedder = embedding_service
        self._settings = settings or get_settings()

    async def search(
        self,
        query: str,
        collection: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Embed query and search Qdrant for nearest dense vectors."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        vector = await self._embedder.embed_query(query)
        qdrant_filter = _build_qdrant_filter(filters) if filters else None

        results = await asyncio.to_thread(
            self._client.search,
            collection_name=collection,
            query_vector=(self._settings.qdrant_dense_vector_name, vector),
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
            score_threshold=self._settings.score_threshold,
        )

        return [
            SearchResult(
                point_id=str(r.id),
                score=r.score,
                payload=r.payload or {},
                dense_score=r.score,
            )
            for r in results
        ]


# ---------------------------------------------------------------------------
# Sparse Retriever
# ---------------------------------------------------------------------------


class SparseRetriever:
    """Performs BM25-style sparse retrieval in Qdrant."""

    def __init__(
        self,
        qdrant_client,
        embedding_service: EmbeddingService,
        settings: Optional[Settings] = None,
    ) -> None:
        self._client = qdrant_client
        self._embedder = embedding_service
        self._settings = settings or get_settings()

    async def search(
        self,
        query: str,
        collection: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Generate sparse query vector and search Qdrant."""
        from qdrant_client.models import SparseVector

        sparse_vec = self._embedder.embed_query_sparse(query)
        if sparse_vec is None:
            logger.debug("sparse_search_skipped_no_sparse_embedder")
            return []

        qdrant_filter = _build_qdrant_filter(filters) if filters else None

        try:
            results = await asyncio.to_thread(
                self._client.search,
                collection_name=collection,
                query_vector=(
                    self._settings.qdrant_sparse_vector_name,
                    SparseVector(
                        indices=sparse_vec["indices"],
                        values=sparse_vec["values"],
                    ),
                ),
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning("sparse_search_error", error=str(exc))
            return []

        return [
            SearchResult(
                point_id=str(r.id),
                score=r.score,
                payload=r.payload or {},
                sparse_score=r.score,
            )
            for r in results
        ]


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def reciprocal_rank_fusion(
    dense_results: List[SearchResult],
    sparse_results: List[SearchResult],
    alpha: float = 0.7,
    k: int = 60,
) -> List[SearchResult]:
    """
    Merge dense and sparse results using Reciprocal Rank Fusion.

    RRF score = alpha * (1 / (k + dense_rank)) + (1-alpha) * (1 / (k + sparse_rank))

    Args:
        dense_results: Ranked dense search results (best first).
        sparse_results: Ranked sparse search results (best first).
        alpha: Weight for dense scores (1.0 = dense only, 0.0 = sparse only).
        k: RRF smoothing constant.

    Returns:
        Merged and re-ranked list of SearchResults.
    """
    scores: Dict[str, float] = {}
    payloads: Dict[str, Dict[str, Any]] = {}
    dense_scores: Dict[str, float] = {}
    sparse_scores_map: Dict[str, float] = {}

    for rank, result in enumerate(dense_results):
        rrf = alpha * (1.0 / (k + rank + 1))
        scores[result.point_id] = scores.get(result.point_id, 0.0) + rrf
        payloads[result.point_id] = result.payload
        if result.dense_score is not None:
            dense_scores[result.point_id] = result.dense_score

    for rank, result in enumerate(sparse_results):
        rrf = (1.0 - alpha) * (1.0 / (k + rank + 1))
        scores[result.point_id] = scores.get(result.point_id, 0.0) + rrf
        if result.point_id not in payloads:
            payloads[result.point_id] = result.payload
        if result.sparse_score is not None:
            sparse_scores_map[result.point_id] = result.sparse_score

    merged = [
        SearchResult(
            point_id=pid,
            score=score,
            payload=payloads[pid],
            dense_score=dense_scores.get(pid),
            sparse_score=sparse_scores_map.get(pid),
        )
        for pid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]

    return merged


# ---------------------------------------------------------------------------
# Qdrant Filter Builder
# ---------------------------------------------------------------------------


def _build_qdrant_filter(filters: Dict[str, Any]):
    """Convert a simple key-value filter dict to a Qdrant Filter object."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    conditions = []
    for key, value in filters.items():
        if value is not None:
            conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))

    return Filter(must=conditions) if conditions else None


# ---------------------------------------------------------------------------
# Hybrid Retriever (Primary Interface)
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    Unified hybrid retriever combining dense + sparse search via RRF.

    Usage::
        retriever = HybridRetriever(qdrant_client, embedding_service)
        chunks = await retriever.retrieve(query="...", collection="default")
    """

    def __init__(
        self,
        qdrant_client,
        embedding_service: EmbeddingService,
        settings: Optional[Settings] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._dense = DenseRetriever(qdrant_client, embedding_service, self._settings)
        self._sparse = SparseRetriever(qdrant_client, embedding_service, self._settings)

    async def retrieve(
        self,
        query: str,
        collection: Optional[str] = None,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        alpha: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """
        Perform hybrid retrieval and return ranked RetrievedChunk objects.

        Args:
            query: The search query string.
            collection: Qdrant collection name (defaults to config).
            top_k: Number of results (defaults to config TOP_K_RETRIEVAL).
            filters: Optional metadata filters (e.g. {'collection': 'legal'}).
            alpha: Dense/sparse balance (defaults to config HYBRID_ALPHA).
        """
        col = collection or self._settings.qdrant_collection
        k = top_k or self._settings.top_k_retrieval
        a = alpha if alpha is not None else self._settings.hybrid_alpha

        with Timer() as timer:
            # Run dense and sparse searches concurrently
            dense_task = asyncio.create_task(
                self._dense.search(query, col, k, filters)
            )
            sparse_task = asyncio.create_task(
                self._sparse.search(query, col, k, filters)
            )
            dense_results, sparse_results = await asyncio.gather(
                dense_task, sparse_task
            )

        logger.info(
            "hybrid_retrieval_complete",
            query_preview=query[:80],
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            latency_ms=round(timer.elapsed_ms, 2),
            collection=col,
        )

        # Fuse results
        merged = reciprocal_rank_fusion(dense_results, sparse_results, alpha=a)

        # Convert to RetrievedChunk schema
        chunks: List[RetrievedChunk] = []
        for result in merged[:k]:
            p = result.payload
            chunks.append(
                RetrievedChunk(
                    chunk_id=result.point_id,
                    document_id=p.get("document_id", ""),
                    document_title=p.get("document_title", "Untitled"),
                    content=p.get("content", ""),
                    score=result.score,
                    dense_score=result.dense_score,
                    sparse_score=result.sparse_score,
                    page_number=p.get("page_number"),
                    section=p.get("section"),
                    metadata={k: v for k, v in p.items() if k not in {"content", "document_id", "document_title"}},
                )
            )

        return chunks
