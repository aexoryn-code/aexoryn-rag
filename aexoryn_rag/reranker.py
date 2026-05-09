# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Cross-Encoder Reranker.

Implements BGE-Reranker-v2-m3 (local) with Cohere Rerank API fallback.
The reranker re-scores candidate chunks against the query using a
cross-encoder (full attention over [query, passage] pairs).
"""

from __future__ import annotations

import asyncio
from typing import List, Optional

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.models.schemas import RetrievedChunk
from aexoryn_rag.observability import Timer, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Local BGE Reranker
# ---------------------------------------------------------------------------


class BGEReranker:
    """
    Cross-encoder reranker using BAAI/bge-reranker-v2-m3.

    The model takes (query, passage) pairs and outputs a relevance score.
    Runs in a thread pool to avoid blocking the async event loop.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = None

    def _load_model(self):
        """Lazy-load the cross-encoder model on first use."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("loading_reranker_model", model=self._model_name, device=self._device)
            self._model = CrossEncoder(
                self._model_name,
                device=self._device,
                max_length=512,
            )
        return self._model

    def _score_pairs(self, query: str, passages: List[str]) -> List[float]:
        """Score all (query, passage) pairs synchronously."""
        model = self._load_model()
        pairs = [[query, p] for p in passages]
        scores: List[float] = []

        for i in range(0, len(pairs), self._batch_size):
            batch = pairs[i : i + self._batch_size]
            batch_scores = model.predict(batch, show_progress_bar=False)
            scores.extend(batch_scores.tolist())

        return scores

    async def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        """
        Rerank chunks asynchronously using the cross-encoder.

        Returns chunks sorted by rerank score (highest first).
        """
        if not chunks:
            return chunks

        passages = [c.content for c in chunks]

        with Timer() as timer:
            scores = await asyncio.to_thread(self._score_pairs, query, passages)

        # Attach rerank scores and sort
        scored = list(zip(chunks, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        result = []
        for chunk, score in scored:
            # Create a new chunk with the rerank score attached
            reranked = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                content=chunk.content,
                score=chunk.score,
                dense_score=chunk.dense_score,
                sparse_score=chunk.sparse_score,
                rerank_score=float(score),
                page_number=chunk.page_number,
                section=chunk.section,
                metadata=chunk.metadata,
            )
            result.append(reranked)

        logger.info(
            "reranking_complete",
            input_count=len(chunks),
            latency_ms=round(timer.elapsed_ms, 2),
            top_score=round(result[0].rerank_score, 4) if result else 0.0,
        )

        return result


# ---------------------------------------------------------------------------
# Cohere Reranker (Cloud Fallback)
# ---------------------------------------------------------------------------


class CohereReranker:
    """
    Cohere Rerank API (v3) — cloud-based cross-encoder alternative.

    Useful when running without GPU or for very high accuracy requirements.
    """

    def __init__(self, api_key: str, model: str = "rerank-v3.5") -> None:
        import cohere

        self._client = cohere.AsyncClientV2(api_key=api_key)
        self._model = model

    async def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        """Rerank using the Cohere Rerank API."""
        if not chunks:
            return chunks

        with Timer() as timer:
            response = await self._client.rerank(
                model=self._model,
                query=query,
                documents=[c.content for c in chunks],
                top_n=len(chunks),
                return_documents=False,
            )

        # Map Cohere results back to chunks
        reranked = []
        for item in response.results:
            original = chunks[item.index]
            reranked_chunk = RetrievedChunk(
                chunk_id=original.chunk_id,
                document_id=original.document_id,
                document_title=original.document_title,
                content=original.content,
                score=original.score,
                dense_score=original.dense_score,
                sparse_score=original.sparse_score,
                rerank_score=item.relevance_score,
                page_number=original.page_number,
                section=original.section,
                metadata=original.metadata,
            )
            reranked.append(reranked_chunk)

        # Sort by rerank score
        reranked.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)

        logger.info(
            "cohere_reranking_complete",
            input_count=len(chunks),
            latency_ms=round(timer.elapsed_ms, 2),
        )

        return reranked


# ---------------------------------------------------------------------------
# Reranker Factory
# ---------------------------------------------------------------------------


class RerankerService:
    """
    Unified reranker that delegates to BGE (local) or Cohere based on config.

    After reranking, applies top-K slicing and optional score normalization.
    """

    def __init__(
        self,
        reranker,
        top_k: int = 5,
    ) -> None:
        self._reranker = reranker
        self._top_k = top_k

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None) -> "RerankerService":
        cfg = settings or get_settings()

        if cfg.reranker_provider == "cohere" and cfg.cohere_api_key:
            reranker = CohereReranker(api_key=cfg.cohere_api_key)
            logger.info("reranker_initialized", provider="cohere")
        else:
            reranker = BGEReranker(
                model_name=cfg.reranker_model,
                device=cfg.reranker_device,
            )
            logger.info(
                "reranker_initialized",
                provider="local",
                model=cfg.reranker_model,
                device=cfg.reranker_device,
            )

        return cls(reranker=reranker, top_k=cfg.top_k_rerank)

    async def rerank_and_slice(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Rerank all candidates and return the top-K most relevant chunks.

        Args:
            query: The original (or transformed) query string.
            chunks: Candidate chunks from the hybrid retriever.
            top_k: Override for number of chunks to return.

        Returns:
            Top-K reranked chunks, sorted by rerank score descending.
        """
        k = top_k or self._top_k

        if not chunks:
            return []

        reranked = await self._reranker.rerank(query, chunks)
        return reranked[:k]

    @staticmethod
    def normalize_scores(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """
        Min-max normalize rerank scores to [0, 1].

        Useful for thresholding or display purposes.
        """
        scores = [c.rerank_score or 0.0 for c in chunks]
        if not scores:
            return chunks

        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return chunks

        for chunk in chunks:
            raw = chunk.rerank_score or 0.0
            chunk.rerank_score = (raw - min_s) / (max_s - min_s)

        return chunks
