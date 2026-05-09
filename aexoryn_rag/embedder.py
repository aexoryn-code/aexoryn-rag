# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Embedding Service.

Supports:
  - OpenAI text-embedding-3-large (3072-dim)
  - Cohere embed-v3 multilingual
  - Local sentence-transformers (fallback)
  - Redis caching to avoid redundant API calls
  - Sparse (BM25/SPLADE) vectors via FastEmbed
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import List, Optional, Tuple

import numpy as np

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.observability import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Redis Embedding Cache
# ---------------------------------------------------------------------------


class EmbeddingCache:
    """
    Redis-backed LRU cache for embedding vectors.

    Cache key: SHA-256(model_name + text).
    Values are stored as JSON-serialized float lists with TTL.
    """

    def __init__(self, redis_client, ttl: int = 3600) -> None:
        self._redis = redis_client
        self._ttl = ttl

    def _make_key(self, model: str, text: str) -> str:
        digest = hashlib.sha256(f"{model}:{text}".encode()).hexdigest()
        return f"emb:{digest}"

    async def get(self, model: str, text: str) -> Optional[List[float]]:
        """Return cached embedding or None."""
        try:
            raw = await self._redis.get(self._make_key(model, text))
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.debug("embedding_cache_get_error", error=str(exc))
        return None

    async def set(self, model: str, text: str, vector: List[float]) -> None:
        """Store embedding vector in cache."""
        try:
            await self._redis.setex(
                self._make_key(model, text),
                self._ttl,
                json.dumps(vector),
            )
        except Exception as exc:
            logger.debug("embedding_cache_set_error", error=str(exc))

    async def get_batch(
        self, model: str, texts: List[str]
    ) -> Tuple[List[Optional[List[float]]], List[int]]:
        """
        Batch cache lookup.

        Returns (results, miss_indices) where results[i] is None for cache misses.
        """
        results: List[Optional[List[float]]] = [None] * len(texts)
        miss_indices: List[int] = []
        for i, text in enumerate(texts):
            cached = await self.get(model, text)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)
        return results, miss_indices


# ---------------------------------------------------------------------------
# OpenAI Embedder
# ---------------------------------------------------------------------------


class OpenAIEmbedder:
    """Async OpenAI embedding client with batching and retry."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-large",
        dimensions: int = 3072,
        batch_size: int = 100,
    ) -> None:
        import openai

        self._client = openai.AsyncOpenAI(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, batching API calls."""
        all_vectors: List[List[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            cleaned = [t.replace("\n", " ").strip() for t in batch]
            response = await self._client.embeddings.create(
                input=cleaned,
                model=self._model,
                dimensions=self._dimensions,
            )
            vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_vectors.extend(vectors)
        return all_vectors

    async def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        vectors = await self.embed_texts([text])
        return vectors[0]

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions


# ---------------------------------------------------------------------------
# Cohere Embedder
# ---------------------------------------------------------------------------


class CohereEmbedder:
    """Async Cohere embedding client for multilingual use."""

    def __init__(
        self,
        api_key: str,
        model: str = "embed-multilingual-v3.0",
        batch_size: int = 96,
    ) -> None:
        import cohere

        self._client = cohere.AsyncClientV2(api_key=api_key)
        self._model = model
        self._batch_size = batch_size

    async def embed_texts(
        self, texts: List[str], input_type: str = "search_document"
    ) -> List[List[float]]:
        """Embed documents (use input_type='search_query' for queries)."""
        all_vectors: List[List[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = await self._client.embed(
                texts=batch,
                model=self._model,
                input_type=input_type,
                embedding_types=["float"],
            )
            all_vectors.extend(response.embeddings.float_)
        return all_vectors

    async def embed_query(self, text: str) -> List[float]:
        vectors = await self.embed_texts([text], input_type="search_query")
        return vectors[0]

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return 1024  # embed-multilingual-v3.0 produces 1024-dim


# ---------------------------------------------------------------------------
# Local Sentence-Transformers Embedder
# ---------------------------------------------------------------------------


class LocalEmbedder:
    """Local embedding using sentence-transformers (CPU/GPU)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self._model_name = model_name
        self._batch_size = batch_size

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed texts asynchronously (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        vectors = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist(),
        )
        return vectors

    async def embed_query(self, text: str) -> List[float]:
        vectors = await self.embed_texts([text])
        return vectors[0]

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._model.get_sentence_embedding_dimension()


# ---------------------------------------------------------------------------
# Sparse (BM25) Embedder via FastEmbed
# ---------------------------------------------------------------------------


class SparseEmbedder:
    """
    Sparse vector embedder using FastEmbed's BM25 implementation.

    Produces sparse vectors compatible with Qdrant's SparseVector format.
    """

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        try:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=model_name)
            self._available = True
            logger.info("sparse_embedder_ready", model=model_name)
        except Exception as exc:
            logger.warning("sparse_embedder_unavailable", error=str(exc))
            self._model = None
            self._available = False

    def embed_texts_sparse(
        self, texts: List[str]
    ) -> List[Optional[dict]]:
        """
        Embed texts as sparse vectors.

        Returns list of {'indices': [...], 'values': [...]} dicts,
        or None for each text if sparse embedder is unavailable.
        """
        if not self._available:
            return [None] * len(texts)
        results = list(self._model.embed(texts))
        return [
            {"indices": r.indices.tolist(), "values": r.values.tolist()}
            for r in results
        ]

    def embed_query_sparse(self, text: str) -> Optional[dict]:
        results = self.embed_texts_sparse([text])
        return results[0] if results else None


# ---------------------------------------------------------------------------
# Unified Embedding Service
# ---------------------------------------------------------------------------


class EmbeddingService:
    """
    Unified embedding service that wraps dense + sparse embedders
    with Redis caching support.

    Factory method: ``EmbeddingService.from_settings(settings, redis_client)``.
    """

    def __init__(
        self,
        dense_embedder,
        sparse_embedder: SparseEmbedder,
        cache: Optional[EmbeddingCache] = None,
    ) -> None:
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._cache = cache

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        redis_client=None,
    ) -> "EmbeddingService":
        """Construct the embedding service from application settings."""
        cfg = settings or get_settings()
        cache = EmbeddingCache(redis_client, ttl=cfg.redis_ttl_seconds) if redis_client else None

        if cfg.embedding_provider == "cohere" and cfg.cohere_api_key:
            dense = CohereEmbedder(
                api_key=cfg.cohere_api_key,
                model=cfg.embedding_model,
            )
        elif cfg.embedding_provider == "openai" and cfg.openai_api_key:
            dense = OpenAIEmbedder(
                api_key=cfg.openai_api_key,
                model=cfg.embedding_model,
                dimensions=cfg.embedding_dimensions,
                batch_size=cfg.embedding_batch_size,
            )
        else:
            logger.warning("no_cloud_api_key_falling_back_to_local_embedder")
            dense = LocalEmbedder()

        sparse = SparseEmbedder()
        logger.info(
            "embedding_service_initialized",
            provider=cfg.embedding_provider,
            model=cfg.embedding_model,
            dimensions=cfg.embedding_dimensions,
        )
        return cls(dense_embedder=dense, sparse_embedder=sparse, cache=cache)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of texts (documents) with cache lookup.

        Returns dense vectors.
        """
        if self._cache is None:
            return await self._dense.embed_texts(texts)

        results, miss_indices = await self._cache.get_batch(
            self._dense.model_name, texts
        )

        if not miss_indices:
            return results  # type: ignore[return-value]

        miss_texts = [texts[i] for i in miss_indices]
        miss_vectors = await self._dense.embed_texts(miss_texts)

        for i, idx in enumerate(miss_indices):
            results[idx] = miss_vectors[i]
            await self._cache.set(self._dense.model_name, texts[idx], miss_vectors[i])

        return results  # type: ignore[return-value]

    async def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query string.

        Tries cache first; falls back to API call.
        """
        if self._cache:
            cached = await self._cache.get(self._dense.model_name, text)
            if cached:
                return cached

        if hasattr(self._dense, "embed_query"):
            vector = await self._dense.embed_query(text)
        else:
            vectors = await self._dense.embed_texts([text])
            vector = vectors[0]

        if self._cache:
            await self._cache.set(self._dense.model_name, text, vector)

        return vector

    def embed_texts_sparse(self, texts: List[str]) -> List[Optional[dict]]:
        """Generate sparse vectors for a list of texts."""
        return self._sparse.embed_texts_sparse(texts)

    def embed_query_sparse(self, text: str) -> Optional[dict]:
        """Generate a sparse vector for a query."""
        return self._sparse.embed_query_sparse(text)

    @property
    def dimensions(self) -> int:
        return self._dense.dimensions

    @property
    def model_name(self) -> str:
        return self._dense.model_name
