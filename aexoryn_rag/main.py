# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - FastAPI Application Entry Point.

Bootstraps all services, registers routers, and configures middleware.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.embedder import EmbeddingService
from aexoryn_rag.generator import GenerationService
from aexoryn_rag.graph import build_rag_graph
from aexoryn_rag.ingestor import DocumentIngestor
from aexoryn_rag.models.database import (
    create_all_tables,
    create_engine,
    create_session_factory,
    dispose_engine,
)
from aexoryn_rag.models.schemas import ErrorResponse
from aexoryn_rag.observability import get_logger, initialize_observability
from aexoryn_rag.query_transformer import QueryTransformer
from aexoryn_rag.reranker import RerankerService
from aexoryn_rag.retriever import CollectionManager, HybridRetriever
from aexoryn_rag.routers import admin, auth, ingest, query

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan Manager (startup + shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Async context manager for application startup and graceful shutdown.

    All heavy initialization is done here to keep it outside of request paths.
    """
    settings = get_settings()
    initialize_observability(settings)
    logger.info("aexoryn_rag_starting", version=settings.app_version, env=settings.environment)

    # ── PostgreSQL ──────────────────────────────────────────────────────────
    engine = create_engine(
        settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )
    session_factory = create_session_factory(engine)
    app.state.db_factory = session_factory

    if settings.environment in ("development", "staging"):
        await create_all_tables(engine)
        logger.info("database_tables_ensured")

    # ── Redis ───────────────────────────────────────────────────────────────
    redis_client = await aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=False,
        max_connections=settings.redis_pool_size,
    )
    app.state.redis = redis_client
    logger.info("redis_connected", url=settings.redis_url)

    # ── Qdrant ──────────────────────────────────────────────────────────────
    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )
    app.state.qdrant_client = qdrant_client
    logger.info("qdrant_connected", url=settings.qdrant_url)

    # Ensure default collection exists
    collection_mgr = CollectionManager(qdrant_client, settings)
    await asyncio.to_thread(
        collection_mgr.ensure_collection,
        settings.qdrant_collection,
        settings.embedding_dimensions,
    )

    # ── Embedding Service ───────────────────────────────────────────────────
    embedding_service = EmbeddingService.from_settings(settings, redis_client)
    app.state.embedding_service = embedding_service

    # ── RAG Components ──────────────────────────────────────────────────────
    retriever = HybridRetriever(qdrant_client, embedding_service, settings)
    reranker = RerankerService.from_settings(settings)
    generator = GenerationService.from_settings(settings)
    transformer = QueryTransformer(settings)

    app.state.retriever = retriever
    app.state.reranker = reranker
    app.state.generator = generator
    app.state.transformer = transformer

    # ── RAG Graph ───────────────────────────────────────────────────────────
    rag_graph = build_rag_graph(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        transformer=transformer,
        settings=settings,
    )
    app.state.rag_graph = rag_graph

    # ── Document Ingestor ───────────────────────────────────────────────────
    ingestor_instance = DocumentIngestor(
        embedding_service=embedding_service,
        qdrant_client=qdrant_client,
        settings=settings,
    )
    app.state.ingestor = ingestor_instance

    logger.info("aexoryn_rag_ready", environment=settings.environment)

    # ── Yield (application is running) ─────────────────────────────────────
    yield

    # ── Shutdown ─────────────────────────────────────────────────────────────
    logger.info("aexoryn_rag_shutting_down")
    await redis_client.aclose()
    await dispose_engine()
    logger.info("aexoryn_rag_shutdown_complete")


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    app = FastAPI(
        title=cfg.app_name,
        description=cfg.app_description,
        version=cfg.app_version,
        docs_url=cfg.docs_url if not cfg.is_production else None,
        redoc_url=cfg.redoc_url if not cfg.is_production else None,
        openapi_url="/openapi.json" if not cfg.is_production else None,
        lifespan=lifespan,
    )

    # ── Middleware ──────────────────────────────────────────────────────────

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=True,
        allow_methods=cfg.allowed_methods,
        allow_headers=cfg.allowed_headers,
    )

    # Gzip compression for large responses
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # Request ID & timing middleware
    @app.middleware("http")
    async def request_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.perf_counter()

        request.state.request_id = request_id

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-MS"] = str(round(elapsed_ms, 2))

        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=round(elapsed_ms, 2),
            request_id=request_id,
        )
        return response

    # Rate limiting middleware
    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        redis_client = getattr(request.app.state, "redis", None)
        settings_instance = get_settings()

        if redis_client and request.url.path.startswith(cfg.api_v1_prefix):
            from aexoryn_rag.security import RateLimiter

            limiter = RateLimiter(redis_client)
            client_ip = request.client.host if request.client else "unknown"

            allowed, count = await limiter.is_allowed(
                key=f"ip:{client_ip}",
                limit=settings_instance.rate_limit_per_minute,
                window_seconds=60,
            )
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content=ErrorResponse(
                        error="Rate limit exceeded",
                        detail=f"Maximum {settings_instance.rate_limit_per_minute} requests per minute.",
                    ).model_dump(),
                    headers={"Retry-After": "60"},
                )

        return await call_next(request)

    # ── Exception Handlers ──────────────────────────────────────────────────

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error="Validation error",
                detail=exc.errors(),
                request_id=getattr(request.state, "request_id", None),
            ).model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        logger.error(
            "unhandled_exception",
            path=request.url.path,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="Internal server error",
                detail="An unexpected error occurred. Please try again later.",
                request_id=getattr(request.state, "request_id", None),
            ).model_dump(mode="json"),
        )

    # ── Routers ─────────────────────────────────────────────────────────────
    prefix = cfg.api_v1_prefix

    app.include_router(auth.router, prefix=prefix)
    app.include_router(ingest.router, prefix=prefix)
    app.include_router(query.router, prefix=prefix)
    app.include_router(admin.router, prefix=prefix)

    # Root health probe (unauthenticated — for Docker/k8s)
    @app.get("/health", tags=["System"], include_in_schema=False)
    async def root_health():
        return {"status": "ok", "service": "aexoryn-rag", "version": cfg.app_version}

    @app.get("/", tags=["System"], include_in_schema=False)
    async def root():
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "docs": cfg.docs_url,
        }

    return app


# ---------------------------------------------------------------------------
# Application Instance
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "aexoryn_rag.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.environment == "development",
        workers=1 if settings.environment == "development" else 4,
        log_level=settings.log_level.lower(),
        access_log=not settings.is_production,
    )
