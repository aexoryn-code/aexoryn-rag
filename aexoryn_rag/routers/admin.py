# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Admin Router.

Endpoints (Admin only):
  GET    /admin/health           — Full system health check
  GET    /admin/stats            — Aggregated system statistics
  GET    /admin/collections      — List all Qdrant collections
  POST   /admin/collections      — Create a new collection
  DELETE /admin/collections/{n}  — Delete a collection
  GET    /admin/users            — List all users
  PUT    /admin/users/{id}/role  — Change user role
  DELETE /admin/users/{id}       — Deactivate a user
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.models.database import Document, QueryLog, User, get_db
from aexoryn_rag.models.schemas import (
    CollectionStats,
    HealthResponse,
    SuccessResponse,
    SystemStats,
    UserResponse,
    UserRole,
)
from aexoryn_rag.observability import get_logger
from aexoryn_rag.security import require_admin

logger = get_logger(__name__)
router = APIRouter(prefix="/admin", tags=["Administration"])

# Record server start time for uptime calculation
_START_TIME = time.time()


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Full system health check",
)
async def health_check(
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _: User = Depends(require_admin),
) -> HealthResponse:
    """
    Comprehensive health check for all system dependencies.
    Returns status for: API, PostgreSQL, Redis, Qdrant.
    """
    services: dict = {}

    # PostgreSQL
    try:
        await db.execute(select(func.now()))
        services["postgres"] = {"status": "healthy", "latency_ms": 0}
    except Exception as exc:
        services["postgres"] = {"status": "unhealthy", "error": str(exc)}

    # Redis
    redis_client = getattr(request.app.state, "redis", None)
    if redis_client:
        try:
            start = time.perf_counter()
            await redis_client.ping()
            latency = (time.perf_counter() - start) * 1000
            services["redis"] = {"status": "healthy", "latency_ms": round(latency, 2)}
        except Exception as exc:
            services["redis"] = {"status": "unhealthy", "error": str(exc)}
    else:
        services["redis"] = {"status": "not_configured"}

    # Qdrant
    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    if qdrant_client:
        try:
            import asyncio
            start = time.perf_counter()
            collections = await asyncio.to_thread(qdrant_client.get_collections)
            latency = (time.perf_counter() - start) * 1000
            services["qdrant"] = {
                "status": "healthy",
                "latency_ms": round(latency, 2),
                "collections": len(collections.collections),
            }
        except Exception as exc:
            services["qdrant"] = {"status": "unhealthy", "error": str(exc)}
    else:
        services["qdrant"] = {"status": "not_configured"}

    overall_status = (
        "healthy"
        if all(s.get("status") == "healthy" for s in services.values() if "status" in s)
        else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        environment=settings.environment,
        services=services,
        timestamp=datetime.now(tz=timezone.utc),
    )


# ---------------------------------------------------------------------------
# System Statistics
# ---------------------------------------------------------------------------


@router.get(
    "/stats",
    response_model=SystemStats,
    summary="Aggregated system statistics",
)
async def system_stats(
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _: User = Depends(require_admin),
) -> SystemStats:
    """Return counts, latency averages, and top queries."""
    import asyncio

    # Counts
    total_users = (await db.execute(select(func.count(User.id)))).scalar() or 0
    total_docs = (await db.execute(select(func.count(Document.id)))).scalar() or 0
    total_queries = (await db.execute(select(func.count(QueryLog.id)))).scalar() or 0

    # Chunk count from documents
    total_chunks_result = await db.execute(select(func.sum(Document.chunk_count)))
    total_chunks = int(total_chunks_result.scalar() or 0)

    # Avg latency
    avg_latency_result = await db.execute(select(func.avg(QueryLog.latency_ms)))
    avg_latency = round(float(avg_latency_result.scalar() or 0.0), 2)

    # Qdrant collection stats
    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    collections: List[CollectionStats] = []
    if qdrant_client:
        try:
            col_list = await asyncio.to_thread(qdrant_client.get_collections)
            for col in col_list.collections:
                info = await asyncio.to_thread(qdrant_client.get_collection, col.name)
                collections.append(
                    CollectionStats(
                        collection_name=col.name,
                        document_count=0,
                        chunk_count=info.points_count or 0,
                        vector_count=info.vectors_count or 0,
                        disk_size_bytes=0,
                        created_at=None,
                    )
                )
        except Exception as exc:
            logger.warning("stats_qdrant_error", error=str(exc))

    # Top 10 queries by frequency
    top_q = await db.execute(
        select(QueryLog.raw_query, func.count(QueryLog.id).label("count"))
        .group_by(QueryLog.raw_query)
        .order_by(func.count(QueryLog.id).desc())
        .limit(10)
    )
    top_queries = [{"query": row[0], "count": row[1]} for row in top_q.fetchall()]

    return SystemStats(
        total_users=total_users,
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_queries=total_queries,
        avg_latency_ms=avg_latency,
        avg_relevance_score=0.0,
        collections=collections,
        top_queries=top_queries,
        uptime_seconds=time.time() - _START_TIME,
    )


# ---------------------------------------------------------------------------
# Collection Management
# ---------------------------------------------------------------------------


@router.get(
    "/collections",
    summary="List all Qdrant collections",
)
async def list_collections(
    request: Request,
    _: User = Depends(require_admin),
) -> dict:
    import asyncio

    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Qdrant not available.")

    cols = await asyncio.to_thread(qdrant_client.get_collections)
    return {"collections": [c.name for c in cols.collections]}


@router.post(
    "/collections",
    response_model=SuccessResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new Qdrant collection",
)
async def create_collection(
    request: Request,
    collection_name: str,
    _: User = Depends(require_admin),
    settings: Settings = Depends(get_settings),
) -> SuccessResponse:
    from aexoryn_rag.retriever import CollectionManager

    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Qdrant not available.")

    manager = CollectionManager(qdrant_client, settings)
    manager.ensure_collection(
        collection_name=collection_name,
        dimensions=settings.embedding_dimensions,
    )
    return SuccessResponse(message=f"Collection '{collection_name}' created.")


@router.delete(
    "/collections/{collection_name}",
    response_model=SuccessResponse,
    summary="Delete a Qdrant collection",
)
async def delete_collection(
    collection_name: str,
    request: Request,
    _: User = Depends(require_admin),
    settings: Settings = Depends(get_settings),
) -> SuccessResponse:
    from aexoryn_rag.retriever import CollectionManager

    qdrant_client = getattr(request.app.state, "qdrant_client", None)
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Qdrant not available.")

    manager = CollectionManager(qdrant_client, settings)
    if not manager.delete_collection(collection_name):
        raise HTTPException(status_code=404, detail="Collection not found.")
    return SuccessResponse(message=f"Collection '{collection_name}' deleted.")


# ---------------------------------------------------------------------------
# User Management
# ---------------------------------------------------------------------------


@router.get(
    "/users",
    response_model=List[UserResponse],
    summary="List all users",
)
async def list_users(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
) -> List[UserResponse]:
    result = await db.execute(select(User).order_by(User.created_at.desc()))
    users = result.scalars().all()
    return [UserResponse.model_validate(u) for u in users]


@router.put(
    "/users/{user_id}/role",
    response_model=UserResponse,
    summary="Change a user's role",
)
async def change_user_role(
    user_id: uuid.UUID,
    role: UserRole,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_admin),
) -> UserResponse:
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    user.role = role.value
    await db.flush()
    logger.info("user_role_changed", user_id=str(user_id), new_role=role.value)
    return UserResponse.model_validate(user)


@router.delete(
    "/users/{user_id}",
    response_model=SuccessResponse,
    summary="Deactivate a user account",
)
async def deactivate_user(
    user_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_admin: User = Depends(require_admin),
) -> SuccessResponse:
    if str(user_id) == str(current_admin.id):
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    user.is_active = False
    await db.flush()
    logger.info("user_deactivated", user_id=str(user_id), by_admin=str(current_admin.id))
    return SuccessResponse(message=f"User '{user.username}' deactivated.")
