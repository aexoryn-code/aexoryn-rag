# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Query Router.

Endpoints:
  POST /query/             — Standard RAG query (JSON response)
  POST /query/stream       — Streaming RAG query (SSE)
  POST /query/feedback     — Submit feedback on a query response
  GET  /query/history      — Get query history for current user
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.graph import RAGState, create_initial_state
from aexoryn_rag.models.database import QueryLog, User, get_db
from aexoryn_rag.models.schemas import (
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    SuccessResponse,
)
from aexoryn_rag.observability import Timer, get_logger
from aexoryn_rag.security import get_current_user

logger = get_logger(__name__)
router = APIRouter(prefix="/query", tags=["Query"])


# ---------------------------------------------------------------------------
# Dependency: get compiled RAG graph from app state
# ---------------------------------------------------------------------------


def get_rag_graph(request: Request):
    graph = getattr(request.app.state, "rag_graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not initialized.",
        )
    return graph


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _persist_query_log(
    db: AsyncSession,
    state: RAGState,
    user_id: str,
) -> None:
    """Write a QueryLog entry to Postgres after pipeline completion."""
    log = QueryLog(
        id=uuid.UUID(state["query_id"]),
        user_id=uuid.UUID(user_id),
        session_id=state.get("session_id"),
        collection=state["collection"],
        raw_query=state["raw_query"],
        transformed_query=state.get("transformed_query"),
        transform_strategy=state.get("transform_strategy"),
        answer=state.get("answer"),
        sources_json=[s.model_dump() for s in state.get("sources", [])],
        context_sufficient=state.get("context_sufficient", True),
        guardrail_triggered=state.get("injection_blocked", False),
        pii_detected=state.get("pii_detected", False),
        injection_blocked=state.get("injection_blocked", False),
        latency_ms=state.get("total_latency_ms"),
        retrieval_latency_ms=state.get("retrieval_latency_ms"),
        rerank_latency_ms=state.get("rerank_latency_ms"),
        generation_latency_ms=state.get("generation_latency_ms"),
        prompt_tokens=state.get("token_usage", {}).get("prompt_tokens"),
        completion_tokens=state.get("token_usage", {}).get("completion_tokens"),
    )
    db.add(log)
    await db.flush()


# ---------------------------------------------------------------------------
# Standard Query
# ---------------------------------------------------------------------------


@router.post(
    "/",
    response_model=QueryResponse,
    summary="Submit a RAG query",
)
async def query(
    payload: QueryRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    """
    Submit a query to the RAG pipeline.

    The pipeline:
      1. Checks for prompt injection (Guardrail Layer)
      2. Redacts PII from the query
      3. Transforms the query (HyDE / rewrite)
      4. Performs hybrid retrieval (dense + sparse)
      5. Reranks results (BGE cross-encoder)
      6. Generates a grounded, cited answer
    """
    rag_graph = get_rag_graph(request)

    initial_state = create_initial_state(
        raw_query=payload.query,
        user_id=str(current_user.id),
        collection=payload.collection,
        session_id=payload.conversation_id,
        transform_strategy=payload.transform_strategy.value,
        top_k=payload.top_k,
        filters=payload.filters,
        include_sources=payload.include_sources,
    )

    with Timer() as timer:
        final_state: RAGState = await rag_graph.ainvoke(initial_state)

    # Persist audit log
    try:
        await _persist_query_log(db, final_state, str(current_user.id))
    except Exception as exc:
        logger.warning("query_log_persist_failed", error=str(exc))

    return QueryResponse(
        query_id=final_state["query_id"],
        query=payload.query,
        answer=final_state.get("answer", ""),
        sources=final_state.get("sources", []) if payload.include_sources else [],
        retrieved_chunks=None,
        conversation_id=payload.conversation_id,
        transform_strategy_used=final_state.get("transform_strategy", "none"),
        context_sufficient=final_state.get("context_sufficient", False),
        pii_detected=final_state.get("pii_detected", False),
        guardrail_triggered=final_state.get("injection_blocked", False),
        latency_ms=final_state.get("total_latency_ms", timer.elapsed_ms),
        token_usage=final_state.get("token_usage", {}),
        created_at=datetime.now(tz=timezone.utc),
    )


# ---------------------------------------------------------------------------
# Streaming Query
# ---------------------------------------------------------------------------


@router.post(
    "/stream",
    summary="Submit a streaming RAG query (SSE)",
    response_class=StreamingResponse,
)
async def query_stream(
    payload: QueryRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """
    Stream the RAG answer token-by-token using Server-Sent Events.

    The client receives a stream of JSON chunks:
      - delta chunks during generation
      - a final chunk with `is_final=true` containing sources

    Event format::
        data: {"query_id": "...", "delta": "word ", "is_final": false}
        data: {"query_id": "...", "delta": "", "is_final": true, "sources": [...]}
    """
    rag_graph = get_rag_graph(request)

    initial_state = create_initial_state(
        raw_query=payload.query,
        user_id=str(current_user.id),
        collection=payload.collection,
        session_id=payload.conversation_id,
        transform_strategy=payload.transform_strategy.value,
        top_k=payload.top_k,
        filters=payload.filters,
        include_sources=payload.include_sources,
    )

    # Run the full RAG pipeline once (single LLM call).
    # The completed answer is then streamed word-by-word via SSE.
    # For true token-level streaming, the generate node would need to be
    # invoked outside the graph with a streaming LLM client.
    final_state: RAGState = await rag_graph.ainvoke(initial_state)
    query_id = final_state["query_id"]

    async def _event_stream() -> AsyncIterator[str]:
        answer: str = final_state.get("answer", "")
        sources = final_state.get("sources", [])
        pii_detected = final_state.get("pii_detected", False)
        guardrail_triggered = final_state.get("injection_blocked", False)

        # If guardrail blocked the query, emit the blocked message as a single chunk
        if guardrail_triggered or not answer:
            blocked_data = json.dumps({
                "query_id": query_id,
                "delta": answer or "",
                "is_final": True,
                "sources": [],
                "pii_detected": pii_detected,
                "guardrail_triggered": guardrail_triggered,
            })
            yield f"data: {blocked_data}\n\n"
            return

        # Stream the answer word by word
        words = answer.split(" ")
        try:
            for i, word in enumerate(words):
                delta = word if i == 0 else f" {word}"
                chunk_data = json.dumps({
                    "query_id": query_id,
                    "delta": delta,
                    "is_final": False,
                })
                yield f"data: {chunk_data}\n\n"
                # Yield control to event loop between words
                await asyncio.sleep(0)
        except Exception as exc:
            error_data = json.dumps({
                "query_id": query_id,
                "delta": "",
                "is_final": True,
                "error": str(exc),
            })
            yield f"data: {error_data}\n\n"
            return

        # Final chunk with sources and metadata
        final_data = json.dumps({
            "query_id": query_id,
            "delta": "",
            "is_final": True,
            "sources": [s.model_dump() for s in sources] if payload.include_sources else [],
            "pii_detected": pii_detected,
            "guardrail_triggered": guardrail_triggered,
        })
        yield f"data: {final_data}\n\n"

    # Persist audit log in background
    try:
        await _persist_query_log(db, final_state, str(current_user.id))
    except Exception as exc:
        logger.warning("stream_query_log_persist_failed", error=str(exc))

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


@router.post(
    "/feedback",
    response_model=SuccessResponse,
    summary="Submit feedback on a query response",
)
async def submit_feedback(
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SuccessResponse:
    """Rate a previous query response (1–5 stars) with optional comment."""
    try:
        query_uuid = uuid.UUID(payload.query_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid query_id format.",
        )

    result = await db.execute(
        select(QueryLog).where(
            QueryLog.id == query_uuid,
            QueryLog.user_id == current_user.id,
        )
    )
    log = result.scalar_one_or_none()
    if not log:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Query log not found.",
        )

    log.rating = payload.rating
    log.feedback = payload.comment
    await db.flush()

    logger.info(
        "feedback_submitted",
        query_id=payload.query_id,
        rating=payload.rating,
        user_id=str(current_user.id),
    )
    return SuccessResponse(message="Feedback submitted. Thank you!")


# ---------------------------------------------------------------------------
# Query History
# ---------------------------------------------------------------------------


@router.get(
    "/history",
    summary="Get query history for current user",
)
async def query_history(
    page: int = 1,
    page_size: int = 20,
    collection: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Return paginated query history for the authenticated user."""
    q = select(QueryLog).where(QueryLog.user_id == current_user.id)
    if collection:
        q = q.where(QueryLog.collection == collection)

    from sqlalchemy import func
    total = (await db.execute(select(func.count()).select_from(q.subquery()))).scalar() or 0

    offset = (page - 1) * page_size
    q = q.order_by(QueryLog.created_at.desc()).offset(offset).limit(page_size)
    logs = (await db.execute(q)).scalars().all()

    return {
        "items": [
            {
                "query_id": str(log.id),
                "query": log.raw_query,
                "answer": log.answer,
                "collection": log.collection,
                "context_sufficient": log.context_sufficient,
                "guardrail_triggered": log.guardrail_triggered,
                "latency_ms": log.latency_ms,
                "rating": log.rating,
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in logs
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }
