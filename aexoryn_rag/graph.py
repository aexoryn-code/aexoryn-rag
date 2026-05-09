# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - LangGraph Stateful Pipeline.

Defines the full RAG workflow as a directed graph using LangGraph.

Node execution order:
  START
    └─► security_check
          ├─► [BLOCKED] → blocked_response (END)
          └─► [PASS]    → pii_redact
                              └─► transform_query
                                      └─► retrieve
                                              └─► rerank
                                                      └─► check_context
                                                              ├─► [INSUFFICIENT] → fallback_response (END)
                                                              └─► [SUFFICIENT]   → generate
                                                                                        └─► post_process (END)
"""

from __future__ import annotations

import operator
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.generator import GenerationService
from aexoryn_rag.models.schemas import RetrievedChunk, SourceReference
from aexoryn_rag.observability import get_logger, record_query
from aexoryn_rag.pii_redactor import redact_pii
from aexoryn_rag.query_transformer import QueryTransformer
from aexoryn_rag.reranker import RerankerService
from aexoryn_rag.retriever import HybridRetriever
from aexoryn_rag.security import run_all_guardrails

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pipeline State
# ---------------------------------------------------------------------------


class RAGState(TypedDict):
    """
    Full mutable state passed through the LangGraph pipeline.

    All nodes read from and write to this shared state dict.
    """

    # Input fields (set before graph invocation)
    query_id: str
    raw_query: str
    user_id: str
    session_id: Optional[str]
    collection: str
    transform_strategy: str
    top_k: Optional[int]
    filters: Optional[Dict[str, Any]]
    include_sources: bool
    start_time: float

    # Security layer outputs
    security_passed: bool
    injection_blocked: bool
    security_reason: Optional[str]

    # PII layer outputs
    pii_detected: bool
    pii_redacted_query: str
    detected_pii_entities: List[str]

    # Query transformation outputs
    transformed_query: str
    query_variants: List[str]

    # Retrieval outputs
    retrieved_chunks: List[RetrievedChunk]
    retrieval_latency_ms: float

    # Reranking outputs
    reranked_chunks: List[RetrievedChunk]
    rerank_latency_ms: float

    # Context assessment
    context_sufficient: bool

    # Generation outputs
    answer: str
    sources: List[SourceReference]
    token_usage: Dict[str, int]
    generation_latency_ms: float

    # Final metadata
    total_latency_ms: float
    pipeline_trace: Annotated[List[str], operator.add]
    error: Optional[str]


# ---------------------------------------------------------------------------
# Node: Security Check
# ---------------------------------------------------------------------------


async def node_security_check(state: RAGState) -> Dict[str, Any]:
    """
    Guard node: detect prompt injection and validate query length.

    Terminates the pipeline early if any guardrail fires.
    """
    logger.debug("node_security_check", query_id=state["query_id"])

    result = run_all_guardrails(state["raw_query"])

    if not result.passed:
        logger.warning(
            "guardrail_blocked_query",
            query_id=state["query_id"],
            severity=result.severity,
            reason=result.reason,
        )
        return {
            "security_passed": False,
            "injection_blocked": True,
            "security_reason": result.reason,
            "pipeline_trace": [f"security_check:BLOCKED:{result.severity}"],
        }

    return {
        "security_passed": True,
        "injection_blocked": False,
        "security_reason": None,
        "pipeline_trace": ["security_check:PASS"],
    }


# ---------------------------------------------------------------------------
# Node: PII Redaction
# ---------------------------------------------------------------------------


async def node_pii_redact(state: RAGState, settings: Settings) -> Dict[str, Any]:
    """
    Redact PII from the query before it is sent to any external LLM API.
    """
    logger.debug("node_pii_redact", query_id=state["query_id"])

    if not settings.pii_redaction_enabled:
        return {
            "pii_detected": False,
            "pii_redacted_query": state["raw_query"],
            "detected_pii_entities": [],
            "pipeline_trace": ["pii_redact:SKIPPED"],
        }

    result = redact_pii(state["raw_query"])

    return {
        "pii_detected": result.pii_detected,
        "pii_redacted_query": result.redacted_text,
        "detected_pii_entities": result.detected_entities,
        "pipeline_trace": [
            f"pii_redact:{'REDACTED' if result.pii_detected else 'CLEAN'}"
        ],
    }


# ---------------------------------------------------------------------------
# Node: Query Transformation
# ---------------------------------------------------------------------------


async def node_transform_query(
    state: RAGState,
    transformer: QueryTransformer,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Apply the selected query transformation strategy.

    HyDE: generate a hypothetical document for better embedding match.
    Rewrite: clarify and expand the query for better keyword coverage.
    Multi-query: generate variants; all are used for retrieval.
    """
    logger.debug("node_transform_query", strategy=state["transform_strategy"])

    base_query = state["pii_redacted_query"]
    strategy = state["transform_strategy"]

    try:
        if strategy == "multi_query" and settings.multi_query_enabled:
            variants = await transformer.generate_variants(base_query)
            transformed = variants[0]  # Primary query
        else:
            transformed = await transformer.transform(base_query, strategy=strategy)
            variants = [transformed]

        return {
            "transformed_query": transformed,
            "query_variants": variants,
            "pipeline_trace": [f"transform_query:{strategy.upper()}"],
        }
    except Exception as exc:
        logger.warning("query_transform_error", error=str(exc), fallback="original")
        return {
            "transformed_query": base_query,
            "query_variants": [base_query],
            "pipeline_trace": ["transform_query:FALLBACK"],
        }


# ---------------------------------------------------------------------------
# Node: Retrieval
# ---------------------------------------------------------------------------


async def node_retrieve(
    state: RAGState,
    retriever: HybridRetriever,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Perform hybrid (dense + sparse) retrieval for all query variants.

    For multi-query, retrieves for each variant and deduplicates by chunk_id.
    """
    logger.debug("node_retrieve", query_id=state["query_id"])

    start = time.perf_counter()

    top_k = state.get("top_k") or settings.top_k_retrieval
    all_chunks: Dict[str, RetrievedChunk] = {}

    for variant in state["query_variants"]:
        chunks = await retriever.retrieve(
            query=variant,
            collection=state["collection"],
            top_k=top_k,
            filters=state.get("filters"),
        )
        for chunk in chunks:
            if chunk.chunk_id not in all_chunks:
                all_chunks[chunk.chunk_id] = chunk
            else:
                # Keep the higher-scored duplicate
                if chunk.score > all_chunks[chunk.chunk_id].score:
                    all_chunks[chunk.chunk_id] = chunk

    deduped = sorted(all_chunks.values(), key=lambda c: c.score, reverse=True)[:top_k]
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "retrieval_complete",
        query_id=state["query_id"],
        retrieved_count=len(deduped),
        latency_ms=round(latency_ms, 2),
    )

    return {
        "retrieved_chunks": deduped,
        "retrieval_latency_ms": latency_ms,
        "pipeline_trace": [f"retrieve:{len(deduped)}_chunks"],
    }


# ---------------------------------------------------------------------------
# Node: Reranking
# ---------------------------------------------------------------------------


async def node_rerank(
    state: RAGState,
    reranker: RerankerService,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Rerank retrieved chunks using BGE cross-encoder or Cohere Rerank API.
    """
    logger.debug("node_rerank", query_id=state["query_id"])

    start = time.perf_counter()
    reranked = await reranker.rerank_and_slice(
        query=state["transformed_query"],
        chunks=state["retrieved_chunks"],
        top_k=settings.top_k_rerank,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "reranking_complete",
        query_id=state["query_id"],
        reranked_count=len(reranked),
        latency_ms=round(latency_ms, 2),
    )

    return {
        "reranked_chunks": reranked,
        "rerank_latency_ms": latency_ms,
        "pipeline_trace": [f"rerank:{len(reranked)}_chunks"],
    }


# ---------------------------------------------------------------------------
# Node: Context Sufficiency Check
# ---------------------------------------------------------------------------


async def node_check_context(state: RAGState, settings: Settings) -> Dict[str, Any]:
    """
    Determine whether the retrieved context is sufficient to answer the query.

    A simple heuristic: at least one chunk with rerank_score > threshold.
    """
    chunks = state["reranked_chunks"]

    if not chunks:
        return {
            "context_sufficient": False,
            "pipeline_trace": ["check_context:INSUFFICIENT_NO_CHUNKS"],
        }

    if settings.context_sandboxing:
        top_score = chunks[0].rerank_score or chunks[0].score
        sufficient = top_score > settings.score_threshold and len(chunks) > 0
    else:
        sufficient = len(chunks) > 0

    return {
        "context_sufficient": sufficient,
        "pipeline_trace": [
            f"check_context:{'SUFFICIENT' if sufficient else 'INSUFFICIENT'}"
        ],
    }


# ---------------------------------------------------------------------------
# Node: Answer Generation
# ---------------------------------------------------------------------------


async def node_generate(
    state: RAGState,
    generator: GenerationService,
) -> Dict[str, Any]:
    """
    Generate the final answer using the LLM with full source attribution.
    """
    logger.debug("node_generate", query_id=state["query_id"])

    start = time.perf_counter()
    answer, sources, token_usage, context_sufficient = await generator.generate(
        query=state["pii_redacted_query"],
        chunks=state["reranked_chunks"],
    )
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "answer": answer,
        "sources": sources,
        "token_usage": token_usage,
        "generation_latency_ms": latency_ms,
        "context_sufficient": context_sufficient,
        "pipeline_trace": [f"generate:{token_usage.get('total_tokens', 0)}_tokens"],
    }


# ---------------------------------------------------------------------------
# Node: Blocked Response
# ---------------------------------------------------------------------------


async def node_blocked_response(state: RAGState) -> Dict[str, Any]:
    """Return a standard response when the guardrail blocks the query."""
    return {
        "answer": (
            "Your request could not be processed due to a security policy violation. "
            "Please rephrase your question and try again."
        ),
        "sources": [],
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "generation_latency_ms": 0.0,
        "context_sufficient": False,
        "pipeline_trace": ["blocked_response"],
    }


# ---------------------------------------------------------------------------
# Node: Fallback Response (Insufficient Context)
# ---------------------------------------------------------------------------


async def node_fallback_response(state: RAGState) -> Dict[str, Any]:
    """Return the canonical 'not found' response when context is insufficient."""
    return {
        "answer": "I cannot find this information in the official records.",
        "sources": [],
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "generation_latency_ms": 0.0,
        "pipeline_trace": ["fallback_response:NO_CONTEXT"],
    }


# ---------------------------------------------------------------------------
# Node: Post-Processing
# ---------------------------------------------------------------------------


async def node_post_process(state: RAGState) -> Dict[str, Any]:
    """Finalize the state: compute total latency and clean up."""
    total_ms = (time.perf_counter() - state["start_time"]) * 1000

    record_query(
        latency_ms=total_ms,
        top_score=(
            state["reranked_chunks"][0].rerank_score or state["reranked_chunks"][0].score
            if state.get("reranked_chunks")
            else 0.0
        ),
        collection=state["collection"],
    )

    logger.info(
        "rag_pipeline_complete",
        query_id=state["query_id"],
        total_latency_ms=round(total_ms, 2),
        context_sufficient=state.get("context_sufficient", False),
        guardrail_blocked=state.get("injection_blocked", False),
        sources_count=len(state.get("sources", [])),
    )

    return {
        "total_latency_ms": total_ms,
        "pipeline_trace": [f"post_process:DONE"],
    }


# ---------------------------------------------------------------------------
# Conditional Edges
# ---------------------------------------------------------------------------


def route_after_security(state: RAGState) -> str:
    """Route to pii_redact if passed; otherwise to blocked_response."""
    return "pii_redact" if state.get("security_passed", False) else "blocked_response"


def route_after_context_check(state: RAGState) -> str:
    """Route to generate if context is sufficient; otherwise to fallback."""
    return "generate" if state.get("context_sufficient", False) else "fallback_response"


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------


def build_rag_graph(
    retriever: HybridRetriever,
    reranker: RerankerService,
    generator: GenerationService,
    transformer: QueryTransformer,
    settings: Optional[Settings] = None,
) -> "CompiledGraph":
    """
    Construct and compile the full Aexoryn RAG LangGraph pipeline.

    Returns a compiled graph that can be invoked with ``await graph.ainvoke(state)``.
    """
    cfg = settings or get_settings()

    graph = StateGraph(RAGState)

    # Bind dependencies to node functions using closures
    async def _pii_redact(s: RAGState) -> Dict[str, Any]:
        return await node_pii_redact(s, cfg)

    async def _transform_query(s: RAGState) -> Dict[str, Any]:
        return await node_transform_query(s, transformer, cfg)

    async def _retrieve(s: RAGState) -> Dict[str, Any]:
        return await node_retrieve(s, retriever, cfg)

    async def _rerank(s: RAGState) -> Dict[str, Any]:
        return await node_rerank(s, reranker, cfg)

    async def _check_context(s: RAGState) -> Dict[str, Any]:
        return await node_check_context(s, cfg)

    async def _generate(s: RAGState) -> Dict[str, Any]:
        return await node_generate(s, generator)

    # Add all nodes
    graph.add_node("security_check", node_security_check)
    graph.add_node("blocked_response", node_blocked_response)
    graph.add_node("pii_redact", _pii_redact)
    graph.add_node("transform_query", _transform_query)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("rerank", _rerank)
    graph.add_node("check_context", _check_context)
    graph.add_node("generate", _generate)
    graph.add_node("fallback_response", node_fallback_response)
    graph.add_node("post_process", node_post_process)

    # Add edges
    graph.add_edge(START, "security_check")

    graph.add_conditional_edges(
        "security_check",
        route_after_security,
        {
            "pii_redact": "pii_redact",
            "blocked_response": "blocked_response",
        },
    )

    graph.add_edge("blocked_response", "post_process")
    graph.add_edge("pii_redact", "transform_query")
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "check_context")

    graph.add_conditional_edges(
        "check_context",
        route_after_context_check,
        {
            "generate": "generate",
            "fallback_response": "fallback_response",
        },
    )

    graph.add_edge("generate", "post_process")
    graph.add_edge("fallback_response", "post_process")
    graph.add_edge("post_process", END)

    compiled = graph.compile()
    logger.info("rag_graph_compiled")
    return compiled


# ---------------------------------------------------------------------------
# State Initializer
# ---------------------------------------------------------------------------


def create_initial_state(
    raw_query: str,
    user_id: str,
    collection: str = "default",
    session_id: Optional[str] = None,
    transform_strategy: str = "hyde",
    top_k: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
    include_sources: bool = True,
) -> RAGState:
    """Build the initial RAGState for a new query."""
    return RAGState(
        query_id=str(uuid.uuid4()),
        raw_query=raw_query,
        user_id=user_id,
        session_id=session_id,
        collection=collection,
        transform_strategy=transform_strategy,
        top_k=top_k,
        filters=filters,
        include_sources=include_sources,
        start_time=time.perf_counter(),
        security_passed=False,
        injection_blocked=False,
        security_reason=None,
        pii_detected=False,
        pii_redacted_query=raw_query,
        detected_pii_entities=[],
        transformed_query=raw_query,
        query_variants=[raw_query],
        retrieved_chunks=[],
        retrieval_latency_ms=0.0,
        reranked_chunks=[],
        rerank_latency_ms=0.0,
        context_sufficient=False,
        answer="",
        sources=[],
        token_usage={},
        generation_latency_ms=0.0,
        total_latency_ms=0.0,
        pipeline_trace=[],
        error=None,
    )
