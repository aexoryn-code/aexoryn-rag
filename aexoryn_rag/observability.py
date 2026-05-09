# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Observability: Logging, Tracing & Metrics.

Provides structured JSON logging via structlog, OpenTelemetry tracing,
LangSmith callback integration, and Arize Phoenix monitoring.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, Dict, Generator, Optional

import structlog
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from aexoryn_rag.config import Settings, get_settings


# ---------------------------------------------------------------------------
# Structlog Configuration
# ---------------------------------------------------------------------------


def configure_logging(settings: Optional[Settings] = None) -> None:
    """
    Configure structlog with JSON or console rendering.

    Must be called once at application startup before any logging occurs.
    """
    if settings is None:
        settings = get_settings()

    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if settings.log_format == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging to route through structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    # Silence noisy third-party loggers
    for noisy in ("httpcore", "httpx", "asyncio", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str = "aexoryn_rag") -> structlog.BoundLogger:
    """Return a bound structlog logger with the given name."""
    return structlog.get_logger(name)


# ---------------------------------------------------------------------------
# OpenTelemetry Tracing Setup
# ---------------------------------------------------------------------------


_tracer_provider: Optional[TracerProvider] = None
_meter_provider: Optional[MeterProvider] = None


def setup_tracing(settings: Optional[Settings] = None) -> None:
    """
    Initialize OpenTelemetry tracing.

    Exports spans to OTLP endpoint if configured; falls back to console.
    """
    global _tracer_provider

    if settings is None:
        settings = get_settings()

    if not settings.enable_tracing:
        return

    resource = Resource.create(
        {
            "service.name": "aexoryn-rag",
            "service.version": "1.0.0",
            "deployment.environment": settings.environment,
        }
    )

    _tracer_provider = TracerProvider(resource=resource)

    if settings.otlp_endpoint:
        exporter = OTLPSpanExporter(endpoint=settings.otlp_endpoint)
    else:
        exporter = ConsoleSpanExporter()

    _tracer_provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(_tracer_provider)


def get_tracer(name: str = "aexoryn_rag") -> trace.Tracer:
    """Return an OpenTelemetry tracer."""
    return trace.get_tracer(name)


# ---------------------------------------------------------------------------
# LangSmith Configuration
# ---------------------------------------------------------------------------


def configure_langsmith(settings: Optional[Settings] = None) -> None:
    """
    Configure LangSmith tracing via environment variables.

    LangChain/LangGraph automatically picks these up.
    """
    if settings is None:
        settings = get_settings()

    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
        get_logger().info(
            "langsmith_enabled",
            project=settings.langchain_project,
        )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


_meter: Optional[metrics.Meter] = None
_query_counter: Optional[metrics.Counter] = None
_query_latency: Optional[metrics.Histogram] = None
_retrieval_score: Optional[metrics.Histogram] = None
_guardrail_block_counter: Optional[metrics.Counter] = None
_pii_redaction_counter: Optional[metrics.Counter] = None
_document_ingest_counter: Optional[metrics.Counter] = None


def setup_metrics(settings: Optional[Settings] = None) -> None:
    """Initialize OpenTelemetry metrics instruments."""
    global _meter, _query_counter, _query_latency, _retrieval_score
    global _guardrail_block_counter, _pii_redaction_counter, _document_ingest_counter

    if settings is None:
        settings = get_settings()

    if not settings.enable_metrics:
        return

    _meter = metrics.get_meter("aexoryn_rag", version="1.0.0")

    _query_counter = _meter.create_counter(
        "rag.queries.total",
        description="Total number of RAG queries processed",
    )
    _query_latency = _meter.create_histogram(
        "rag.query.latency_ms",
        description="End-to-end query latency in milliseconds",
        unit="ms",
    )
    _retrieval_score = _meter.create_histogram(
        "rag.retrieval.score",
        description="Top-1 retrieval relevance score",
    )
    _guardrail_block_counter = _meter.create_counter(
        "rag.guardrail.blocks.total",
        description="Total queries blocked by guardrails",
    )
    _pii_redaction_counter = _meter.create_counter(
        "rag.pii.redactions.total",
        description="Total PII redaction events",
    )
    _document_ingest_counter = _meter.create_counter(
        "rag.documents.ingested.total",
        description="Total documents successfully ingested",
    )


def record_query(latency_ms: float, top_score: float, collection: str) -> None:
    """Record a completed RAG query."""
    if _query_counter:
        _query_counter.add(1, {"collection": collection})
    if _query_latency:
        _query_latency.record(latency_ms, {"collection": collection})
    if _retrieval_score and top_score > 0:
        _retrieval_score.record(top_score, {"collection": collection})


def record_guardrail_block(reason: str) -> None:
    """Record a guardrail block event."""
    if _guardrail_block_counter:
        _guardrail_block_counter.add(1, {"reason": reason})


def record_pii_redaction(entity_types: list[str]) -> None:
    """Record PII redaction events."""
    if _pii_redaction_counter:
        for entity_type in entity_types:
            _pii_redaction_counter.add(1, {"entity_type": entity_type})


def record_document_ingest(collection: str, file_type: str) -> None:
    """Record a successful document ingestion."""
    if _document_ingest_counter:
        _document_ingest_counter.add(
            1, {"collection": collection, "file_type": file_type}
        )


# ---------------------------------------------------------------------------
# Request Context & Correlation IDs
# ---------------------------------------------------------------------------


def generate_request_id() -> str:
    """Generate a UUID4 request correlation ID."""
    return str(uuid.uuid4())


@contextmanager
def request_context(
    request_id: Optional[str] = None, **extra: Any
) -> Generator[str, None, None]:
    """
    Sync context manager that binds a request ID to structlog's context.

    Usage::
        with request_context() as req_id:
            logger.info("processing", user_id=...)
    """
    req_id = request_id or generate_request_id()
    structlog.contextvars.bind_contextvars(request_id=req_id, **extra)
    try:
        yield req_id
    finally:
        structlog.contextvars.unbind_contextvars("request_id", *extra.keys())


@asynccontextmanager
async def async_request_context(
    request_id: Optional[str] = None, **extra: Any
) -> AsyncGenerator[str, None]:
    """
    Async context manager that binds a request ID to structlog's context.

    Usage::
        async with async_request_context() as req_id:
            await some_async_operation()
    """
    req_id = request_id or generate_request_id()
    structlog.contextvars.bind_contextvars(request_id=req_id, **extra)
    try:
        yield req_id
    finally:
        structlog.contextvars.unbind_contextvars("request_id", *extra.keys())


# ---------------------------------------------------------------------------
# Performance Timer
# ---------------------------------------------------------------------------


class Timer:
    """High-resolution wall-clock timer for latency measurement."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self._end: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self._end = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        end = self._end if self._end else time.perf_counter()
        return (end - self._start) * 1000.0


# ---------------------------------------------------------------------------
# Initialization Entry Point
# ---------------------------------------------------------------------------


def initialize_observability(settings: Optional[Settings] = None) -> None:
    """
    Initialize all observability subsystems.

    Call once at application startup (e.g., in FastAPI lifespan).
    """
    if settings is None:
        settings = get_settings()

    configure_logging(settings)
    configure_langsmith(settings)
    setup_tracing(settings)
    setup_metrics(settings)

    logger = get_logger()
    logger.info(
        "observability_initialized",
        log_level=settings.log_level,
        tracing_enabled=settings.enable_tracing,
        metrics_enabled=settings.enable_metrics,
        langsmith_enabled=settings.langchain_tracing_v2,
        environment=settings.environment,
    )
