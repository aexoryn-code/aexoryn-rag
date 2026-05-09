# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Pydantic Request/Response Schemas.

All API request and response models with full validation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class UserRole(str, Enum):
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class ChunkStrategy(str, Enum):
    SEMANTIC = "semantic"
    FIXED = "fixed"
    SENTENCE = "sentence"
    RECURSIVE = "recursive"


class EmbeddingProvider(str, Enum):
    OPENAI = "openai"
    COHERE = "cohere"
    LOCAL = "local"


class RerankerProvider(str, Enum):
    LOCAL = "local"
    COHERE = "cohere"


class QueryTransformStrategy(str, Enum):
    HYDE = "hyde"
    REWRITE = "rewrite"
    MULTI_QUERY = "multi_query"
    NONE = "none"


# ---------------------------------------------------------------------------
# Auth Schemas
# ---------------------------------------------------------------------------


class UserCreate(BaseModel):
    """Register a new user."""

    email: EmailStr
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_\-]+$")
    password: str = Field(..., min_length=8, max_length=128)
    full_name: Optional[str] = Field(None, max_length=256)

    @field_validator("password")
    @classmethod
    def validate_password_strength(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit")
        if not any(c in "!@#$%^&*()_+-=[]{}|;':\",./<>?" for c in v):
            raise ValueError("Password must contain at least one special character")
        return v


class UserResponse(BaseModel):
    """Public user information."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    username: str
    full_name: Optional[str]
    role: UserRole
    is_active: bool
    created_at: datetime


class LoginRequest(BaseModel):
    """JSON login payload (alternative to OAuth2 form)."""

    username: str
    password: str


class TokenResponse(BaseModel):
    """JWT token pair response."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class RefreshTokenRequest(BaseModel):
    """Refresh token request."""

    refresh_token: str


class APIKeyCreate(BaseModel):
    """Create a new API key."""

    name: str = Field(..., min_length=1, max_length=128)
    expires_in_days: Optional[int] = Field(None, ge=1, le=365)


class APIKeyResponse(BaseModel):
    """API key response — key shown only on creation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    key_prefix: str
    created_at: datetime
    expires_at: Optional[datetime]
    is_active: bool
    key: Optional[str] = None  # Only returned on creation


# ---------------------------------------------------------------------------
# Document / Ingestion Schemas
# ---------------------------------------------------------------------------


class DocumentIngestRequest(BaseModel):
    """Metadata accompanying a document upload."""

    title: Optional[str] = Field(None, max_length=512)
    description: Optional[str] = Field(None, max_length=2048)
    collection: str = Field("default", max_length=128, pattern=r"^[a-zA-Z0-9_\-]+$")
    tags: List[str] = Field(default_factory=list, max_length=20)
    chunk_strategy: ChunkStrategy = ChunkStrategy.SEMANTIC
    language: str = Field("en", max_length=10)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    """Document record response."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    filename: str
    file_type: str
    file_size_bytes: int
    collection: str
    tags: List[str]
    status: DocumentStatus
    chunk_count: int
    language: str
    metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime
    indexed_at: Optional[datetime]


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""

    items: List[DocumentResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class IngestJobResponse(BaseModel):
    """Background ingestion job status."""

    job_id: str
    document_id: uuid.UUID
    status: DocumentStatus
    message: str
    progress: float = Field(0.0, ge=0.0, le=1.0)
    created_at: datetime


# ---------------------------------------------------------------------------
# Source Attribution Schemas
# ---------------------------------------------------------------------------


class SourceReference(BaseModel):
    """A source citation attached to an answer."""

    document_id: str
    document_title: str
    chunk_id: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    relevance_score: float = Field(..., ge=0.0)
    excerpt: str = Field(..., max_length=500)
    citation: str


class RetrievedChunk(BaseModel):
    """A single retrieved and ranked document chunk."""

    chunk_id: str
    document_id: str
    document_title: str
    content: str
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Query / Chat Schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    """A RAG query request."""

    query: str = Field(..., min_length=1, max_length=4096)
    collection: str = Field("default", max_length=128)
    conversation_id: Optional[str] = None
    transform_strategy: QueryTransformStrategy = QueryTransformStrategy.HYDE
    top_k: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict[str, Any]] = None
    stream: bool = False
    include_sources: bool = True
    language: str = Field("en", max_length=10)

    @field_validator("query")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        return v.strip()


class QueryResponse(BaseModel):
    """A RAG query response with answer and citations."""

    query_id: str
    query: str
    answer: str
    sources: List[SourceReference]
    retrieved_chunks: Optional[List[RetrievedChunk]] = None
    conversation_id: Optional[str] = None
    transform_strategy_used: str
    context_sufficient: bool
    pii_detected: bool
    guardrail_triggered: bool
    latency_ms: float
    token_usage: Dict[str, int]
    created_at: datetime


class StreamChunk(BaseModel):
    """A single chunk in a streaming response."""

    query_id: str
    delta: str
    is_final: bool = False
    sources: Optional[List[SourceReference]] = None
    metadata: Optional[Dict[str, Any]] = None


class ConversationMessage(BaseModel):
    """A single turn in a conversation."""

    role: str = Field(..., pattern=r"^(user|assistant|system)$")
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FeedbackRequest(BaseModel):
    """User feedback on a query response."""

    query_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = Field(None, max_length=1024)
    is_answer_correct: Optional[bool] = None
    is_sources_relevant: Optional[bool] = None


# ---------------------------------------------------------------------------
# Admin / Health Schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """System health check response."""

    status: str
    version: str
    environment: str
    services: Dict[str, Dict[str, Any]]
    timestamp: datetime


class CollectionStats(BaseModel):
    """Vector collection statistics."""

    collection_name: str
    document_count: int
    chunk_count: int
    vector_count: int
    disk_size_bytes: int
    created_at: Optional[datetime]


class SystemStats(BaseModel):
    """Aggregated system statistics for admin dashboard."""

    total_users: int
    total_documents: int
    total_chunks: int
    total_queries: int
    avg_latency_ms: float
    avg_relevance_score: float
    collections: List[CollectionStats]
    top_queries: List[Dict[str, Any]]
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    error: str
    detail: Optional[Union[str, List[Any]]] = None
    request_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SuccessResponse(BaseModel):
    """Generic success acknowledgment."""

    message: str
    data: Optional[Dict[str, Any]] = None
