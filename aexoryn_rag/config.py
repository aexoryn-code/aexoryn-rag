# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Centralized Configuration Management.

All settings are loaded from environment variables or a .env file.
Uses Pydantic Settings for type-safe, validated configuration.
"""

from __future__ import annotations

import secrets
from functools import lru_cache
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# App Settings
# ---------------------------------------------------------------------------


class AppSettings(BaseSettings):
    """Core application metadata and feature flags."""

    app_name: str = "Aexoryn RAG"
    app_version: str = "1.0.0"
    app_description: str = (
        "Production-ready Enterprise RAG system with multi-layer security, "
        "hybrid vector search, BGE reranking, PII redaction, "
        "and prompt injection defense."
    )
    environment: str = Field("development", validation_alias="ENVIRONMENT")
    debug: bool = Field(False, validation_alias="DEBUG")
    api_v1_prefix: str = "/api/v1"
    docs_url: Optional[str] = "/docs"
    redoc_url: Optional[str] = "/redoc"

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        allowed = {"development", "staging", "production"}
        if v.lower() not in allowed:
            raise ValueError(f"ENVIRONMENT must be one of: {allowed}")
        return v.lower()

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


# ---------------------------------------------------------------------------
# Database Settings
# ---------------------------------------------------------------------------


class DatabaseSettings(BaseSettings):
    """PostgreSQL and Redis connection settings."""

    postgres_url: str = Field(
        "postgresql+asyncpg://aexoryn:password@localhost:5432/aexoryn_rag",
        validation_alias="POSTGRES_URL",
    )
    postgres_pool_size: int = Field(20, validation_alias="POSTGRES_POOL_SIZE")
    postgres_max_overflow: int = Field(10, validation_alias="POSTGRES_MAX_OVERFLOW")
    postgres_pool_timeout: int = Field(30, validation_alias="POSTGRES_POOL_TIMEOUT")

    redis_url: str = Field("redis://localhost:6379/0", validation_alias="REDIS_URL")
    redis_pool_size: int = Field(20, validation_alias="REDIS_POOL_SIZE")
    redis_ttl_seconds: int = Field(3600, validation_alias="REDIS_TTL_SECONDS")


# ---------------------------------------------------------------------------
# Qdrant Settings
# ---------------------------------------------------------------------------


class QdrantSettings(BaseSettings):
    """Qdrant vector database configuration."""

    qdrant_url: str = Field("http://localhost:6333", validation_alias="QDRANT_URL")
    qdrant_api_key: Optional[str] = Field(None, validation_alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(
        "aexoryn_documents", validation_alias="QDRANT_COLLECTION"
    )
    qdrant_timeout: float = Field(30.0, validation_alias="QDRANT_TIMEOUT")
    qdrant_prefer_grpc: bool = Field(False, validation_alias="QDRANT_PREFER_GRPC")

    # Sparse (BM25) vector collection name suffix
    qdrant_sparse_vector_name: str = "sparse"
    qdrant_dense_vector_name: str = "dense"


# ---------------------------------------------------------------------------
# Security Settings
# ---------------------------------------------------------------------------


class SecuritySettings(BaseSettings):
    """Authentication, rate limiting, and upload security settings."""

    secret_key: str = Field(
        default_factory=lambda: secrets.token_urlsafe(64),
        validation_alias="SECRET_KEY",
    )
    algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(
        30, validation_alias="ACCESS_TOKEN_EXPIRE_MINUTES"
    )
    refresh_token_expire_days: int = Field(
        7, validation_alias="REFRESH_TOKEN_EXPIRE_DAYS"
    )
    api_key_length: int = 64
    bcrypt_rounds: int = Field(12, validation_alias="BCRYPT_ROUNDS")

    # Rate limiting (stored in Redis)
    rate_limit_per_minute: int = Field(60, validation_alias="RATE_LIMIT_PER_MINUTE")
    rate_limit_per_hour: int = Field(1000, validation_alias="RATE_LIMIT_PER_HOUR")
    rate_limit_per_day: int = Field(10000, validation_alias="RATE_LIMIT_PER_DAY")

    # File upload
    max_upload_size_mb: int = Field(50, validation_alias="MAX_UPLOAD_SIZE_MB")
    allowed_file_types: List[str] = Field(
        [".pdf", ".docx", ".txt", ".md", ".html", ".csv"],
        validation_alias="ALLOWED_FILE_TYPES",
    )

    # CORS
    allowed_origins: List[str] = Field(
        ["http://localhost:3000", "http://localhost:8000"],
        validation_alias="ALLOWED_ORIGINS",
    )
    allowed_methods: List[str] = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
    allowed_headers: List[str] = ["*"]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


# ---------------------------------------------------------------------------
# Model Settings
# ---------------------------------------------------------------------------


class ModelSettings(BaseSettings):
    """LLM, embedding, and reranker model configuration."""

    # Provider API keys
    openai_api_key: Optional[str] = Field(None, validation_alias="OPENAI_API_KEY")
    cohere_api_key: Optional[str] = Field(None, validation_alias="COHERE_API_KEY")
    anthropic_api_key: Optional[str] = Field(
        None, validation_alias="ANTHROPIC_API_KEY"
    )

    # Embedding
    embedding_provider: str = Field("openai", validation_alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(
        "text-embedding-3-large", validation_alias="EMBEDDING_MODEL"
    )
    embedding_dimensions: int = Field(3072, validation_alias="EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = Field(100, validation_alias="EMBEDDING_BATCH_SIZE")

    # LLM
    llm_provider: str = Field("openai", validation_alias="LLM_PROVIDER")
    llm_model: str = Field("gpt-4o", validation_alias="LLM_MODEL")
    llm_temperature: float = Field(0.1, validation_alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(2048, validation_alias="LLM_MAX_TOKENS")
    llm_timeout: float = Field(60.0, validation_alias="LLM_TIMEOUT")

    # Reranker
    reranker_provider: str = Field("local", validation_alias="RERANKER_PROVIDER")
    reranker_model: str = Field(
        "BAAI/bge-reranker-v2-m3", validation_alias="RERANKER_MODEL"
    )
    reranker_device: str = Field("cpu", validation_alias="RERANKER_DEVICE")


# ---------------------------------------------------------------------------
# RAG Settings
# ---------------------------------------------------------------------------


class RAGSettings(BaseSettings):
    """RAG pipeline: chunking, retrieval, and generation settings."""

    # Chunking
    chunk_strategy: str = Field("semantic", validation_alias="CHUNK_STRATEGY")
    chunk_size: int = Field(512, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(64, validation_alias="CHUNK_OVERLAP")
    min_chunk_size: int = Field(100, validation_alias="MIN_CHUNK_SIZE")
    semantic_similarity_threshold: float = Field(
        0.85, validation_alias="SEMANTIC_SIMILARITY_THRESHOLD"
    )

    # Retrieval
    top_k_retrieval: int = Field(20, validation_alias="TOP_K_RETRIEVAL")
    top_k_rerank: int = Field(5, validation_alias="TOP_K_RERANK")
    hybrid_alpha: float = Field(0.7, validation_alias="HYBRID_ALPHA")
    score_threshold: float = Field(0.3, validation_alias="SCORE_THRESHOLD")

    # Query transformation
    hyde_enabled: bool = Field(True, validation_alias="HYDE_ENABLED")
    query_rewrite_enabled: bool = Field(True, validation_alias="QUERY_REWRITE_ENABLED")
    multi_query_enabled: bool = Field(False, validation_alias="MULTI_QUERY_ENABLED")
    max_query_variants: int = Field(3, validation_alias="MAX_QUERY_VARIANTS")

    # Context assembly
    max_context_tokens: int = Field(8000, validation_alias="MAX_CONTEXT_TOKENS")
    context_window_strategy: str = Field(
        "top_k", validation_alias="CONTEXT_WINDOW_STRATEGY"
    )

    # Security
    guardrails_enabled: bool = Field(True, validation_alias="GUARDRAILS_ENABLED")
    pii_redaction_enabled: bool = Field(True, validation_alias="PII_REDACTION_ENABLED")
    context_sandboxing: bool = Field(True, validation_alias="CONTEXT_SANDBOXING")

    @field_validator("hybrid_alpha")
    @classmethod
    def validate_hybrid_alpha(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("HYBRID_ALPHA must be between 0.0 and 1.0")
        return v

    @field_validator("chunk_strategy")
    @classmethod
    def validate_chunk_strategy(cls, v: str) -> str:
        allowed = {"semantic", "fixed", "sentence", "recursive"}
        if v.lower() not in allowed:
            raise ValueError(f"CHUNK_STRATEGY must be one of: {allowed}")
        return v.lower()


# ---------------------------------------------------------------------------
# Observability Settings
# ---------------------------------------------------------------------------


class ObservabilitySettings(BaseSettings):
    """Logging, tracing, and metrics configuration."""

    log_level: str = Field("INFO", validation_alias="LOG_LEVEL")
    log_format: str = Field("json", validation_alias="LOG_FORMAT")
    log_file: Optional[str] = Field(None, validation_alias="LOG_FILE")

    # LangSmith
    langchain_tracing_v2: bool = Field(
        False, validation_alias="LANGCHAIN_TRACING_V2"
    )
    langchain_api_key: Optional[str] = Field(
        None, validation_alias="LANGCHAIN_API_KEY"
    )
    langchain_project: str = Field(
        "aexoryn-rag", validation_alias="LANGCHAIN_PROJECT"
    )
    langchain_endpoint: str = Field(
        "https://api.smith.langchain.com",
        validation_alias="LANGCHAIN_ENDPOINT",
    )

    # Arize Phoenix
    arize_api_key: Optional[str] = Field(None, validation_alias="ARIZE_API_KEY")
    arize_space_key: Optional[str] = Field(None, validation_alias="ARIZE_SPACE_KEY")
    phoenix_host: str = Field("localhost", validation_alias="PHOENIX_HOST")
    phoenix_port: int = Field(6006, validation_alias="PHOENIX_PORT")

    # OpenTelemetry
    otlp_endpoint: Optional[str] = Field(None, validation_alias="OTLP_ENDPOINT")
    enable_tracing: bool = Field(True, validation_alias="ENABLE_TRACING")
    enable_metrics: bool = Field(True, validation_alias="ENABLE_METRICS")


# ---------------------------------------------------------------------------
# Master Settings
# ---------------------------------------------------------------------------


class Settings(
    AppSettings,
    DatabaseSettings,
    QdrantSettings,
    SecuritySettings,
    ModelSettings,
    RAGSettings,
    ObservabilitySettings,
):
    """
    Master settings class aggregating all configuration domains.

    Values are resolved in this order:
      1. Environment variables
      2. .env file
      3. Defaults defined in the class

    Usage:
        from aexoryn_rag.config import get_settings
        settings = get_settings()
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Returns a cached singleton Settings instance.

    Thread-safe due to GIL + lru_cache.
    Use as a FastAPI dependency: ``Depends(get_settings)``.
    """
    return Settings()
