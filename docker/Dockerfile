# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
#
# Multi-stage Dockerfile for Aexoryn RAG
# Stage 1: Build (install dependencies)
# Stage 2: Runtime (minimal image)

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Dependency Builder
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    libmagic1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install into a virtual env
COPY requirements.txt .
RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip wheel && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN /opt/venv/bin/python -m spacy download en_core_web_lg

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Runtime
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="Irfan Syazwan <irfan@aexoryn.com>"
LABEL org.opencontainers.image.title="Aexoryn RAG"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.licenses="MIT"

# Runtime system dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libmagic1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && addgroup --system aexoryn \
    && adduser --system --ingroup aexoryn --no-create-home aexoryn

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Set PATH to use venv binaries
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONFAULTHANDLER=1

WORKDIR /app

# Copy application source
COPY aexoryn_rag/ ./aexoryn_rag/
COPY scripts/ ./scripts/

# Create log directory
RUN mkdir -p /app/logs && chown -R aexoryn:aexoryn /app

# Switch to non-root user
USER aexoryn

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "aexoryn_rag.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--loop", "uvloop", \
     "--http", "httptools", \
     "--log-level", "info", \
     "--no-access-log"]
