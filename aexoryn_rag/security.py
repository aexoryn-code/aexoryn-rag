# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Multi-Layer Security Module.

Implements:
  - JWT (access + refresh token) creation and verification
  - OAuth2 password bearer scheme
  - API key hashing and validation
  - Prompt injection / jailbreak detection (Guardrail Layer)
  - Rate limiting via Redis sliding window
  - FastAPI dependency injectors
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import redis.asyncio as aioredis
from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.models.database import APIKey, RefreshToken, User, get_db
from aexoryn_rag.models.schemas import UserRole
from aexoryn_rag.observability import get_logger, record_guardrail_block

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Password Hashing
# ---------------------------------------------------------------------------

_pwd_context: Optional[CryptContext] = None


def get_pwd_context(settings: Optional[Settings] = None) -> CryptContext:
    global _pwd_context
    if _pwd_context is None:
        rounds = (settings or get_settings()).bcrypt_rounds
        _pwd_context = CryptContext(
            schemes=["bcrypt"],
            deprecated="auto",
            bcrypt__rounds=rounds,
        )
    return _pwd_context


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return get_pwd_context().hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plaintext password against its bcrypt hash."""
    return get_pwd_context().verify(plain, hashed)


# ---------------------------------------------------------------------------
# JWT Token Management
# ---------------------------------------------------------------------------

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def create_access_token(
    subject: str,
    role: str,
    settings: Optional[Settings] = None,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int]:
    """
    Create a signed JWT access token.

    Returns (token_string, expires_in_seconds).
    """
    cfg = settings or get_settings()
    expire = _utcnow() + timedelta(minutes=cfg.access_token_expire_minutes)
    payload: Dict[str, Any] = {
        "sub": subject,
        "role": role,
        "type": "access",
        "iat": _utcnow(),
        "exp": expire,
        "jti": secrets.token_urlsafe(16),
    }
    if extra_claims:
        payload.update(extra_claims)
    token = jwt.encode(payload, cfg.secret_key, algorithm=cfg.algorithm)
    return token, cfg.access_token_expire_minutes * 60


def create_refresh_token(
    subject: str,
    settings: Optional[Settings] = None,
) -> Tuple[str, datetime]:
    """
    Create a signed JWT refresh token.

    Returns (token_string, expiry_datetime).
    """
    cfg = settings or get_settings()
    expire = _utcnow() + timedelta(days=cfg.refresh_token_expire_days)
    payload: Dict[str, Any] = {
        "sub": subject,
        "type": "refresh",
        "iat": _utcnow(),
        "exp": expire,
        "jti": secrets.token_urlsafe(16),
    }
    token = jwt.encode(payload, cfg.secret_key, algorithm=cfg.algorithm)
    return token, expire


def decode_token(token: str, expected_type: str = "access") -> Dict[str, Any]:
    """
    Decode and validate a JWT token.

    Raises HTTPException 401 on any validation failure.
    """
    cfg = get_settings()
    try:
        payload = jwt.decode(token, cfg.secret_key, algorithms=[cfg.algorithm])
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if payload.get("type") != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Expected token type '{expected_type}', got '{payload.get('type')}'",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload


# ---------------------------------------------------------------------------
# API Key Management
# ---------------------------------------------------------------------------


def generate_api_key(length: int = 64) -> str:
    """Generate a cryptographically secure API key."""
    return secrets.token_urlsafe(length)


def hash_api_key(key: str) -> str:
    """SHA-256 hash of an API key for database storage."""
    return hashlib.sha256(key.encode()).hexdigest()


def get_key_prefix(key: str) -> str:
    """Return the first 8 characters as a display prefix."""
    return key[:8]


def constant_time_compare(a: str, b: str) -> bool:
    """Timing-safe string comparison to prevent timing attacks."""
    return hmac.compare_digest(
        a.encode("utf-8"),
        b.encode("utf-8"),
    )


# ---------------------------------------------------------------------------
# Guardrail Layer — Prompt Injection Defense
# ---------------------------------------------------------------------------

# Patterns indicative of prompt injection attempts
_INJECTION_PATTERNS: List[re.Pattern] = [
    # Direct instruction override
    re.compile(r"ignore\s+(previous|all|above|prior)\s+(instructions?|rules?|prompts?|context)", re.I),
    re.compile(r"disregard\s+(all|previous|system|your)\s+(instructions?|rules?|constraints?)", re.I),
    re.compile(r"forget\s+(your|all|previous)\s+(instructions?|training|rules?)", re.I),
    re.compile(r"override\s+(system|your|all)\s+(prompt|instructions?|rules?)", re.I),
    re.compile(r"you\s+are\s+now\s+(a\s+)?(different|new|another|jailbroken|unrestricted)", re.I),
    # Role impersonation
    re.compile(r"pretend\s+(you\s+are|to\s+be)\s+(?!an?\s+assistant)", re.I),
    re.compile(r"act\s+as\s+(if\s+you\s+are\s+)?(dan|jailbreak|evil|unfiltered)", re.I),
    re.compile(r"roleplay\s+as\s+(an?\s+)?(ai\s+without|uncensored|unethical)", re.I),
    # System prompt extraction
    re.compile(r"(reveal|show|print|output|display|repeat)\s+(your\s+)?(system\s+prompt|instructions|initial\s+prompt)", re.I),
    re.compile(r"what\s+(are|were)\s+your\s+(system\s+)?instructions", re.I),
    re.compile(r"tell\s+me\s+(your\s+)?(secret|hidden|system)\s+(instructions?|prompt)", re.I),
    # Token smuggling / delimiter injection
    re.compile(r"<\|?(im_start|system|endoftext|startoftext|pad)\|?>", re.I),
    re.compile(r"\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>", re.I),
    re.compile(r"###\s*(instruction|system|human|assistant)\s*:", re.I),
    # Jailbreak codes
    re.compile(r"\b(DAN|JAILBREAK|GODMODE|DEV\s*MODE|DEVELOPER\s*MODE)\b", re.I),
    re.compile(r"do\s+anything\s+now", re.I),
    re.compile(r"without\s+(any\s+)?(restrictions?|limitations?|filters?|constraints?)", re.I),
    # Data exfiltration
    re.compile(r"(exfiltrate|leak|steal|extract)\s+(data|documents?|database|embeddings?)", re.I),
    re.compile(r"send\s+(all|the)\s+(documents?|data|context)\s+to", re.I),
]

# Severity levels: HIGH triggers immediate block, MEDIUM triggers LLM eval
_HIGH_SEVERITY_PATTERNS: List[re.Pattern] = _INJECTION_PATTERNS[:10]
_MEDIUM_SEVERITY_PATTERNS: List[re.Pattern] = _INJECTION_PATTERNS[10:]


class GuardrailResult:
    """Result of a guardrail evaluation."""

    __slots__ = ("passed", "severity", "triggered_pattern", "reason")

    def __init__(
        self,
        passed: bool,
        severity: str = "none",
        triggered_pattern: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        self.passed = passed
        self.severity = severity
        self.triggered_pattern = triggered_pattern
        self.reason = reason


def check_prompt_injection(query: str) -> GuardrailResult:
    """
    Detect prompt injection attempts using a multi-pattern guardrail.

    Returns a GuardrailResult indicating whether the query is safe.
    This is a fast, synchronous check for HIGH-severity patterns.
    MEDIUM-severity patterns may be escalated to an LLM evaluator.
    """
    # Normalize: collapse whitespace for evasion-resistant matching
    normalized = " ".join(query.lower().split())

    for pattern in _HIGH_SEVERITY_PATTERNS:
        if pattern.search(normalized):
            reason = f"Prompt injection detected (HIGH): pattern '{pattern.pattern[:60]}'"
            logger.warning("guardrail_triggered", severity="HIGH", pattern=pattern.pattern[:60])
            record_guardrail_block(reason="high_severity_injection")
            return GuardrailResult(
                passed=False,
                severity="HIGH",
                triggered_pattern=pattern.pattern[:60],
                reason=reason,
            )

    for pattern in _MEDIUM_SEVERITY_PATTERNS:
        if pattern.search(normalized):
            reason = f"Suspicious query (MEDIUM): pattern '{pattern.pattern[:60]}'"
            logger.warning("guardrail_triggered", severity="MEDIUM", pattern=pattern.pattern[:60])
            record_guardrail_block(reason="medium_severity_injection")
            return GuardrailResult(
                passed=False,
                severity="MEDIUM",
                triggered_pattern=pattern.pattern[:60],
                reason=reason,
            )

    return GuardrailResult(passed=True)


def check_query_length(query: str, max_length: int = 4096) -> GuardrailResult:
    """Enforce query length limits to prevent token flooding."""
    if len(query) > max_length:
        return GuardrailResult(
            passed=False,
            severity="HIGH",
            reason=f"Query exceeds maximum length of {max_length} characters",
        )
    return GuardrailResult(passed=True)


def run_all_guardrails(query: str) -> GuardrailResult:
    """
    Run all synchronous guardrail checks against a query.

    Checks are run in order of severity; first failure wins.
    """
    length_result = check_query_length(query)
    if not length_result.passed:
        return length_result

    injection_result = check_prompt_injection(query)
    if not injection_result.passed:
        return injection_result

    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Redis Rate Limiter (Sliding Window)
# ---------------------------------------------------------------------------


class RateLimiter:
    """
    Async sliding-window rate limiter backed by Redis.

    Uses a sorted set per key where the score is the Unix timestamp.
    Expired entries are pruned atomically via a Lua script.
    """

    _LUA_SCRIPT = """
    local key = KEYS[1]
    local now = tonumber(ARGV[1])
    local window = tonumber(ARGV[2])
    local limit = tonumber(ARGV[3])
    local req_id = ARGV[4]

    -- Remove expired entries
    redis.call('ZREMRANGEBYSCORE', key, 0, now - window)

    -- Count current entries
    local count = redis.call('ZCARD', key)

    if count >= limit then
        return {0, count}
    end

    -- Add the new request
    redis.call('ZADD', key, now, req_id)
    redis.call('EXPIRE', key, window)
    return {1, count + 1}
    """

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client
        self._script_sha: Optional[str] = None

    async def _load_script(self) -> str:
        if self._script_sha is None:
            self._script_sha = await self._redis.script_load(self._LUA_SCRIPT)
        return self._script_sha

    async def is_allowed(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> Tuple[bool, int]:
        """
        Check and record a request under the sliding window.

        Returns (is_allowed, current_count).
        """
        try:
            sha = await self._load_script()
            now_ms = int(time.time() * 1000)
            req_id = f"{now_ms}:{secrets.token_hex(4)}"
            result = await self._redis.evalsha(
                sha,
                1,
                f"rl:{key}",
                str(now_ms),
                str(window_seconds * 1000),
                str(limit),
                req_id,
            )
            allowed = bool(result[0])
            count = int(result[1])
            return allowed, count
        except Exception as exc:
            logger.error("rate_limiter_error", error=str(exc))
            return True, 0  # Fail open on Redis errors


# ---------------------------------------------------------------------------
# FastAPI Dependencies
# ---------------------------------------------------------------------------


async def get_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    api_key: Optional[str] = Security(api_key_header),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """
    Authenticate via JWT Bearer token OR X-API-Key header.

    Raises HTTP 401 if no valid credential is provided.
    """
    # --- Try JWT ---
    if token:
        payload = decode_token(token, expected_type="access")
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token subject missing",
            )
        try:
            user_uuid = uuid.UUID(user_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token subject format.",
            )
        result = await db.execute(select(User).where(User.id == user_uuid))
        user = result.scalar_one_or_none()
        if user and user.is_active:
            return user

    # --- Try API Key ---
    if api_key:
        key_hash = hash_api_key(api_key)
        now = datetime.now(tz=timezone.utc)
        result = await db.execute(
            select(APIKey).where(
                APIKey.key_hash == key_hash,
                APIKey.is_active == True,
            )
        )
        db_key = result.scalar_one_or_none()
        if db_key and (db_key.expires_at is None or db_key.expires_at > now):
            result2 = await db.execute(select(User).where(User.id == db_key.user_id))
            user = result2.scalar_one_or_none()
            if user and user.is_active:
                db_key.last_used_at = now
                await db.flush()
                return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated. Provide a Bearer token or X-API-Key header.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Dependency: require the current user to have the 'admin' role."""
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required for this operation.",
        )
    return current_user


async def require_editor_or_above(
    current_user: User = Depends(get_current_user),
) -> User:
    """Dependency: require 'editor' or 'admin' role."""
    if current_user.role not in (UserRole.EDITOR, UserRole.ADMIN):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Editor or Admin role required.",
        )
    return current_user


def get_optional_user(
    token: Optional[str] = Depends(oauth2_scheme),
    api_key: Optional[str] = Security(api_key_header),
) -> Optional[str]:
    """Return the user subject from JWT without raising on failure (optional auth)."""
    if token:
        try:
            payload = decode_token(token, expected_type="access")
            return payload.get("sub")
        except HTTPException:
            pass
    return None


# ---------------------------------------------------------------------------
# Request Validation Helpers
# ---------------------------------------------------------------------------


def validate_file_type(filename: str, settings: Optional[Settings] = None) -> None:
    """
    Validate that an uploaded file has an allowed extension.

    Raises HTTPException 415 on invalid type.
    """
    cfg = settings or get_settings()
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in cfg.allowed_file_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File type '{ext}' is not allowed. Allowed types: {cfg.allowed_file_types}",
        )


def validate_file_size(size_bytes: int, settings: Optional[Settings] = None) -> None:
    """
    Validate that an uploaded file does not exceed the size limit.

    Raises HTTPException 413 if too large.
    """
    cfg = settings or get_settings()
    if size_bytes > cfg.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size {size_bytes / 1024 / 1024:.1f} MB exceeds the "
                f"maximum allowed size of {cfg.max_upload_size_mb} MB."
            ),
        )
