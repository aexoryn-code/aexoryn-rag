# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Authentication Router.

Endpoints:
  POST /auth/register     — Create a new user account
  POST /auth/token        — OAuth2 login (form data)
  POST /auth/login        — JSON login
  POST /auth/refresh      — Refresh access token
  POST /auth/logout       — Revoke refresh token
  GET  /auth/me           — Get current user profile
  POST /auth/api-keys     — Create an API key
  GET  /auth/api-keys     — List API keys
  DELETE /auth/api-keys/{id} — Revoke an API key
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.models.database import APIKey, RefreshToken, User, get_db
from aexoryn_rag.models.schemas import (
    APIKeyCreate,
    APIKeyResponse,
    LoginRequest,
    RefreshTokenRequest,
    SuccessResponse,
    TokenResponse,
    UserCreate,
    UserResponse,
    UserRole,
)
from aexoryn_rag.observability import get_logger
from aexoryn_rag.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_api_key,
    get_current_user,
    get_key_prefix,
    hash_api_key,
    hash_password,
    verify_password,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["Authentication"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _get_user_by_username(
    username: str, db: AsyncSession
) -> User | None:
    result = await db.execute(select(User).where(User.username == username))
    return result.scalar_one_or_none()


async def _get_user_by_email(email: str, db: AsyncSession) -> User | None:
    result = await db.execute(select(User).where(User.email == email))
    return result.scalar_one_or_none()


def _make_token_response(user: User, settings: Settings) -> TokenResponse:
    access_token, expires_in = create_access_token(
        subject=str(user.id),
        role=user.role,
        settings=settings,
    )
    refresh_token, _ = create_refresh_token(
        subject=str(user.id),
        settings=settings,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=expires_in,
    )


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: UserCreate,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    """
    Create a new user. The first registered user is automatically promoted to admin.
    Subsequent users receive the 'viewer' role.
    """
    # Check for existing email / username
    if await _get_user_by_email(payload.email, db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    if await _get_user_by_username(payload.username, db):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This username is already taken.",
        )

    # Check if first user (auto-admin) — use count for efficiency
    count_result = await db.execute(select(func.count()).select_from(User))
    is_first_user = (count_result.scalar() or 0) == 0

    user = User(
        id=uuid.uuid4(),
        email=payload.email,
        username=payload.username,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
        role=UserRole.ADMIN if is_first_user else UserRole.VIEWER,
        is_active=True,
        is_verified=False,
    )
    db.add(user)
    await db.flush()

    logger.info("user_registered", user_id=str(user.id), role=user.role)
    return UserResponse.model_validate(user)


# ---------------------------------------------------------------------------
# OAuth2 Token Login (form data — compatible with Swagger UI)
# ---------------------------------------------------------------------------


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="OAuth2 login (form data)",
)
async def token_login(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Standard OAuth2 password flow. Used by Swagger UI 'Authorize' button."""
    user = await _get_user_by_username(form_data.username, db)
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated.",
        )

    user.last_login_at = datetime.now(tz=timezone.utc)
    await db.flush()

    # Store refresh token hash
    tokens = _make_token_response(user, settings)
    rt_payload = decode_token(tokens.refresh_token, expected_type="refresh")
    rt = RefreshToken(
        user_id=user.id,
        token_hash=hash_api_key(tokens.refresh_token),
        expires_at=datetime.now(tz=timezone.utc) + timedelta(days=settings.refresh_token_expire_days),
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )
    db.add(rt)
    await db.flush()

    logger.info("user_logged_in", user_id=str(user.id))
    return tokens


# ---------------------------------------------------------------------------
# JSON Login
# ---------------------------------------------------------------------------


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="JSON login",
)
async def json_login(
    payload: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Login with JSON body instead of form data."""
    return await token_login(
        request=request,
        form_data=OAuth2PasswordRequestForm(
            username=payload.username,
            password=payload.password,
            scope="",
            grant_type="password",
        ),
        db=db,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Refresh Token
# ---------------------------------------------------------------------------


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Refresh access token",
)
async def refresh_token(
    payload: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """
    Exchange a valid refresh token for a new access + refresh token pair.
    The old refresh token is revoked (token rotation).
    """
    rt_payload = decode_token(payload.refresh_token, expected_type="refresh")
    user_id = rt_payload.get("sub")

    # Verify stored refresh token
    token_hash = hash_api_key(payload.refresh_token)
    try:
        user_uuid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token subject format.",
        )
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == token_hash,
            RefreshToken.user_id == user_uuid,
            RefreshToken.is_revoked == False,
        )
    )
    stored_rt = result.scalar_one_or_none()

    if not stored_rt or stored_rt.expires_at < datetime.now(tz=timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token is invalid or expired.",
        )

    # Rotate: revoke old token
    stored_rt.is_revoked = True

    # Get user
    user_result = await db.execute(select(User).where(User.id == user_uuid))
    user = user_result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or deactivated.",
        )

    # Issue new tokens
    tokens = _make_token_response(user, settings)
    new_rt = RefreshToken(
        user_id=user.id,
        token_hash=hash_api_key(tokens.refresh_token),
        expires_at=datetime.now(tz=timezone.utc) + timedelta(days=settings.refresh_token_expire_days),
    )
    db.add(new_rt)
    await db.flush()

    logger.info("token_refreshed", user_id=str(user.id))
    return tokens


# ---------------------------------------------------------------------------
# Logout
# ---------------------------------------------------------------------------


@router.post(
    "/logout",
    response_model=SuccessResponse,
    summary="Revoke refresh token (logout)",
)
async def logout(
    payload: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SuccessResponse:
    """Revoke the provided refresh token. The access token remains valid until expiry."""
    token_hash = hash_api_key(payload.refresh_token)
    result = await db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    stored = result.scalar_one_or_none()
    if stored:
        stored.is_revoked = True
        await db.flush()

    logger.info("user_logged_out", user_id=str(current_user.id))
    return SuccessResponse(message="Successfully logged out.")


# ---------------------------------------------------------------------------
# Current User Profile
# ---------------------------------------------------------------------------


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user profile",
)
async def get_me(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    return UserResponse.model_validate(current_user)


# ---------------------------------------------------------------------------
# API Key Management
# ---------------------------------------------------------------------------


@router.post(
    "/api-keys",
    response_model=APIKeyResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new API key",
)
async def create_api_key(
    payload: APIKeyCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> APIKeyResponse:
    """
    Generate a new API key. The raw key is shown ONCE — store it securely.
    Only the hash is persisted in the database.
    """
    raw_key = generate_api_key(settings.api_key_length)
    key_hash = hash_api_key(raw_key)
    prefix = get_key_prefix(raw_key)

    expires_at = None
    if payload.expires_in_days:
        expires_at = datetime.now(tz=timezone.utc) + timedelta(days=payload.expires_in_days)

    db_key = APIKey(
        id=uuid.uuid4(),
        user_id=current_user.id,
        name=payload.name,
        key_hash=key_hash,
        key_prefix=prefix,
        is_active=True,
        expires_at=expires_at,
    )
    db.add(db_key)
    await db.flush()

    logger.info("api_key_created", user_id=str(current_user.id), key_id=str(db_key.id))

    response = APIKeyResponse.model_validate(db_key)
    response.key = raw_key  # Only returned here
    return response


@router.get(
    "/api-keys",
    response_model=List[APIKeyResponse],
    summary="List all API keys",
)
async def list_api_keys(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> List[APIKeyResponse]:
    result = await db.execute(
        select(APIKey).where(APIKey.user_id == current_user.id, APIKey.is_active == True)
    )
    keys = result.scalars().all()
    return [APIKeyResponse.model_validate(k) for k in keys]


@router.delete(
    "/api-keys/{key_id}",
    response_model=SuccessResponse,
    summary="Revoke an API key",
)
async def revoke_api_key(
    key_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SuccessResponse:
    result = await db.execute(
        select(APIKey).where(APIKey.id == key_id, APIKey.user_id == current_user.id)
    )
    key = result.scalar_one_or_none()
    if not key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        )
    key.is_active = False
    await db.flush()

    logger.info("api_key_revoked", key_id=str(key_id), user_id=str(current_user.id))
    return SuccessResponse(message="API key revoked successfully.")
