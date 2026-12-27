"""Shared async authentication dependencies for REST, SSE, and /mcp middleware."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Annotated

import psycopg
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg_pool import AsyncConnectionPool

from app.auth.jwks import JWKSJWTVerifier, JWKSUnavailableError, TokenVerificationError
from app.db import get_db
from app.schemas.auth import AuthUser
from app.services.cache import CacheBackend, profile_cache_key
from app.services.profiles import load_auth_user

_bearer_scheme = HTTPBearer(auto_error=False)
_current_auth_user: ContextVar[AuthUser | None] = ContextVar("current_auth_user", default=None)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def resolve_user_from_token(
    token: str,
    verifier: JWKSJWTVerifier,
    conn: psycopg.AsyncConnection,
    *,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 20.0,
) -> AuthUser:
    """Verify ES256 JWT off the event loop and load AuthUser (with generation-guarded cache).

    Never caches missing profiles (None) or JWT email; refreshes `email` from the JWT claim.
    """
    try:
        claims = await verifier.verify_async(token)
    except JWKSUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication keys temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise _unauthorized(str(exc)) from exc

    key = profile_cache_key(claims.user_id)
    expected_gen: int | None = None
    if cache is not None:
        cached = cache.get(key)
        if isinstance(cached, AuthUser):
            return cached.model_copy(update={"email": claims.email})
        expected_gen = cache.get_generation(key)

    user = await load_auth_user(conn, claims.user_id, email=claims.email)
    if user is None:
        raise _unauthorized("User profile not found.")
    if cache is not None and expected_gen is not None:
        cache.set_if_generation(
            key,
            user.model_copy(update={"email": None}),
            cache_ttl_seconds,
            expected_gen,
        )
    return user


async def resolve_user_without_pinning(
    token: str,
    *,
    verifier: JWKSJWTVerifier,
    pool: AsyncConnectionPool,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 20.0,
) -> AuthUser:
    """Resolve AuthUser checking cache BEFORE borrowing a Session pooler connection."""
    try:
        claims = await verifier.verify_async(token)
    except JWKSUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication keys temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise _unauthorized(str(exc)) from exc

    key = profile_cache_key(claims.user_id)
    expected_gen: int | None = None
    if cache is not None:
        cached = cache.get(key)
        if isinstance(cached, AuthUser):
            return cached.model_copy(update={"email": claims.email})
        expected_gen = cache.get_generation(key)

    async with pool.connection() as conn:
        user = await load_auth_user(conn, claims.user_id, email=claims.email)
    if user is None:
        raise _unauthorized("User profile not found.")
    if cache is not None and expected_gen is not None:
        cache.set_if_generation(
            key,
            user.model_copy(update={"email": None}),
            cache_ttl_seconds,
            expected_gen,
        )
    return user


async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    conn: Annotated[psycopg.AsyncConnection, Depends(get_db)],
) -> AuthUser:
    """FastAPI dependency returning cached/loaded AuthUser (401 on auth failure)."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing bearer token.")
    verifier: JWKSJWTVerifier = request.app.state.jwt_verifier
    cache: CacheBackend | None = getattr(request.app.state, "cache", None)
    ttl = getattr(request.app.state.settings, "profile_cache_ttl_seconds", 20.0)
    return await resolve_user_from_token(
        credentials.credentials,
        verifier,
        conn,
        cache=cache,
        cache_ttl_seconds=ttl,
    )


async def get_fresh_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    conn: Annotated[psycopg.AsyncConnection, Depends(get_db)],
) -> AuthUser:
    """Bypass profile cache on safety-critical writes (cart, preview, place_order, profile)."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing bearer token.")
    return await resolve_user_from_token(
        credentials.credentials,
        request.app.state.jwt_verifier,
        conn,
        cache=None,
    )


async def get_bearer_user_for_stream(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> tuple[AuthUser, str]:
    """Authenticate an SSE request without pinning a DB connection across the stream."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing bearer token.")
    cache: CacheBackend | None = getattr(request.app.state, "cache", None)
    ttl = getattr(request.app.state.settings, "profile_cache_ttl_seconds", 20.0)
    user = await resolve_user_without_pinning(
        credentials.credentials,
        verifier=request.app.state.jwt_verifier,
        pool=request.app.state.db_pool,
        cache=cache,
        cache_ttl_seconds=ttl,
    )
    return user, credentials.credentials


def set_current_user(user: AuthUser) -> Token[AuthUser | None]:
    """Bind the authenticated user into the current async context (for /mcp middleware)."""
    return _current_auth_user.set(user)


def reset_current_user(token: Token[AuthUser | None]) -> None:
    """Restore the previous ContextVar state after an /mcp request completes."""
    _current_auth_user.reset(token)


@contextmanager
def bind_current_user(user: AuthUser) -> Iterator[AuthUser]:
    """Context manager binding `user` for the duration of an /mcp request."""
    token = set_current_user(user)
    try:
        yield user
    finally:
        reset_current_user(token)


def get_mcp_current_user() -> AuthUser:
    """Retrieve the authenticated user inside /mcp tool handlers."""
    user = _current_auth_user.get()
    if user is None:
        raise _unauthorized("Authentication required.")
    return user
