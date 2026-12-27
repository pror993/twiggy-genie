"""Shared async authentication dependencies for REST, SSE, and /mcp middleware."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg_pool import AsyncConnectionPool

from app.auth.jwks import (
    JWKSJWTVerifier,
    JWKSUnavailableError,
    TokenVerificationError,
    VerifiedClaims,
)
from app.schemas.auth import AuthUser
from app.services.cache import CacheBackend, profile_cache_key
from app.services.profiles import load_auth_user

_bearer_scheme = HTTPBearer(auto_error=False)
_current_auth_user: ContextVar[AuthUser | None] = ContextVar("current_auth_user", default=None)


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_bearer(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> str:
    """Return the raw bearer token or raise 401."""
    if credentials is None or not credentials.credentials:
        raise unauthorized("Missing bearer token.")
    return credentials.credentials


BearerToken = Annotated[str, Depends(require_bearer)]


async def verify_claims(token: str, verifier: JWKSJWTVerifier) -> VerifiedClaims:
    """Verify a JWT, mapping failures to 401 and an unreachable JWKS endpoint to 503."""
    try:
        return await verifier.verify_async(token)
    except JWKSUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication keys temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise unauthorized(str(exc)) from exc


async def resolve_user(
    token: str,
    *,
    verifier: JWKSJWTVerifier,
    pool: AsyncConnectionPool,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 20.0,
) -> AuthUser:
    """Verify the JWT and load AuthUser, borrowing a pooled connection only on a cache miss.

    The connection is returned before the caller proceeds, so streaming responses never pin
    one and service transactions always start on an idle connection. Missing profiles and
    JWT emails are never cached.
    """
    claims = await verify_claims(token, verifier)
    key = profile_cache_key(claims.user_id)
    generation = (0, 0)
    if cache is not None:
        cached = cache.get(key)
        if isinstance(cached, AuthUser):
            return cached.model_copy(update={"email": claims.email})
        generation = cache.get_generation(key)

    async with pool.connection() as conn:
        user = await load_auth_user(conn, claims.user_id, email=claims.email)
    if user is None:
        raise unauthorized("User profile not found.")
    if cache is not None:
        cache.set_if_generation(
            key, user.model_copy(update={"email": None}), cache_ttl_seconds, generation
        )
    return user


async def get_current_user(request: Request, token: BearerToken) -> AuthUser:
    """Return the authenticated user, served from the short-TTL profile cache when warm."""
    state = request.app.state
    return await resolve_user(
        token,
        verifier=state.jwt_verifier,
        pool=state.db_pool,
        cache=state.cache,
        cache_ttl_seconds=state.settings.profile_cache_ttl_seconds,
    )


async def get_fresh_current_user(request: Request, token: BearerToken) -> AuthUser:
    """Return the authenticated user straight from Postgres, for safety-critical writes."""
    state = request.app.state
    return await resolve_user(token, verifier=state.jwt_verifier, pool=state.db_pool)


CurrentUser = Annotated[AuthUser, Depends(get_current_user)]
FreshCurrentUser = Annotated[AuthUser, Depends(get_fresh_current_user)]


@contextmanager
def bind_current_user(user: AuthUser) -> Iterator[None]:
    """Bind `user` for the duration of an /mcp request."""
    token = _current_auth_user.set(user)
    try:
        yield
    finally:
        _current_auth_user.reset(token)


def get_mcp_current_user() -> AuthUser:
    """Return the authenticated user inside /mcp tool handlers."""
    user = _current_auth_user.get()
    if user is None:
        raise unauthorized("Authentication required.")
    return user
