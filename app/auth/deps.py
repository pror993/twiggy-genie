"""Shared async authentication dependencies for REST and upcoming /mcp middleware."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Annotated

import psycopg
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.jwks import JWKSJWTVerifier, JWKSUnavailableError, TokenVerificationError
from app.db import get_db
from app.schemas.auth import AuthUser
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
) -> AuthUser:
    """Verify ES256 JWT off the event loop and load AuthUser via async Postgres."""
    try:
        claims = await verifier.verify_async(token)
    except JWKSUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication keys temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise _unauthorized(str(exc)) from exc

    user = await load_auth_user(conn, claims.user_id, email=claims.email)
    if user is None:
        raise _unauthorized("User profile not found.")
    return user


async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    conn: Annotated[psycopg.AsyncConnection, Depends(get_db)],
) -> AuthUser:
    """FastAPI dependency returning the authenticated AuthUser (401 on any auth failure)."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing bearer token.")
    verifier: JWKSJWTVerifier = request.app.state.jwt_verifier
    return await resolve_user_from_token(credentials.credentials, verifier, conn)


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
