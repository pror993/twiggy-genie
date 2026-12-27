"""Authenticated user profile read/update endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.deps import get_current_user
from app.auth.jwks import JWKSJWTVerifier, JWKSUnavailableError, TokenVerificationError
from app.schemas.auth import AuthUser, ProfileResponse, ProfileUpdateRequest
from app.services.allergens import normalize_city
from app.services.cache import CacheBackend
from app.services.profiles import patch_profile_atomic

router = APIRouter(prefix="/api", tags=["profile"])
_bearer_scheme = HTTPBearer(auto_error=False)


@router.get("/profile", response_model=ProfileResponse)
async def get_profile(
    user: Annotated[AuthUser, Depends(get_current_user)],
) -> ProfileResponse:
    """Return the authenticated user's profile (including lat/lng for map pins)."""
    return ProfileResponse.from_auth_user(user)


@router.patch("/profile", response_model=ProfileResponse)
async def patch_profile(
    request: Request,
    payload: ProfileUpdateRequest,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> ProfileResponse:
    """Update profile atomically on a dedicated IDLE connection; invalidate cache post-commit."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    verifier: JWKSJWTVerifier = request.app.state.jwt_verifier
    try:
        claims = await verifier.verify_async(credentials.credentials)
    except JWKSUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication keys temporarily unavailable.",
        ) from exc
    except TokenVerificationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    fields = payload.model_fields_set
    updates: dict[str, object] = {}
    if "city" in fields and payload.city is not None:
        try:
            updates["city"] = normalize_city(payload.city)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
    if "address" in fields:
        updates["address"] = payload.address.strip() if payload.address is not None else None
    if "lat" in fields:
        updates["lat"] = payload.lat
    if "lng" in fields:
        updates["lng"] = payload.lng
    if "diet" in fields and payload.diet is not None:
        updates["diet"] = payload.diet
    if "budget" in fields and payload.budget is not None:
        updates["default_budget"] = payload.budget
    if "allergens" in fields and payload.allergens is not None:
        updates["allergens"] = payload.allergens

    pool = request.app.state.db_pool
    cache: CacheBackend | None = getattr(request.app.state, "cache", None)
    try:
        # Dedicated pool connection (starts IDLE) guarantees conn.transaction() executes a real
        # Postgres COMMIT — not a savepoint — strictly before cache invalidation.
        async with pool.connection() as conn:
            updated = await patch_profile_atomic(
                conn,
                user_id=claims.user_id,
                updates=updates,
                email=claims.email,
                cache=cache,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return ProfileResponse.from_auth_user(updated)
