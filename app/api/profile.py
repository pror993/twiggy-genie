"""Authenticated user profile read/update endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.auth.deps import BearerToken, CurrentUser, unauthorized, verify_claims
from app.schemas.auth import ProfileResponse, ProfileUpdateRequest
from app.services.allergens import normalize_city
from app.services.profiles import patch_profile_atomic

router = APIRouter(prefix="/api", tags=["profile"])


def _to_profile_updates(payload: ProfileUpdateRequest) -> dict[str, Any]:
    """Map explicitly sent request fields to normalized user_profiles values."""
    updates = payload.model_dump(exclude_unset=True)
    if "city" in updates:
        updates["city"] = normalize_city(updates["city"])
    if "budget" in updates:
        updates["default_budget"] = updates.pop("budget")
    return updates


@router.get("/profile")
async def get_profile(user: CurrentUser) -> ProfileResponse:
    """Return the authenticated user's profile (including lat/lng for map pins)."""
    return ProfileResponse.from_auth_user(user)


@router.patch("/profile")
async def patch_profile(
    request: Request,
    payload: ProfileUpdateRequest,
    token: BearerToken,
) -> ProfileResponse:
    """Update the profile atomically and invalidate its cache entry after commit."""
    state = request.app.state
    claims = await verify_claims(token, state.jwt_verifier)
    try:
        updates = _to_profile_updates(payload)
        async with state.db_pool.connection() as conn:
            updated = await patch_profile_atomic(
                conn,
                user_id=claims.user_id,
                updates=updates,
                email=claims.email,
                cache=state.cache,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except LookupError as exc:
        raise unauthorized(str(exc)) from exc

    return ProfileResponse.from_auth_user(updated)
