"""Authenticated user profile read/update endpoints."""

from __future__ import annotations

from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.deps import get_current_user
from app.db import get_db
from app.schemas.auth import AuthUser, ProfileResponse, ProfileUpdateRequest
from app.services.allergens import normalize_and_validate_allergens, normalize_city
from app.services.profiles import update_profile

router = APIRouter(prefix="/api", tags=["profile"])


@router.get("/profile", response_model=ProfileResponse)
async def get_profile(
    user: Annotated[AuthUser, Depends(get_current_user)],
) -> ProfileResponse:
    """Return the authenticated user's profile (including lat/lng for map pins)."""
    return ProfileResponse.from_auth_user(user)


@router.patch("/profile", response_model=ProfileResponse)
async def patch_profile(
    payload: ProfileUpdateRequest,
    user: Annotated[AuthUser, Depends(get_current_user)],
    conn: Annotated[psycopg.AsyncConnection, Depends(get_db)],
) -> ProfileResponse:
    """Update profile fields while distinguishing omitted fields from explicit null."""
    fields = payload.model_fields_set

    city = user.city
    if "city" in fields and payload.city is not None:
        try:
            city = normalize_city(payload.city)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    allergens: list[str] | None = None
    if "allergens" in fields and payload.allergens is not None:
        try:
            allergens = await normalize_and_validate_allergens(conn, payload.allergens)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    address = user.address
    if "address" in fields:
        address = payload.address.strip() if payload.address is not None else None

    lat = payload.lat if "lat" in fields else user.lat
    lng = payload.lng if "lng" in fields else user.lng
    if (lat is None) != (lng is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="lat and lng must both be set or both be null.",
        )

    diet = payload.diet if "diet" in fields and payload.diet is not None else user.diet
    budget = (
        payload.budget
        if "budget" in fields and payload.budget is not None
        else user.default_budget
    )

    updated = await update_profile(
        conn,
        user_id=user.id,
        city=city,
        address=address,
        lat=lat,
        lng=lng,
        diet=diet,
        default_budget=budget,
        allergens=allergens,
        email=user.email,
    )
    return ProfileResponse.from_auth_user(updated)
