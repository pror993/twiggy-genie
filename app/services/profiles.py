"""Async Postgres persistence helpers for user profiles and allergen preferences."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

import psycopg

from app.schemas.auth import AuthUser


async def load_auth_user(
    conn: psycopg.AsyncConnection,
    user_id: UUID,
    email: str | None = None,
) -> AuthUser | None:
    """Load a user's safety profile and canonical allergen codes in one query."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                p.id,
                p.city,
                p.address,
                p.lat,
                p.lng,
                p.diet,
                p.default_budget,
                p.is_eval,
                COALESCE(
                    array_agg(ua.allergen_code ORDER BY ua.allergen_code)
                    FILTER (WHERE ua.allergen_code IS NOT NULL),
                    '{}'
                ) AS allergens
            FROM public.user_profiles p
            LEFT JOIN public.user_allergens ua ON ua.user_id = p.id
            WHERE p.id = %s
            GROUP BY p.id
            """,
            (user_id,),
        )
        row = await cur.fetchone()

    if row is None:
        return None
    return AuthUser(
        id=row[0],
        email=email,
        city=row[1],
        address=row[2],
        lat=row[3],
        lng=row[4],
        diet=row[5],
        default_budget=row[6],
        is_eval=row[7],
        allergens=tuple(row[8]),
    )


async def create_profile(
    conn: psycopg.AsyncConnection,
    *,
    user_id: UUID,
    city: str,
    diet: str,
    allergens: Sequence[str],
    default_budget: int,
    address: str | None,
    lat: float | None,
    lng: float | None,
    is_eval: bool = False,
    email: str | None = None,
) -> AuthUser:
    """Insert user_profiles and user_allergens atomically."""
    async with conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO public.user_profiles (
                id, city, address, lat, lng, diet, default_budget, is_eval
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (user_id, city, address, lat, lng, diet, default_budget, is_eval),
        )
        if allergens:
            await cur.executemany(
                """
                INSERT INTO public.user_allergens (user_id, allergen_code)
                VALUES (%s, %s)
                """,
                [(user_id, code) for code in allergens],
            )
    return AuthUser(
        id=user_id,
        email=email,
        city=city,
        address=address,
        lat=lat,
        lng=lng,
        diet=diet,
        allergens=tuple(sorted(set(allergens))),
        default_budget=default_budget,
        is_eval=is_eval,
    )


async def update_profile(
    conn: psycopg.AsyncConnection,
    *,
    user_id: UUID,
    city: str,
    address: str | None,
    lat: float | None,
    lng: float | None,
    diet: str,
    default_budget: int,
    allergens: Sequence[str] | None,
    email: str | None = None,
) -> AuthUser:
    """Update user_profiles (and replace user_allergens when provided) atomically."""
    async with conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            """
            UPDATE public.user_profiles
            SET city = %s,
                address = %s,
                lat = %s,
                lng = %s,
                diet = %s,
                default_budget = %s
            WHERE id = %s
            """,
            (city, address, lat, lng, diet, default_budget, user_id),
        )
        if cur.rowcount != 1:
            raise LookupError("User profile not found.")
        if allergens is not None:
            await cur.execute(
                "DELETE FROM public.user_allergens WHERE user_id = %s",
                (user_id,),
            )
            if allergens:
                await cur.executemany(
                    """
                    INSERT INTO public.user_allergens (user_id, allergen_code)
                    VALUES (%s, %s)
                    """,
                    [(user_id, code) for code in allergens],
                )
    loaded = await load_auth_user(conn, user_id, email=email)
    if loaded is None:
        raise LookupError("User profile not found after update.")
    return loaded
