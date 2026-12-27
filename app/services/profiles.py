"""Async Postgres persistence helpers for user profiles and allergen preferences."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import psycopg

from app.schemas.auth import AuthUser
from app.services.allergens import normalize_and_validate_allergens
from app.services.cache import CacheBackend, profile_cache_key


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
    cache: CacheBackend | None = None,
) -> AuthUser:
    """Update user_profiles (and replace user_allergens when provided) atomically.

    Invalidates the profile cache strictly AFTER the transaction commits.
    """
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
    if cache is not None:
        cache.delete(profile_cache_key(user_id))
    loaded = await load_auth_user(conn, user_id, email=email)
    if loaded is None:
        raise LookupError("User profile not found after update.")
    return loaded


async def patch_profile_atomic(
    conn: psycopg.AsyncConnection,
    *,
    user_id: UUID,
    updates: dict[str, Any],
    email: str | None = None,
    cache: CacheBackend | None = None,
) -> AuthUser:
    """Atomically lock, merge, validate, and update a profile; invalidate cache post-commit.

    Callers should pass a fresh IDLE connection so `conn.transaction()` issues a real
    Postgres COMMIT (not a savepoint) before cache invalidation runs.
    """
    async with conn.transaction():
        normalized_allergens: list[str] | None = None
        if "allergens" in updates and updates["allergens"] is not None:
            normalized_allergens = await normalize_and_validate_allergens(
                conn, updates["allergens"]
            )

        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT city, address, lat, lng, diet, default_budget, is_eval
                FROM public.user_profiles
                WHERE id = %s
                FOR UPDATE
                """,
                (user_id,),
            )
            current = await cur.fetchone()
            if current is None:
                raise LookupError("User profile not found.")

            city = updates.get("city", current[0])
            address = updates["address"] if "address" in updates else current[1]
            lat = updates["lat"] if "lat" in updates else current[2]
            lng = updates["lng"] if "lng" in updates else current[3]
            diet = updates.get("diet", current[4])
            default_budget = updates.get("default_budget", current[5])
            is_eval = bool(current[6])

            if (lat is None) != (lng is None):
                raise ValueError("lat and lng must both be set or both be null.")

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
            if normalized_allergens is not None:
                await cur.execute(
                    "DELETE FROM public.user_allergens WHERE user_id = %s",
                    (user_id,),
                )
                if normalized_allergens:
                    await cur.executemany(
                        """
                        INSERT INTO public.user_allergens (user_id, allergen_code)
                        VALUES (%s, %s)
                        """,
                        [(user_id, code) for code in normalized_allergens],
                    )
                final_allergens = tuple(normalized_allergens)
            else:
                await cur.execute(
                    """
                    SELECT allergen_code
                    FROM public.user_allergens
                    WHERE user_id = %s
                    ORDER BY allergen_code
                    """,
                    (user_id,),
                )
                final_allergens = tuple(row[0] for row in await cur.fetchall())

    # Cache invalidation executes strictly AFTER conn.transaction() exits.
    if cache is not None:
        cache.delete(profile_cache_key(user_id))

    return AuthUser(
        id=user_id,
        email=email,
        city=city,
        address=address,
        lat=lat,
        lng=lng,
        diet=diet,
        allergens=final_allergens,
        default_budget=default_budget,
        is_eval=is_eval,
    )
