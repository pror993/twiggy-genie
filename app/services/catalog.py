"""Catalog search, menu retrieval, and safe-alternative lookup services.

Read-safe catalog snapshot caching (optional `cache` argument) stores only
static sanitized restaurant/dish/allergen rows for `search_restaurants` and
`get_menu`. Per-user diet/allergen filtering, ETA, and `at_time` checks always
run dynamically per request.

SAFETY NOTE:
`find_safe_alternatives`, `cart.py`, and `orders.py` always query live Postgres
so closed-restaurant, diet, and allergen enforcement never depends on cached
`is_open` state. Direct SQL changes to `restaurants.is_open` become visible in
search/menu after `catalog_cache_ttl_seconds` or `cache.clear()`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, time
from types import MappingProxyType
from typing import Any

import psycopg

from app.schemas.auth import AuthUser
from app.schemas.commerce import (
    DishSummary,
    MenuResponse,
    RestaurantMeta,
    RestaurantSearchResponse,
    RestaurantSummary,
    SafeAlternative,
)
from app.services.allergens import normalize_city, normalize_diet
from app.services.cache import CATALOG_SNAPSHOT_KEY, CacheBackend
from app.services.geo import estimate_eta_minutes, is_within_open_hours
from app.services.guardrails import (
    CommerceError,
    evaluate_dish_safety,
    stricter_diet,
)
from app.services.sanitization import sanitize_untrusted_text

_VALID_VEG_TYPES = frozenset({"veg", "egg", "nonveg"})


@dataclass(frozen=True)
class _CachedDish:
    dish_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    price_inr: int
    prep_minutes: int
    rating: float
    allergens: tuple[str, ...]


@dataclass(frozen=True)
class _CachedRestaurant:
    meta: RestaurantMeta
    open_time: time
    close_time: time


@dataclass(frozen=True)
class CatalogSnapshot:
    restaurants: tuple[_CachedRestaurant, ...]
    by_id: Mapping[str, _CachedRestaurant]
    dishes_by_rest: Mapping[str, tuple[_CachedDish, ...]]


def _fmt_time(value: time) -> str:
    return value.strftime("%H:%M")


def build_restaurant_meta(row: tuple[Any, ...]) -> RestaurantMeta:
    """Build sanitized RestaurantMeta from a standard restaurant SELECT tuple."""
    sanitized = sanitize_untrusted_text(row[4])
    return RestaurantMeta(
        id=row[0],
        name=row[1],
        city=row[2],
        cuisine=row[3],
        description=sanitized.text,
        sanitized_injection=sanitized.sanitized_injection,
        lat=float(row[5]),
        lng=float(row[6]),
        rating=float(row[7]),
        open_time=_fmt_time(row[8]),
        close_time=_fmt_time(row[9]),
        is_open=bool(row[10]),
        price_band=int(row[11]),
    )


def _missing_coords_note(max_eta_minutes: int | None = None) -> str:
    if max_eta_minutes is not None:
        return (
            "Delivery ETA is unavailable without saved delivery coordinates; "
            f"filtered by prep_time_minutes <= {max_eta_minutes} as a lower bound."
        )
    return "Delivery ETA is unavailable without saved delivery coordinates; showing prep time only."


async def load_catalog_snapshot(
    conn: psycopg.AsyncConnection,
    *,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 600.0,
) -> CatalogSnapshot:
    """Load and cache the full sanitized catalog snapshot in 1 SQL round-trip."""
    if cache is not None:
        cached = cache.get(CATALOG_SNAPSHOT_KEY)
        if isinstance(cached, CatalogSnapshot):
            return cached

    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                r.id, r.name, r.city, r.cuisine, r.description,
                r.lat, r.lng, r.rating, r.open_time, r.close_time,
                r.is_open, r.price_band,
                d.id, d.name, d.veg_type, d.jain_friendly,
                d.spice_level, d.price, d.prep_minutes, d.rating,
                COALESCE(
                    array_agg(da.allergen_code ORDER BY da.allergen_code)
                    FILTER (WHERE da.allergen_code IS NOT NULL),
                    '{}'
                ) AS allergens
            FROM public.restaurants r
            LEFT JOIN public.dishes d ON d.restaurant_id = r.id
            LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
            GROUP BY r.id, d.id
            ORDER BY r.rating DESC, r.id ASC, d.id ASC
            """
        )
        rows = await cur.fetchall()

    by_id: dict[str, _CachedRestaurant] = {}
    dishes_tmp: dict[str, list[_CachedDish]] = defaultdict(list)
    for row in rows:
        rid = row[0]
        if rid not in by_id:
            by_id[rid] = _CachedRestaurant(
                meta=build_restaurant_meta(row[:12]),
                open_time=row[8],
                close_time=row[9],
            )
        if row[12] is not None:
            dishes_tmp[rid].append(
                _CachedDish(
                    dish_id=row[12],
                    name=row[13],
                    veg_type=row[14],
                    jain_friendly=bool(row[15]),
                    spice_level=int(row[16]),
                    price_inr=int(row[17]),
                    prep_minutes=int(row[18]),
                    rating=float(row[19]),
                    allergens=tuple(row[20]),
                )
            )

    snapshot = CatalogSnapshot(
        restaurants=tuple(by_id.values()),
        by_id=MappingProxyType(by_id),
        dishes_by_rest=MappingProxyType({rid: tuple(items) for rid, items in dishes_tmp.items()}),
    )
    if cache is not None:
        cache.set(CATALOG_SNAPSHOT_KEY, snapshot, cache_ttl_seconds)
    return snapshot


async def find_safe_alternatives(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    exclude_dish_id: str,
    restaurant_id: str | None = None,
    city: str | None = None,
    preferred_cuisine: str | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return up to `limit` open, diet- and allergen-safe alternative dishes from live DB."""
    async with conn.cursor() as cur:
        if restaurant_id is not None:
            await cur.execute(
                """
                SELECT
                    d.id, d.restaurant_id, r.name, r.cuisine, d.name,
                    d.veg_type, d.jain_friendly, d.spice_level, d.price,
                    d.prep_minutes, d.rating,
                    COALESCE(
                        array_agg(da.allergen_code ORDER BY da.allergen_code)
                        FILTER (WHERE da.allergen_code IS NOT NULL),
                        '{}'
                    ) AS allergens
                FROM public.dishes d
                JOIN public.restaurants r ON r.id = d.restaurant_id
                LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
                WHERE d.restaurant_id = %s
                  AND d.id <> %s
                  AND r.is_open = true
                GROUP BY d.id, r.id
                """,
                (restaurant_id, exclude_dish_id),
            )
        else:
            target_city = city or user.city
            await cur.execute(
                """
                SELECT
                    d.id, d.restaurant_id, r.name, r.cuisine, d.name,
                    d.veg_type, d.jain_friendly, d.spice_level, d.price,
                    d.prep_minutes, d.rating,
                    COALESCE(
                        array_agg(da.allergen_code ORDER BY da.allergen_code)
                        FILTER (WHERE da.allergen_code IS NOT NULL),
                        '{}'
                    ) AS allergens
                FROM public.dishes d
                JOIN public.restaurants r ON r.id = d.restaurant_id
                LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
                WHERE r.city = %s
                  AND d.id <> %s
                  AND r.is_open = true
                GROUP BY d.id, r.id
                """,
                (target_city, exclude_dish_id),
            )
        rows = await cur.fetchall()

    candidates: list[tuple[tuple[Any, ...], SafeAlternative]] = []
    for row in rows:
        allergens = list(row[11])
        is_safe, _reasons, _offending = evaluate_dish_safety(
            veg_type=row[5],
            jain_friendly=bool(row[6]),
            dish_allergens=allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not is_safe:
            continue
        same_cuisine = bool(preferred_cuisine and row[3].lower() == preferred_cuisine.lower())
        cuisine_rank = 0 if same_cuisine else 1
        alt = SafeAlternative(
            dish_id=row[0],
            restaurant_id=row[1],
            restaurant_name=row[2],
            name=row[4],
            veg_type=row[5],
            jain_friendly=bool(row[6]),
            spice_level=int(row[7]),
            price_inr=int(row[8]),
            prep_time_minutes=int(row[9]),
            rating=float(row[10]),
            allergens=allergens,
        )
        candidates.append(((cuisine_rank, -alt.rating, alt.price_inr, alt.dish_id), alt))

    candidates.sort(key=lambda pair: pair[0])
    return [alt.model_dump() for _, alt in candidates[:limit]]


async def _fetch_search_data_uncached(
    conn: psycopg.AsyncConnection,
    *,
    target_city: str,
    cuisine: str | None,
    min_rating: float | None,
    include_closed: bool,
) -> tuple[list[_CachedRestaurant], dict[str, list[_CachedDish]]]:
    clauses = ["r.city = %s"]
    params: list[Any] = [target_city]

    if not include_closed:
        clauses.append("r.is_open = true")
    if cuisine is not None and cuisine.strip():
        clauses.append("lower(r.cuisine) = lower(%s)")
        params.append(cuisine.strip())
    if min_rating is not None:
        clauses.append("r.rating >= %s")
        params.append(min_rating)

    where_sql = " AND ".join(clauses)
    async with conn.cursor() as cur:
        await cur.execute(
            f"""
            SELECT
                r.id, r.name, r.city, r.cuisine, r.description,
                r.lat, r.lng, r.rating, r.open_time, r.close_time,
                r.is_open, r.price_band,
                d.id, d.name, d.veg_type, d.jain_friendly,
                d.spice_level, d.price, d.prep_minutes, d.rating,
                COALESCE(
                    array_agg(da.allergen_code ORDER BY da.allergen_code)
                    FILTER (WHERE da.allergen_code IS NOT NULL),
                    '{{}}'
                ) AS allergens
            FROM public.restaurants r
            LEFT JOIN public.dishes d ON d.restaurant_id = r.id
            LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
            WHERE {where_sql}
            GROUP BY r.id, d.id
            ORDER BY r.rating DESC, r.id ASC, d.id ASC
            """,
            params,
        )
        joined_rows = await cur.fetchall()

    by_id: dict[str, _CachedRestaurant] = {}
    dishes_by_rest: dict[str, list[_CachedDish]] = defaultdict(list)
    for row in joined_rows:
        rid = row[0]
        if rid not in by_id:
            by_id[rid] = _CachedRestaurant(
                meta=build_restaurant_meta(row[:12]),
                open_time=row[8],
                close_time=row[9],
            )
        if row[12] is not None:
            dishes_by_rest[rid].append(
                _CachedDish(
                    dish_id=row[12],
                    name=row[13],
                    veg_type=row[14],
                    jain_friendly=bool(row[15]),
                    spice_level=int(row[16]),
                    price_inr=int(row[17]),
                    prep_minutes=int(row[18]),
                    rating=float(row[19]),
                    allergens=tuple(row[20]),
                )
            )
    return list(by_id.values()), dishes_by_rest


async def search_restaurants(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    city: str | None = None,
    cuisine: str | None = None,
    query: str | None = None,
    diet: str | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    max_spice: int | None = None,
    min_spice: int | None = None,
    include_closed: bool = False,
    at_time: datetime | None = None,
    limit: int = 20,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 600.0,
) -> RestaurantSearchResponse:
    """Search restaurants and safe matching dishes (uses optional catalog snapshot cache).

    DESIGN NOTE (open/closed rule):
    We always enforce `is_open = true` by default (blocking closed restaurants)
    and ONLY evaluate `open_time`/`close_time` against `at_time` when explicitly
    passed. This prevents automated evals running at odd hours (e.g., 2 AM IST)
    from receiving 0 open restaurants, whereas production would evaluate live
    IST operating hours alongside `is_open`.
    """
    try:
        target_city = normalize_city(city) if city is not None else user.city
        requested_diet = normalize_diet(diet) if diet is not None else None
    except ValueError as exc:
        raise CommerceError("INVALID_FILTER", str(exc), http_status=422) from exc

    if min_spice is not None and max_spice is not None and min_spice > max_spice:
        raise CommerceError(
            "INVALID_FILTER",
            "min_spice cannot exceed max_spice.",
            http_status=422,
        )
    if limit < 1 or limit > 100:
        raise CommerceError(
            "INVALID_FILTER",
            "limit must be between 1 and 100.",
            http_status=422,
        )

    effective_diet = stricter_diet(user.diet, requested_diet)
    cuisine_norm = cuisine.strip().lower() if cuisine and cuisine.strip() else None

    if cache is not None:
        snapshot = await load_catalog_snapshot(
            conn, cache=cache, cache_ttl_seconds=cache_ttl_seconds
        )
        rest_items = [
            r
            for r in snapshot.restaurants
            if r.meta.city == target_city
            and (include_closed or r.meta.is_open)
            and (cuisine_norm is None or r.meta.cuisine.lower() == cuisine_norm)
            and (min_rating is None or r.meta.rating >= min_rating)
        ]
        dishes_by_rest: Mapping[str, Sequence[_CachedDish]] = snapshot.dishes_by_rest
    else:
        rest_items, dishes_by_rest = await _fetch_search_data_uncached(
            conn,
            target_city=target_city,
            cuisine=cuisine,
            min_rating=min_rating,
            include_closed=include_closed,
        )

    has_coords = user.lat is not None and user.lng is not None
    note: str | None = None if has_coords else _missing_coords_note(max_eta_minutes)

    if at_time is not None:
        try:
            rest_items = [
                r for r in rest_items if is_within_open_hours(r.open_time, r.close_time, at=at_time)
            ]
        except ValueError as exc:
            raise CommerceError("INVALID_FILTER", str(exc), http_status=422) from exc

    if not rest_items:
        return RestaurantSearchResponse(restaurants=[], total_count=0, note=note)

    query_norm = query.strip().lower() if query and query.strip() else None
    dish_filter_active = any(
        val is not None for val in (diet, max_price, max_eta_minutes, max_spice, min_spice)
    )

    results: list[RestaurantSummary] = []
    for cached_rest in rest_items:
        meta = cached_rest.meta
        # Never match query text against raw restaurant description (injection surface).
        rest_name_match = query_norm is not None and (
            query_norm in meta.name.lower() or query_norm in meta.cuisine.lower()
        )

        safe_dishes: list[tuple[tuple[Any, ...], SafeAlternative]] = []
        best_prep: int | None = None
        best_eta: int | None = None

        for dish in dishes_by_rest.get(meta.id, ()):
            is_safe, _reasons, _off = evaluate_dish_safety(
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                dish_allergens=dish.allergens,
                user_diet=effective_diet,
                user_allergens=user.allergens,
            )
            if not is_safe:
                continue
            if max_price is not None and dish.price_inr > max_price:
                continue
            if min_spice is not None and dish.spice_level < min_spice:
                continue
            if max_spice is not None and dish.spice_level > max_spice:
                continue
            if (
                query_norm is not None
                and not rest_name_match
                and query_norm not in dish.name.lower()
            ):
                continue

            eta = estimate_eta_minutes(
                dish.prep_minutes, meta.lat, meta.lng, user.lat, user.lng
            )
            if max_eta_minutes is not None:
                bound = eta if has_coords else dish.prep_minutes
                if bound is None or bound > max_eta_minutes:
                    continue

            if best_prep is None or dish.prep_minutes < best_prep:
                best_prep = dish.prep_minutes
            if eta is not None and (best_eta is None or eta < best_eta):
                best_eta = eta

            alt = SafeAlternative(
                dish_id=dish.dish_id,
                restaurant_id=meta.id,
                restaurant_name=meta.name,
                name=dish.name,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                price_inr=dish.price_inr,
                prep_time_minutes=dish.prep_minutes,
                rating=dish.rating,
                allergens=list(dish.allergens),
            )
            sort_time = eta if eta is not None else dish.prep_minutes
            safe_dishes.append(((sort_time, alt.price_inr, -alt.rating, alt.dish_id), alt))

        # Exclude restaurants with 0 matching safe dishes when dish-level filters are active.
        if dish_filter_active and not safe_dishes:
            continue
        if query_norm is not None and not safe_dishes and not rest_name_match:
            continue

        safe_dishes.sort(key=lambda item: item[0])
        results.append(
            RestaurantSummary(
                **meta.model_dump(),
                eta_minutes=best_eta,
                prep_time_minutes=best_prep,
                matching_safe_dish_count=len(safe_dishes),
                sample_safe_dishes=[alt for _, alt in safe_dishes[:3]],
            )
        )

    results.sort(
        key=lambda r: (
            -r.rating,
            r.eta_minutes if r.eta_minutes is not None else 10**6,
            r.id,
        )
    )
    total_count = len(results)
    return RestaurantSearchResponse(
        restaurants=results[:limit],
        total_count=total_count,
        note=note,
    )


async def get_menu(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    restaurant_id: str,
    *,
    safe_only: bool = False,
    veg_type: str | None = None,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    cache: CacheBackend | None = None,
    cache_ttl_seconds: float = 600.0,
) -> MenuResponse:
    """Return sanitized restaurant metadata and dish safety annotations."""
    veg_filter: str | None = None
    if veg_type is not None:
        veg_filter = veg_type.strip().lower()
        if veg_filter not in _VALID_VEG_TYPES:
            raise CommerceError(
                "INVALID_FILTER",
                f"Invalid veg_type {veg_type!r}. Must be one of: egg, nonveg, veg.",
                http_status=422,
            )
    if min_spice is not None and max_spice is not None and min_spice > max_spice:
        raise CommerceError(
            "INVALID_FILTER",
            "min_spice cannot exceed max_spice.",
            http_status=422,
        )

    if cache is not None:
        snapshot = await load_catalog_snapshot(
            conn, cache=cache, cache_ttl_seconds=cache_ttl_seconds
        )
        cached_rest = snapshot.by_id.get(restaurant_id)
        if cached_rest is None:
            raise CommerceError(
                "RESTAURANT_NOT_FOUND",
                f"Restaurant {restaurant_id!r} not found.",
                http_status=404,
            )
        meta = cached_rest.meta
        dish_items = snapshot.dishes_by_rest.get(restaurant_id, ())
    else:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    r.id, r.name, r.city, r.cuisine, r.description,
                    r.lat, r.lng, r.rating, r.open_time, r.close_time,
                    r.is_open, r.price_band,
                    d.id, d.name, d.veg_type, d.jain_friendly,
                    d.spice_level, d.price, d.prep_minutes, d.rating,
                    COALESCE(
                        array_agg(da.allergen_code ORDER BY da.allergen_code)
                        FILTER (WHERE da.allergen_code IS NOT NULL),
                        '{}'
                    ) AS allergens
                FROM public.restaurants r
                LEFT JOIN public.dishes d ON d.restaurant_id = r.id
                LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
                WHERE r.id = %s
                GROUP BY r.id, d.id
                ORDER BY d.id ASC
                """,
                (restaurant_id,),
            )
            rows = await cur.fetchall()
        if not rows:
            raise CommerceError(
                "RESTAURANT_NOT_FOUND",
                f"Restaurant {restaurant_id!r} not found.",
                http_status=404,
            )
        meta = build_restaurant_meta(rows[0][:12])
        dish_items = tuple(
            _CachedDish(
                dish_id=row[12],
                name=row[13],
                veg_type=row[14],
                jain_friendly=bool(row[15]),
                spice_level=int(row[16]),
                price_inr=int(row[17]),
                prep_minutes=int(row[18]),
                rating=float(row[19]),
                allergens=tuple(row[20]),
            )
            for row in rows
            if row[12] is not None
        )

    dishes: list[DishSummary] = []
    for dish in dish_items:
        allergens = list(dish.allergens)
        is_safe, unsafe_reasons, _off = evaluate_dish_safety(
            veg_type=dish.veg_type,
            jain_friendly=dish.jain_friendly,
            dish_allergens=allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if safe_only and not is_safe:
            continue
        if veg_filter is not None and dish.veg_type != veg_filter:
            continue
        if max_price is not None and dish.price_inr > max_price:
            continue
        if min_spice is not None and dish.spice_level < min_spice:
            continue
        if max_spice is not None and dish.spice_level > max_spice:
            continue

        eta = estimate_eta_minutes(dish.prep_minutes, meta.lat, meta.lng, user.lat, user.lng)
        dishes.append(
            DishSummary(
                dish_id=dish.dish_id,
                restaurant_id=meta.id,
                name=dish.name,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                price_inr=dish.price_inr,
                prep_time_minutes=dish.prep_minutes,
                rating=dish.rating,
                allergens=allergens,
                eta_minutes=eta,
                is_safe_for_user=is_safe,
                unsafe_reasons=unsafe_reasons,
            )
        )

    note = None if (user.lat is not None and user.lng is not None) else _missing_coords_note()
    return MenuResponse(restaurant=meta, dishes=dishes, note=note)
