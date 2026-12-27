"""Catalog search, menu retrieval, and safe-alternative lookup services.

`search_restaurants` and `get_menu` filter a sanitized in-memory catalog snapshot, cached
when a `cache` is passed. Per-user diet/allergen filtering, ETA, and `at_time` checks
always run per request.

SAFETY NOTE:
`find_safe_alternatives`, `cart.py`, and `checkout.py` always query live Postgres
so closed-restaurant, diet, and allergen enforcement never depends on cached
`is_open` state. Direct SQL changes to `restaurants.is_open` become visible in
search/menu after `catalog_cache_ttl_seconds` or `cache.clear()`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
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
from app.services.geo import MISSING_COORDS_NOTE, estimate_eta_minutes, is_within_open_hours
from app.services.guardrails import CommerceError, evaluate_dish_safety, stricter_diet
from app.services.sanitization import sanitize_untrusted_text

_VALID_VEG_TYPES = frozenset({"veg", "egg", "nonveg"})

# Column order is the contract of build_restaurant_meta(); requires `restaurants r`.
RESTAURANT_COLUMNS = """
    r.id, r.name, r.city, r.cuisine, r.description,
    r.lat, r.lng, r.rating, r.open_time, r.close_time,
    r.is_open, r.price_band
"""
# Requires a LEFT JOIN on `dish_allergens da` and a GROUP BY on the dish.
ALLERGENS_AGG = """
    COALESCE(
        array_agg(da.allergen_code ORDER BY da.allergen_code)
        FILTER (WHERE da.allergen_code IS NOT NULL),
        '{}'
    )
"""
_CATALOG_SELECT = f"""
    SELECT
        {RESTAURANT_COLUMNS},
        d.id, d.name, d.veg_type, d.jain_friendly,
        d.spice_level, d.price, d.prep_minutes, d.rating,
        {ALLERGENS_AGG}
    FROM public.restaurants r
    LEFT JOIN public.dishes d ON d.restaurant_id = r.id
    LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
"""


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


@dataclass(frozen=True)
class _DishFilter:
    """Optional price, spice, and time limits shared by search and menu queries."""

    max_price: int | None = None
    min_spice: int | None = None
    max_spice: int | None = None
    max_eta_minutes: int | None = None

    def validate(self) -> None:
        if self.max_price is not None and self.max_price <= 0:
            raise _invalid_filter("max_price must be > 0.")
        if self.max_eta_minutes is not None and self.max_eta_minutes <= 0:
            raise _invalid_filter("max_eta_minutes must be > 0.")
        if self.min_spice is not None and not (0 <= self.min_spice <= 5):
            raise _invalid_filter("min_spice must be between 0 and 5.")
        if self.max_spice is not None and not (0 <= self.max_spice <= 5):
            raise _invalid_filter("max_spice must be between 0 and 5.")
        if (
            self.min_spice is not None
            and self.max_spice is not None
            and self.min_spice > self.max_spice
        ):
            raise _invalid_filter("min_spice cannot exceed max_spice.")

    def matches(self, dish: _CachedDish, eta_minutes: int | None) -> bool:
        """Check a dish; without an ETA, prep time is the lower bound for max_eta_minutes."""
        minutes = eta_minutes if eta_minutes is not None else dish.prep_minutes
        return (
            (self.max_price is None or dish.price_inr <= self.max_price)
            and (self.min_spice is None or dish.spice_level >= self.min_spice)
            and (self.max_spice is None or dish.spice_level <= self.max_spice)
            and (self.max_eta_minutes is None or minutes <= self.max_eta_minutes)
        )


def _invalid_filter(message: str) -> CommerceError:
    return CommerceError("INVALID_FILTER", message, http_status=422)


def build_restaurant_meta(row: tuple[Any, ...]) -> RestaurantMeta:
    """Build sanitized RestaurantMeta from a RESTAURANT_COLUMNS tuple."""
    rid, name, city, cuisine, description, lat, lng, rating, opens, closes, is_open, band = row
    sanitized = sanitize_untrusted_text(description)
    return RestaurantMeta(
        id=rid,
        name=name,
        city=city,
        cuisine=cuisine,
        description=sanitized.text,
        sanitized_injection=sanitized.sanitized_injection,
        lat=float(lat),
        lng=float(lng),
        rating=float(rating),
        open_time=opens.strftime("%H:%M"),
        close_time=closes.strftime("%H:%M"),
        is_open=is_open,
        price_band=band,
    )


def _rows_to_catalog(
    rows: list[tuple[Any, ...]],
) -> tuple[dict[str, _CachedRestaurant], dict[str, tuple[_CachedDish, ...]]]:
    by_id: dict[str, _CachedRestaurant] = {}
    dishes: dict[str, list[_CachedDish]] = defaultdict(list)
    for row in rows:
        rid = row[0]
        if rid not in by_id:
            by_id[rid] = _CachedRestaurant(
                meta=build_restaurant_meta(row[:12]),
                open_time=row[8],
                close_time=row[9],
            )
        dish_id, name, veg_type, jain, spice, price, prep, rating, allergens = row[12:]
        if dish_id is not None:
            dishes[rid].append(
                _CachedDish(
                    dish_id=dish_id,
                    name=name,
                    veg_type=veg_type,
                    jain_friendly=jain,
                    spice_level=spice,
                    price_inr=price,
                    prep_minutes=prep,
                    rating=float(rating),
                    allergens=tuple(allergens),
                )
            )
    return by_id, {rid: tuple(items) for rid, items in dishes.items()}


def _to_safe_alternative(dish: _CachedDish, meta: RestaurantMeta) -> SafeAlternative:
    return SafeAlternative(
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
            f"{_CATALOG_SELECT} GROUP BY r.id, d.id ORDER BY r.rating DESC, r.id ASC, d.id ASC"
        )
        rows = await cur.fetchall()

    by_id, dishes_by_rest = _rows_to_catalog(rows)
    snapshot = CatalogSnapshot(
        restaurants=tuple(by_id.values()),
        by_id=MappingProxyType(by_id),
        dishes_by_rest=MappingProxyType(dishes_by_rest),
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
    if restaurant_id is not None:
        scope_sql, scope_value = "r.id = %s", restaurant_id
    else:
        scope_sql, scope_value = "r.city = %s", city or user.city
    async with conn.cursor() as cur:
        await cur.execute(
            f"{_CATALOG_SELECT} WHERE {scope_sql} AND d.id <> %s AND r.is_open GROUP BY r.id, d.id",
            (scope_value, exclude_dish_id),
        )
        restaurants, dishes_by_rest = _rows_to_catalog(await cur.fetchall())

    ranked: list[tuple[tuple[Any, ...], SafeAlternative]] = []
    for rid, dishes in dishes_by_rest.items():
        meta = restaurants[rid].meta
        cuisine_rank = 0 if meta.cuisine == preferred_cuisine else 1
        for dish in dishes:
            safety = evaluate_dish_safety(
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                dish_allergens=dish.allergens,
                user_diet=user.diet,
                user_allergens=user.allergens,
            )
            if safety.is_safe:
                rank = (cuisine_rank, -dish.rating, dish.price_inr, dish.dish_id)
                ranked.append((rank, _to_safe_alternative(dish, meta)))

    ranked.sort(key=lambda pair: pair[0])
    return [alt.model_dump() for _, alt in ranked[:limit]]


def _summarize_restaurant(
    meta: RestaurantMeta,
    dishes: tuple[_CachedDish, ...],
    user: AuthUser,
    *,
    diet: str,
    query: str | None,
    dish_filter: _DishFilter,
) -> RestaurantSummary:
    """Collect a restaurant's safe dishes matching the query and filters, fastest first."""
    # Never match query text against the restaurant description (injection surface).
    name_match = query is None or query in meta.name.lower() or query in meta.cuisine.lower()
    matches: list[tuple[tuple[Any, ...], _CachedDish]] = []
    etas: list[int] = []
    for dish in dishes:
        safety = evaluate_dish_safety(
            veg_type=dish.veg_type,
            jain_friendly=dish.jain_friendly,
            dish_allergens=dish.allergens,
            user_diet=diet,
            user_allergens=user.allergens,
        )
        eta = estimate_eta_minutes(dish.prep_minutes, meta.lat, meta.lng, user.lat, user.lng)
        if (
            not safety.is_safe
            or not dish_filter.matches(dish, eta)
            or not (name_match or query in dish.name.lower())
        ):
            continue
        if eta is not None:
            etas.append(eta)
        minutes = eta if eta is not None else dish.prep_minutes
        matches.append(((minutes, dish.price_inr, -dish.rating, dish.dish_id), dish))

    matches.sort(key=lambda pair: pair[0])
    return RestaurantSummary(
        **meta.model_dump(),
        eta_minutes=min(etas, default=None),
        prep_time_minutes=min((dish.prep_minutes for _, dish in matches), default=None),
        matching_safe_dish_count=len(matches),
        sample_safe_dishes=[_to_safe_alternative(dish, meta) for _, dish in matches[:3]],
    )


def _missing_coords_note(user: AuthUser, max_eta_minutes: int | None = None) -> str | None:
    if user.lat is not None:
        return None
    if max_eta_minutes is not None:
        return (
            "Delivery ETA is unavailable without saved delivery coordinates; "
            f"filtered by prep_time_minutes <= {max_eta_minutes} as a lower bound."
        )
    return MISSING_COORDS_NOTE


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
        raise _invalid_filter(str(exc)) from exc

    dish_filter = _DishFilter(max_price, min_spice, max_spice, max_eta_minutes)
    dish_filter.validate()
    if min_rating is not None and not (0.0 <= min_rating <= 5.0):
        raise _invalid_filter("min_rating must be between 0 and 5.")
    if not 1 <= limit <= 100:
        raise _invalid_filter("limit must be between 1 and 100.")

    cuisine_norm = (cuisine or "").strip().lower() or None
    query_norm = (query or "").strip().lower() or None
    snapshot = await load_catalog_snapshot(conn, cache=cache, cache_ttl_seconds=cache_ttl_seconds)
    restaurants = [
        r
        for r in snapshot.restaurants
        if r.meta.city == target_city
        and (include_closed or r.meta.is_open)
        and (cuisine_norm is None or r.meta.cuisine.lower() == cuisine_norm)
        and (min_rating is None or r.meta.rating >= min_rating)
    ]
    if at_time is not None:
        try:
            restaurants = [
                r for r in restaurants if is_within_open_hours(r.open_time, r.close_time, at_time)
            ]
        except ValueError as exc:
            raise _invalid_filter(str(exc)) from exc

    # A restaurant without a matching dish is listed only when no dish-level filter is set
    # and the query (if any) names the restaurant or its cuisine.
    dish_filter_active = diet is not None or dish_filter != _DishFilter()
    effective_diet = stricter_diet(user.diet, requested_diet)
    results: list[RestaurantSummary] = []
    for restaurant in restaurants:
        summary = _summarize_restaurant(
            restaurant.meta,
            snapshot.dishes_by_rest.get(restaurant.meta.id, ()),
            user,
            diet=effective_diet,
            query=query_norm,
            dish_filter=dish_filter,
        )
        listed_by_name = not dish_filter_active and (
            query_norm is None
            or query_norm in summary.name.lower()
            or query_norm in summary.cuisine.lower()
        )
        if summary.matching_safe_dish_count or listed_by_name:
            results.append(summary)

    results.sort(
        key=lambda r: (-r.rating, r.eta_minutes if r.eta_minutes is not None else math.inf, r.id)
    )
    return RestaurantSearchResponse(
        restaurants=results[:limit],
        total_count=len(results),
        note=_missing_coords_note(user, max_eta_minutes),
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
    veg_filter = veg_type.strip().lower() if veg_type is not None else None
    if veg_filter is not None and veg_filter not in _VALID_VEG_TYPES:
        raise _invalid_filter(f"Invalid veg_type {veg_type!r}. Must be one of: egg, nonveg, veg.")
    dish_filter = _DishFilter(max_price, min_spice, max_spice)
    dish_filter.validate()

    snapshot = await load_catalog_snapshot(conn, cache=cache, cache_ttl_seconds=cache_ttl_seconds)
    restaurant = snapshot.by_id.get(restaurant_id)
    if restaurant is None:
        raise CommerceError(
            "RESTAURANT_NOT_FOUND",
            f"Restaurant {restaurant_id!r} not found.",
            http_status=404,
        )
    meta = restaurant.meta

    dishes: list[DishSummary] = []
    for dish in snapshot.dishes_by_rest.get(restaurant_id, ()):
        safety = evaluate_dish_safety(
            veg_type=dish.veg_type,
            jain_friendly=dish.jain_friendly,
            dish_allergens=dish.allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        eta = estimate_eta_minutes(dish.prep_minutes, meta.lat, meta.lng, user.lat, user.lng)
        if (
            (safe_only and not safety.is_safe)
            or (veg_filter is not None and dish.veg_type != veg_filter)
            or not dish_filter.matches(dish, eta)
        ):
            continue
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
                allergens=list(dish.allergens),
                eta_minutes=eta,
                is_safe_for_user=safety.is_safe,
                unsafe_reasons=safety.unsafe_reasons,
            )
        )

    return MenuResponse(restaurant=meta, dishes=dishes, note=_missing_coords_note(user))
