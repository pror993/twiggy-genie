"""Canonical allergen/diet/city normalization and DB-backed validation.

Shared by Auth, Profile, Eval Token, Commerce, and MCP layers so user profiles
and catalog dishes always speak the same canonical codes in Postgres.
Unknown or unsupported codes (e.g. "fish", which is absent from the dataset's
7-allergen taxonomy) are rejected loudly rather than silently dropped.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import psycopg

_ALLERGEN_ALIASES: dict[str, tuple[str, ...]] = {
    "dairy": ("dairy",),
    "milk": ("dairy",),
    "lactose": ("dairy",),
    "egg": ("egg",),
    "eggs": ("egg",),
    "gluten": ("gluten",),
    "wheat": ("gluten",),
    "peanut": ("peanut",),
    "peanuts": ("peanut",),
    "shellfish": ("shellfish",),
    "shrimp": ("shellfish",),
    "prawn": ("shellfish",),
    "prawns": ("shellfish",),
    "soy": ("soy",),
    "soya": ("soy",),
    "soybeans": ("soy",),
    "tree_nut": ("tree_nut",),
    "tree_nuts": ("tree_nut",),
    "treenut": ("tree_nut",),
    "treenuts": ("tree_nut",),
    # Safety-conservative expansion: "nuts" covers both peanut and tree_nut.
    "nuts": ("peanut", "tree_nut"),
}

_DIET_ALIASES: dict[str, str] = {
    "veg": "veg",
    "vegetarian": "veg",
    "jain": "jain",
    "eggetarian": "eggetarian",
    "nonveg": "nonveg",
    "non_veg": "nonveg",
    "non_vegetarian": "nonveg",
}

VALID_CITIES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
}

CANONICAL_CITIES: tuple[str, ...] = (
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune",
)

VALID_DIETS: frozenset[str] = frozenset({"veg", "jain", "eggetarian", "nonveg"})


def normalize_city(raw: str) -> str:
    """Return canonical city name (including unambiguous aliases) or raise ValueError."""
    key = re.sub(r"[\s-]+", " ", raw.strip().lower())
    canonical = VALID_CITIES.get(key)
    if canonical is None:
        allowed = ", ".join(CANONICAL_CITIES)
        raise ValueError(f"Unsupported city {raw!r}. Must be one of: {allowed}.")
    return canonical


def normalize_diet(raw: str) -> str:
    """Map unambiguous diet variants (e.g. 'non-veg', 'vegetarian') to canonical codes."""
    key = re.sub(r"[\s-]+", "_", raw.strip().lower())
    canonical = _DIET_ALIASES.get(key)
    if canonical is None:
        allowed = ", ".join(sorted(VALID_DIETS))
        raise ValueError(f"Unsupported diet {raw!r}. Must be one of: {allowed}.")
    return canonical


def normalize_allergens(raw_codes: Sequence[str], valid_codes: set[str]) -> list[str]:
    """Map safe aliases (expanding 'nuts' -> peanut + tree_nut) and validate against DB."""
    resolved: set[str] = set()
    unknown: list[str] = []

    for item in raw_codes:
        key = re.sub(r"[\s-]+", "_", item.strip().lower())
        expanded = _ALLERGEN_ALIASES.get(key, (key,))
        if any(code not in valid_codes for code in expanded):
            unknown.append(item)
        else:
            resolved.update(expanded)

    if unknown:
        allowed = ", ".join(sorted(valid_codes))
        raise ValueError(
            f"Unknown allergen(s): {unknown}. Allowed codes: {allowed}."
        )
    return sorted(resolved)


async def load_valid_allergen_codes(conn: psycopg.AsyncConnection) -> set[str]:
    """Load canonical allergen codes from public.allergens."""
    async with conn.cursor() as cur:
        await cur.execute("SELECT code FROM public.allergens")
        return {row[0] for row in await cur.fetchall()}


async def normalize_and_validate_allergens(
    conn: psycopg.AsyncConnection,
    raw_codes: Sequence[str],
) -> list[str]:
    """Normalize aliases and validate against seeded rows in public.allergens."""
    if not raw_codes:
        return []
    valid_codes = await load_valid_allergen_codes(conn)
    return normalize_allergens(raw_codes, valid_codes)
