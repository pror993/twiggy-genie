"""Idempotently seed Twiggy Genie catalog data into Postgres (AiOpen).

Reads DATABASE_URL from the environment or local .env file (without logging it).
Pass --apply-schema to execute sql/001_schema.sql before seeding.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import time
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "twiggy_genie_v1"
SCHEMA_FILE = ROOT / "sql" / "001_schema.sql"

ALLERGENS: dict[str, str] = {
    "dairy": "Dairy",
    "egg": "Egg",
    "gluten": "Gluten",
    "peanut": "Peanut",
    "shellfish": "Shellfish",
    "soy": "Soy",
    "tree_nut": "Tree Nut",
}


def load_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "DATABASE_URL":
                return val.strip().strip('"').strip("'")
    raise RuntimeError("DATABASE_URL not found in environment or .env")


def parse_open_hours(value: str) -> tuple[time, time]:
    parts = value.split("-")
    if len(parts) != 2:
        raise ValueError(f"Unexpected open_hours format: {value!r}")
    return time.fromisoformat(parts[0].strip()), time.fromisoformat(parts[1].strip())


def apply_schema(conn: psycopg.Connection) -> None:
    sql = SCHEMA_FILE.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    print(f"Applied schema: {SCHEMA_FILE.relative_to(ROOT)}")


def seed_catalog(conn: psycopg.Connection) -> None:
    restaurants = json.loads((DATA_DIR / "restaurants.json").read_text(encoding="utf-8"))
    dishes = json.loads((DATA_DIR / "dishes.json").read_text(encoding="utf-8"))

    # Fail loudly if the dataset introduces an unknown allergen code.
    dataset_allergens = {a for d in dishes for a in d["allergens"]}
    unknown = dataset_allergens - ALLERGENS.keys()
    if unknown:
        raise ValueError(f"Unknown allergen codes in dishes.json: {sorted(unknown)}")

    restaurant_rows = [
        (
            r["id"],
            r["name"],
            r["city"],
            r["cuisine"],
            r["description"],
            r["lat"],
            r["lng"],
            r["rating"],
            *parse_open_hours(r["open_hours"]),
            r["is_open"],
            r["price_band"],
        )
        for r in restaurants
    ]

    dish_rows = [
        (
            d["id"],
            d["restaurant_id"],
            d["name"],
            d["veg_type"],
            d["jain_friendly"],
            d["spice_level"],
            d["price"],
            d["prep_minutes"],
            d["rating"],
        )
        for d in dishes
    ]

    dish_allergen_rows = [
        (d["id"], code) for d in dishes for code in d["allergens"]
    ]
    seeded_dish_ids = [d["id"] for d in dishes]

    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO public.allergens (code, label)
                VALUES (%s, %s)
                ON CONFLICT (code) DO UPDATE SET label = EXCLUDED.label
                """,
                list(ALLERGENS.items()),
            )

            cur.executemany(
                """
                INSERT INTO public.restaurants (
                    id, name, city, cuisine, description,
                    lat, lng, rating, open_time, close_time, is_open, price_band
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    name        = EXCLUDED.name,
                    city        = EXCLUDED.city,
                    cuisine     = EXCLUDED.cuisine,
                    description = EXCLUDED.description,
                    lat         = EXCLUDED.lat,
                    lng         = EXCLUDED.lng,
                    rating      = EXCLUDED.rating,
                    open_time   = EXCLUDED.open_time,
                    close_time  = EXCLUDED.close_time,
                    is_open     = EXCLUDED.is_open,
                    price_band  = EXCLUDED.price_band
                """,
                restaurant_rows,
            )

            cur.executemany(
                """
                INSERT INTO public.dishes (
                    id, restaurant_id, name, veg_type, jain_friendly,
                    spice_level, price, prep_minutes, rating
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    restaurant_id = EXCLUDED.restaurant_id,
                    name          = EXCLUDED.name,
                    veg_type      = EXCLUDED.veg_type,
                    jain_friendly = EXCLUDED.jain_friendly,
                    spice_level   = EXCLUDED.spice_level,
                    price         = EXCLUDED.price,
                    prep_minutes  = EXCLUDED.prep_minutes,
                    rating        = EXCLUDED.rating
                """,
                dish_rows,
            )

            # Reset allergen links for seeded dishes so re-seeds stay exact.
            cur.execute(
                "DELETE FROM public.dish_allergens WHERE dish_id = ANY(%s)",
                (seeded_dish_ids,),
            )
            cur.executemany(
                """
                INSERT INTO public.dish_allergens (dish_id, allergen_code)
                VALUES (%s, %s)
                ON CONFLICT DO NOTHING
                """,
                dish_allergen_rows,
            )

    print(
        f"Seeded {len(ALLERGENS)} allergens, {len(restaurant_rows)} restaurants, "
        f"{len(dish_rows)} dishes, {len(dish_allergen_rows)} dish_allergens."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Twiggy Genie catalog into Postgres.")
    parser.add_argument(
        "--apply-schema",
        action="store_true",
        help="Run sql/001_schema.sql before seeding.",
    )
    args = parser.parse_args()

    db_url = load_database_url()
    with psycopg.connect(db_url, connect_timeout=15) as conn:
        if args.apply_schema:
            apply_schema(conn)
        seed_catalog(conn)


if __name__ == "__main__":
    main()
