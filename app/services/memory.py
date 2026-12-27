"""G2 preference memory: lightweight past-order affinity summary for Genie."""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from app.schemas.auth import AuthUser
from app.services.guardrails import evaluate_dish_safety


@dataclass(frozen=True)
class DishAffinity:
    """Most frequently ordered open, safe dish/restaurant pair for a user."""

    restaurant_id: str
    restaurant_name: str
    dish_id: str | None
    dish_name: str
    order_count: int
    total_quantity: int


async def load_user_preferences(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    limit: int = 5,
) -> list[DishAffinity]:
    """Return top past ordered safe dishes from open restaurants in user's city."""
    safe_limit = max(1, min(limit, 20))
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                o.restaurant_id,
                r.name,
                oi.dish_id,
                oi.dish_name_snap,
                d.veg_type,
                d.jain_friendly,
                COALESCE(
                    array_agg(da.allergen_code ORDER BY da.allergen_code)
                    FILTER (WHERE da.allergen_code IS NOT NULL),
                    '{}'
                ) AS allergens,
                COUNT(DISTINCT o.id) AS order_count,
                SUM(oi.quantity) AS total_quantity
            FROM public.orders o
            JOIN public.order_items oi ON oi.order_id = o.id
            JOIN public.restaurants r ON r.id = o.restaurant_id
            JOIN public.dishes d ON d.id = oi.dish_id
            LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
            WHERE o.user_id = %s
              AND o.status <> 'CANCELLED'
              AND r.is_open = true
              AND r.city = %s
            GROUP BY o.restaurant_id, r.name, oi.dish_id, oi.dish_name_snap,
                     d.veg_type, d.jain_friendly
            ORDER BY COUNT(DISTINCT o.id) DESC, MAX(o.created_at) DESC, oi.dish_name_snap ASC
            LIMIT %s
            """,
            (user.id, user.city, safe_limit * 3),
        )
        rows = await cur.fetchall()

    results: list[DishAffinity] = []
    for row in rows:
        is_safe, _reasons, _off = evaluate_dish_safety(
            veg_type=row[4],
            jain_friendly=bool(row[5]),
            dish_allergens=list(row[6]),
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not is_safe:
            continue
        results.append(
            DishAffinity(
                restaurant_id=row[0],
                restaurant_name=row[1],
                dish_id=row[2],
                dish_name=row[3],
                order_count=int(row[7]),
                total_quantity=int(row[8]),
            )
        )
        if len(results) >= safe_limit:
            break
    return results
