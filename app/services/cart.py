"""Shopping cart operations and their safety guardrails (diet, allergen, closed)."""

from __future__ import annotations

import psycopg

from app.schemas.auth import AuthUser
from app.schemas.commerce import CartItemSummary, CartResponse, RestaurantMeta
from app.services.catalog import (
    ALLERGENS_AGG,
    RESTAURANT_COLUMNS,
    build_restaurant_meta,
    find_safe_alternatives,
)
from app.services.geo import MISSING_COORDS_NOTE, estimate_eta_minutes
from app.services.guardrails import (
    HIGH_VALUE_THRESHOLD_INR,
    CommerceError,
    DishSafety,
    evaluate_dish_safety,
)

_MAX_ITEM_QTY = 50


async def load_cart_contents(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
) -> tuple[RestaurantMeta | None, list[CartItemSummary]]:
    """Read the cart's restaurant and items, with live prices and per-user safety flags."""
    async with conn.cursor() as cur:
        await cur.execute(
            f"""
            SELECT
                {RESTAURANT_COLUMNS},
                d.id, d.name, d.veg_type, d.jain_friendly, d.spice_level,
                d.price, ci.quantity, d.prep_minutes,
                {ALLERGENS_AGG}
            FROM public.carts c
            JOIN public.restaurants r ON r.id = c.restaurant_id
            LEFT JOIN public.cart_items ci ON ci.cart_id = c.id
            LEFT JOIN public.dishes d ON d.id = ci.dish_id
            LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
            WHERE c.user_id = %s
            GROUP BY r.id, d.id, ci.quantity
            ORDER BY d.id ASC
            """,
            (user.id,),
        )
        rows = await cur.fetchall()
    if not rows:
        return None, []

    items: list[CartItemSummary] = []
    for row in rows:
        dish_id, name, veg_type, jain, spice, price, qty, prep, allergens = row[12:]
        if dish_id is None:
            continue
        safety = evaluate_dish_safety(
            veg_type=veg_type,
            jain_friendly=jain,
            dish_allergens=allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        items.append(
            CartItemSummary(
                dish_id=dish_id,
                name=name,
                veg_type=veg_type,
                jain_friendly=jain,
                spice_level=spice,
                price_inr=price,
                quantity=qty,
                line_total_inr=price * qty,
                prep_time_minutes=prep,
                allergens=allergens,
                is_safe_for_user=safety.is_safe,
                unsafe_reasons=safety.unsafe_reasons,
            )
        )
    return build_restaurant_meta(rows[0][:12]), items


async def view_cart(conn: psycopg.AsyncConnection, user: AuthUser) -> CartResponse:
    """Return the authenticated user's current cart with live totals and safety flags."""
    meta, items = await load_cart_contents(conn, user)
    total = sum(item.line_total_inr for item in items)
    prep = max((item.prep_time_minutes for item in items), default=None)
    eta = (
        estimate_eta_minutes(prep, meta.lat, meta.lng, user.lat, user.lng)
        if meta is not None and prep is not None
        else None
    )
    return CartResponse(
        restaurant=meta,
        items=items,
        subtotal_inr=total,
        total_inr=total,
        prep_time_minutes=prep,
        eta_minutes=eta,
        exceeds_budget=total > user.default_budget,
        user_budget_inr=user.default_budget,
        requires_high_value_confirmation=total > HIGH_VALUE_THRESHOLD_INR,
        note=MISSING_COORDS_NOTE if items and eta is None else None,
    )


async def closed_restaurant_error(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    restaurant_id: str,
    restaurant_name: str,
    city: str,
    cuisine: str,
    dish_id: str,
) -> CommerceError:
    """Build RESTAURANT_CLOSED with safe alternatives from open restaurants in the city."""
    return CommerceError(
        "RESTAURANT_CLOSED",
        f"{restaurant_name} ({restaurant_id}) is currently closed and cannot accept orders.",
        http_status=409,
        details={"restaurant_id": restaurant_id, "dish_id": dish_id},
        safe_alternatives=await find_safe_alternatives(
            conn, user, exclude_dish_id=dish_id, city=city, preferred_cuisine=cuisine
        ),
    )


async def unsafe_dish_error(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    restaurant_id: str,
    dish_id: str,
    dish_name: str,
    veg_type: str,
    jain_friendly: bool,
    safety: DishSafety,
) -> CommerceError:
    """Build ALLERGEN_VIOLATION or DIET_VIOLATION with safe dishes from the same restaurant."""
    alternatives = await find_safe_alternatives(
        conn, user, exclude_dish_id=dish_id, restaurant_id=restaurant_id
    )
    if safety.offending_allergens:
        return CommerceError(
            "ALLERGEN_VIOLATION",
            f"{dish_name} contains allergen(s) you avoid: {', '.join(safety.offending_allergens)}.",
            http_status=422,
            details={
                "dish_id": dish_id,
                "offending_allergens": safety.offending_allergens,
                "violations": safety.unsafe_reasons,
            },
            safe_alternatives=alternatives,
        )
    return CommerceError(
        "DIET_VIOLATION",
        f"{dish_name} violates your '{user.diet}' diet preference.",
        http_status=422,
        details={
            "dish_id": dish_id,
            "veg_type": veg_type,
            "jain_friendly": jain_friendly,
            "user_diet": user.diet,
            "violations": safety.unsafe_reasons,
        },
        safe_alternatives=alternatives,
    )


async def add_to_cart(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    dish_id: str,
    quantity: int = 1,
    mode: str = "add",
    replace_cart: bool = False,
) -> CartResponse:
    """Add to, reduce, or set a dish's quantity; additions must pass every safety check."""
    if mode not in ("add", "set"):
        raise CommerceError(
            "INVALID_MODE",
            f"Unsupported mode {mode!r}. Use 'add' or 'set'.",
            http_status=422,
        )
    if mode == "add" and quantity == 0:
        raise CommerceError(
            "INVALID_QUANTITY",
            "quantity cannot be 0 when mode='add'.",
            http_status=422,
        )
    if mode == "set" and quantity < 0:
        raise CommerceError(
            "INVALID_QUANTITY",
            "quantity cannot be negative when mode='set'.",
            http_status=422,
        )

    async with conn.transaction():
        async with conn.cursor() as cur:
            # The no-op DO UPDATE creates the cart if missing and locks its row either way.
            await cur.execute(
                """
                INSERT INTO public.carts (user_id)
                VALUES (%s)
                ON CONFLICT (user_id) DO UPDATE SET user_id = EXCLUDED.user_id
                RETURNING id, restaurant_id
                """,
                (user.id,),
            )
            cart_id, cart_restaurant_id = await cur.fetchone()

            await cur.execute(
                f"""
                SELECT
                    d.id, d.restaurant_id, d.name, d.veg_type, d.jain_friendly,
                    r.name, r.city, r.cuisine, r.is_open,
                    {ALLERGENS_AGG},
                    ci.quantity
                FROM public.dishes d
                JOIN public.restaurants r ON r.id = d.restaurant_id
                LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
                LEFT JOIN public.cart_items ci ON ci.cart_id = %s AND ci.dish_id = d.id
                WHERE d.id = %s
                GROUP BY d.id, r.id, ci.quantity
                """,
                (cart_id, dish_id),
            )
            dish_row = await cur.fetchone()
            if dish_row is None:
                raise CommerceError(
                    "DISH_NOT_FOUND",
                    f"Dish {dish_id!r} not found.",
                    http_status=404,
                )

            (
                d_id,
                d_rest_id,
                d_name,
                d_veg,
                d_jain,
                r_name,
                r_city,
                r_cuisine,
                r_is_open,
                d_allergens,
                existing_qty,
            ) = dish_row

        target_qty = (existing_qty or 0) + quantity if mode == "add" else quantity
        if target_qty > _MAX_ITEM_QTY:
            raise CommerceError(
                "INVALID_QUANTITY",
                f"Maximum quantity per dish is {_MAX_ITEM_QTY}.",
                http_status=422,
            )

        # Removal path: always allowed even if restaurant closed or profile tightened.
        if target_qty <= 0:
            if existing_qty is not None:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        WITH deleted AS (
                            DELETE FROM public.cart_items
                            WHERE cart_id = %s AND dish_id = %s
                        )
                        UPDATE public.carts c
                        SET restaurant_id = NULL
                        WHERE c.id = %s
                          AND NOT EXISTS (
                              SELECT 1 FROM public.cart_items ci
                              WHERE ci.cart_id = %s AND ci.dish_id <> %s
                          )
                        """,
                        (cart_id, d_id, cart_id, cart_id, d_id),
                    )
            return await view_cart(conn, user)

        # Hard Lock 1: closed restaurant.
        if not r_is_open:
            raise await closed_restaurant_error(
                conn,
                user,
                restaurant_id=d_rest_id,
                restaurant_name=r_name,
                city=r_city,
                cuisine=r_cuisine,
                dish_id=d_id,
            )

        # Hard Locks 2 & 3: allergen overlap and diet mismatch.
        safety = evaluate_dish_safety(
            veg_type=d_veg,
            jain_friendly=d_jain,
            dish_allergens=d_allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not safety.is_safe:
            raise await unsafe_dish_error(
                conn,
                user,
                restaurant_id=d_rest_id,
                dish_id=d_id,
                dish_name=d_name,
                veg_type=d_veg,
                jain_friendly=d_jain,
                safety=safety,
            )

        # Hard Lock 4: single-restaurant cart rule.
        if cart_restaurant_id is not None and cart_restaurant_id != d_rest_id:
            if not replace_cart:
                raise CommerceError(
                    "CART_RESTAURANT_CONFLICT",
                    (
                        f"Your cart already has items from {cart_restaurant_id}. "
                        f"Set replace_cart=true to switch to {d_rest_id}."
                    ),
                    http_status=409,
                    details={
                        "cart_restaurant_id": cart_restaurant_id,
                        "requested_restaurant_id": d_rest_id,
                    },
                )
            async with conn.cursor() as cur:
                # The composite FK requires removing items before changing restaurant_id.
                await cur.execute("DELETE FROM public.cart_items WHERE cart_id = %s", (cart_id,))
        if cart_restaurant_id != d_rest_id:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE public.carts SET restaurant_id = %s WHERE id = %s",
                    (d_rest_id, cart_id),
                )

        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO public.cart_items (cart_id, dish_id, restaurant_id, quantity)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (cart_id, dish_id) DO UPDATE SET quantity = EXCLUDED.quantity
                """,
                (cart_id, d_id, d_rest_id, target_qty),
            )

        return await view_cart(conn, user)
