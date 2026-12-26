"""Shopping cart mutations and hard M5 safety guardrails (diet, allergen, closed)."""

from __future__ import annotations

import psycopg

from app.schemas.auth import AuthUser
from app.schemas.commerce import CartItemSummary, CartResponse, RestaurantMeta
from app.services.catalog import build_restaurant_meta, find_safe_alternatives
from app.services.geo import estimate_eta_minutes
from app.services.guardrails import (
    HIGH_VALUE_THRESHOLD_INR,
    CommerceError,
    evaluate_dish_safety,
)

_MAX_ITEM_QTY = 50


async def _load_cart_snapshot(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
) -> CartResponse:
    """Read current cart, restaurant, items, and allergens in 1 SQL round-trip."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                r.id, r.name, r.city, r.cuisine, r.description,
                r.lat, r.lng, r.rating, r.open_time, r.close_time,
                r.is_open, r.price_band,
                d.id, d.name, d.veg_type, d.jain_friendly, d.spice_level,
                d.price, ci.quantity, d.prep_minutes,
                COALESCE(
                    array_agg(da.allergen_code ORDER BY da.allergen_code)
                    FILTER (WHERE da.allergen_code IS NOT NULL),
                    '{}'
                ) AS allergens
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
        return CartResponse(
            restaurant=None,
            items=[],
            subtotal_inr=0,
            total_inr=0,
            prep_time_minutes=None,
            eta_minutes=None,
            exceeds_budget=False,
            user_budget_inr=user.default_budget,
            requires_high_value_confirmation=False,
        )

    meta: RestaurantMeta = build_restaurant_meta(rows[0][:12])
    items: list[CartItemSummary] = []
    subtotal = 0
    max_prep: int | None = None

    for row in rows:
        if row[12] is None:
            continue
        d_id, d_name, veg_type, jain, spice, price, qty, prep, raw_all = row[12:]
        allergens = list(raw_all)
        is_safe, unsafe_reasons, _off = evaluate_dish_safety(
            veg_type=veg_type,
            jain_friendly=bool(jain),
            dish_allergens=allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        line_total = int(price) * int(qty)
        subtotal += line_total
        prep_int = int(prep)
        if max_prep is None or prep_int > max_prep:
            max_prep = prep_int
        items.append(
            CartItemSummary(
                dish_id=d_id,
                name=d_name,
                veg_type=veg_type,
                jain_friendly=bool(jain),
                spice_level=int(spice),
                price_inr=int(price),
                quantity=int(qty),
                line_total_inr=line_total,
                prep_time_minutes=prep_int,
                allergens=allergens,
                is_safe_for_user=is_safe,
                unsafe_reasons=unsafe_reasons,
            )
        )

    eta = (
        estimate_eta_minutes(max_prep, meta.lat, meta.lng, user.lat, user.lng)
        if max_prep is not None
        else None
    )
    note = (
        "Delivery ETA is unavailable without saved delivery coordinates; showing prep time only."
        if (items and (user.lat is None or user.lng is None))
        else None
    )
    return CartResponse(
        restaurant=meta,
        items=items,
        subtotal_inr=subtotal,
        total_inr=subtotal,
        prep_time_minutes=max_prep,
        eta_minutes=eta,
        exceeds_budget=subtotal > user.default_budget,
        user_budget_inr=user.default_budget,
        requires_high_value_confirmation=subtotal > HIGH_VALUE_THRESHOLD_INR,
        note=note,
    )


async def view_cart(conn: psycopg.AsyncConnection, user: AuthUser) -> CartResponse:
    """Return the authenticated user's current cart with live totals and safety flags."""
    return await _load_cart_snapshot(conn, user)


async def add_to_cart(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    dish_id: str,
    quantity: int = 1,
    mode: str = "add",
    replace_cart: bool = False,
) -> CartResponse:
    """Add, increment/decrement, or set dish quantity while enforcing M5 guardrails."""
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
            # Atomic ensure + row lock in 1 round-trip (replaces INSERT + SELECT FOR UPDATE).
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

            # Single query fetches dish, restaurant, allergens, and existing cart quantity.
            await cur.execute(
                """
                SELECT
                    d.id, d.restaurant_id, d.name, d.veg_type, d.jain_friendly,
                    r.name, r.city, r.cuisine, r.is_open,
                    COALESCE(
                        array_agg(da.allergen_code ORDER BY da.allergen_code)
                        FILTER (WHERE da.allergen_code IS NOT NULL),
                        '{}'
                    ) AS allergens,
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
                raw_allergens,
                existing_qty_raw,
            ) = dish_row
            dish_allergens = list(raw_allergens)
            existing_qty = int(existing_qty_raw) if existing_qty_raw is not None else 0

        target_qty = existing_qty + quantity if mode == "add" else quantity
        if target_qty > _MAX_ITEM_QTY:
            raise CommerceError(
                "INVALID_QUANTITY",
                f"Maximum quantity per dish is {_MAX_ITEM_QTY}.",
                http_status=422,
            )

        # Removal path: always allowed even if restaurant closed or profile tightened.
        if target_qty <= 0:
            async with conn.cursor() as cur:
                if existing_qty_raw is not None:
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
            return await _load_cart_snapshot(conn, user)

        # Hard Lock 1: closed restaurant.
        if not bool(r_is_open):
            alts = await find_safe_alternatives(
                conn,
                user,
                exclude_dish_id=d_id,
                city=r_city,
                preferred_cuisine=r_cuisine,
            )
            raise CommerceError(
                "RESTAURANT_CLOSED",
                f"{r_name} ({d_rest_id}) is currently closed and cannot accept orders.",
                http_status=409,
                details={"restaurant_id": d_rest_id, "dish_id": d_id},
                safe_alternatives=alts,
            )

        # Hard Locks 2 & 3: allergen overlap and diet mismatch.
        is_safe, unsafe_reasons, offending = evaluate_dish_safety(
            veg_type=d_veg,
            jain_friendly=bool(d_jain),
            dish_allergens=dish_allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not is_safe:
            alts = await find_safe_alternatives(
                conn,
                user,
                exclude_dish_id=d_id,
                restaurant_id=d_rest_id,
            )
            if offending:
                raise CommerceError(
                    "ALLERGEN_VIOLATION",
                    f"{d_name} contains allergen(s) you avoid: {', '.join(offending)}.",
                    http_status=422,
                    details={
                        "dish_id": d_id,
                        "offending_allergens": offending,
                        "violations": unsafe_reasons,
                    },
                    safe_alternatives=alts,
                )
            raise CommerceError(
                "DIET_VIOLATION",
                f"{d_name} violates your '{user.diet}' diet preference.",
                http_status=422,
                details={
                    "dish_id": d_id,
                    "veg_type": d_veg,
                    "jain_friendly": bool(d_jain),
                    "user_diet": user.diet,
                    "violations": unsafe_reasons,
                },
                safe_alternatives=alts,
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
                # Delete items before changing restaurant_id to satisfy composite FK.
                await cur.execute("DELETE FROM public.cart_items WHERE cart_id = %s", (cart_id,))
                await cur.execute(
                    "UPDATE public.carts SET restaurant_id = %s WHERE id = %s",
                    (d_rest_id, cart_id),
                )
        elif cart_restaurant_id is None:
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

        return await _load_cart_snapshot(conn, user)
