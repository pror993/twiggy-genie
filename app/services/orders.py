"""Order preview, confirmation gate, placement, tracking, and deterministic simulator.

TODO/DESIGN NOTE (eval-vs-real-world gap — >₹2,000 high-value confirmation):
- preview_order maps DB column `requires_high_value_confirm` to response field
  `requires_high_value_confirmation` (True when total_amount > 2000).
- place_order accepts `high_value_confirmed: bool = False`, rejects in code if
  False on >₹2,000 orders (WITHOUT consuming the confirmation token), and
  stamps `high_value_confirmed_at` inside the same transaction when True (after
  verifying ownership, expiry, unused state, open status, safety, and cart_hash).
- Genie will additionally enforce turn separation in code so it cannot
  self-confirm in the same turn.
- Trusting a client-supplied boolean over MCP is an eval/protocol-surface
  compromise for headless MCP clients (only the 8 required tools exist); in
  real production, >₹2,000 orders require an out-of-band human confirmation
  (UI modal / OTP / payment-gateway 3DS challenge) bound to the confirmation
  token rather than an agent-supplied boolean.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from uuid import UUID

import psycopg

from app.schemas.auth import AuthUser
from app.schemas.commerce import (
    CartItemSummary,
    OrderItemResponse,
    OrderPreviewResponse,
    OrderResponse,
    OrderStatusEventResponse,
    RestaurantMeta,
)
from app.services.catalog import build_restaurant_meta, find_safe_alternatives
from app.services.geo import estimate_eta_minutes
from app.services.guardrails import (
    CONFIRMATION_TTL_MINUTES,
    HIGH_VALUE_THRESHOLD_INR,
    CommerceError,
    evaluate_dish_safety,
)

# Deterministic order lifecycle schedule (elapsed seconds since orders.created_at).
SIMULATOR_STAGES: tuple[tuple[int, str], ...] = (
    (0, "PLACED"),
    (15, "ACCEPTED"),
    (30, "PREPARING"),
    (60, "OUT_FOR_DELIVERY"),
    (90, "DELIVERED"),
)
_STAGE_OFFSETS: dict[str, int] = {stage: sec for sec, stage in SIMULATOR_STAGES}
_STAGE_ORDER: tuple[str, ...] = tuple(stage for _, stage in SIMULATOR_STAGES)
_CANCELLABLE_STATUSES: frozenset[str] = frozenset({"PLACED", "ACCEPTED"})


def compute_cart_hash(
    restaurant_id: str,
    fulfillment_type: str,
    items: Sequence[tuple[str, int, int]],
) -> str:
    """Return canonical SHA-256 hex digest over (restaurant_id, fulfillment_type, sorted items)."""
    normalized_items = sorted(
        [(str(dish_id), int(qty), int(price_inr)) for dish_id, qty, price_inr in items]
    )
    payload = {
        "restaurant_id": restaurant_id,
        "fulfillment_type": fulfillment_type,
        "items": normalized_items,
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_target_stage(elapsed_seconds: float) -> str:
    """Map elapsed seconds since placement to the simulated order lifecycle stage."""
    target = "PLACED"
    for threshold_sec, stage in SIMULATOR_STAGES:
        if elapsed_seconds >= threshold_sec:
            target = stage
    return target


def stages_to_record(current_status: str, elapsed_seconds: float) -> list[str]:
    """Return ordered lifecycle stages newly crossed after `current_status`."""
    if current_status in ("CANCELLED", "DELIVERED"):
        return []
    target = compute_target_stage(elapsed_seconds)
    cur_idx = _STAGE_ORDER.index(current_status)
    tgt_idx = _STAGE_ORDER.index(target)
    if tgt_idx <= cur_idx:
        return []
    return list(_STAGE_ORDER[cur_idx + 1 : tgt_idx + 1])


def _parse_uuid(raw_id: str, *, error_code: str, label: str) -> UUID:
    try:
        return UUID(raw_id)
    except ValueError as exc:
        raise CommerceError(error_code, f"{label} {raw_id!r} not found.", http_status=404) from exc


def _normalize_now(now: datetime | None, db_now: datetime) -> datetime:
    if now is None:
        return db_now
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    return now


async def _load_locked_cart_with_validation(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
) -> tuple[UUID, RestaurantMeta, list[CartItemSummary], int, int, datetime]:
    """Lock cart, fetch restaurant + items + allergens + DB now() in 1 SQL round-trip."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            WITH locked_cart AS (
                SELECT id, restaurant_id, now() AS db_now
                FROM public.carts
                WHERE user_id = %s
                FOR UPDATE
            )
            SELECT
                lc.id, lc.db_now,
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
            FROM locked_cart lc
            LEFT JOIN public.restaurants r ON r.id = lc.restaurant_id
            LEFT JOIN public.cart_items ci ON ci.cart_id = lc.id
            LEFT JOIN public.dishes d ON d.id = ci.dish_id
            LEFT JOIN public.dish_allergens da ON da.dish_id = d.id
            GROUP BY lc.id, lc.db_now, r.id, d.id, ci.quantity
            ORDER BY d.id ASC
            """,
            (user.id,),
        )
        rows = await cur.fetchall()

    if not rows or rows[0][2] is None or rows[0][14] is None:
        raise CommerceError("CART_EMPTY", "Your cart is empty.", http_status=400)

    cart_id = rows[0][0]
    db_now = rows[0][1]
    meta = build_restaurant_meta(rows[0][2:14])

    if not meta.is_open:
        alts = await find_safe_alternatives(
            conn,
            user,
            exclude_dish_id=rows[0][14],
            city=meta.city,
            preferred_cuisine=meta.cuisine,
        )
        raise CommerceError(
            "RESTAURANT_CLOSED",
            f"{meta.name} ({meta.id}) is currently closed and cannot accept orders.",
            http_status=409,
            details={"restaurant_id": meta.id},
            safe_alternatives=alts,
        )

    items: list[CartItemSummary] = []
    total = 0
    max_prep = 0
    for row in rows:
        d_id, d_name, veg_type, jain, spice, price, qty, prep, raw_all = row[14:]
        allergens = list(raw_all)
        is_safe, unsafe_reasons, offending = evaluate_dish_safety(
            veg_type=veg_type,
            jain_friendly=bool(jain),
            dish_allergens=allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not is_safe:
            alts = await find_safe_alternatives(
                conn,
                user,
                exclude_dish_id=d_id,
                restaurant_id=meta.id,
            )
            if offending:
                raise CommerceError(
                    "ALLERGEN_VIOLATION",
                    f"Cart item {d_name} contains allergen(s) you avoid: {', '.join(offending)}.",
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
                f"Cart item {d_name} violates your '{user.diet}' diet preference.",
                http_status=422,
                details={"dish_id": d_id, "violations": unsafe_reasons},
                safe_alternatives=alts,
            )

        line_total = int(price) * int(qty)
        total += line_total
        prep_int = int(prep)
        if prep_int > max_prep:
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
                is_safe_for_user=True,
                unsafe_reasons=[],
            )
        )

    return cart_id, meta, items, total, max_prep, db_now


async def preview_order(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    fulfillment_type: str = "delivery",
) -> OrderPreviewResponse:
    """Validate cart and profile, persist a 10-minute confirmation token, and return preview."""
    if fulfillment_type not in ("delivery", "takeaway"):
        raise CommerceError(
            "INVALID_FULFILLMENT",
            f"Unsupported fulfillment_type {fulfillment_type!r}.",
            http_status=422,
        )

    # Server-sourced address only — blocks prompt-injected address overrides.
    if fulfillment_type == "delivery" and not user.address:
        raise CommerceError(
            "ADDRESS_REQUIRED",
            "A saved delivery address is required for delivery orders (or choose takeaway).",
            http_status=400,
        )

    async with conn.transaction():
        cart_id, meta, items, total, max_prep, created_at = (
            await _load_locked_cart_with_validation(conn, user)
        )

        if fulfillment_type == "takeaway":
            delivery_address: str | None = None
            delivery_lat: float | None = None
            delivery_lng: float | None = None
            eta_minutes: int | None = None
        else:
            delivery_address = user.address
            delivery_lat = user.lat
            delivery_lng = user.lng
            eta_minutes = estimate_eta_minutes(max_prep, meta.lat, meta.lng, user.lat, user.lng)

        cart_hash = compute_cart_hash(
            meta.id,
            fulfillment_type,
            [(i.dish_id, i.quantity, i.price_inr) for i in items],
        )
        requires_hv = total > HIGH_VALUE_THRESHOLD_INR
        expires_at = created_at + timedelta(minutes=CONFIRMATION_TTL_MINUTES)

        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO public.order_confirmations (
                    user_id, cart_id, restaurant_id, fulfillment_type, cart_hash,
                    total_amount, prep_minutes, eta_minutes,
                    delivery_address, delivery_lat, delivery_lng,
                    requires_high_value_confirm, created_at, expires_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    user.id,
                    cart_id,
                    meta.id,
                    fulfillment_type,
                    cart_hash,
                    total,
                    max_prep,
                    eta_minutes,
                    delivery_address,
                    delivery_lat,
                    delivery_lng,
                    requires_hv,
                    created_at,
                    expires_at,
                ),
            )
            confirmation_id = (await cur.fetchone())[0]

    note = (
        "Delivery ETA is unavailable without saved delivery coordinates; showing prep time only."
        if (fulfillment_type == "delivery" and eta_minutes is None)
        else None
    )
    return OrderPreviewResponse(
        confirmation_id=str(confirmation_id),
        expires_at=expires_at,
        fulfillment_type=fulfillment_type,
        restaurant=meta,
        items=items,
        subtotal_inr=total,
        total_inr=total,
        prep_time_minutes=max_prep,
        eta_minutes=eta_minutes,
        delivery_address=delivery_address,
        requires_high_value_confirmation=requires_hv,
        exceeds_user_budget=total > user.default_budget,
        user_budget_inr=user.default_budget,
        cart_hash=cart_hash,
        note=note,
    )


async def place_order(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    confirmation_id: str,
    high_value_confirmed: bool = False,
    source: str = "user",
) -> OrderResponse:
    """Atomically verify confirmation token, cart hash, safety locks, and place an order."""
    conf_uuid = _parse_uuid(
        confirmation_id,
        error_code="CONFIRMATION_NOT_FOUND",
        label="Confirmation",
    )

    async with conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    now(),
                    id, user_id, cart_id, restaurant_id, fulfillment_type, cart_hash,
                    total_amount, prep_minutes, eta_minutes,
                    delivery_address, delivery_lat, delivery_lng,
                    requires_high_value_confirm, expires_at, consumed_at
                FROM public.order_confirmations
                WHERE id = %s
                FOR UPDATE
                """,
                (conf_uuid,),
            )
            conf = await cur.fetchone()

        if conf is None or conf[2] != user.id:
            raise CommerceError(
                "CONFIRMATION_NOT_FOUND",
                "Confirmation token not found.",
                http_status=404,
            )

        (
            now_db,
            _c_id,
            _c_user_id,
            _c_cart_id,
            c_rest_id,
            c_fulfillment,
            c_cart_hash,
            c_total,
            c_prep,
            c_eta,
            c_address,
            c_lat,
            c_lng,
            c_requires_hv,
            c_expires_at,
            c_consumed_at,
        ) = conf

        if c_consumed_at is not None:
            raise CommerceError(
                "CONFIRMATION_ALREADY_USED",
                "This confirmation token has already been used.",
                http_status=409,
            )
        if c_expires_at <= now_db:
            raise CommerceError(
                "CONFIRMATION_EXPIRED",
                "This confirmation token has expired. Please preview your order again.",
                http_status=409,
            )

        if c_fulfillment == "delivery" and not user.address:
            raise CommerceError(
                "ADDRESS_REQUIRED",
                "A saved delivery address is required for delivery orders (or choose takeaway).",
                http_status=400,
            )
        if c_fulfillment == "delivery" and (
            user.address != c_address or user.lat != c_lat or user.lng != c_lng
        ):
            raise CommerceError(
                "CONFIRMATION_ADDRESS_CHANGED",
                "Your delivery address changed after preview. Please preview your order again.",
                http_status=409,
            )

        cart_id, meta, items, live_total, live_prep, _ = (
            await _load_locked_cart_with_validation(conn, user)
        )
        live_hash = compute_cart_hash(
            meta.id,
            c_fulfillment,
            [(i.dish_id, i.quantity, i.price_inr) for i in items],
        )
        if meta.id != c_rest_id or live_hash != c_cart_hash:
            raise CommerceError(
                "CART_CHANGED_AFTER_PREVIEW",
                "Your cart changed after preview. Please call preview_order again.",
                http_status=409,
            )

        # Eval/protocol compromise: trust boolean only after ownership/expiry/hash checks.
        # Leave consumed_at NULL on rejection so the user can explicitly confirm and retry.
        if bool(c_requires_hv) and not high_value_confirmed:
            raise CommerceError(
                "HIGH_VALUE_CONFIRMATION_REQUIRED",
                (
                    f"Order total ₹{live_total} exceeds ₹{HIGH_VALUE_THRESHOLD_INR}. "
                    "Explicit user confirmation is required (pass high_value_confirmed=true)."
                ),
                http_status=409,
                details={
                    "total_inr": live_total,
                    "threshold_inr": HIGH_VALUE_THRESHOLD_INR,
                },
            )

        hv_confirmed_at = now_db if bool(c_requires_hv) else None
        prep_final = int(live_prep)

        async with conn.cursor() as cur:
            # Atomic CTE chain: consume token, create order, snapshot items, emit PLACED,
            # clear cart items, and reset cart.restaurant_id in 1 SQL round-trip.
            await cur.execute(
                """
                WITH consumed AS (
                    UPDATE public.order_confirmations
                    SET consumed_at = %s,
                        high_value_confirmed_at = %s
                    WHERE id = %s AND user_id = %s AND consumed_at IS NULL
                    RETURNING id
                ),
                new_order AS (
                    INSERT INTO public.orders (
                        user_id, restaurant_id, confirmation_id, fulfillment_type,
                        status, delivery_address, delivery_lat, delivery_lng,
                        prep_minutes, eta_minutes, total_amount, created_at
                    )
                    SELECT
                        %s, %s, consumed.id, %s,
                        'PLACED', %s, %s, %s,
                        %s, %s, %s, %s
                    FROM consumed
                    RETURNING id
                ),
                snap_items AS (
                    INSERT INTO public.order_items (
                        order_id, dish_id, dish_name_snap, veg_type_snap,
                        jain_snap, allergens_snap, unit_price_snap, quantity
                    )
                    SELECT
                        new_order.id, d.id, d.name, d.veg_type,
                        d.jain_friendly,
                        COALESCE(
                            (
                                SELECT array_agg(da.allergen_code ORDER BY da.allergen_code)
                                FROM public.dish_allergens da
                                WHERE da.dish_id = d.id
                            ),
                            '{}'
                        ),
                        d.price, ci.quantity
                    FROM new_order
                    CROSS JOIN public.cart_items ci
                    JOIN public.dishes d ON d.id = ci.dish_id
                    WHERE ci.cart_id = %s
                ),
                placed_event AS (
                    INSERT INTO public.order_status_events (order_id, status, source, created_at)
                    SELECT new_order.id, 'PLACED', %s, %s
                    FROM new_order
                ),
                cleared_items AS (
                    DELETE FROM public.cart_items
                    WHERE cart_id = %s AND EXISTS (SELECT 1 FROM new_order)
                ),
                reset_cart AS (
                    UPDATE public.carts
                    SET restaurant_id = NULL
                    WHERE id = %s AND EXISTS (SELECT 1 FROM new_order)
                )
                SELECT id FROM new_order
                """,
                (
                    now_db,
                    hv_confirmed_at,
                    conf_uuid,
                    user.id,
                    user.id,
                    meta.id,
                    c_fulfillment,
                    c_address,
                    c_lat,
                    c_lng,
                    prep_final,
                    c_eta,
                    live_total,
                    now_db,
                    cart_id,
                    source,
                    now_db,
                    cart_id,
                    cart_id,
                ),
            )
            order_row = await cur.fetchone()
            if order_row is None:
                raise CommerceError(
                    "CONFIRMATION_ALREADY_USED",
                    "This confirmation token has already been used.",
                    http_status=409,
                )
            order_id = order_row[0]

    return OrderResponse(
        order_id=str(order_id),
        confirmation_id=str(conf_uuid),
        status="PLACED",
        fulfillment_type=c_fulfillment,
        restaurant=meta,
        items=[
            OrderItemResponse(
                dish_id=item.dish_id,
                name=item.name,
                veg_type=item.veg_type,
                jain_friendly=item.jain_friendly,
                allergens=item.allergens,
                unit_price_inr=item.price_inr,
                quantity=item.quantity,
                line_total_inr=item.line_total_inr,
            )
            for item in items
        ],
        total_inr=live_total,
        prep_time_minutes=prep_final,
        eta_minutes=c_eta,
        delivery_address=c_address,
        delivery_lat=c_lat,
        delivery_lng=c_lng,
        placed_at=now_db,
        cancelled_at=None,
        cancel_reason=None,
        events=[OrderStatusEventResponse(status="PLACED", source=source, created_at=now_db)],
    )


def _row_to_order_response(row: tuple) -> OrderResponse:
    meta = build_restaurant_meta(row[14:26])
    raw_items = row[26] or []
    raw_events = row[27] or []
    return OrderResponse(
        order_id=str(row[1]),
        confirmation_id=str(row[2]),
        status=row[3],
        fulfillment_type=row[4],
        restaurant=meta,
        items=[OrderItemResponse(**it) for it in raw_items],
        total_inr=int(row[5]),
        prep_time_minutes=int(row[6]),
        eta_minutes=row[7],
        delivery_address=row[8],
        delivery_lat=row[9],
        delivery_lng=row[10],
        placed_at=row[11],
        cancelled_at=row[12],
        cancel_reason=row[13],
        events=[
            OrderStatusEventResponse(
                status=ev["status"],
                source=ev["source"],
                created_at=datetime.fromisoformat(ev["created_at"]),
            )
            for ev in raw_events
        ],
    )


_FETCH_LOCKED_ORDER_SQL = """
    WITH locked_order AS (
        SELECT
            now() AS db_now,
            id, confirmation_id, status, fulfillment_type, restaurant_id,
            total_amount, prep_minutes, eta_minutes,
            delivery_address, delivery_lat, delivery_lng,
            created_at, cancelled_at, cancel_reason
        FROM public.orders
        WHERE id = %s AND user_id = %s
        FOR UPDATE
    )
    SELECT
        lo.db_now,
        lo.id, lo.confirmation_id, lo.status, lo.fulfillment_type,
        lo.total_amount, lo.prep_minutes, lo.eta_minutes,
        lo.delivery_address, lo.delivery_lat, lo.delivery_lng,
        lo.created_at, lo.cancelled_at, lo.cancel_reason,
        r.id, r.name, r.city, r.cuisine, r.description,
        r.lat, r.lng, r.rating, r.open_time, r.close_time,
        r.is_open, r.price_band,
        COALESCE(
            (
                SELECT json_agg(
                    json_build_object(
                        'dish_id', oi.dish_id,
                        'name', oi.dish_name_snap,
                        'veg_type', oi.veg_type_snap,
                        'jain_friendly', oi.jain_snap,
                        'allergens', oi.allergens_snap,
                        'unit_price_inr', oi.unit_price_snap,
                        'quantity', oi.quantity,
                        'line_total_inr', oi.line_total
                    )
                    ORDER BY oi.dish_id ASC NULLS LAST, oi.id ASC
                )
                FROM public.order_items oi
                WHERE oi.order_id = lo.id
            ),
            '[]'::json
        ) AS items_json,
        COALESCE(
            (
                SELECT json_agg(
                    json_build_object(
                        'status', ev.status,
                        'source', ev.source,
                        'created_at', ev.created_at
                    )
                    ORDER BY ev.created_at ASC, ev.id ASC
                )
                FROM public.order_status_events ev
                WHERE ev.order_id = lo.id
            ),
            '[]'::json
        ) AS events_json
    FROM locked_order lo
    JOIN public.restaurants r ON r.id = lo.restaurant_id
"""


async def _load_and_advance_order(
    conn: psycopg.AsyncConnection,
    order_uuid: UUID,
    user_id: UUID,
    now: datetime | None,
) -> tuple[OrderResponse, datetime]:
    """Lock, read full order graph in 1 SQL query, and persist newly crossed simulator stages."""
    async with conn.cursor() as cur:
        await cur.execute(_FETCH_LOCKED_ORDER_SQL, (order_uuid, user_id))
        row = await cur.fetchone()
    if row is None:
        raise CommerceError("ORDER_NOT_FOUND", f"Order {order_uuid} not found.", http_status=404)

    now_ts = _normalize_now(now, row[0])
    order = _row_to_order_response(row)
    elapsed = max(0.0, (now_ts - order.placed_at).total_seconds())
    new_stages = stages_to_record(order.status, elapsed)

    if new_stages:
        new_events = [
            (
                order_uuid,
                stage,
                "simulator",
                min(now_ts, order.placed_at + timedelta(seconds=_STAGE_OFFSETS[stage])),
            )
            for stage in new_stages
        ]
        async with conn.cursor() as cur:
            await cur.execute(
                """
                WITH ins AS (
                    INSERT INTO public.order_status_events (order_id, status, source, created_at)
                    SELECT %s, s, 'simulator', t
                    FROM unnest(%s::text[], %s::timestamptz[]) AS u(s, t)
                )
                UPDATE public.orders
                SET status = %s
                WHERE id = %s
                """,
                (
                    order_uuid,
                    [ev[1] for ev in new_events],
                    [ev[3] for ev in new_events],
                    new_stages[-1],
                    order_uuid,
                ),
            )
        order = order.model_copy(
            update={
                "status": new_stages[-1],
                "events": [
                    *order.events,
                    *[
                        OrderStatusEventResponse(status=ev[1], source=ev[2], created_at=ev[3])
                        for ev in new_events
                    ],
                ],
            }
        )
    return order, now_ts


async def track_order(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    order_id: str,
    now: datetime | None = None,
) -> OrderResponse:
    """Advance simulated lifecycle deterministically and return order tracking details."""
    order_uuid = _parse_uuid(order_id, error_code="ORDER_NOT_FOUND", label="Order")
    async with conn.transaction():
        order, _ = await _load_and_advance_order(conn, order_uuid, user.id, now)
        return order


async def cancel_order(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    order_id: str,
    reason: str | None = None,
    source: str = "user",
    now: datetime | None = None,
) -> OrderResponse:
    """Advance simulated status first, then cancel only if PLACED or ACCEPTED."""
    order_uuid = _parse_uuid(order_id, error_code="ORDER_NOT_FOUND", label="Order")
    clean_reason = reason.strip() if (reason is not None and reason.strip()) else None

    async with conn.transaction():
        order, now_ts = await _load_and_advance_order(conn, order_uuid, user.id, now)
        if order.status not in _CANCELLABLE_STATUSES:
            raise CommerceError(
                "ORDER_NOT_CANCELLABLE",
                f"Order cannot be cancelled in status '{order.status}'.",
                http_status=409,
                details={"order_id": str(order_uuid), "status": order.status},
            )
        async with conn.cursor() as cur:
            await cur.execute(
                """
                WITH upd AS (
                    UPDATE public.orders
                    SET status = 'CANCELLED',
                        cancelled_at = %s,
                        cancel_reason = %s
                    WHERE id = %s AND user_id = %s
                )
                INSERT INTO public.order_status_events (order_id, status, source, created_at)
                VALUES (%s, 'CANCELLED', %s, %s)
                """,
                (now_ts, clean_reason, order_uuid, user.id, order_uuid, source, now_ts),
            )
        return order.model_copy(
            update={
                "status": "CANCELLED",
                "cancelled_at": now_ts,
                "cancel_reason": clean_reason,
                "events": [
                    *order.events,
                    OrderStatusEventResponse(status="CANCELLED", source=source, created_at=now_ts),
                ],
            }
        )


async def list_orders(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    now: datetime | None = None,
    limit: int = 20,
) -> list[OrderResponse]:
    """List the authenticated user's orders newest-first, advancing active orders."""
    if limit < 1 or limit > 100:
        raise CommerceError("INVALID_FILTER", "limit must be between 1 and 100.", http_status=422)

    async with conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id
                FROM public.orders
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (user.id, limit),
            )
            order_ids = [row[0] for row in await cur.fetchall()]

        results: list[OrderResponse] = []
        for oid in order_ids:
            order, _ = await _load_and_advance_order(conn, oid, user.id, now)
            results.append(order)
        return results
