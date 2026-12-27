"""Order tracking, cancellation, and the deterministic timestamp-based simulator."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from app.schemas.auth import AuthUser
from app.schemas.commerce import OrderResponse, OrderStatusEventResponse
from app.services.catalog import RESTAURANT_COLUMNS, build_restaurant_meta
from app.services.guardrails import CommerceError, parse_uuid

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


def _row_to_order_response(row: tuple[Any, ...]) -> OrderResponse:
    (
        order_id,
        confirmation_id,
        status,
        fulfillment_type,
        total,
        prep_minutes,
        eta_minutes,
        address,
        lat,
        lng,
        created_at,
        cancelled_at,
        cancel_reason,
        *restaurant,
        items,
        events,
    ) = row
    return OrderResponse(
        order_id=str(order_id),
        confirmation_id=str(confirmation_id),
        status=status,
        fulfillment_type=fulfillment_type,
        restaurant=build_restaurant_meta(tuple(restaurant)),
        items=items,
        total_inr=total,
        prep_time_minutes=prep_minutes,
        eta_minutes=eta_minutes,
        delivery_address=address,
        delivery_lat=lat,
        delivery_lng=lng,
        placed_at=created_at,
        cancelled_at=cancelled_at,
        cancel_reason=cancel_reason,
        events=events,
    )


_LOCK_ORDERS_SQL = f"""
    WITH locked_orders AS (
        SELECT
            now() AS db_now,
            id, confirmation_id, status, fulfillment_type, restaurant_id,
            total_amount, prep_minutes, eta_minutes,
            delivery_address, delivery_lat, delivery_lng,
            created_at, cancelled_at, cancel_reason
        FROM public.orders
        WHERE id = ANY(%s) AND user_id = %s
        ORDER BY id
        FOR UPDATE
    )
    SELECT
        lo.db_now,
        lo.id, lo.confirmation_id, lo.status, lo.fulfillment_type,
        lo.total_amount, lo.prep_minutes, lo.eta_minutes,
        lo.delivery_address, lo.delivery_lat, lo.delivery_lng,
        lo.created_at, lo.cancelled_at, lo.cancel_reason,
        {RESTAURANT_COLUMNS},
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
        ),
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
        )
    FROM locked_orders lo
    JOIN public.restaurants r ON r.id = lo.restaurant_id
    ORDER BY lo.created_at DESC
"""


async def _lock_orders(
    conn: psycopg.AsyncConnection,
    order_ids: list[UUID],
    user_id: UUID,
) -> list[tuple[datetime, OrderResponse]]:
    """Lock the user's orders and return (database now, order) pairs, newest first."""
    async with conn.cursor() as cur:
        await cur.execute(_LOCK_ORDERS_SQL, (order_ids, user_id))
        return [(row[0], _row_to_order_response(row[1:])) for row in await cur.fetchall()]


async def _advance_order(
    conn: psycopg.AsyncConnection,
    order: OrderResponse,
    now: datetime,
) -> OrderResponse:
    """Persist any simulator stages a locked order has crossed by `now`."""
    elapsed = max(0.0, (now - order.placed_at).total_seconds())
    new_events = [
        OrderStatusEventResponse(
            status=stage,
            source="simulator",
            created_at=min(now, order.placed_at + timedelta(seconds=_STAGE_OFFSETS[stage])),
        )
        for stage in stages_to_record(order.status, elapsed)
    ]
    if not new_events:
        return order

    status = new_events[-1].status
    async with conn.cursor() as cur:
        await cur.execute(
            """
            WITH ins AS (
                INSERT INTO public.order_status_events (order_id, status, source, created_at)
                SELECT %s::uuid, s, 'simulator', t
                FROM unnest(%s::text[], %s::timestamptz[]) AS u(s, t)
            )
            UPDATE public.orders
            SET status = %s
            WHERE id = %s
            """,
            (
                order.order_id,
                [ev.status for ev in new_events],
                [ev.created_at for ev in new_events],
                status,
                order.order_id,
            ),
        )
    return order.model_copy(update={"status": status, "events": [*order.events, *new_events]})


async def _lock_and_advance_order(
    conn: psycopg.AsyncConnection,
    order_id: str,
    user_id: UUID,
    now: datetime | None,
) -> tuple[OrderResponse, datetime]:
    order_uuid = parse_uuid(order_id, error_code="ORDER_NOT_FOUND", label="Order")
    locked = await _lock_orders(conn, [order_uuid], user_id)
    if not locked:
        raise CommerceError("ORDER_NOT_FOUND", f"Order {order_uuid} not found.", http_status=404)
    db_now, order = locked[0]
    now_ts = now or db_now
    return await _advance_order(conn, order, now_ts), now_ts


async def track_order(
    conn: psycopg.AsyncConnection,
    user: AuthUser,
    *,
    order_id: str,
    now: datetime | None = None,
) -> OrderResponse:
    """Advance simulated lifecycle deterministically and return order tracking details."""
    async with conn.transaction():
        order, _ = await _lock_and_advance_order(conn, order_id, user.id, now)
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
    clean_reason = (reason or "").strip() or None

    async with conn.transaction():
        order, now_ts = await _lock_and_advance_order(conn, order_id, user.id, now)
        if order.status not in _CANCELLABLE_STATUSES:
            raise CommerceError(
                "ORDER_NOT_CANCELLABLE",
                f"Order cannot be cancelled in status '{order.status}'.",
                http_status=409,
                details={"order_id": order.order_id, "status": order.status},
            )
        async with conn.cursor() as cur:
            await cur.execute(
                """
                WITH upd AS (
                    UPDATE public.orders
                    SET status = 'CANCELLED',
                        cancelled_at = %s,
                        cancel_reason = %s
                    WHERE id = %s
                )
                INSERT INTO public.order_status_events (order_id, status, source, created_at)
                VALUES (%s, 'CANCELLED', %s, %s)
                """,
                (now_ts, clean_reason, order.order_id, order.order_id, source, now_ts),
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

        locked = await _lock_orders(conn, order_ids, user.id)
        return [await _advance_order(conn, order, now or db_now) for db_now, order in locked]
