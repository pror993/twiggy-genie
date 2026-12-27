"""G3 live order tracking SSE endpoint backed by the deterministic simulator."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from psycopg_pool import PoolTimeout

from app.auth.deps import get_bearer_user_for_stream
from app.schemas.auth import AuthUser
from app.schemas.commerce import OrderResponse
from app.services.guardrails import CommerceError
from app.services.orders import track_order
from app.services.telemetry import emit_event

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["orders"])

_TERMINAL_STATUSES = frozenset({"DELIVERED", "CANCELLED"})
_PROGRESS_MAP: dict[str, float] = {
    "PLACED": 0.1,
    "ACCEPTED": 0.3,
    "PREPARING": 0.6,
    "OUT_FOR_DELIVERY": 0.85,
    "DELIVERED": 1.0,
    "CANCELLED": 0.0,
}
_STREAM_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}
_KEEPALIVE_INTERVAL_S = 15.0


def _order_event_payload(order: OrderResponse) -> dict[str, Any]:
    return {
        "order_id": order.order_id,
        "status": order.status,
        "progress": _PROGRESS_MAP.get(order.status, 0.0),
        "eta_minutes": order.eta_minutes,
        "prep_time_minutes": order.prep_time_minutes,
        "restaurant": {
            "id": order.restaurant.id,
            "name": order.restaurant.name,
            "lat": order.restaurant.lat,
            "lng": order.restaurant.lng,
        },
        "delivery_address": order.delivery_address,
        "delivery_lat": order.delivery_lat,
        "delivery_lng": order.delivery_lng,
        "events": [ev.model_dump(mode="json") for ev in order.events],
    }


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/orders/{order_id}/stream")
async def stream_order_status(
    request: Request,
    order_id: str,
    auth: Annotated[tuple[AuthUser, str], Depends(get_bearer_user_for_stream)],
) -> StreamingResponse:
    """Stream deterministic order lifecycle transitions over SSE until terminal state."""
    user, _token = auth
    pool = request.app.state.db_pool
    poll_seconds: float = getattr(request.app.state.settings, "order_stream_poll_seconds", 2.0)

    # Pre-flight lookup returns 404 before opening SSE on missing/cross-user order_id.
    async with pool.connection() as conn:
        initial = await track_order(conn, user, order_id=order_id)

    async def _event_stream() -> AsyncIterator[str]:
        last_status = initial.status
        last_event_count = len(initial.events)
        last_emit = time.monotonic()
        end_status = "disconnected"

        try:
            yield _format_sse("order_status", _order_event_payload(initial))
            if initial.status in _TERMINAL_STATUSES:
                end_status = initial.status.lower()
                return

            while True:
                await asyncio.sleep(poll_seconds)
                if await request.is_disconnected():
                    return

                try:
                    async with pool.connection() as conn:
                        current = await track_order(conn, user, order_id=order_id)
                except CommerceError as exc:
                    end_status = "error"
                    yield _format_sse("error", {"code": exc.code, "message": exc.message})
                    return
                except (psycopg.Error, PoolTimeout):
                    end_status = "error"
                    logger.warning(
                        "Order stream poll failed for order %s.", order_id, exc_info=False
                    )
                    yield _format_sse(
                        "error",
                        {"code": "STREAM_DB_ERROR", "message": "Unable to fetch order status."},
                    )
                    return

                if current.status != last_status or len(current.events) != last_event_count:
                    last_status = current.status
                    last_event_count = len(current.events)
                    last_emit = time.monotonic()
                    yield _format_sse("order_status", _order_event_payload(current))
                    if current.status in _TERMINAL_STATUSES:
                        end_status = current.status.lower()
                        return
                elif time.monotonic() - last_emit >= _KEEPALIVE_INTERVAL_S:
                    last_emit = time.monotonic()
                    yield ": keepalive\n\n"
        finally:
            emit_event("order_stream_end", order_id=order_id, status=end_status)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers=_STREAM_HEADERS,
    )
