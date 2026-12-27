"""Shared fakes and builders for the offline test suite."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, time
from typing import Any
from uuid import uuid4

from app.config import Settings
from app.schemas.auth import AuthUser
from app.schemas.commerce import OrderResponse, OrderStatusEventResponse, RestaurantMeta

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)


def fake_settings(**overrides: Any) -> Settings:
    """Settings with dummy credentials, no .env, and no startup catalog query."""
    values = {
        "database_url": "postgresql://user:pass@localhost:5432/db",
        "supabase_url": "https://example.supabase.co",
        "supabase_publishable_key": "sb_publishable_dummy",
        "supabase_secret_key": "sb_secret_dummy",
        "cache_enabled": False,
        "order_stream_poll_seconds": 0.01,
    }
    return Settings(_env_file=None, **{**values, **overrides})


class DummyPool:
    """Stands in for AsyncConnectionPool; connections must not be used for queries."""

    async def open(self, wait: bool = True) -> None:  # noqa: ARG002
        return None

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def connection(self):
        yield object()


def sample_user(**overrides: Any) -> AuthUser:
    values = {
        "id": uuid4(),
        "city": "Bengaluru",
        "address": "1 MG Road, Bengaluru",
        "lat": 12.975,
        "lng": 77.606,
        "diet": "veg",
        "allergens": ("peanut",),
        "default_budget": 500,
    }
    return AuthUser(**{**values, **overrides})


def sample_meta() -> RestaurantMeta:
    return RestaurantMeta(
        id="R001",
        name="Chaat Hub 1",
        city="Bengaluru",
        cuisine="South Indian",
        description="South Indian favourites in Bengaluru, cooked fresh.",
        sanitized_injection=False,
        lat=13.04,
        lng=77.61,
        rating=4.7,
        open_time="10:00",
        close_time="23:00",
        is_open=True,
        price_band=2,
    )


def sample_order(user: AuthUser, **overrides: Any) -> OrderResponse:
    status = overrides.get("status", "PLACED")
    values = {
        "order_id": "ord-1",
        "confirmation_id": "conf-1",
        "status": status,
        "fulfillment_type": "delivery",
        "restaurant": sample_meta(),
        "items": [],
        "total_inr": 250,
        "prep_time_minutes": 10,
        "eta_minutes": 20,
        "delivery_address": user.address,
        "delivery_lat": user.lat,
        "delivery_lng": user.lng,
        "placed_at": NOW,
        "cancelled_at": None,
        "cancel_reason": None,
        "events": [OrderStatusEventResponse(status=status, source="simulator", created_at=NOW)],
    }
    return OrderResponse(**{**values, **overrides})


def catalog_row(**overrides: Any) -> tuple[Any, ...]:
    """One joined restaurant/dish row in the column order of the catalog query."""

    row = {
        "restaurant_id": "R001",
        "restaurant_name": "Dosa Palace",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "description": "South Indian favourites in Bengaluru, cooked fresh.",
        "lat": 12.97,
        "lng": 77.59,
        "restaurant_rating": 4.5,
        "open_time": time(10, 0),
        "close_time": time(23, 0),
        "is_open": True,
        "price_band": 2,
        "dish_id": "D0001",
        "dish_name": "Masala Dosa",
        "veg_type": "veg",
        "jain_friendly": False,
        "spice_level": 2,
        "price": 200,
        "prep_minutes": 15,
        "dish_rating": 4.2,
        "allergens": [],
    }
    assert overrides.keys() <= row.keys()
    return tuple({**row, **overrides}.values())


class CatalogConn:
    """Connection whose every query returns the given catalog rows, counting executions."""

    def __init__(self, *rows: tuple[Any, ...]) -> None:
        self.rows = list(rows)
        self.executions = 0

    @asynccontextmanager
    async def cursor(self):
        yield self

    async def execute(self, _sql: str, _params: Any = None) -> None:
        self.executions += 1

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events
