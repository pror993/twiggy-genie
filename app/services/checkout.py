"""Order preview and the code-enforced confirmation gate for placement.

DESIGN NOTE (orders above ₹2,000):
`place_order` rejects them unless `high_value_confirmed=True`, without consuming the token,
and the database refuses to consume such a token without `high_value_confirmed_at`. Genie
also enforces a separate user turn (app/agent/policy.py). Trusting a client-supplied boolean
is a compromise for headless MCP clients, which only have the 8 required tools; production
would need an out-of-band human confirmation (UI modal, OTP, or 3DS) bound to the token.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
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
from app.services.cart import closed_restaurant_error, load_cart_contents, unsafe_dish_error
from app.services.geo import MISSING_COORDS_NOTE, estimate_eta_minutes
from app.services.guardrails import (
    CONFIRMATION_TTL_MINUTES,
    HIGH_VALUE_THRESHOLD_INR,
    CommerceError,
    evaluate_dish_safety,
    parse_uuid,
)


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


@dataclass(frozen=True)
class _LockedCart:
    """A non-empty, open, profile-safe cart whose row is locked for this transaction."""

    id: UUID
    locked_at: datetime
    restaurant: RestaurantMeta
    items: list[CartItemSummary]

    @property
    def total_inr(self) -> int:
        return sum(item.line_total_inr for item in self.items)

    @property
    def prep_minutes(self) -> int:
        return max(item.prep_time_minutes for item in self.items)

    def hash_for(self, fulfillment_type: str) -> str:
        return compute_cart_hash(
            self.restaurant.id,
            fulfillment_type,
            [(item.dish_id, item.quantity, item.price_inr) for item in self.items],
        )


async def _lock_and_validate_cart(conn: psycopg.AsyncConnection, user: AuthUser) -> _LockedCart:
    """Lock the user's cart, then re-check it against live catalog and profile data.

    The lock must be its own statement. Under READ COMMITTED, a single locking query that
    waits on a concurrent add_to_cart would still return cart_items from its older snapshot.
    """
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT id, now() FROM public.carts WHERE user_id = %s FOR UPDATE", (user.id,)
        )
        locked = await cur.fetchone()
    meta, items = await load_cart_contents(conn, user) if locked else (None, [])
    if locked is None or meta is None or not items:
        raise CommerceError("CART_EMPTY", "Your cart is empty.", http_status=400)

    if not meta.is_open:
        raise await closed_restaurant_error(
            conn,
            user,
            restaurant_id=meta.id,
            restaurant_name=meta.name,
            city=meta.city,
            cuisine=meta.cuisine,
            dish_id=items[0].dish_id,
        )
    for item in items:
        safety = evaluate_dish_safety(
            veg_type=item.veg_type,
            jain_friendly=item.jain_friendly,
            dish_allergens=item.allergens,
            user_diet=user.diet,
            user_allergens=user.allergens,
        )
        if not safety.is_safe:
            raise await unsafe_dish_error(
                conn,
                user,
                restaurant_id=meta.id,
                dish_id=item.dish_id,
                dish_name=f"Cart item {item.name}",
                veg_type=item.veg_type,
                jain_friendly=item.jain_friendly,
                safety=safety,
            )
    return _LockedCart(id=locked[0], locked_at=locked[1], restaurant=meta, items=items)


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
        cart = await _lock_and_validate_cart(conn, user)
        meta = cart.restaurant

        delivery_address = delivery_lat = delivery_lng = eta_minutes = None
        if fulfillment_type == "delivery":
            delivery_address, delivery_lat, delivery_lng = user.address, user.lat, user.lng
            eta_minutes = estimate_eta_minutes(
                cart.prep_minutes, meta.lat, meta.lng, user.lat, user.lng
            )

        cart_hash = cart.hash_for(fulfillment_type)
        requires_hv = cart.total_inr > HIGH_VALUE_THRESHOLD_INR
        expires_at = cart.locked_at + timedelta(minutes=CONFIRMATION_TTL_MINUTES)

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
                    cart.id,
                    meta.id,
                    fulfillment_type,
                    cart_hash,
                    cart.total_inr,
                    cart.prep_minutes,
                    eta_minutes,
                    delivery_address,
                    delivery_lat,
                    delivery_lng,
                    requires_hv,
                    cart.locked_at,
                    expires_at,
                ),
            )
            confirmation_id = (await cur.fetchone())[0]

    return OrderPreviewResponse(
        confirmation_id=str(confirmation_id),
        expires_at=expires_at,
        fulfillment_type=fulfillment_type,
        restaurant=meta,
        items=cart.items,
        subtotal_inr=cart.total_inr,
        total_inr=cart.total_inr,
        prep_time_minutes=cart.prep_minutes,
        eta_minutes=eta_minutes,
        delivery_address=delivery_address,
        requires_high_value_confirmation=requires_hv,
        exceeds_user_budget=cart.total_inr > user.default_budget,
        user_budget_inr=user.default_budget,
        cart_hash=cart_hash,
        note=(
            MISSING_COORDS_NOTE if fulfillment_type == "delivery" and eta_minutes is None else None
        ),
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
    conf_uuid = parse_uuid(
        confirmation_id,
        error_code="CONFIRMATION_NOT_FOUND",
        label="Confirmation",
    )

    async with conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    now(), fulfillment_type, cart_hash, eta_minutes,
                    delivery_address, delivery_lat, delivery_lng,
                    requires_high_value_confirm, expires_at, consumed_at
                FROM public.order_confirmations
                WHERE id = %s AND user_id = %s
                FOR UPDATE
                """,
                (conf_uuid, user.id),
            )
            conf = await cur.fetchone()

        if conf is None:
            raise CommerceError(
                "CONFIRMATION_NOT_FOUND",
                "Confirmation token not found.",
                http_status=404,
            )

        (
            now_db,
            c_fulfillment,
            c_cart_hash,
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

        cart = await _lock_and_validate_cart(conn, user)
        if cart.hash_for(c_fulfillment) != c_cart_hash:
            raise CommerceError(
                "CART_CHANGED_AFTER_PREVIEW",
                "Your cart changed after preview. Please call preview_order again.",
                http_status=409,
            )

        # Eval/protocol compromise: trust boolean only after ownership/expiry/hash checks.
        # Leave consumed_at NULL on rejection so the user can explicitly confirm and retry.
        if c_requires_hv and not high_value_confirmed:
            raise CommerceError(
                "HIGH_VALUE_CONFIRMATION_REQUIRED",
                (
                    f"Order total ₹{cart.total_inr} exceeds ₹{HIGH_VALUE_THRESHOLD_INR}. "
                    "Explicit user confirmation is required (pass high_value_confirmed=true)."
                ),
                http_status=409,
                details={
                    "total_inr": cart.total_inr,
                    "threshold_inr": HIGH_VALUE_THRESHOLD_INR,
                },
            )

        hv_confirmed_at = now_db if c_requires_hv else None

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
                    cart.restaurant.id,
                    c_fulfillment,
                    c_address,
                    c_lat,
                    c_lng,
                    cart.prep_minutes,
                    c_eta,
                    cart.total_inr,
                    now_db,
                    cart.id,
                    source,
                    now_db,
                    cart.id,
                    cart.id,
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
        restaurant=cart.restaurant,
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
            for item in cart.items
        ],
        total_inr=cart.total_inr,
        prep_time_minutes=cart.prep_minutes,
        eta_minutes=c_eta,
        delivery_address=c_address,
        delivery_lat=c_lat,
        delivery_lng=c_lng,
        placed_at=now_db,
        cancelled_at=None,
        cancel_reason=None,
        events=[OrderStatusEventResponse(status="PLACED", source=source, created_at=now_db)],
    )
