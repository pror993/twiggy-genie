"""Authenticated REST endpoints for catalog, cart, orders, and tracking."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request, status

from app.auth.deps import CurrentUser, FreshCurrentUser
from app.db import DbConn
from app.schemas.commerce import (
    AddToCartRequest,
    CancelOrderRequest,
    CartResponse,
    MenuResponse,
    OrderPreviewResponse,
    OrderResponse,
    PlaceOrderRequest,
    PreviewOrderRequest,
    RestaurantSearchResponse,
)
from app.services.cart import add_to_cart, view_cart
from app.services.catalog import get_menu, search_restaurants
from app.services.checkout import place_order, preview_order
from app.services.orders import cancel_order, list_orders, track_order

router = APIRouter(prefix="/api", tags=["commerce"])


@router.get("/restaurants")
async def list_restaurants(
    request: Request,
    user: CurrentUser,
    conn: DbConn,
    city: str | None = None,
    cuisine: str | None = None,
    query: str | None = None,
    diet: str | None = None,
    max_price: Annotated[int | None, Query(gt=0)] = None,
    min_rating: Annotated[float | None, Query(ge=0.0, le=5.0)] = None,
    max_eta_minutes: Annotated[int | None, Query(gt=0)] = None,
    min_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    include_closed: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> RestaurantSearchResponse:
    """Search restaurants and safe matching dishes scoped to the user's safety profile."""
    return await search_restaurants(
        conn,
        user,
        city=city,
        cuisine=cuisine,
        query=query,
        diet=diet,
        max_price=max_price,
        min_rating=min_rating,
        max_eta_minutes=max_eta_minutes,
        min_spice=min_spice,
        max_spice=max_spice,
        include_closed=include_closed,
        limit=limit,
        cache=request.app.state.cache,
        cache_ttl_seconds=request.app.state.settings.catalog_cache_ttl_seconds,
    )


@router.get("/restaurants/{restaurant_id}/menu")
async def read_menu(
    request: Request,
    restaurant_id: str,
    user: CurrentUser,
    conn: DbConn,
    safe_only: bool = False,
    veg_type: str | None = None,
    max_price: Annotated[int | None, Query(gt=0)] = None,
    min_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
    max_spice: Annotated[int | None, Query(ge=0, le=5)] = None,
) -> MenuResponse:
    """Return a restaurant's menu annotated with per-user safety and ETA."""
    return await get_menu(
        conn,
        user,
        restaurant_id,
        safe_only=safe_only,
        veg_type=veg_type,
        max_price=max_price,
        min_spice=min_spice,
        max_spice=max_spice,
        cache=request.app.state.cache,
        cache_ttl_seconds=request.app.state.settings.catalog_cache_ttl_seconds,
    )


@router.get("/cart")
async def read_cart(
    user: CurrentUser,
    conn: DbConn,
) -> CartResponse:
    """Return the authenticated user's cart with totals, budget, and high-value flags."""
    return await view_cart(conn, user)


@router.post("/cart/items")
async def mutate_cart_item(
    payload: AddToCartRequest,
    user: FreshCurrentUser,
    conn: DbConn,
) -> CartResponse:
    """Add, adjust, replace, or remove a dish in the cart."""
    return await add_to_cart(
        conn,
        user,
        dish_id=payload.dish_id,
        quantity=payload.quantity,
        mode=payload.mode,
        replace_cart=payload.replace_cart,
    )


@router.post("/orders/preview")
async def create_order_preview(
    user: FreshCurrentUser,
    conn: DbConn,
    payload: PreviewOrderRequest | None = None,
) -> OrderPreviewResponse:
    """Validate cart and issue a 10-minute confirmation_id for place_order."""
    req = payload or PreviewOrderRequest()
    return await preview_order(conn, user, fulfillment_type=req.fulfillment_type)


@router.post("/orders", status_code=status.HTTP_201_CREATED)
async def create_order(
    payload: PlaceOrderRequest,
    user: FreshCurrentUser,
    conn: DbConn,
) -> OrderResponse:
    """Place an order using a valid, unexpired, unused confirmation_id."""
    return await place_order(
        conn,
        user,
        confirmation_id=payload.confirmation_id,
        high_value_confirmed=payload.high_value_confirmed,
        source="user",
    )


@router.get("/orders")
async def read_orders(
    user: CurrentUser,
    conn: DbConn,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[OrderResponse]:
    """List the authenticated user's orders newest-first."""
    return await list_orders(conn, user, limit=limit)


@router.get("/orders/{order_id}")
async def read_order(
    order_id: str,
    user: CurrentUser,
    conn: DbConn,
) -> OrderResponse:
    """Track an order (advancing the deterministic lifecycle simulator as needed)."""
    return await track_order(conn, user, order_id=order_id)


@router.post("/orders/{order_id}/cancel")
async def cancel_user_order(
    order_id: str,
    user: FreshCurrentUser,
    conn: DbConn,
    payload: CancelOrderRequest | None = None,
) -> OrderResponse:
    """Cancel an order while in PLACED or ACCEPTED status."""
    reason = payload.reason if payload is not None else None
    return await cancel_order(conn, user, order_id=order_id, reason=reason, source="user")
