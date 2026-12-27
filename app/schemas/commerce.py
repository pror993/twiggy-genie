"""Shared Pydantic request/response schemas for Commerce API (and upcoming MCP)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.allergens import normalize_diet

CartMode = Literal["add", "set"]
FulfillmentType = Literal["delivery", "takeaway"]
OrderStatus = Literal[
    "PLACED",
    "ACCEPTED",
    "PREPARING",
    "OUT_FOR_DELIVERY",
    "DELIVERED",
    "CANCELLED",
]
VegType = Literal["veg", "egg", "nonveg"]


class SafeAlternative(BaseModel):
    dish_id: str
    restaurant_id: str
    restaurant_name: str
    name: str
    veg_type: VegType
    jain_friendly: bool
    spice_level: int
    price_inr: int
    prep_time_minutes: int
    rating: float
    allergens: list[str]


class DishSummary(BaseModel):
    dish_id: str
    restaurant_id: str
    name: str
    veg_type: VegType
    jain_friendly: bool
    spice_level: int
    price_inr: int
    prep_time_minutes: int
    rating: float
    allergens: list[str]
    eta_minutes: int | None
    is_safe_for_user: bool
    unsafe_reasons: list[str]


class RestaurantSummary(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    description: str
    sanitized_injection: bool
    lat: float
    lng: float
    rating: float
    open_time: str
    close_time: str
    is_open: bool
    price_band: int
    eta_minutes: int | None = None
    prep_time_minutes: int | None = None
    matching_safe_dish_count: int = 0
    sample_safe_dishes: list[SafeAlternative] = Field(default_factory=list)


class RestaurantSearchResponse(BaseModel):
    restaurants: list[RestaurantSummary]
    total_count: int
    note: str | None = None


class RestaurantMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    city: str
    cuisine: str
    description: str
    sanitized_injection: bool
    lat: float
    lng: float
    rating: float
    open_time: str
    close_time: str
    is_open: bool
    price_band: int


class MenuResponse(BaseModel):
    restaurant: RestaurantMeta
    dishes: list[DishSummary]
    note: str | None = None


class AddToCartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(default=1, ge=-50, le=50)
    mode: CartMode = "add"
    replace_cart: bool = False


class CartItemSummary(BaseModel):
    dish_id: str
    name: str
    veg_type: VegType
    jain_friendly: bool
    spice_level: int
    price_inr: int
    quantity: int
    line_total_inr: int
    prep_time_minutes: int
    allergens: list[str]
    is_safe_for_user: bool
    unsafe_reasons: list[str]


class CartResponse(BaseModel):
    restaurant: RestaurantMeta | None
    items: list[CartItemSummary]
    subtotal_inr: int
    total_inr: int
    prep_time_minutes: int | None
    eta_minutes: int | None
    exceeds_budget: bool
    user_budget_inr: int
    requires_high_value_confirmation: bool
    note: str | None = None


class PreviewOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fulfillment_type: FulfillmentType = "delivery"


class OrderPreviewResponse(BaseModel):
    confirmation_id: str
    expires_at: datetime
    fulfillment_type: FulfillmentType
    restaurant: RestaurantMeta
    items: list[CartItemSummary]
    subtotal_inr: int
    total_inr: int
    prep_time_minutes: int
    eta_minutes: int | None
    delivery_address: str | None
    requires_high_value_confirmation: bool
    exceeds_user_budget: bool
    user_budget_inr: int
    cart_hash: str
    note: str | None = None


class PlaceOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str = Field(min_length=1, max_length=64)
    high_value_confirmed: bool = False


class CancelOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=240)


class OrderItemResponse(BaseModel):
    dish_id: str | None
    name: str
    veg_type: VegType
    jain_friendly: bool
    allergens: list[str]
    unit_price_inr: int
    quantity: int
    line_total_inr: int


class OrderStatusEventResponse(BaseModel):
    status: OrderStatus
    source: str
    created_at: datetime


class OrderResponse(BaseModel):
    order_id: str
    confirmation_id: str
    status: OrderStatus
    fulfillment_type: FulfillmentType
    restaurant: RestaurantMeta
    items: list[OrderItemResponse]
    total_inr: int
    prep_time_minutes: int
    eta_minutes: int | None
    delivery_address: str | None
    delivery_lat: float | None
    delivery_lng: float | None
    placed_at: datetime
    cancelled_at: datetime | None
    cancel_reason: str | None
    events: list[OrderStatusEventResponse]


class SearchRestaurantsQuery(BaseModel):
    city: str | None = None
    cuisine: str | None = None
    query: str | None = None
    diet: str | None = None
    max_price: int | None = Field(default=None, gt=0)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    max_eta_minutes: int | None = Field(default=None, gt=0)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    include_closed: bool = False
    limit: int = Field(default=20, ge=1, le=100)

    @field_validator("diet", mode="before")
    @classmethod
    def _normalize_optional_diet(cls, value: Any) -> Any:
        if value is None:
            return None
        return normalize_diet(value) if isinstance(value, str) else value


class ErrorDetailResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    safe_alternatives: list[SafeAlternative] = Field(default_factory=list)
