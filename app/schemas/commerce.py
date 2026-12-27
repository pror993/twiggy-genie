"""Shared Pydantic request/response schemas shared by the Commerce API and MCP tools."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel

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


class RestaurantSummary(RestaurantMeta):
    eta_minutes: int | None = None
    prep_time_minutes: int | None = None
    matching_safe_dish_count: int = 0
    sample_safe_dishes: list[SafeAlternative] = Field(default_factory=list)


class RestaurantSearchResponse(BaseModel):
    restaurants: list[RestaurantSummary]
    total_count: int
    note: str | None = None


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

    @classmethod
    def empty(cls, user_budget_inr: int) -> CartResponse:
        return cls(
            restaurant=None,
            items=[],
            subtotal_inr=0,
            total_inr=0,
            prep_time_minutes=None,
            eta_minutes=None,
            exceeds_budget=False,
            user_budget_inr=user_budget_inr,
            requires_high_value_confirmation=False,
        )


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


class ToolError(BaseModel):
    """Why a tool call was refused. `details` can include safe_alternatives."""

    ok: Literal[False]
    error_code: str
    message: str
    details: dict[str, Any]


class SearchSuccess(RestaurantSearchResponse):
    ok: Literal[True]


class MenuSuccess(MenuResponse):
    ok: Literal[True]


class CartSuccess(CartResponse):
    ok: Literal[True]


class PreviewSuccess(OrderPreviewResponse):
    ok: Literal[True]


class OrderSuccess(OrderResponse):
    ok: Literal[True]


class ToolResult[SuccessT: BaseModel](RootModel[SuccessT | ToolError]):
    """An MCP tool's published output: its success shape or a ToolError, told apart by `ok`."""

    # MCP requires an object at the schema root, which a bare union does not declare.
    model_config = ConfigDict(json_schema_extra={"type": "object"})
