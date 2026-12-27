"""Shared Pydantic request/response schemas for Auth, Profile, and Eval Token."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.services.allergens import normalize_diet

CityName = Literal["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"]
DietName = Literal["veg", "jain", "eggetarian", "nonveg"]

DEFAULT_BUDGET_INR = 500
_POSTGRES_INT_MAX = 2_147_483_647


def _normalize_diet_input(value: Any) -> Any:
    return normalize_diet(value) if isinstance(value, str) else value


Diet = Annotated[DietName, BeforeValidator(_normalize_diet_input)]
Budget = Annotated[int, Field(gt=0, le=_POSTGRES_INT_MAX)]
Address = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Latitude = Annotated[float, Field(ge=-90.0, le=90.0)]
Longitude = Annotated[float, Field(ge=-180.0, le=180.0)]


class AuthUser(BaseModel):
    """Immutable authenticated user identity + safety profile loaded from Postgres."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    email: str | None = None
    city: CityName
    address: str | None = None
    lat: Latitude | None = None
    lng: Longitude | None = None
    diet: DietName
    allergens: tuple[str, ...] = ()
    default_budget: int = Field(gt=0)
    is_eval: bool = False


class ProfileResponse(BaseModel):
    """Public profile payload (always includes lat/lng for frontend map pins)."""

    id: UUID
    city: CityName
    address: str | None
    lat: float | None
    lng: float | None
    diet: DietName
    allergens: list[str]
    budget: int
    is_eval: bool

    @classmethod
    def from_auth_user(cls, user: AuthUser) -> ProfileResponse:
        return cls(
            id=user.id,
            city=user.city,
            address=user.address,
            lat=user.lat,
            lng=user.lng,
            diet=user.diet,
            allergens=list(user.allergens),
            budget=user.default_budget,
            is_eval=user.is_eval,
        )


class _ProfileInput(BaseModel):
    """Profile fields shared by signup and eval-token requests."""

    model_config = ConfigDict(extra="forbid")

    city: str
    allergens: list[str] = Field(default_factory=list)
    budget: Budget = DEFAULT_BUDGET_INR
    address: Address | None = None
    lat: Latitude | None = None
    lng: Longitude | None = None

    @model_validator(mode="after")
    def _require_coords_pair(self) -> Self:
        if (self.lat is None) != (self.lng is None):
            raise ValueError("lat and lng must both be provided or both be omitted")
        return self


class SignupRequest(_ProfileInput):
    """Human signup payload. Address/coords remain optional (strict null behavior).

    password min_length=6 matches Supabase Auth's default GOTRUE_PASSWORD_MIN_LENGTH.
    """

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=6, max_length=128)
    diet: Diet = "veg"


class LoginRequest(BaseModel):
    """Human password login payload."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=1, max_length=1024)


class RefreshResponse(BaseModel):
    """New session tokens; the submitted refresh token must not be reused."""

    token: str
    refresh_token: str


class AuthResponse(BaseModel):
    """Response for signup and login endpoints."""

    token: str | None
    refresh_token: str | None
    user: ProfileResponse
    email_confirmation_required: bool = False


class ProfileUpdateRequest(BaseModel):
    """Partial profile update; distinguishes omitted fields from explicit null."""

    model_config = ConfigDict(extra="forbid")

    city: str | None = None
    address: Address | None = None
    lat: Latitude | None = None
    lng: Longitude | None = None
    diet: Diet | None = None
    allergens: list[str] | None = None
    budget: Budget | None = None

    @model_validator(mode="after")
    def _reject_null_for_required_fields(self) -> Self:
        for name in ("city", "diet", "allergens", "budget"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be set to null")
        return self


class EvalTokenRequest(_ProfileInput):
    """Grading contract for POST /api/eval/token plus optional explicit address/coords."""

    diet: Diet

    @field_validator("allergens", mode="before")
    @classmethod
    def _null_allergens_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("budget", mode="before")
    @classmethod
    def _null_budget_to_default(cls, value: Any) -> Any:
        return DEFAULT_BUDGET_INR if value is None else value


class EvalTokenResponse(BaseModel):
    """Response matching the exact required grading contract."""

    token: str
