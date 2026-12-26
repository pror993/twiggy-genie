"""Shared Pydantic request/response schemas for Auth, Profile, and Eval Token."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.allergens import normalize_diet

CityName = Literal["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"]
DietName = Literal["veg", "jain", "eggetarian", "nonveg"]


class AuthUser(BaseModel):
    """Immutable authenticated user identity + safety profile loaded from Postgres."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    email: str | None = None
    city: CityName
    address: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lng: float | None = Field(default=None, ge=-180.0, le=180.0)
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


class SignupRequest(BaseModel):
    """Human signup payload. Address/coords remain optional (strict null behavior).

    password min_length=6 matches Supabase Auth's default GOTRUE_PASSWORD_MIN_LENGTH.
    (Note: /auth/v1/settings does not expose custom password_min_length overrides.)
    """

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=6, max_length=128)
    city: str
    diet: DietName = "veg"
    allergens: list[str] = Field(default_factory=list)
    budget: int = Field(default=500, gt=0)
    address: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lng: float | None = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("diet", mode="before")
    @classmethod
    def _normalize_diet(cls, value: Any) -> Any:
        return normalize_diet(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_coords_pair(self) -> SignupRequest:
        if (self.lat is None) != (self.lng is None):
            raise ValueError("lat and lng must both be provided or both be omitted")
        if self.address is not None and not self.address.strip():
            raise ValueError("address must not be blank")
        return self


class LoginRequest(BaseModel):
    """Human password login payload."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=128)


class AuthResponse(BaseModel):
    """Response for signup and login endpoints."""

    token: str | None
    user: ProfileResponse
    email_confirmation_required: bool = False


class ProfileUpdateRequest(BaseModel):
    """Partial profile update; distinguishes omitted fields from explicit null."""

    model_config = ConfigDict(extra="forbid")

    city: str | None = None
    address: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lng: float | None = Field(default=None, ge=-180.0, le=180.0)
    diet: DietName | None = None
    allergens: list[str] | None = None
    budget: int | None = Field(default=None, gt=0)

    @field_validator("diet", mode="before")
    @classmethod
    def _normalize_diet(cls, value: Any) -> Any:
        return normalize_diet(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_non_null_scalars(self) -> ProfileUpdateRequest:
        if "address" in self.model_fields_set and self.address is not None:
            if not self.address.strip():
                raise ValueError("address must not be blank")
        for required_if_present in ("city", "diet", "allergens", "budget"):
            if required_if_present in self.model_fields_set and getattr(
                self, required_if_present
            ) is None:
                raise ValueError(f"{required_if_present} cannot be set to null")
        return self


class EvalTokenRequest(BaseModel):
    """Grading contract for POST /api/eval/token plus optional explicit address/coords."""

    model_config = ConfigDict(extra="forbid")

    diet: DietName
    allergens: list[str] = Field(default_factory=list)
    city: str
    budget: int = Field(default=500, gt=0)
    address: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lng: float | None = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("allergens", mode="before")
    @classmethod
    def _null_allergens_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("budget", mode="before")
    @classmethod
    def _null_budget_to_default(cls, value: Any) -> Any:
        return 500 if value is None else value

    @field_validator("diet", mode="before")
    @classmethod
    def _normalize_diet(cls, value: Any) -> Any:
        return normalize_diet(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_coords_pair(self) -> EvalTokenRequest:
        if (self.lat is None) != (self.lng is None):
            raise ValueError("lat and lng must both be provided or both be omitted")
        if self.address is not None and not self.address.strip():
            raise ValueError("address must not be blank")
        return self


class EvalTokenResponse(BaseModel):
    """Response matching the exact required grading contract."""

    token: str
