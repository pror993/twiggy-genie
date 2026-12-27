"""Shared safety guardrails and structured commerce error types.

Enforced strictly in Python inside `app/services/` so REST and MCP callers
cannot bypass diet, allergen, closed-restaurant, or confirmation invariants.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple
from uuid import UUID

HIGH_VALUE_THRESHOLD_INR = 2000
CONFIRMATION_TTL_MINUTES = 10

# Diet strictness mapping (used when intersecting user.diet with optional query diet).
_DIET_RANK: dict[str, int] = {
    "nonveg": 0,
    "eggetarian": 1,
    "veg": 2,
    "jain": 3,
}


class CommerceError(Exception):
    """Structured domain error returned identically across REST and MCP layers."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 400,
        details: dict[str, Any] | None = None,
        safe_alternatives: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}
        self.safe_alternatives = safe_alternatives or []

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        if self.safe_alternatives:
            payload["safe_alternatives"] = self.safe_alternatives
        return payload


def parse_uuid(raw_id: str, *, error_code: str, label: str) -> UUID:
    """Parse a caller-supplied id, reporting malformed values as not found."""
    try:
        return UUID(raw_id)
    except ValueError as exc:
        raise CommerceError(error_code, f"{label} {raw_id!r} not found.", http_status=404) from exc


def stricter_diet(user_diet: str, requested_diet: str | None) -> str:
    """Return the stricter diet so filters never widen a user's safety constraint."""
    if requested_diet is None:
        return user_diet
    if _DIET_RANK[requested_diet] >= _DIET_RANK[user_diet]:
        return requested_diet
    return user_diet


def dish_matches_diet(veg_type: str, jain_friendly: bool, diet: str) -> bool:
    """Return True if a dish satisfies the given diet."""
    if diet == "jain":
        return veg_type == "veg" and jain_friendly
    if diet == "veg":
        return veg_type == "veg"
    if diet == "eggetarian":
        return veg_type in ("veg", "egg")
    if diet == "nonveg":
        return True
    raise ValueError(f"Unsupported diet: {diet!r}")


class DishSafety(NamedTuple):
    is_safe: bool
    unsafe_reasons: list[str]
    offending_allergens: list[str]


def evaluate_dish_safety(
    *,
    veg_type: str,
    jain_friendly: bool,
    dish_allergens: Sequence[str],
    user_diet: str,
    user_allergens: Sequence[str],
) -> DishSafety:
    """Check a dish against a user's allergens and diet."""
    reasons: list[str] = []
    offending = sorted(set(dish_allergens) & set(user_allergens))
    if offending:
        reasons.append(f"ALLERGEN_VIOLATION: contains {', '.join(offending)}")
    if not dish_matches_diet(veg_type, jain_friendly, user_diet):
        if user_diet == "jain":
            reasons.append("DIET_VIOLATION: dish is not Jain-friendly")
        else:
            reasons.append(
                f"DIET_VIOLATION: dish is '{veg_type}', incompatible with diet '{user_diet}'"
            )
    return DishSafety(not reasons, reasons, offending)
