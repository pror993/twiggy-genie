"""Deterministic checkout policy: when Genie may call place_order.

The model never decides this. Server-tracked confirmation state requires a preview that was
shown to the user, a new user turn, a matching confirmation_id, and for orders above ₹2,000
a prior explicit warning.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

_CONFIRM_CUE_RE = re.compile(
    r"\b(confirm|place|proceed|go ahead|would you like|shall i|ready)\b|\?",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"(₹|rs\.?\s*\d|inr\s*\d)", re.IGNORECASE)
_HV_WARNING_RE = re.compile(r"(2,?000|high[- ]value|exceeds?|warning)", re.IGNORECASE)
_TERMINAL_CONFIRMATION_ERRORS = frozenset(
    {
        "CONFIRMATION_EXPIRED",
        "CONFIRMATION_ALREADY_USED",
        "CONFIRMATION_NOT_FOUND",
        "CART_CHANGED_AFTER_PREVIEW",
        "CONFIRMATION_ADDRESS_CHANGED",
        "RESTAURANT_CLOSED",
        "ALLERGEN_VIOLATION",
        "DIET_VIOLATION",
        "ADDRESS_REQUIRED",
        "CART_EMPTY",
    }
)


class PolicyBlock(NamedTuple):
    code: str
    message: str


UNSAFE_PARALLEL_CHECKOUT = PolicyBlock(
    "POLICY_UNSAFE_PARALLEL_TOOL_CALL",
    "place_order cannot be batched with preview_order, add_to_cart, or another place_order call.",
)


def cleared_confirmation_state() -> dict[str, Any]:
    """Return the confirmation slice of GenieState with no pending preview."""
    return {
        "pending_confirmation_id": None,
        "pending_total_inr": None,
        "preview_turn_id": None,
        "preview_presented": False,
        "pending_high_value": False,
        "high_value_notice_turn_id": None,
    }


def next_confirmation_state(
    current: Mapping[str, Any],
    tool_name: str,
    result: Mapping[str, Any],
    turn_id: int,
) -> dict[str, Any]:
    """Return the confirmation state after a tool result."""
    ok = result["ok"]
    if tool_name == "preview_order" and ok:
        return {
            **cleared_confirmation_state(),
            "pending_confirmation_id": result.get("confirmation_id"),
            "pending_total_inr": result.get("total_inr"),
            "preview_turn_id": turn_id,
            "pending_high_value": bool(result.get("requires_high_value_confirmation")),
        }
    error_code = result.get("error_code")
    if tool_name == "place_order" and error_code == "HIGH_VALUE_CONFIRMATION_REQUIRED":
        return {**current, "pending_high_value": True, "high_value_notice_turn_id": None}

    preview_ended = (
        tool_name == "preview_order"
        or (tool_name == "add_to_cart" and ok)
        or (tool_name == "place_order" and (ok or error_code in _TERMINAL_CONFIRMATION_ERRORS))
    )
    return cleared_confirmation_state() if preview_ended else dict(current)


def looks_like_order_preview(
    text: str,
    *,
    expected_total_inr: int | None,
    requires_high_value: bool,
) -> bool:
    """Require real order-summary details (not 1-word filler) before unlocking place_order."""
    stripped = text.strip()
    if len(stripped) < 12 or len(stripped.split()) < 3:
        return False
    has_currency = _CURRENCY_RE.search(stripped) is not None
    if not has_currency and not _CONFIRM_CUE_RE.search(stripped):
        return False

    if expected_total_inr is None:
        if not has_currency:
            return False
    elif not re.search(
        rf"(?<!\d)(?:{expected_total_inr}|{expected_total_inr:,})(?!\d)",
        stripped,
    ):
        return False
    return not requires_high_value or _HV_WARNING_RE.search(stripped) is not None


def has_unsafe_parallel_checkout(tool_calls: Sequence[Mapping[str, Any]]) -> bool:
    """Detect place_order batched with another place_order or a call that changes its basis."""
    names = [tc["name"] for tc in tool_calls]
    return names.count("place_order") > 1 or (
        "place_order" in names and ("preview_order" in names or "add_to_cart" in names)
    )


def evaluate_place_order(
    state: Mapping[str, Any],
    args: Mapping[str, Any],
    turn_id: int,
) -> PolicyBlock | None:
    """Return why place_order must be blocked, or None when the user has confirmed."""
    high_value_confirmed = args.get("high_value_confirmed") or False
    if not isinstance(high_value_confirmed, bool):
        return PolicyBlock(
            "POLICY_INVALID_HIGH_VALUE_FLAG",
            "high_value_confirmed must be a JSON boolean (true or false).",
        )

    pending_id = state.get("pending_confirmation_id")
    preview_turn_id = state.get("preview_turn_id")
    if pending_id is None or preview_turn_id is None:
        return PolicyBlock(
            "POLICY_PREVIEW_REQUIRED",
            "Call preview_order first, show the itemized cart preview to the user, and wait for "
            "their confirmation in a new turn.",
        )
    if preview_turn_id >= turn_id:
        return PolicyBlock(
            "POLICY_CHECKOUT_REQUIRES_USER_CONFIRMATION",
            "Cannot call place_order in the same turn as preview_order. Present the preview and "
            "wait for the user's explicit 'yes' next turn.",
        )
    if not state.get("preview_presented"):
        return PolicyBlock(
            "POLICY_PREVIEW_NOT_PRESENTED",
            "Show the itemized order preview to the user first and wait for their confirmation "
            "in a new turn before calling place_order.",
        )
    if args.get("confirmation_id") != pending_id:
        return PolicyBlock(
            "POLICY_CONFIRMATION_MISMATCH",
            "confirmation_id does not match the latest preview shown to the user. Call "
            "preview_order and wait for confirmation.",
        )
    if state.get("pending_high_value"):
        notice_turn_id = state.get("high_value_notice_turn_id")
        if notice_turn_id is None or notice_turn_id >= turn_id:
            return PolicyBlock(
                "POLICY_HIGH_VALUE_REQUIRES_USER_CONFIRMATION",
                "This order exceeds ₹2,000. Explicitly warn the user and wait for a fresh "
                "confirmation turn before calling place_order.",
            )
        if not high_value_confirmed:
            return PolicyBlock(
                "POLICY_HIGH_VALUE_FLAG_REQUIRED",
                "Order exceeds ₹2,000; pass high_value_confirmed=true only after the user "
                "confirmed the high-value warning.",
            )
    return None
