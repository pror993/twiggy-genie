"""Authenticated usage and credit-metering endpoint for the current user."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.auth.deps import CurrentUser
from app.services.telemetry import UsageMeter

router = APIRouter(prefix="/api", tags=["usage"])


@router.get("/usage")
async def get_my_usage(request: Request, user: CurrentUser) -> dict[str, Any]:
    """Return token, estimated/actual USD cost, tool, and guardrail counts for the current user."""
    meter: UsageMeter = request.app.state.usage_meter
    return {"user_id": str(user.id), **meter.user_snapshot(user.id)}
