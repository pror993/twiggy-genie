"""Health check endpoint verifying live async Postgres connectivity."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.db import check_db_health

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    """Verify the app process and pooled Postgres connection are alive."""
    if await check_db_health(request.app.state.db_pool):
        return JSONResponse(status_code=200, content={"status": "ok", "database": "ok"})
    return JSONResponse(
        status_code=503,
        content={"status": "error", "database": "unavailable"},
    )
