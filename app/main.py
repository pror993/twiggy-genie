"""FastAPI application entrypoint and lifespan wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.health import router as health_router
from app.config import Settings, get_settings
from app.db import create_pool


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()
        pool = create_pool(resolved)
        pool.open(wait=True)
        app.state.settings = resolved
        app.state.db_pool = pool
        try:
            yield
        finally:
            pool.close()

    application = FastAPI(title="Twiggy Genie API", version="0.1.0", lifespan=lifespan)
    application.include_router(health_router)
    return application


app = create_app()
