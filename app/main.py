"""FastAPI application entrypoint and lifespan wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.health import router as health_router
from app.api.profile import router as profile_router
from app.auth.jwks import JWKSJWTVerifier
from app.auth.supabase import SupabaseAuthClient
from app.config import Settings, get_settings
from app.db import create_pool


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()
        pool = create_pool(resolved)
        await pool.open(wait=True)
        http_client = httpx.AsyncClient(timeout=15.0)
        app.state.settings = resolved
        app.state.db_pool = pool
        app.state.http_client = http_client
        app.state.supabase_auth = SupabaseAuthClient(
            http_client=http_client,
            supabase_url=resolved.supabase_url,
            publishable_key=resolved.supabase_publishable_key,
            secret_key=resolved.supabase_secret_key.get_secret_value(),
        )
        app.state.jwt_verifier = JWKSJWTVerifier(
            jwks_url=resolved.supabase_jwks_url,
            issuer=resolved.supabase_issuer,
        )
        try:
            yield
        finally:
            try:
                await http_client.aclose()
            finally:
                await pool.close()

    application = FastAPI(title="Twiggy Genie API", version="0.1.0", lifespan=lifespan)
    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(profile_router)
    return application


app = create_app()
