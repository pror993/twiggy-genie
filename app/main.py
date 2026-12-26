"""FastAPI application entrypoint and lifespan wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.commerce import router as commerce_router
from app.api.health import router as health_router
from app.api.profile import router as profile_router
from app.auth.jwks import JWKSJWTVerifier
from app.auth.supabase import SupabaseAuthClient
from app.config import Settings, get_settings
from app.db import create_pool
from app.mcp.server import create_mcp_app
from app.services.guardrails import CommerceError


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with Streamable HTTP /mcp."""
    resolved = settings or get_settings()

    # Build MCP server + session_manager up front so lifespan can enter session_manager.run().
    application: FastAPI
    mcp_server, mcp_asgi_app = create_mcp_app(
        resolved,
        get_pool=lambda: application.state.db_pool,
        get_verifier=lambda: application.state.jwt_verifier,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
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
            async with mcp_server.session_manager.run():
                yield
        finally:
            try:
                await http_client.aclose()
            finally:
                await pool.close()

    application = FastAPI(title="Twiggy Genie API", version="0.1.0", lifespan=lifespan)

    # CORSMiddleware wraps the entire app (strictly outside MCPAuthMiddleware) so browser
    # OPTIONS /mcp preflights succeed without auth and expose Mcp-Session-Id.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_allow_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "Mcp-Session-Id",
            "Mcp-Protocol-Version",
            "Last-Event-Id",
        ],
        expose_headers=["Mcp-Session-Id"],
    )

    @application.exception_handler(CommerceError)
    async def _commerce_error_handler(_request: Request, exc: CommerceError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_payload())

    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(profile_router)
    application.include_router(commerce_router)

    # Mount /mcp last at root so POST /mcp serves directly with no 307 trailing-slash redirect.
    application.mount("/", mcp_asgi_app)
    return application


app = create_app()
