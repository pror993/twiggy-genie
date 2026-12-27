"""FastAPI application entrypoint and lifespan wiring."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import psycopg
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout

from app.agent.graph import ThreadRegistry, build_genie_graph
from app.agent.llm_router import LLMRouter, load_model_specs
from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.commerce import router as commerce_router
from app.api.health import router as health_router
from app.api.orders import router as orders_stream_router
from app.api.profile import router as profile_router
from app.api.usage import router as usage_router
from app.auth.jwks import JWKSJWTVerifier
from app.auth.supabase import SupabaseAuthClient
from app.config import Settings, get_settings
from app.db import create_pool
from app.mcp.server import create_mcp_app
from app.services.cache import InMemoryTTLCache
from app.services.catalog import load_catalog_snapshot
from app.services.guardrails import CommerceError
from app.services.telemetry import RequestTelemetryMiddleware, UsageMeter

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with Streamable HTTP /mcp."""
    resolved = settings or get_settings()

    # Build MCP server + session_manager up front so lifespan can enter session_manager.run().
    application: FastAPI
    usage_meter = UsageMeter()
    mcp_server, mcp_asgi_app = create_mcp_app(
        resolved,
        get_pool=lambda: application.state.db_pool,
        get_verifier=lambda: application.state.jwt_verifier,
        get_cache=lambda: application.state.cache,
        usage_meter=usage_meter,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = create_pool(resolved)
        await pool.open(wait=True)
        http_client: httpx.AsyncClient | None = None
        try:
            http_client = httpx.AsyncClient(timeout=15.0)
            app.state.settings = resolved
            app.state.db_pool = pool
            app.state.http_client = http_client
            app.state.cache = InMemoryTTLCache(enabled=resolved.cache_enabled)
            app.state.usage_meter = usage_meter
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
            app.state.llm_router = LLMRouter(
                load_model_specs(resolved),
                mode=resolved.llm_routing_mode,
                cooldown_seconds=resolved.llm_cooldown_seconds,
                timeout_seconds=resolved.llm_timeout_seconds,
                on_call=lambda tel, uid=None: usage_meter.record_llm_call(
                    provider=tel.provider,
                    model=tel.model,
                    model_alias=tel.name,
                    latency_ms=tel.latency_ms,
                    input_tokens=tel.input_tokens,
                    output_tokens=tel.output_tokens,
                    cached_tokens=tel.cached_tokens,
                    reasoning_tokens=tel.reasoning_tokens,
                    estimated_cost_usd=tel.estimated_cost_usd,
                    actual_cost_usd=tel.actual_cost_usd,
                    fallback_used=tel.fallback_used,
                    outcome=tel.outcome,
                    error_type=tel.error_type,
                    user_id=uid,
                ),
            )
            app.state.thread_registry = ThreadRegistry()
            app.state.genie_graph = build_genie_graph(usage_meter=usage_meter)
            app.state.mcp_server = mcp_server
            app.state.mcp_asgi_app = mcp_asgi_app
            if resolved.cache_enabled and hasattr(pool, "connection"):
                try:
                    async def _prewarm() -> None:
                        async with pool.connection() as conn:
                            # Skip cleanly for minimal offline test pool stubs.
                            if not hasattr(conn, "cursor"):
                                return
                            await load_catalog_snapshot(
                                conn,
                                cache=app.state.cache,
                                cache_ttl_seconds=resolved.catalog_cache_ttl_seconds,
                            )

                    await asyncio.wait_for(_prewarm(), timeout=12.0)
                except (psycopg.Error, PoolTimeout, TimeoutError):
                    logger.warning(
                        "Catalog cache pre-warm skipped due to transient DB timeout/error.",
                        exc_info=False,
                    )
            async with mcp_server.session_manager.run():
                yield
        finally:
            try:
                if http_client is not None:
                    await http_client.aclose()
            finally:
                await pool.close()

    application = FastAPI(title="Twiggy Genie API", version="0.1.0", lifespan=lifespan)

    # Pure ASGI HTTP request telemetry (safe for SSE / Streamable HTTP).
    application.add_middleware(RequestTelemetryMiddleware, meter=usage_meter)

    # CORSMiddleware wraps the entire app (strictly outside MCPAuthMiddleware) so browser
    # OPTIONS /mcp and PATCH /api/profile preflights succeed and expose Mcp-Session-Id.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_allow_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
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
    application.include_router(orders_stream_router)
    application.include_router(chat_router)
    application.include_router(usage_router)

    # Mount /mcp last at root so POST /mcp serves directly with no 307 trailing-slash redirect.
    application.mount("/", mcp_asgi_app)
    return application


app = create_app()
