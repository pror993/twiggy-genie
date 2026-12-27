"""Async Postgres connection pool management (Supabase Session pooler :5432)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import Request
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import Settings

logger = logging.getLogger(__name__)


def create_pool(settings: Settings) -> AsyncConnectionPool:
    """Construct a closed AsyncConnectionPool sized conservatively for Session mode."""
    return AsyncConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=10.0,
        # Fail fast on dropped cross-region TCP handshakes so pool workers retry promptly.
        kwargs={"connect_timeout": 8},
        open=False,
    )


@asynccontextmanager
async def pool_connection(pool: AsyncConnectionPool) -> AsyncIterator[psycopg.AsyncConnection]:
    """Borrow a pooled async Postgres connection and return it cleanly on exit."""
    async with pool.connection() as conn:
        yield conn


async def get_db(request: Request) -> AsyncIterator[psycopg.AsyncConnection]:
    """FastAPI dependency yielding a pooled async Postgres connection."""
    pool: AsyncConnectionPool = request.app.state.db_pool
    async with pool_connection(pool) as conn:
        yield conn


async def check_db_health(pool: AsyncConnectionPool) -> bool:
    """Run SELECT 1 against Postgres without leaking connection details on error."""
    try:
        async with pool_connection(pool) as conn, conn.cursor() as cur:
            await cur.execute("SELECT 1")
            row = await cur.fetchone()
            return row == (1,)
    except (psycopg.Error, PoolTimeout):
        logger.warning("Database health check failed.", exc_info=False)
        return False
