"""Postgres connection pool management (Supabase Session pooler :5432)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from fastapi import Request
from psycopg_pool import ConnectionPool, PoolTimeout

from app.config import Settings

logger = logging.getLogger(__name__)


def create_pool(settings: Settings) -> ConnectionPool:
    """Construct a closed sync ConnectionPool sized conservatively for Session mode."""
    return ConnectionPool(
        conninfo=settings.database_url.get_secret_value(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=10.0,
        open=False,
    )


@contextmanager
def pool_connection(pool: ConnectionPool) -> Iterator[psycopg.Connection]:
    """Borrow a pooled Postgres connection and return it cleanly on exit."""
    with pool.connection() as conn:
        yield conn


def get_db(request: Request) -> Iterator[psycopg.Connection]:
    """FastAPI dependency yielding a pooled Postgres connection."""
    pool: ConnectionPool = request.app.state.db_pool
    with pool_connection(pool) as conn:
        yield conn


def check_db_health(pool: ConnectionPool) -> bool:
    """Run SELECT 1 against Postgres without leaking connection details on error."""
    try:
        with pool_connection(pool) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            row = cur.fetchone()
            return row == (1,)
    except (psycopg.Error, PoolTimeout):
        logger.warning("Database health check failed.", exc_info=False)
        return False
