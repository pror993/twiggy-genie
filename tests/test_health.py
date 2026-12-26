"""Offline and live tests for GET /health and seeded city centroids."""

from __future__ import annotations

import asyncio
import json
import math
from collections import defaultdict
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.api import health as health_module
from app.config import Settings
from app.main import create_app
from app.services.geo import compute_city_centroid, get_city_centroid

RESTAURANTS_JSON = Path(__file__).resolve().parent.parent / "data" / "twiggy_genie_v1" / (
    "restaurants.json"
)


class _DummyPool:
    async def open(self, wait: bool = True) -> None:  # noqa: ARG002
        return None

    async def close(self) -> None:
        return None


def test_health_returns_503_when_db_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _always_false(_pool: object) -> bool:
        return False

    monkeypatch.setattr(main_module, "create_pool", lambda _settings: _DummyPool())
    monkeypatch.setattr(health_module, "check_db_health", _always_false)
    fake_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="sb_publishable_dummy",
        supabase_secret_key="sb_secret_dummy",
    )
    app = create_app(settings=fake_settings)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "error", "database": "unavailable"}


@pytest.mark.live
def test_health_live_supabase() -> None:
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


@pytest.mark.live
def test_get_city_centroid_matches_seeded_dataset() -> None:
    restaurants = json.loads(RESTAURANTS_JSON.read_text(encoding="utf-8"))
    by_city: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in restaurants:
        by_city[r["city"]].append((r["lat"], r["lng"]))

    from app.config import get_settings

    db_url = get_settings().database_url.get_secret_value()

    async def _check() -> None:
        async with await psycopg.AsyncConnection.connect(db_url, connect_timeout=10) as conn:
            for city, coords in by_city.items():
                expected_lat, expected_lng = compute_city_centroid(coords)
                actual_lat, actual_lng = await get_city_centroid(conn, city)
                assert math.isclose(actual_lat, expected_lat, abs_tol=1e-6)
                assert math.isclose(actual_lng, expected_lng, abs_tol=1e-6)
            with pytest.raises(ValueError):
                await get_city_centroid(conn, "Atlantis")

    asyncio.run(_check())
