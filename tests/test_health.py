"""Live integration tests for GET /health and city centroids against Supabase AiOpen."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import health as health_module
from app.main import create_app
from app.services.geo import compute_city_centroid, get_city_centroid

RESTAURANTS_JSON = Path(__file__).resolve().parent.parent / "data" / "twiggy_genie_v1" / (
    "restaurants.json"
)


def test_health_live_supabase() -> None:
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_returns_503_when_db_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_module, "check_db_health", lambda _pool: False)
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "error", "database": "unavailable"}


def test_get_city_centroid_matches_seeded_dataset() -> None:
    restaurants = json.loads(RESTAURANTS_JSON.read_text(encoding="utf-8"))
    by_city: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in restaurants:
        by_city[r["city"]].append((r["lat"], r["lng"]))

    app = create_app()
    with TestClient(app), app.state.db_pool.connection() as conn:
        for city, coords in by_city.items():
            expected_lat, expected_lng = compute_city_centroid(coords)
            actual_lat, actual_lng = get_city_centroid(conn, city)
            assert math.isclose(actual_lat, expected_lat, abs_tol=1e-6)
            assert math.isclose(actual_lng, expected_lng, abs_tol=1e-6)
        with pytest.raises(ValueError):
            get_city_centroid(conn, "Atlantis")
