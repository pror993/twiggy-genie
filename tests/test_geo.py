"""Unit tests for Haversine distance, ETA, centroids, and IST open/closed logic."""

from __future__ import annotations

import math
from datetime import UTC, datetime, time

import pytest

from app.services.geo import (
    IST,
    compute_city_centroid,
    estimate_eta_minutes,
    estimate_travel_minutes,
    haversine_km,
    is_restaurant_open,
    is_within_open_hours,
)


def test_haversine_same_point_is_zero() -> None:
    assert haversine_km(12.9716, 77.5946, 12.9716, 77.5946) == 0.0


def test_haversine_bengaluru_to_mumbai() -> None:
    dist = haversine_km(12.9716, 77.5946, 19.0760, 72.8777)
    assert math.isclose(dist, 845.0, abs_tol=5.0)


def test_haversine_antipodal_does_not_domain_error() -> None:
    dist = haversine_km(0.0, 0.0, 0.0, 180.0)
    assert math.isclose(dist, math.pi * 6371.0088, rel_tol=1e-9)


def test_estimate_travel_minutes_clamps_and_rounds_up() -> None:
    assert estimate_travel_minutes(0.0) == 5
    assert estimate_travel_minutes(0.5) == 5
    # 5.0 * 1.35 / 22 * 60 = 18.409... -> 19
    assert estimate_travel_minutes(5.0) == 19
    with pytest.raises(ValueError):
        estimate_travel_minutes(-0.1)


def test_estimate_eta_minutes_null_user_coords_returns_none() -> None:
    assert estimate_eta_minutes(15, 12.97, 77.59, None, None) is None


def test_estimate_eta_minutes_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        estimate_eta_minutes(15, 12.97, 77.59, 12.98, None)
    with pytest.raises(ValueError):
        estimate_eta_minutes(15, 12.97, 77.59, None, 77.60)
    with pytest.raises(ValueError):
        estimate_eta_minutes(0, 12.97, 77.59, 12.98, 77.60)


def test_estimate_eta_minutes_combines_prep_and_travel() -> None:
    # Same location -> minimum 5 min travel + 12 min prep = 17 min.
    assert estimate_eta_minutes(12, 12.97, 77.59, 12.97, 77.59) == 17


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [
        (9, 59, False),
        (10, 0, True),
        (15, 30, True),
        (22, 59, True),
        (23, 0, False),
        (23, 30, False),
    ],
)
def test_daytime_open_hours_ist(hour: int, minute: int, expected: bool) -> None:
    at = datetime(2026, 12, 26, hour, minute, tzinfo=IST)
    assert is_within_open_hours(time(10, 0), time(23, 0), at=at) is expected


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [
        (17, 59, False),
        (18, 0, True),
        (23, 59, True),
        (0, 0, True),
        (1, 59, True),
        (2, 0, False),
        (12, 0, False),
    ],
)
def test_overnight_open_hours_ist(hour: int, minute: int, expected: bool) -> None:
    at = datetime(2026, 12, 26, hour, minute, tzinfo=IST)
    assert is_within_open_hours(time(18, 0), time(2, 0), at=at) is expected


def test_open_hours_converts_utc_to_ist() -> None:
    # 19:30 UTC == 01:00 IST (next day): open for 18:00-02:00, closed for 10:00-23:00.
    utc_dt = datetime(2026, 12, 26, 19, 30, tzinfo=UTC)
    assert is_within_open_hours(time(18, 0), time(2, 0), at=utc_dt) is True
    assert is_within_open_hours(time(10, 0), time(23, 0), at=utc_dt) is False


def test_open_hours_equal_times_is_24h() -> None:
    at = datetime(2026, 12, 26, 4, 0, tzinfo=IST)
    assert is_within_open_hours(time(0, 0), time(0, 0), at=at) is True


def test_open_hours_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError):
        is_within_open_hours(time(10, 0), time(23, 0), at=datetime(2026, 12, 26, 12, 0))


def test_is_restaurant_open_respects_flag() -> None:
    midday = datetime(2026, 12, 26, 13, 0, tzinfo=IST)
    assert is_restaurant_open(False, time(10, 0), time(23, 0), at=midday) is False
    assert is_restaurant_open(True, time(10, 0), time(23, 0), at=midday) is True


def test_compute_city_centroid() -> None:
    lat, lng = compute_city_centroid([(12.0, 77.0), (14.0, 79.0)])
    assert lat == 13.0
    assert lng == 78.0
    with pytest.raises(ValueError):
        compute_city_centroid([])
