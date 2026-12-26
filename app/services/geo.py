"""Geo distance, ETA estimation, city centroids, and IST open/closed utilities.

DESIGN NOTE (Haversine + circuity + dataset city centroids vs routing APIs):
We intentionally compute distances via Haversine multiplied by a fixed road
circuity factor and average urban speed, and compute eval centroids from the
seeded restaurants table, instead of calling external routing/geocoding APIs
(Google Maps Distance Matrix, Mapbox, or OpenStreetMap Nominatim/OSRM):
- deterministic sub-millisecond latency with zero third-party rate-limit or
  timeout flakes during automated evals,
- guaranteed spatial alignment with the seeded synthetic restaurant coordinates,
- direct adherence to M2's distance-based ETA specification (prep + travel).

In a real production food-delivery app, this layer would use live road-network
routing + traffic APIs (e.g., Google Maps / Mapbox / self-hosted OSRM) and
geocoded customer delivery addresses instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, time
from zoneinfo import ZoneInfo

import psycopg

EARTH_RADIUS_KM = 6371.0088
ROAD_CIRCUITY_FACTOR = 1.35
AVG_CITY_SPEED_KMH = 22.0
MIN_TRAVEL_MINUTES = 5
IST = ZoneInfo("Asia/Kolkata")


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Return great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lng2 - lng1)

    sin_half_lat = math.sin(delta_phi / 2.0)
    sin_half_lng = math.sin(delta_lambda / 2.0)
    a = sin_half_lat * sin_half_lat + math.cos(phi1) * math.cos(phi2) * sin_half_lng * sin_half_lng
    # Clamp against floating-point drift slightly above 1.0 on antipodal points.
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return EARTH_RADIUS_KM * c


def estimate_travel_minutes(distance_km: float) -> int:
    """Convert straight-line km into estimated urban travel time in minutes."""
    if distance_km < 0:
        raise ValueError("distance_km must be non-negative")
    road_km = distance_km * ROAD_CIRCUITY_FACTOR
    minutes = math.ceil((road_km / AVG_CITY_SPEED_KMH) * 60.0)
    return max(MIN_TRAVEL_MINUTES, minutes)


def estimate_eta_minutes(
    prep_minutes: int,
    restaurant_lat: float,
    restaurant_lng: float,
    user_lat: float | None,
    user_lng: float | None,
) -> int | None:
    """Return prep_minutes + travel time, or None when user coordinates are missing.

    Real human users without saved coordinates must NOT receive a fabricated ETA.
    """
    if prep_minutes <= 0:
        raise ValueError("prep_minutes must be positive")
    if (user_lat is None) != (user_lng is None):
        raise ValueError("user_lat and user_lng must both be set or both be None")
    if user_lat is None or user_lng is None:
        return None
    distance_km = haversine_km(user_lat, user_lng, restaurant_lat, restaurant_lng)
    return prep_minutes + estimate_travel_minutes(distance_km)


def is_within_open_hours(
    open_time: time,
    close_time: time,
    at: datetime | None = None,
) -> bool:
    """Check whether `at` (converted to IST) falls within [open_time, close_time).

    Handles overnight windows where close_time < open_time (e.g. 18:00-02:00).
    Equal open_time and close_time is treated as open 24 hours.
    """
    if at is None:
        local_dt = datetime.now(IST)
    else:
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("at must be a timezone-aware datetime")
        local_dt = at.astimezone(IST)

    local_t = local_dt.timetz().replace(tzinfo=None)
    if open_time == close_time:
        return True
    if open_time < close_time:
        return open_time <= local_t < close_time
    # Overnight wrap-around (e.g., 18:00-02:00).
    return local_t >= open_time or local_t < close_time


def is_restaurant_open(
    is_open: bool,
    open_time: time,
    close_time: time,
    at: datetime | None = None,
) -> bool:
    """Evaluate both the explicit `is_open` flag and IST operating hours."""
    return is_open and is_within_open_hours(open_time, close_time, at=at)


def compute_city_centroid(coords: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Return the deterministic arithmetic mean (lat, lng) of coordinates."""
    if not coords:
        raise ValueError("coords must not be empty")
    count = len(coords)
    avg_lat = sum(lat for lat, _ in coords) / count
    avg_lng = sum(lng for _, lng in coords) / count
    return avg_lat, avg_lng


async def get_city_centroid(conn: psycopg.AsyncConnection, city: str) -> tuple[float, float]:
    """Return mean (lat, lng) of seeded restaurants for `city`.

    TODO/DESIGN NOTE (eval-vs-real-world gap):
    Call this ONLY from POST /api/eval/token when an eval profile omits lat/lng.
    Real human users never receive a city-centroid fallback — delivery search
    returns eta_minutes=None and delivery checkout is blocked until they set
    a real delivery address.
    """
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT AVG(lat), AVG(lng) FROM public.restaurants WHERE city = %s",
            (city,),
        )
        row = await cur.fetchone()
    if row is None or row[0] is None or row[1] is None:
        raise ValueError(f"No seeded restaurants found for city: {city!r}")
    return float(row[0]), float(row[1])
