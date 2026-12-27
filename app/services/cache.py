"""Pluggable TTL cache abstraction for read-safe data only.

DESIGN NOTE (in-process TTL cache vs remote Redis/Upstash):
On a single-worker deployment serving a static ~1.5 MB catalog (120 restaurants,
3,000 dishes), an in-process dictionary with monotonic TTL expiry delivers
sub-microsecond reads with zero network hops, zero serialization overhead, and
no extra infrastructure dependency.

In a multi-replica / multi-worker production deployment where profile
invalidations and catalog refreshes must be coherent across instances, swap in
a Redis or Upstash implementation satisfying the `CacheBackend` protocol.

SAFETY RULE:
Cache ONLY read-safe catalog snapshots and short-TTL `AuthUser` profiles
(explicitly invalidated after commit on `PATCH /api/profile` with generation
guards against stale repopulation, and bypassed on all safety-critical writes).
NEVER cache `carts`, `order_confirmations`, `orders`, or `order_status_events`.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol
from uuid import UUID

CATALOG_SNAPSHOT_KEY = "catalog:snapshot:v1"

# (clears of the whole cache, deletes of this key): changes whenever a key is invalidated.
Generation = tuple[int, int]


def profile_cache_key(user_id: UUID) -> str:
    return f"profile:{user_id}"


class CacheBackend(Protocol):
    """Minimal key/value TTL cache protocol replaceable with Redis/Upstash."""

    def get(self, key: str) -> Any | None: ...

    def set(self, key: str, value: Any, ttl_seconds: float) -> None: ...

    def delete(self, key: str) -> None: ...

    def clear(self) -> None: ...

    def get_generation(self, key: str) -> Generation: ...

    def set_if_generation(
        self,
        key: str,
        value: Any,
        ttl_seconds: float,
        expected_generation: Generation,
    ) -> bool: ...


class InMemoryTTLCache:
    """Single-process bounded LRU TTL cache using a monotonic clock and key generations."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_entries: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._enabled = enabled
        self._max_entries = max_entries
        self._clock = clock
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._generations: dict[str, int] = {}
        self._global_generation = 0

    def get_generation(self, key: str) -> Generation:
        return self._global_generation, self._generations.get(key, 0)

    def get(self, key: str) -> Any | None:
        if not self._enabled:
            return None
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def _evict_if_full(self, key: str, now: float) -> None:
        if len(self._store) < self._max_entries or key in self._store:
            return
        expired = [k for k, (exp, _) in self._store.items() if now >= exp]
        for k in expired:
            self._store.pop(k, None)
        while len(self._store) >= self._max_entries:
            self._store.popitem(last=False)

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        if not self._enabled or ttl_seconds <= 0:
            return
        now = self._clock()
        self._evict_if_full(key, now)
        self._store[key] = (now + ttl_seconds, value)
        self._store.move_to_end(key)

    def set_if_generation(
        self,
        key: str,
        value: Any,
        ttl_seconds: float,
        expected_generation: Generation,
    ) -> bool:
        """Write only if `key` has not been invalidated since `expected_generation`."""
        if not self._enabled or ttl_seconds <= 0:
            return False
        if self.get_generation(key) != expected_generation:
            return False
        self.set(key, value, ttl_seconds)
        return True

    def delete(self, key: str) -> None:
        self._generations[key] = self._generations.get(key, 0) + 1
        self._store.pop(key, None)

    def clear(self) -> None:
        # Incrementing global generation invalidates cold/in-flight misses as well as warm keys,
        # and lets us drop per-key generation entries so memory stays bounded.
        self._global_generation += 1
        self._generations.clear()
        self._store.clear()
