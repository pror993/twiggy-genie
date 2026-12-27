"""In-memory conversation thread ownership and per-thread turn locking."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from uuid import UUID, uuid4


class ThreadAccessError(Exception):
    """Raised when a user tries to access an unknown or another user's conversation thread."""

    def __init__(self) -> None:
        super().__init__("Thread not found.")


class ThreadBusyError(Exception):
    """Raised when a concurrent turn is already executing on the same thread_id."""

    def __init__(self) -> None:
        super().__init__("A turn is already in progress for this thread.")


class ThreadRegistry:
    """Bounded LRU/TTL owner map with per-thread active-turn locking.

    `on_evict` receives each forgotten thread_id so its checkpoints can be freed too.
    """

    def __init__(
        self,
        *,
        max_threads: int = 1024,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        if max_threads < 1:
            raise ValueError("max_threads must be >= 1")
        self._max_threads = max_threads
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._on_evict = on_evict
        # Least recently used first: thread_id -> (owner, last_used).
        self._entries: OrderedDict[str, tuple[UUID, float]] = OrderedDict()
        self._active_turns: set[str] = set()

    def _evict(self, thread_id: str) -> None:
        del self._entries[thread_id]
        if self._on_evict is not None:
            self._on_evict(thread_id)

    def _is_expired(self, thread_id: str, now: float) -> bool:
        return (
            thread_id not in self._active_turns
            and now - self._entries[thread_id][1] >= self._ttl_seconds
        )

    def _prune(self, now: float) -> None:
        for thread_id in [tid for tid in self._entries if self._is_expired(tid, now)]:
            self._evict(thread_id)
        excess = len(self._entries) - self._max_threads + 1
        if excess > 0:
            idle = [tid for tid in self._entries if tid not in self._active_turns]
            for thread_id in idle[:excess]:
                self._evict(thread_id)

    def _touch(self, thread_id: str, owner: UUID) -> None:
        self._entries[thread_id] = (owner, self._clock())
        self._entries.move_to_end(thread_id)

    def verify(self, user_id: UUID, thread_id: str) -> None:
        """Raise ThreadAccessError unless this is a live thread owned by the user."""
        if thread_id not in self._entries:
            raise ThreadAccessError
        if self._is_expired(thread_id, self._clock()):
            self._evict(thread_id)
            raise ThreadAccessError
        if self._entries[thread_id][0] != user_id:
            raise ThreadAccessError

    def claim_or_verify(self, user_id: UUID, thread_id: str | None) -> str:
        """Issue a fresh server UUID or verify an existing server-issued thread's owner."""
        clean_id = (thread_id or "").strip()
        if clean_id:
            self.verify(user_id, clean_id)
        else:
            self._prune(self._clock())
            clean_id = str(uuid4())
        self._touch(clean_id, user_id)
        return clean_id

    def try_acquire_turn(self, user_id: UUID, thread_id: str | None) -> str:
        """Claim/verify thread ownership and mark a turn active, or raise ThreadBusyError."""
        resolved_id = self.claim_or_verify(user_id, thread_id)
        if resolved_id in self._active_turns:
            raise ThreadBusyError
        self._active_turns.add(resolved_id)
        return resolved_id

    def release_turn(self, thread_id: str) -> None:
        self._active_turns.discard(thread_id)
        if thread_id in self._entries:
            self._touch(thread_id, self._entries[thread_id][0])
