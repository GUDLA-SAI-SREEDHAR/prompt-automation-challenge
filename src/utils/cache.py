"""Thread-safe TTL + LRU response cache for deterministic and live task executions."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of response cache hit/miss metrics."""

    hits: int
    misses: int
    size: int
    max_size: int


@dataclass
class _CacheEntry(Generic[T]):
    value: T
    expires_at: float


class ResponseCache(Generic[T]):
    """Thread-safe in-memory LRU cache with per-entry TTL expiration."""

    def __init__(self, *, max_size: int = 128, ttl_seconds: float = 300.0) -> None:
        self.max_size = max(1, max_size)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CacheEntry[T]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def build_key(
        *,
        task_id: int,
        model_name: str,
        execution_mode: str,
        task_question: str,
        clean_context: str,
    ) -> str:
        """Compute a collision-resistant SHA-256 cache key without storing raw text."""
        digest = hashlib.sha256()
        for part in (
            str(task_id),
            model_name,
            execution_mode,
            task_question,
            clean_context,
        ):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x1f")
        return digest.hexdigest()

    def get(self, key: str) -> Optional[T]:
        """Retrieve a non-expired entry or return None on miss."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if self.ttl_seconds > 0 and now >= entry.expires_at:
                del self._entries[key]
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: str, value: T) -> None:
        """Insert or refresh a cache entry, evicting the oldest if at capacity."""
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
        with self._lock:
            self._entries[key] = _CacheEntry(value=value, expires_at=expires_at)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Clear all entries and reset hit/miss counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> CacheStats:
        """Return current cache hit, miss, and capacity statistics."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                size=len(self._entries),
                max_size=self.max_size,
            )


_GLOBAL_RESPONSE_CACHE: ResponseCache = ResponseCache(max_size=128, ttl_seconds=300.0)


def get_response_cache() -> ResponseCache:
    """Return the shared thread-safe response cache instance."""
    return _GLOBAL_RESPONSE_CACHE
