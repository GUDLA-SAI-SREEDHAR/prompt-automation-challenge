"""Two-tier (in-memory LRU + persistent disk JSON) TTL response cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

T = TypeVar("T")

logger = logging.getLogger("anits_automation.cache")


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of response cache hit/miss metrics."""

    hits: int
    misses: int
    size: int
    max_size: int
    persistent_enabled: bool = False


@dataclass
class _CacheEntry(Generic[T]):
    value: T
    expires_at_mono: float


class ResponseCache(Generic[T]):
    """Thread-safe in-memory LRU cache with TTL expiration and optional disk persistence."""

    def __init__(
        self,
        *,
        max_size: int = 128,
        ttl_seconds: float = 300.0,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.max_size = max(1, max_size)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self.cache_dir: Optional[Path] = cache_dir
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

    def _entry_path(self, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_key = "".join(ch for ch in key if ch.isalnum() or ch in ("-", "_"))
        if not safe_key:
            return None
        return self.cache_dir / f"{safe_key}.json"

    def _read_disk(self, key: str) -> Optional[Any]:
        path = self._entry_path(key)
        if path is None or not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            expires_at_wall = raw.get("expires_at_wall")
            if expires_at_wall is not None and time.time() >= float(expires_at_wall):
                path.unlink(missing_ok=True)
                return None
            return raw.get("value")
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Ignoring unreadable disk cache entry '%s': %s", path.name, exc)
            return None

    def _write_disk(self, key: str, value: Any) -> None:
        path = self._entry_path(key)
        if path is None:
            return
        try:
            serializable = value
            if hasattr(value, "to_cache_dict"):
                serializable = value.to_cache_dict()
            json.dumps(serializable)
        except (TypeError, ValueError):
            # Non-JSON-serializable objects stay memory-cached only.
            return

        expires_at_wall = time.time() + self.ttl_seconds if self.ttl_seconds > 0 else None
        envelope = {
            "key": key,
            "expires_at_wall": expires_at_wall,
            "value": serializable,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            tmp_path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, path)
        except OSError as exc:
            logger.debug("Failed to persist disk cache entry '%s': %s", path.name, exc)

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a non-expired entry from memory or disk, or return None on miss."""
        now_mono = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if self.ttl_seconds > 0 and now_mono >= entry.expires_at_mono:
                    del self._entries[key]
                else:
                    self._entries.move_to_end(key)
                    self._hits += 1
                    return entry.value

            disk_value = self._read_disk(key)
            if disk_value is not None:
                expires_at_mono = (
                    now_mono + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
                )
                self._entries[key] = _CacheEntry(
                    value=disk_value,
                    expires_at_mono=expires_at_mono,
                )
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_size:
                    self._entries.popitem(last=False)
                self._hits += 1
                return disk_value

            self._misses += 1
            return None

    def set(self, key: str, value: T) -> None:
        """Insert or refresh a cache entry in memory (and disk if configured)."""
        expires_at_mono = (
            time.monotonic() + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
        )
        with self._lock:
            self._entries[key] = _CacheEntry(value=value, expires_at_mono=expires_at_mono)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
            self._write_disk(key, value)

    def clear(self) -> None:
        """Clear in-memory entries, disk cache files (if configured), and reset counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            if self.cache_dir is not None and self.cache_dir.exists():
                for item in self.cache_dir.glob("*.json"):
                    try:
                        item.unlink(missing_ok=True)
                    except OSError:
                        pass

    def stats(self) -> CacheStats:
        """Return current cache hit, miss, and capacity statistics."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                size=len(self._entries),
                max_size=self.max_size,
                persistent_enabled=self.cache_dir is not None,
            )


_GLOBAL_CACHE_LOCK = threading.RLock()
_GLOBAL_RESPONSE_CACHE: ResponseCache = ResponseCache(max_size=128, ttl_seconds=300.0)


def configure_response_cache(
    *,
    cache_dir: Optional[Path] = None,
    ttl_seconds: float = 300.0,
    max_size: int = 128,
) -> ResponseCache:
    """Configure the shared global two-tier response cache."""
    global _GLOBAL_RESPONSE_CACHE
    with _GLOBAL_CACHE_LOCK:
        if (
            _GLOBAL_RESPONSE_CACHE.cache_dir != cache_dir
            or _GLOBAL_RESPONSE_CACHE.ttl_seconds != ttl_seconds
            or _GLOBAL_RESPONSE_CACHE.max_size != max_size
        ):
            _GLOBAL_RESPONSE_CACHE = ResponseCache(
                max_size=max_size,
                ttl_seconds=ttl_seconds,
                cache_dir=cache_dir,
            )
        return _GLOBAL_RESPONSE_CACHE


def get_response_cache() -> ResponseCache:
    """Return the shared thread-safe response cache instance."""
    with _GLOBAL_CACHE_LOCK:
        return _GLOBAL_RESPONSE_CACHE
