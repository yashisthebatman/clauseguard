"""Metadata-scoped semantic cache.

Keys include query + effective_fy + doc_type + status, so a cached
FY 2024-25 answer can never be served for an FY 2025-26 query.
Redis is used when configured and importable; otherwise an in-process
TTL cache with identical key semantics (used in tests/CI).
"""

import hashlib
import json
import time


def cache_key(query: str, filters: dict | None) -> str:
    scope = {k: str((filters or {}).get(k, "")) for k in ("effective_fy", "doc_type", "status")}
    payload = json.dumps({"q": query.strip().lower(), **scope}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class MemoryCache:
    def __init__(self, ttl_seconds: int = 3600):
        self._ttl = ttl_seconds
        self._data: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if not item:
            return None
        expires, value = item
        if time.time() > expires:
            del self._data[key]
            return None
        return value

    def set(self, key: str, value: str) -> None:
        self._data[key] = (time.time() + self._ttl, value)

    def clear(self) -> None:
        self._data.clear()


class RedisCache:
    def __init__(self, url: str, ttl_seconds: int = 3600):
        import redis  # lazy

        self._client = redis.from_url(url, decode_responses=True)
        self._ttl = ttl_seconds

    def get(self, key: str) -> str | None:
        return self._client.get(f"clauseguard:{key}")

    def set(self, key: str, value: str) -> None:
        self._client.setex(f"clauseguard:{key}", self._ttl, value)

    def clear(self) -> None:
        self._client.flushdb()


def build_cache(settings) -> MemoryCache | RedisCache:
    if settings.redis_url:
        try:
            return RedisCache(settings.redis_url, settings.cache_ttl_seconds)
        except Exception:  # noqa: BLE001, S110
            pass
    return MemoryCache(settings.cache_ttl_seconds)
