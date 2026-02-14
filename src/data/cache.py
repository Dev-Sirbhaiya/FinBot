"""
Redis-based caching layer with TTL management and connection pooling.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from typing import Any, Optional

import redis.asyncio as redis

from config.settings import get_db_settings, load_data_sources_config

logger = logging.getLogger(__name__)

# Connection pool for Redis (handles high load efficiently)
_redis_pool: Optional[redis.ConnectionPool] = None
_redis_client: Optional[redis.Redis] = None
_redis_lock = asyncio.Lock()


async def get_redis() -> redis.Redis:
    """Get Redis client with connection pooling for high load scenarios."""
    global _redis_pool, _redis_client
    
    async with _redis_lock:
        if _redis_client is None:
            settings = get_db_settings()
            # Create a connection pool for better performance under load
            _redis_pool = redis.ConnectionPool.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                max_connections=50,  # Pool size
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
            )
            _redis_client = redis.Redis(connection_pool=_redis_pool)
            logger.info("Redis connection pool initialized")
    return _redis_client


async def close_redis():
    """Close Redis client and connection pool."""
    global _redis_pool, _redis_client
    async with _redis_lock:
        if _redis_client:
            await _redis_client.close()
            _redis_client = None
        if _redis_pool:
            await _redis_pool.disconnect()
            _redis_pool = None
        logger.info("Redis connection pool closed")


class RedisCache:
    """Typed cache operations with configurable TTL per data type."""

    def __init__(self):
        self._config = load_data_sources_config()
        self._ttl_config = self._config.get("cache_ttl", {})

    def _get_ttl(self, data_type: str) -> int:
        return self._ttl_config.get(data_type, 300)  # Default 5 minutes

    def _make_key(self, data_type: str, ticker: str, extra: str = "") -> str:
        key = f"mais:{data_type}:{ticker}"
        if extra:
            key += f":{extra}"
        return key

    async def get(self, data_type: str, ticker: str, extra: str = "") -> Optional[Any]:
        client = await get_redis()
        key = self._make_key(data_type, ticker, extra)
        try:
            data = await client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            logger.warning(f"Cache get error for {key}: {e}")
        return None

    async def set(
        self,
        data_type: str,
        ticker: str,
        value: Any,
        extra: str = "",
        ttl: Optional[int] = None,
    ):
        client = await get_redis()
        key = self._make_key(data_type, ticker, extra)
        ttl = ttl or self._get_ttl(data_type)
        try:
            serialized = json.dumps(value, default=str)
            await client.setex(key, timedelta(seconds=ttl), serialized)
        except Exception as e:
            logger.warning(f"Cache set error for {key}: {e}")

    async def delete(self, data_type: str, ticker: str, extra: str = ""):
        client = await get_redis()
        key = self._make_key(data_type, ticker, extra)
        try:
            await client.delete(key)
        except Exception as e:
            logger.warning(f"Cache delete error for {key}: {e}")

    async def invalidate_ticker(self, ticker: str):
        client = await get_redis()
        try:
            # Use specific pattern to avoid matching partial ticker names
            pattern = f"mais:*:{ticker}"
            deleted = 0
            async for key in client.scan_iter(match=pattern):
                await client.delete(key)
                deleted += 1
            # Also match keys with extra suffix (e.g., mais:ohlcv_1d:AAPL:period=1y)
            pattern_extra = f"mais:*:{ticker}:*"
            async for key in client.scan_iter(match=pattern_extra):
                await client.delete(key)
                deleted += 1
            logger.info(f"Invalidated {deleted} cache entries for ticker {ticker}")
        except Exception as e:
            logger.warning(f"Cache invalidation error for {ticker}: {e}")

    async def get_or_fetch(
        self,
        data_type: str,
        ticker: str,
        fetch_fn,
        extra: str = "",
        ttl: Optional[int] = None,
    ) -> Any:
        """Get from cache or fetch using the provided function."""
        cached = await self.get(data_type, ticker, extra)
        if cached is not None:
            logger.debug(f"Cache hit: {data_type}:{ticker}:{extra}")
            return cached

        logger.debug(f"Cache miss: {data_type}:{ticker}:{extra}")
        result = await fetch_fn()
        if result is not None:
            await self.set(data_type, ticker, result, extra, ttl)
        return result
