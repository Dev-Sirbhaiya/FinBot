"""Tests for src.core.market_data_cache — centralized data caching."""

import asyncio
import pytest
from src.core.market_data_cache import (
    MarketDataCache,
    clear_sync_cache,
)


@pytest.fixture
def cache():
    """Fresh cache for each test."""
    c = MarketDataCache()
    yield c
    c._cache.clear()


class TestMarketDataCache:
    @pytest.mark.asyncio
    async def test_set_and_get(self, cache):
        await cache.set("AAPL", "ohlcv_1d", {"price": 150.0})
        result = await cache.get("AAPL", "ohlcv_1d")
        assert result == {"price": 150.0}

    @pytest.mark.asyncio
    async def test_get_returns_none_for_missing(self, cache):
        result = await cache.get("AAPL", "nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_expired_data_returns_none(self, cache):
        await cache.set("AAPL", "ohlcv_1d", {"price": 150.0}, ttl_seconds=0)
        await asyncio.sleep(0.01)
        result = await cache.get("AAPL", "ohlcv_1d")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_key_includes_kwargs(self, cache):
        await cache.set("AAPL", "ohlcv_1d", {"period": "1y"}, period="1y")
        await cache.set("AAPL", "ohlcv_1d", {"period": "2y"}, period="2y")

        r1 = await cache.get("AAPL", "ohlcv_1d", period="1y")
        r2 = await cache.get("AAPL", "ohlcv_1d", period="2y")
        assert r1 != r2

    @pytest.mark.asyncio
    async def test_invalidate_by_ticker(self, cache):
        await cache.set("AAPL", "ohlcv_1d", {"data": 1})
        await cache.set("NVDA", "ohlcv_1d", {"data": 2})
        await cache.invalidate(ticker="AAPL")

        assert await cache.get("AAPL", "ohlcv_1d") is None
        assert await cache.get("NVDA", "ohlcv_1d") is not None

    @pytest.mark.asyncio
    async def test_get_or_fetch_calls_fetch_on_miss(self, cache):
        call_count = 0

        async def fetch(ticker, **kwargs):
            nonlocal call_count
            call_count += 1
            return {"fetched": True}

        result = await cache.get_or_fetch("AAPL", "test_data", fetch, validate=False)
        assert result == {"fetched": True}
        assert call_count == 1

        # Second call should hit cache
        result2 = await cache.get_or_fetch("AAPL", "test_data", fetch, validate=False)
        assert result2 == {"fetched": True}
        assert call_count == 1  # No additional fetch

    def test_get_stats(self, cache):
        stats = cache.get_stats()
        assert "total_entries" in stats
        assert "circuit_breaker" in stats


class TestSyncCache:
    def test_clear_sync_cache(self):
        clear_sync_cache()  # Should not raise
