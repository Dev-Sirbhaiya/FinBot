"""
Market Data Cache - Centralized data fetching to avoid redundant API calls.
Agents share data from this cache instead of fetching independently.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from src.core.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from src.core.data_validator import DataValidator

logger = logging.getLogger(__name__)


@dataclass
class CachedData:
    """Container for cached data with metadata."""
    data: Any
    fetched_at: float
    ticker: str
    data_type: str
    ttl_seconds: float = 300.0  # 5 minutes default
    
    @property
    def is_expired(self) -> bool:
        return time.time() - self.fetched_at > self.ttl_seconds
    
    @property
    def age_seconds(self) -> float:
        return time.time() - self.fetched_at


class MarketDataCache:
    """
    Centralized market data cache that:
    - Fetches data once per analysis task
    - Shares data across all agents
    - Validates data from external sources
    - Uses circuit breaker for resilience
    """
    
    _instance: Optional["MarketDataCache"] = None
    _instance_lock = threading.Lock()
    
    # Cache TTLs by data type
    DEFAULT_TTLS = {
        "ohlcv_1d": 300,      # 5 minutes for daily data
        "ohlcv_intraday": 60, # 1 minute for intraday
        "options": 300,
        "news": 600,          # 10 minutes for news
        "sentiment": 600,
        "financials": 3600,   # 1 hour for fundamentals
        "analyst_ratings": 3600,
    }
    
    def __init__(self):
        self._cache: Dict[str, CachedData] = {}
        self._lock = asyncio.Lock()
        self._validator = DataValidator(strict=False)
        self._max_entries = 500  # Prevent unbounded cache growth
        
        # Circuit breaker for yfinance
        self._yf_circuit = CircuitBreaker.get(
            "yfinance",
            CircuitBreakerConfig(
                failure_threshold=3,
                timeout_seconds=30,
                success_threshold=2,
            )
        )
    
    @classmethod
    def get_instance(cls) -> "MarketDataCache":
        """Singleton access (thread-safe)."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = MarketDataCache()
        return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset the cache (for testing or new analysis)."""
        if cls._instance:
            cls._instance._cache.clear()
    
    def _cache_key(self, ticker: str, data_type: str, **kwargs) -> str:
        """Generate a cache key."""
        key_parts = [ticker.upper(), data_type]
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}={v}")
        return ":".join(key_parts)
    
    async def get(
        self,
        ticker: str,
        data_type: str,
        **kwargs,
    ) -> Optional[Any]:
        """
        Get data from cache if available and not expired.
        
        Args:
            ticker: Stock ticker symbol
            data_type: Type of data (ohlcv_1d, options, news, etc.)
            **kwargs: Additional cache key components (period, interval, etc.)
        
        Returns:
            Cached data if available, None otherwise
        """
        key = self._cache_key(ticker, data_type, **kwargs)
        async with self._lock:
            cached = self._cache.get(key)
            if cached and not cached.is_expired:
                logger.debug(f"Cache hit: {key} (age: {cached.age_seconds:.1f}s)")
                # Return a copy for mutable types to prevent cache corruption
                data = cached.data
                if isinstance(data, pd.DataFrame):
                    return data.copy()
                return data
        return None
    
    async def set(
        self,
        ticker: str,
        data_type: str,
        data: Any,
        ttl_seconds: Optional[float] = None,
        **kwargs,
    ):
        """
        Store data in cache.
        
        Args:
            ticker: Stock ticker symbol
            data_type: Type of data
            data: Data to cache
            ttl_seconds: Time-to-live in seconds (uses default if None)
            **kwargs: Additional cache key components
        """
        key = self._cache_key(ticker, data_type, **kwargs)
        ttl = ttl_seconds or self.DEFAULT_TTLS.get(data_type, 300)
        
        async with self._lock:
            # Evict expired entries if cache is at capacity
            if len(self._cache) >= self._max_entries:
                expired = [k for k, v in self._cache.items() if v.is_expired]
                for k in expired:
                    del self._cache[k]
                # If still at capacity, evict oldest entries
                if len(self._cache) >= self._max_entries:
                    oldest = sorted(self._cache.items(), key=lambda x: x[1].fetched_at)
                    for k, _ in oldest[:len(self._cache) - self._max_entries + 1]:
                        del self._cache[k]
            self._cache[key] = CachedData(
                data=data,
                fetched_at=time.time(),
                ticker=ticker.upper(),
                data_type=data_type,
                ttl_seconds=ttl,
            )
            logger.debug(f"Cached: {key} (ttl: {ttl}s)")
    
    async def get_or_fetch(
        self,
        ticker: str,
        data_type: str,
        fetch_func,
        ttl_seconds: Optional[float] = None,
        validate: bool = True,
        **kwargs,
    ) -> Any:
        """
        Get data from cache or fetch if not available.
        
        Args:
            ticker: Stock ticker symbol
            data_type: Type of data
            fetch_func: Async function to fetch data
            ttl_seconds: Time-to-live in seconds
            validate: Whether to validate OHLCV data
            **kwargs: Additional arguments passed to fetch_func and cache key
        
        Returns:
            Data from cache or freshly fetched
        """
        # Try cache first
        cached = await self.get(ticker, data_type, **kwargs)
        if cached is not None:
            return cached
        
        # Fetch through circuit breaker
        try:
            data = await self._yf_circuit.call(fetch_func, ticker, **kwargs)
        except Exception as e:
            logger.error(f"Failed to fetch {data_type} for {ticker}: {e}")
            return None
        
        if data is None:
            return None
        
        # Validate OHLCV data
        if validate and data_type.startswith("ohlcv") and isinstance(data, pd.DataFrame):
            try:
                data = self._validator.validate_ohlcv(data, ticker)
            except Exception as e:
                logger.warning(f"Validation failed for {ticker} {data_type}: {e}")
                return None
        
        # Cache the result
        await self.set(ticker, data_type, data, ttl_seconds, **kwargs)
        
        return data
    
    async def get_ohlcv(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> Optional[pd.DataFrame]:
        """
        Get OHLCV data for a ticker.
        
        This is the primary method agents should use to get price data.
        Data is fetched once and shared across all agents analyzing the same ticker.
        """
        data_type = f"ohlcv_{interval}"
        
        async def fetch(t, **_):
            import yfinance as yf
            loop = asyncio.get_running_loop()
            
            def _fetch():
                stock = yf.Ticker(t)
                return stock.history(period=period, interval=interval)
            
            return await loop.run_in_executor(None, _fetch)
        
        return await self.get_or_fetch(
            ticker=ticker,
            data_type=data_type,
            fetch_func=fetch,
            period=period,
        )
    
    async def get_options_chain(self, ticker: str) -> Optional[dict]:
        """Get options chain data for a ticker."""
        
        async def fetch(t, **_):
            import yfinance as yf
            loop = asyncio.get_running_loop()
            
            def _fetch():
                stock = yf.Ticker(t)
                expirations = stock.options
                if not expirations:
                    return None
                
                nearest_exp = expirations[0]
                chain = stock.option_chain(nearest_exp)
                return {
                    "expirations": list(expirations[:5]),
                    "nearest_expiration": nearest_exp,
                    "calls": chain.calls.to_dict("records") if not chain.calls.empty else [],
                    "puts": chain.puts.to_dict("records") if not chain.puts.empty else [],
                }
            
            return await loop.run_in_executor(None, _fetch)
        
        return await self.get_or_fetch(
            ticker=ticker,
            data_type="options",
            fetch_func=fetch,
            validate=False,
        )
    
    async def get_company_info(self, ticker: str) -> Optional[dict]:
        """Get company info for a ticker."""
        
        async def fetch(t, **_):
            import yfinance as yf
            loop = asyncio.get_running_loop()
            
            def _fetch():
                stock = yf.Ticker(t)
                return stock.info
            
            return await loop.run_in_executor(None, _fetch)
        
        return await self.get_or_fetch(
            ticker=ticker,
            data_type="company_info",
            fetch_func=fetch,
            validate=False,
            ttl_seconds=3600,
        )
    
    async def get_financials(self, ticker: str) -> Optional[dict]:
        """Get financial statements for a ticker."""
        
        async def fetch(t, **_):
            import yfinance as yf
            loop = asyncio.get_running_loop()
            
            def _fetch():
                stock = yf.Ticker(t)
                return {
                    "income_statement": stock.income_stmt.to_dict() if stock.income_stmt is not None and not stock.income_stmt.empty else {},
                    "balance_sheet": stock.balance_sheet.to_dict() if stock.balance_sheet is not None and not stock.balance_sheet.empty else {},
                    "cash_flow": stock.cashflow.to_dict() if stock.cashflow is not None and not stock.cashflow.empty else {},
                }
            
            return await loop.run_in_executor(None, _fetch)
        
        return await self.get_or_fetch(
            ticker=ticker,
            data_type="financials",
            fetch_func=fetch,
            validate=False,
            ttl_seconds=3600,
        )
    
    async def invalidate(
        self,
        ticker: Optional[str] = None,
        data_type: Optional[str] = None,
    ):
        """
        Invalidate cached data.
        
        Args:
            ticker: If provided, invalidate only for this ticker
            data_type: If provided, invalidate only this data type
        """
        async with self._lock:
            keys_to_remove = []
            
            for key, cached in self._cache.items():
                if ticker and cached.ticker != ticker.upper():
                    continue
                if data_type and cached.data_type != data_type:
                    continue
                keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self._cache[key]
            
            logger.info(f"Invalidated {len(keys_to_remove)} cache entries")
    
    def get_stats(self) -> dict:
        """Get cache statistics."""
        total = len(self._cache)
        expired = sum(1 for c in self._cache.values() if c.is_expired)
        
        by_type = {}
        for cached in self._cache.values():
            by_type[cached.data_type] = by_type.get(cached.data_type, 0) + 1
        
        return {
            "total_entries": total,
            "expired_entries": expired,
            "by_data_type": by_type,
            "circuit_breaker": self._yf_circuit.get_status(),
        }


# Convenience function
def get_market_data_cache() -> MarketDataCache:
    """Get the global market data cache instance."""
    return MarketDataCache.get_instance()


# ---------------------------------------------------------------------------
# Synchronous helper for use inside run_in_executor (tool functions).
# Wraps yf.Ticker with a per-process in-memory cache keyed by (ticker, call).
# ---------------------------------------------------------------------------
import threading
from collections import OrderedDict

_sync_cache: OrderedDict[str, Any] = OrderedDict()
_sync_cache_lock = threading.Lock()
_SYNC_CACHE_DEFAULT_TTL = 300  # 5 minutes
_SYNC_CACHE_MAX_SIZE = 500     # LRU eviction limit


class _SyncCacheEntry:
    """Lightweight TTL container for sync cache with per-entry TTL."""
    __slots__ = ("data", "ts", "ttl")

    def __init__(self, data: Any, ttl: float = _SYNC_CACHE_DEFAULT_TTL):
        self.data = data
        self.ts = time.time()
        self.ttl = ttl

    @property
    def expired(self) -> bool:
        return time.time() - self.ts > self.ttl


def _sync_cache_put(key: str, entry: "_SyncCacheEntry"):
    """Insert into cache with LRU eviction (caller must hold _sync_cache_lock)."""
    _sync_cache[key] = entry
    _sync_cache.move_to_end(key)
    # Evict oldest entries if over limit
    while len(_sync_cache) > _SYNC_CACHE_MAX_SIZE:
        _sync_cache.popitem(last=False)


def cached_yf_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    yfinance .history() with in-memory caching.

    Call this from synchronous code running inside run_in_executor.
    Eliminates redundant yfinance calls when multiple tools analyse the same ticker.
    """
    import yfinance as yf

    key = f"yf_hist:{ticker}:{period}:{interval}"
    with _sync_cache_lock:
        entry = _sync_cache.get(key)
        if entry and not entry.expired:
            logger.debug(f"Sync cache hit: {key}")
            return entry.data.copy()

    df = yf.Ticker(ticker).history(period=period, interval=interval)

    # Archive raw response for reproducibility
    try:
        from src.core.response_archive import get_response_archive
        archive = get_response_archive()
        archive.store(
            provider="yfinance",
            query="history",
            response={
                "shape": list(df.shape),
                "columns": list(df.columns),
                "index_start": str(df.index[0]) if len(df) > 0 else None,
                "index_end": str(df.index[-1]) if len(df) > 0 else None,
                "rows": len(df),
            },
            params={"ticker": ticker, "period": period, "interval": interval},
            ticker=ticker,
        )
    except Exception as e:
        logger.debug(f"Response archive failed (best-effort): {e}")

    with _sync_cache_lock:
        _sync_cache_put(key, _SyncCacheEntry(df))

    return df.copy()  # Return copy so callers can't corrupt the cache


def cached_yf_info(ticker: str) -> dict:
    """
    yfinance .info with in-memory caching (TTL = 1 hour for fundamentals).
    """
    import copy
    import yfinance as yf

    key = f"yf_info:{ticker}"
    with _sync_cache_lock:
        entry = _sync_cache.get(key)
        if entry and not entry.expired:
            return copy.deepcopy(entry.data)  # Deep copy to protect nested dicts

    info = yf.Ticker(ticker).info

    with _sync_cache_lock:
        _sync_cache_put(key, _SyncCacheEntry(info, ttl=3600))

    return copy.deepcopy(info)


def clear_sync_cache():
    """Clear the synchronous yfinance cache (for testing or between analyses)."""
    with _sync_cache_lock:
        _sync_cache.clear()


def cached_yf_ticker(ticker: str):
    """
    Return a cached yfinance Ticker *object* (TTL = 5 min).

    Useful when you need multiple attributes (info, income_stmt,
    balance_sheet, cashflow, options, etc.) from the same ticker
    without re-constructing the Ticker object each time.
    """
    import yfinance as yf

    key = f"yf_ticker:{ticker}"
    with _sync_cache_lock:
        entry = _sync_cache.get(key)
        if entry and not entry.expired:
            return entry.data

    obj = yf.Ticker(ticker)

    with _sync_cache_lock:
        _sync_cache_put(key, _SyncCacheEntry(obj))

    return obj
