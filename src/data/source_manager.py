"""
Data Source Manager - Orchestrates data fetching with fallback and caching.
Loads enabled sources from config, tries in priority order.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Coroutine, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config.settings import load_data_sources_config, get_datasource_settings
from .cache import RedisCache
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


class DataSourceError(Exception):
    pass


class AllSourcesFailedError(DataSourceError):
    pass


class DataSourceManager:
    """
    Manages data fetching across multiple sources with:
    - Priority-based fallback
    - Rate limiting per source
    - Redis caching with TTL
    - Retry with exponential backoff
    """

    def __init__(self):
        self.config = load_data_sources_config()
        self.api_settings = get_datasource_settings()
        self.cache = RedisCache()
        self.rate_limiter = RateLimiter()
        self._source_registry: dict[str, dict[str, Callable]] = {}

    def register_source(
        self,
        category: str,
        source_name: str,
        fetch_fn: Callable[..., Coroutine],
    ):
        """Register a data fetching function for a source."""
        if category not in self._source_registry:
            self._source_registry[category] = {}
        self._source_registry[category][source_name] = fetch_fn

    def get_enabled_sources(self, category: str) -> list[dict[str, Any]]:
        """Get enabled sources for a category, sorted by priority."""
        category_config = self.config.get(category, {})
        sources = []

        for name, config in category_config.items():
            if not isinstance(config, dict):
                continue
            if not config.get("enabled", False):
                continue

            # Check if required API key is available
            if config.get("requires_key", False):
                env_key = config.get("env_key", "")
                key_value = getattr(self.api_settings, env_key.lower(), None) if env_key else None
                if not key_value:
                    logger.debug(f"Skipping {name}: API key {env_key} not configured")
                    continue

            sources.append({
                "name": name,
                "priority": config.get("priority", 99),
                "rate_limit_per_minute": config.get("rate_limit_per_minute"),
                "rate_limit_per_hour": config.get("rate_limit_per_hour"),
                "rate_limit_per_day": config.get("rate_limit_per_day"),
                "rate_limit_per_second": config.get("rate_limit_per_second"),
                "config": config,
            })

        return sorted(sources, key=lambda x: x["priority"])

    async def fetch_with_fallback(
        self,
        category: str,
        ticker: str,
        cache_extra: str = "",
        **kwargs,
    ) -> Any:
        """
        Fetch data trying sources in priority order.
        Uses cache if available, falls back through sources on failure.
        """
        # Check cache first
        cached = await self.cache.get(category, ticker, cache_extra)
        if cached is not None:
            return cached

        enabled = self.get_enabled_sources(category)
        errors = []

        for source in enabled:
            source_name = source["name"]
            fetch_fn = self._source_registry.get(category, {}).get(source_name)

            if not fetch_fn:
                continue

            # Check rate limit
            rate_ok = await self._check_source_rate_limit(source)
            if not rate_ok:
                logger.warning(f"Rate limited on {source_name}, skipping to next")
                continue

            try:
                result = await self._fetch_with_retry(fetch_fn, ticker=ticker, **kwargs)
                if result is not None:
                    await self.cache.set(category, ticker, result, cache_extra)
                    return result
            except Exception as e:
                error_msg = f"{source_name}: {type(e).__name__}: {e}"
                logger.warning(f"Source failed - {error_msg}")
                errors.append(error_msg)
                continue

        if errors:
            raise AllSourcesFailedError(
                f"All sources failed for {category}/{ticker}:\n" + "\n".join(errors)
            )
        raise DataSourceError(f"No enabled sources for category '{category}'")

    async def _check_source_rate_limit(self, source: dict) -> bool:
        name = source["name"]

        # Check ALL applicable rate limits, not just the first one
        if source.get("rate_limit_per_second"):
            ok = await self.rate_limiter.wait_if_needed(
                f"{name}:sec", source["rate_limit_per_second"], 1, max_wait=5.0
            )
            if not ok:
                return False
        if source.get("rate_limit_per_minute"):
            ok = await self.rate_limiter.wait_if_needed(
                f"{name}:min", source["rate_limit_per_minute"], 60, max_wait=15.0
            )
            if not ok:
                return False
        if source.get("rate_limit_per_hour"):
            ok = await self.rate_limiter.check_rate_limit(
                f"{name}:hr", source["rate_limit_per_hour"], 3600
            )
            if not ok:
                return False
        if source.get("rate_limit_per_day"):
            ok = await self.rate_limiter.check_rate_limit(
                f"{name}:day", source["rate_limit_per_day"], 86400
            )
            if not ok:
                return False
        return True

    @staticmethod
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
        reraise=True,
    )
    async def _fetch_with_retry(fetch_fn: Callable, **kwargs) -> Any:
        return await fetch_fn(**kwargs)
