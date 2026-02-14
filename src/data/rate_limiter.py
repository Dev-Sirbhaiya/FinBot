"""
Rate limiter using Redis sorted sets (sliding window algorithm).
Uses atomic operations to prevent race conditions.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Optional

import redis.asyncio as redis

from .cache import get_redis

logger = logging.getLogger(__name__)

# Lua script for atomic check-and-increment operation
# Returns: [allowed (0/1), current_count, ttl_remaining]
RATE_LIMIT_LUA_SCRIPT = """
local key = KEYS[1]
local max_requests = tonumber(ARGV[1])
local window_seconds = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local request_id = ARGV[4]

-- Remove expired entries
local window_start = now - window_seconds
redis.call('ZREMRANGEBYSCORE', key, 0, window_start)

-- Get current count
local current_count = redis.call('ZCARD', key)

-- Check if we can proceed
if current_count < max_requests then
    -- Atomically add this request
    redis.call('ZADD', key, now, request_id)
    redis.call('EXPIRE', key, window_seconds + 60)
    return {1, current_count + 1, window_seconds}
else
    return {0, current_count, window_seconds}
end
"""


class RateLimiter:
    """
    Per-source rate limiting using Redis sliding window.
    Supports per-minute, per-hour, and per-day limits.
    Uses atomic Lua script to prevent race conditions.
    """

    def __init__(self):
        self._local_locks: dict[str, asyncio.Lock] = {}
        self._script_sha: Optional[str] = None

    def _get_lock(self, source: str) -> asyncio.Lock:
        # H14: dict.setdefault is atomic for CPython dict ops,
        # avoiding the check-then-act race with two coroutines.
        return self._local_locks.setdefault(source, asyncio.Lock())

    async def _ensure_script(self, client: redis.Redis) -> str:
        """Ensure the Lua script is loaded and return its SHA."""
        if self._script_sha is None:
            self._script_sha = await client.script_load(RATE_LIMIT_LUA_SCRIPT)
        return self._script_sha

    async def check_and_record(
        self,
        source: str,
        max_requests: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """
        Atomically check rate limit and record request if allowed.
        Returns (allowed, current_count).
        """
        client = await get_redis()
        key = f"mais:ratelimit:{source}"
        now = time.time()
        request_id = f"{now}:{uuid.uuid4().hex[:8]}"

        try:
            script_sha = await self._ensure_script(client)
            result = await client.evalsha(
                script_sha,
                1,  # numkeys
                key,
                max_requests,
                window_seconds,
                now,
                request_id,
            )
            allowed = bool(result[0])
            current_count = int(result[1])
            return allowed, current_count
        except redis.exceptions.NoScriptError:
            # Script was flushed, reload it
            self._script_sha = None
            return await self.check_and_record(source, max_requests, window_seconds)
        except Exception as e:
            logger.warning(f"Rate limit check failed for {source}: {e}, allowing request")
            return True, 0

    async def check_rate_limit(
        self,
        source: str,
        max_requests: int,
        window_seconds: int,
    ) -> bool:
        """Check if a request is within rate limits (without recording)."""
        client = await get_redis()
        key = f"mais:ratelimit:{source}"
        now = time.time()
        window_start = now - window_seconds

        try:
            pipe = client.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zcard(key)
            results = await pipe.execute()

            current_count = results[1]
            return current_count < max_requests
        except Exception as e:
            logger.warning(f"Rate limit check failed for {source}: {e}, allowing request")
            return True

    async def record_request(self, source: str, window_seconds: int):
        """Record a request for rate limiting."""
        client = await get_redis()
        key = f"mais:ratelimit:{source}"
        now = time.time()
        request_id = f"{now}:{uuid.uuid4().hex[:8]}"

        try:
            pipe = client.pipeline()
            pipe.zadd(key, {request_id: now})
            pipe.expire(key, window_seconds + 60)
            await pipe.execute()
        except Exception as e:
            logger.warning(f"Rate limit record failed for {source}: {e}")

    async def wait_if_needed(
        self,
        source: str,
        max_requests: int,
        window_seconds: int,
        max_wait: float = 30.0,
    ) -> bool:
        """Wait until rate limit allows, or timeout. Returns True if request can proceed."""
        async with self._get_lock(source):
            total_waited = 0.0
            wait_increment = 1.0

            while total_waited < max_wait:
                # Use atomic check_and_record to prevent race conditions
                allowed, _ = await self.check_and_record(source, max_requests, window_seconds)
                if allowed:
                    return True

                logger.debug(f"Rate limited on {source}, waiting {wait_increment}s...")
                await asyncio.sleep(wait_increment)
                total_waited += wait_increment
                wait_increment = min(wait_increment * 1.5, 5.0)

            logger.warning(f"Rate limit timeout for {source} after {max_wait}s")
            return False

    async def get_remaining(
        self,
        source: str,
        max_requests: int,
        window_seconds: int,
    ) -> int:
        """Get remaining requests in the current window."""
        client = await get_redis()
        key = f"mais:ratelimit:{source}"
        now = time.time()
        window_start = now - window_seconds

        try:
            pipe = client.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zcard(key)
            results = await pipe.execute()

            current_count = results[1]
            return max(0, max_requests - current_count)
        except Exception:
            return max_requests
