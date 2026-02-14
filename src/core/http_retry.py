"""
Shared HTTP retry helper for external API calls.

Wraps httpx requests with tenacity retry logic to handle transient
network errors and rate limits without duplicating retry code in
every tool module.
"""

from __future__ import annotations

import logging

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Retry parameters
MAX_ATTEMPTS = 3
WAIT_MIN = 1  # seconds
WAIT_MAX = 8  # seconds

_RETRYABLE = (
    httpx.ConnectError,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.ConnectTimeout,
)


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=WAIT_MIN, max=WAIT_MAX),
    reraise=True,
)
async def get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    **kwargs,
) -> httpx.Response:
    """GET request with automatic retry on transient failures."""
    resp = await client.get(url, **kwargs)
    resp.raise_for_status()
    return resp


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=WAIT_MIN, max=WAIT_MAX),
    reraise=True,
)
async def post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    **kwargs,
) -> httpx.Response:
    """POST request with automatic retry on transient failures."""
    resp = await client.post(url, **kwargs)
    resp.raise_for_status()
    return resp
