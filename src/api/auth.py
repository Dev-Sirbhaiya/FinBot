"""
API Authentication - API key based authentication middleware.

Protects all API endpoints with a configurable API key.
Set MAIS_API_KEY environment variable to enable authentication.
When MAIS_API_KEY is not set, authentication is disabled (development mode).
"""

from __future__ import annotations

import logging
import os
import secrets
from typing import Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# The API key is read from environment on each call (supports rotation)


def _get_configured_api_key() -> Optional[str]:
    """Get the configured API key from environment (re-read each time for rotation support)."""
    key = os.getenv("MAIS_API_KEY", "")
    return key if key else None


async def require_api_key(
    api_key: Optional[str] = Security(API_KEY_HEADER),
) -> str:
    """
    Dependency that enforces API key authentication.

    - If MAIS_API_KEY is not set: authentication is disabled (dev mode).
    - If MAIS_API_KEY is set: requests must include X-API-Key header.
    """
    configured_key = _get_configured_api_key()

    # If no key is configured, allow all requests (development mode)
    if configured_key is None:
        return "dev-mode"

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
        )

    # Use constant-time comparison to prevent timing attacks
    if not secrets.compare_digest(api_key, configured_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )

    return api_key


# Convenience alias for route dependencies
api_key_dep = Depends(require_api_key)
