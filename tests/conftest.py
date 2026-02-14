"""Shared test fixtures and configuration for the MAIS test suite."""

import os
import sys
from pathlib import Path

import pytest

# Ensure the project root is on sys.path so imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Set test environment variables before any imports
os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset singleton caches between tests to prevent cross-contamination."""
    yield
    # Reset MarketDataCache singleton
    try:
        from src.core.market_data_cache import MarketDataCache, clear_sync_cache
        MarketDataCache._instance = None
        clear_sync_cache()
    except ImportError:
        pass
