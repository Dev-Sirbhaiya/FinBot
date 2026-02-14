"""
Async database engine and session management.
Includes savepoint handling for partial failure recovery.
"""

from __future__ import annotations

import logging
import re
import threading
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from config.settings import get_db_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


_engine = None
_session_factory = None
_db_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        with _db_lock:
            if _engine is None:
                settings = get_db_settings()
                _engine = create_async_engine(
                    settings.database_url,
                    pool_size=settings.db_pool_size,
                    max_overflow=settings.db_max_overflow,
                    pool_timeout=settings.db_pool_timeout,
                    pool_recycle=3600,  # M15: Recycle stale connections every hour
                    pool_pre_ping=True,  # M15: Verify connections are alive before use
                    echo=False,
                )
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        with _db_lock:
            if _session_factory is None:
                _session_factory = async_sessionmaker(
                    bind=get_engine(),
                    class_=AsyncSession,
                    expire_on_commit=False,
                )
    return _session_factory


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get a database session with automatic commit/rollback."""
    session = get_session_factory()()
    try:
        yield session
        await session.commit()
    except Exception as e:
        logger.warning(f"Database session error, rolling back: {e}")
        await session.rollback()
        raise
    finally:
        await session.close()


@asynccontextmanager
async def savepoint(session: AsyncSession, name: Optional[str] = None):
    """
    Create a savepoint for partial transaction recovery.
    
    Usage:
        async with get_db_session() as session:
            # Do some work
            async with savepoint(session, "before_risky_op"):
                # Risky operation - if it fails, only this part rolls back
                await session.execute(...)
            # Continue with other work
    """
    savepoint_name = name or f"sp_{id(session)}"
    
    # Validate savepoint name to prevent SQL injection
    if not re.match(r'^[a-zA-Z0-9_]+$', savepoint_name):
        raise ValueError(f"Invalid savepoint name: {savepoint_name!r}. Only alphanumerics and underscores allowed.")
    
    # Create savepoint (name is validated, safe to interpolate for DDL-like statement)
    await session.execute(text(f"SAVEPOINT {savepoint_name}"))
    
    try:
        yield
        # Release savepoint on success
        await session.execute(text(f"RELEASE SAVEPOINT {savepoint_name}"))
    except Exception as e:
        # Rollback to savepoint on failure
        logger.warning(f"Rolling back to savepoint {savepoint_name}: {e}")
        await session.execute(text(f"ROLLBACK TO SAVEPOINT {savepoint_name}"))
        raise


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database sessions."""
    async with get_db_session() as session:
        yield session


async def init_db():
    """Create all tables."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialized")


async def close_db():
    """Close the database engine."""
    global _engine
    if _engine:
        await _engine.dispose()
        _engine = None
        logger.info("Database engine closed")
