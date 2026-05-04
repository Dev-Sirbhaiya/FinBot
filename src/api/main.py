"""
MAIS FastAPI Application - Main entry point for the API server.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config.settings import get_app_settings
from .auth import require_api_key
from .dependencies import cleanup_dependencies, init_dependencies
from .routes import agents, analysis, analytics, config, debate, governance, predictions, reports, trading, training

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    logger.info("MAIS API starting up...")
    await init_dependencies()
    yield
    # Shutdown
    logger.info("MAIS API shutting down...")
    await cleanup_dependencies()


app = FastAPI(
    title="MAIS - Multimodal Agentic Investment System",
    description=(
        "Multi-agent financial analysis API with 5 specialized AI agents, "
        "multi-round debate, ML ensemble predictions, and RL paper trading validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
settings = get_app_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "X-API-Key"],
)

# Routes — protected by API key authentication
_auth_deps = [Depends(require_api_key)]
app.include_router(analysis.router, prefix="/api/v1", tags=["Analysis"], dependencies=_auth_deps)
app.include_router(agents.router, prefix="/api/v1", tags=["Agents"], dependencies=_auth_deps)
app.include_router(debate.router, prefix="/api/v1", tags=["Debate"], dependencies=_auth_deps)
app.include_router(predictions.router, prefix="/api/v1", tags=["Predictions"], dependencies=_auth_deps)
app.include_router(trading.router, prefix="/api/v1", tags=["Trading"], dependencies=_auth_deps)
app.include_router(config.router, prefix="/api/v1", tags=["Config"], dependencies=_auth_deps)
app.include_router(training.router, prefix="/api/v1", tags=["Training & Simulation"], dependencies=_auth_deps)
app.include_router(governance.router, prefix="/api/v1", tags=["Risk Governance"], dependencies=_auth_deps)
app.include_router(reports.router, prefix="/api/v1", tags=["Reports"], dependencies=_auth_deps)
app.include_router(analytics.router, prefix="/api/v1", tags=["Analytics"], dependencies=_auth_deps)


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    from src.llm.fallback_chain import FallbackLLM

    llm = FallbackLLM()
    try:
        provider_health = await llm.health_check()
    except Exception:
        provider_health = {}
    finally:
        await llm.close()

    # M32: Check database connectivity
    db_ok = False
    try:
        from src.db.database import async_session
        from sqlalchemy import text
        async with async_session() as session:
            await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        pass

    # M32: Check Redis connectivity
    redis_ok = False
    try:
        import redis.asyncio as aioredis
        from config.settings import get_db_settings
        r = aioredis.from_url(get_db_settings().redis_url, socket_connect_timeout=2)
        await r.ping()
        await r.aclose()
        redis_ok = True
    except Exception:
        pass

    overall = "healthy" if (db_ok and redis_ok) else "degraded"

    return {
        "status": overall,
        "version": "1.0.0",
        "llm_providers": provider_health,
        "services": {
            "api": "running",
            "database": "connected" if db_ok else "unavailable",
            "redis": "connected" if redis_ok else "unavailable",
        },
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error_code": "INTERNAL_ERROR"},
    )
