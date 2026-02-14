"""FastAPI Dependencies - Shared instances for injection into route handlers."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Optional

from config.settings import get_app_settings, get_db_settings
from src.orchestrator.master_orchestrator import MasterOrchestrator
from src.orchestrator.task_manager import TaskManager

logger = logging.getLogger(__name__)

# Singleton instances (protected by _singleton_lock)
_task_manager: Optional[TaskManager] = None
_orchestrator: Optional[MasterOrchestrator] = None
_cleanup_task: Optional[asyncio.Task] = None
_singleton_lock = threading.Lock()


def get_task_manager() -> TaskManager:
    global _task_manager
    if _task_manager is None:
        with _singleton_lock:
            if _task_manager is None:
                db_settings = get_db_settings()
                _task_manager = TaskManager(redis_url=db_settings.redis_url)
    return _task_manager


def get_orchestrator() -> MasterOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        with _singleton_lock:
            if _orchestrator is None:
                _orchestrator = MasterOrchestrator()
    return _orchestrator


async def init_dependencies():
    """Initialize all shared dependencies at startup."""
    global _cleanup_task
    logger.info("Initializing API dependencies...")
    
    task_manager = get_task_manager()
    get_orchestrator()
    
    # Start the background cleanup task for old tasks (runs every hour)
    _cleanup_task = asyncio.create_task(task_manager.start_cleanup_loop(interval_hours=1.0))
    logger.info("Started task cleanup background job")
    
    logger.info("API dependencies initialized")


async def cleanup_dependencies():
    """Cleanup at shutdown."""
    global _task_manager, _orchestrator, _cleanup_task
    
    # Cancel the cleanup task
    if _cleanup_task:
        _cleanup_task.cancel()
        try:
            await _cleanup_task
        except asyncio.CancelledError:
            pass
        _cleanup_task = None
    
    # Close LLM provider connections (e.g. Ollama httpx client)
    if _orchestrator and hasattr(_orchestrator, "llm") and _orchestrator.llm:
        try:
            await _orchestrator.llm.close()
        except Exception as e:
            logger.warning(f"Error closing LLM client during cleanup: {e}")
    
    _task_manager = None
    _orchestrator = None
    logger.info("API dependencies cleaned up")
