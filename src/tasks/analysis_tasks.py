"""
Celery Tasks - Async analysis pipeline tasks for worker processing.

These tasks are used when running with Celery workers for production deployments.
For development, the FastAPI BackgroundTasks approach in routes/analysis.py is simpler.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

import redis

from .celery_app import celery_app

logger = logging.getLogger(__name__)


def _get_redis_client():
    from config.settings import get_db_settings
    db = get_db_settings()
    return redis.Redis.from_url(db.redis_url)


def _publish_progress(redis_client, task_id: str, event: dict):
    """Publish progress event to Redis pub/sub channel."""
    channel = f"mais:progress:{task_id}"
    redis_client.publish(channel, json.dumps(event, default=str))


@celery_app.task(
    bind=True,
    name="mais.run_full_analysis",
    acks_late=True,
    autoretry_for=(Exception,),
    max_retries=3,
    retry_backoff=True,
    retry_backoff_max=120,
)
def run_full_analysis_task(
    self,
    task_id: str,
    ticker: str,
    depth: str = "standard",
    enable_ml: bool = True,
    enable_rl_validation: bool = True,
    agents: list[str] = None,
):
    """
    Celery task that runs the full MAIS analysis pipeline.
    Publishes progress events to Redis pub/sub for WebSocket delivery.
    """
    r = _get_redis_client()

    # Idempotency guard: skip if already completed
    result_key = f"mais:result:{task_id}"
    if r.exists(result_key):
        logger.info(f"Task {task_id} already completed (idempotency guard)")
        return {"task_id": task_id, "ticker": ticker, "status": "COMPLETED", "cached": True}

    def progress_callback(event):
        _publish_progress(r, task_id, {
            "task_id": event.task_id,
            "event_type": event.event_type,
            "status": event.status.value,
            "progress_pct": event.progress_pct,
            "message": event.message,
            "agent_name": event.agent_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    # C19: Use asyncio.run() instead of manually managing the event loop.
    # asyncio.run() creates & closes the loop safely, won't corrupt
    # the global loop in a threaded Celery worker.
    try:
        from src.orchestrator.master_orchestrator import MasterOrchestrator

        orchestrator = MasterOrchestrator()

        result = asyncio.run(
            orchestrator.run_full_analysis(
                ticker=ticker,
                task_id=task_id,
                depth=depth,
                enable_ml=enable_ml,
                enable_rl_validation=enable_rl_validation,
                selected_agents=agents,
                progress_callback=progress_callback,
            )
        )

        # Store result in Redis for retrieval
        r.set(result_key, result.model_dump_json(), ex=86400)  # 24h TTL

        return {
            "task_id": task_id,
            "ticker": ticker,
            "status": result.status.value,
            "recommendation": result.recommendation.value if result.recommendation else None,
            "confidence": result.confidence,
        }

    except Exception as e:
        logger.error(f"Celery task failed for {ticker}: {e}", exc_info=True)
        _publish_progress(r, task_id, {
            "task_id": task_id,
            "event_type": "error",
            "status": "FAILED",
            "progress_pct": 0,
            "message": f"Analysis failed: {str(e)}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        raise


@celery_app.task(name="mais.cleanup_old_results")
def cleanup_old_results():
    """Periodic task to clean up old analysis results from Redis."""
    r = _get_redis_client()
    # Redis keys with TTL are auto-cleaned, but we can do additional cleanup
    logger.info("Running periodic cleanup of old results")


@celery_app.task(name="mais.evaluate_and_retrain")
def evaluate_and_retrain_task(max_tickers: int = 3):
    """
    Periodic task that:
    1. Evaluates pending predictions against actual outcomes
    2. Checks which models need retraining
    3. Retrains stale / underperforming models
    """
    logger.info("Starting periodic evaluate & retrain task")
    # H27: Let exceptions propagate so Celery marks the task as FAILED
    # instead of silently returning {"error": ...} as SUCCESS.
    from src.tasks.retraining_tasks import run_scheduled_retraining
    results = run_scheduled_retraining(max_tickers=max_tickers)
    logger.info(
        f"Retraining complete: evaluated {results.get('evaluations', {}).get('evaluated_count', 0)} "
        f"predictions, retrained {len(results.get('retrained', {}))} tickers"
    )
    return results


# Beat schedule for periodic tasks
celery_app.conf.beat_schedule = {
    "cleanup-old-results": {
        "task": "mais.cleanup_old_results",
        "schedule": 3600.0,  # Every hour
    },
    "evaluate-and-retrain": {
        "task": "mais.evaluate_and_retrain",
        "schedule": 86400.0,  # Every 24 hours
        "kwargs": {"max_tickers": 3},
    },
}
