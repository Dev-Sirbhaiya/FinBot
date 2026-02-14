"""
Celery Application Configuration - For heavy background task processing.
"""

from __future__ import annotations

import logging

from celery import Celery

from config.settings import get_db_settings

logger = logging.getLogger(__name__)


def create_celery_app() -> Celery:
    """Create and configure the Celery application."""
    db_settings = get_db_settings()

    app = Celery(
        "mais",
        broker=db_settings.redis_url,
        backend=db_settings.redis_url,
    )

    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_time_limit=600,  # 10 minutes hard limit
        task_soft_time_limit=540,  # 9 minutes soft limit
        worker_prefetch_multiplier=1,
        worker_max_tasks_per_child=50,
        worker_concurrency=2,
        task_routes={
            "src.tasks.analysis_tasks.*": {"queue": "analysis"},
        },
        task_default_queue="default",
    )

    app.autodiscover_tasks(["src.tasks"])

    return app


celery_app = create_celery_app()
