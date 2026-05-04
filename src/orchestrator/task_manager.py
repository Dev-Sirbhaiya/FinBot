"""
Task Manager - In-memory task state tracking with Redis pub/sub for real-time updates.
Thread-safe implementation with proper async locking.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from src.data.schemas import AnalysisStatus, FullAnalysisResult, ProgressEvent

logger = logging.getLogger(__name__)


class TaskState:
    """Holds the runtime state of a single analysis task."""

    def __init__(self, task_id: str, ticker: str):
        self.task_id = task_id
        self.ticker = ticker
        self.status = AnalysisStatus.PENDING
        self.progress_pct: float = 0.0
        self.message: str = ""
        self.created_at = datetime.now(timezone.utc)
        self.updated_at = datetime.now(timezone.utc)
        self.result: Optional[FullAnalysisResult] = None
        self.events: list[ProgressEvent] = []

    def update(self, event: ProgressEvent):
        self.status = event.status
        self.progress_pct = event.progress_pct
        self.message = event.message
        self.updated_at = datetime.now(timezone.utc)
        self.events.append(event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "ticker": self.ticker,
            "status": self.status.value,
            "progress_pct": self.progress_pct,
            "message": self.message,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "has_result": self.result is not None,
        }


class TaskManager:
    """
    Manages analysis tasks in memory with optional Redis pub/sub for WebSocket delivery.
    Thread-safe via asyncio locks.
    """

    MAX_TASKS = 500  # Prevent unbounded memory growth

    def __init__(self, redis_url: Optional[str] = None):
        self._tasks: dict[str, TaskState] = {}
        self._lock = asyncio.Lock()
        self._subscribers: dict[str, list[asyncio.Queue]] = {}
        self._redis_url = redis_url

    async def create_task(self, task_id: str, ticker: str) -> TaskState:
        """Register a new analysis task."""
        async with self._lock:
            # Evict oldest completed tasks if at capacity
            if len(self._tasks) >= self.MAX_TASKS:
                terminal = {AnalysisStatus.COMPLETED, AnalysisStatus.FAILED}
                completed = [
                    (tid, t) for tid, t in self._tasks.items()
                    if t.status in terminal
                ]
                completed.sort(key=lambda x: x[1].created_at)
                if completed:
                    for tid, _ in completed[:max(1, len(completed) // 2)]:
                        del self._tasks[tid]
                        self._subscribers.pop(tid, None)
                else:
                    # C7: No evictable (terminal) tasks — reject the new task
                    # to prevent unbounded memory growth.
                    raise RuntimeError(
                        f"Task limit ({self.MAX_TASKS}) reached with no completed "
                        f"tasks to evict. Try again later."
                    )
            state = TaskState(task_id=task_id, ticker=ticker)
            self._tasks[task_id] = state
            logger.info(f"Task created: {task_id} for {ticker}")
            return state

    async def create_task_if_allowed(
        self, task_id: str, ticker: str, max_concurrent: int | None = None,
    ) -> bool:
        """
        H12: Atomic check-and-create that enforces the concurrent analysis limit.
        Returns True if the task was created, False if the limit was hit.
        """
        if max_concurrent is None:
            from config.settings import get_app_settings
            max_concurrent = get_app_settings().max_concurrent_analyses

        async with self._lock:
            terminal = {AnalysisStatus.COMPLETED, AnalysisStatus.FAILED}
            active_count = sum(
                1 for t in self._tasks.values() if t.status not in terminal
            )
            if active_count >= max_concurrent:
                return False

            # Evict if at capacity
            if len(self._tasks) >= self.MAX_TASKS:
                completed = [
                    (tid, t) for tid, t in self._tasks.items()
                    if t.status in terminal
                ]
                completed.sort(key=lambda x: x[1].created_at)
                if completed:
                    for tid, _ in completed[:max(1, len(completed) // 2)]:
                        del self._tasks[tid]
                        self._subscribers.pop(tid, None)
                else:
                    return False

            state = TaskState(task_id=task_id, ticker=ticker)
            self._tasks[task_id] = state
            logger.info(f"Task created: {task_id} for {ticker}")
            return True

    async def get_task(self, task_id: str) -> Optional[TaskState]:
        """Get task state by ID (thread-safe)."""
        async with self._lock:
            return self._tasks.get(task_id)

    async def update_task(self, event: ProgressEvent):
        """Update task state and notify subscribers (thread-safe)."""
        async with self._lock:
            task = self._tasks.get(event.task_id)
            if task:
                task.update(event)
        # Notify outside lock to prevent deadlock
        await self._notify_subscribers(event)

    async def set_result(self, task_id: str, result: FullAnalysisResult):
        """Store the final analysis result and emit a terminal event (thread-safe)."""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.result = result
                task.status = result.status
                task.updated_at = datetime.now(timezone.utc)

        # Emit a COMPLETED/FAILED event so WebSocket subscribers that are already
        # waiting, AND late subscribers (who replay task.events), both receive it.
        terminal_event = ProgressEvent(
            task_id=task_id,
            event_type="completed",
            status=result.status,
            progress_pct=100.0,
            message=f"Analysis complete — {result.recommendation.value if result.recommendation else 'HOLD'}",
        )
        await self.update_task(terminal_event)

    async def list_tasks(
        self,
        limit: int = 20,
        status: Optional[AnalysisStatus] = None,
    ) -> list[dict[str, Any]]:
        """List recent tasks."""
        async with self._lock:
            tasks = list(self._tasks.values())

        if status:
            tasks = [t for t in tasks if t.status == status]

        tasks.sort(key=lambda t: t.created_at, reverse=True)
        return [t.to_dict() for t in tasks[:limit]]

    async def subscribe(self, task_id: str) -> asyncio.Queue:
        """Subscribe to progress events for a task."""
        async with self._lock:
            if task_id not in self._subscribers:
                self._subscribers[task_id] = []
            queue: asyncio.Queue = asyncio.Queue()
            self._subscribers[task_id].append(queue)

            # Send any existing events
            task = self._tasks.get(task_id)
            if task:
                for event in task.events:
                    await queue.put(event)

            return queue

    async def unsubscribe(self, task_id: str, queue: asyncio.Queue):
        """Remove a subscriber queue."""
        async with self._lock:
            if task_id in self._subscribers:
                try:
                    self._subscribers[task_id].remove(queue)
                except ValueError:
                    pass
                if not self._subscribers[task_id]:
                    del self._subscribers[task_id]

    async def _notify_subscribers(self, event: ProgressEvent):
        """Push event to all subscribers of a task."""
        # H10: Snapshot subscriber list under lock to prevent mutation during iteration
        async with self._lock:
            queues = list(self._subscribers.get(event.task_id, []))
        for queue in queues:
            try:
                await queue.put(event)
            except Exception as e:
                logger.debug(f"Failed to push event to subscriber: {e}")

    async def cleanup_old_tasks(self, max_age_hours: int = 24):
        """Remove tasks older than max_age_hours."""
        now = datetime.now(timezone.utc)
        async with self._lock:
            to_remove = []
            for task_id, task in self._tasks.items():
                # Handle both timezone-aware and naive datetimes
                created = task.created_at
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                age = (now - created).total_seconds() / 3600
                if age > max_age_hours:
                    to_remove.append(task_id)

            for task_id in to_remove:
                del self._tasks[task_id]
                self._subscribers.pop(task_id, None)

            if to_remove:
                logger.info(f"Cleaned up {len(to_remove)} old tasks")

    async def start_cleanup_loop(self, interval_hours: float = 1.0):
        """Start a background task to periodically cleanup old tasks."""
        while True:
            await asyncio.sleep(interval_hours * 3600)
            await self.cleanup_old_tasks()

    def progress_callback_for(self, task_id: str):
        """Return an async callback that updates this task's state."""
        async def callback(event: ProgressEvent):
            await self.update_task(event)
        return callback
