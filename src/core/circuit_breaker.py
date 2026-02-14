"""
Circuit Breaker - Prevents cascade failures for external services.
Implements the circuit breaker pattern with configurable thresholds.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"    # Normal operation
    OPEN = "open"        # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitStats:
    """Track circuit breaker statistics."""
    failures: int = 0
    successes: int = 0
    last_failure_time: Optional[float] = None
    last_success_time: Optional[float] = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    total_calls: int = 0
    rejected_calls: int = 0


@dataclass
class CircuitBreakerConfig:
    """Configuration for a circuit breaker."""
    failure_threshold: int = 5  # Failures before opening
    success_threshold: int = 3  # Successes in half-open before closing
    timeout_seconds: float = 60.0  # Time before trying half-open
    half_open_max_calls: int = 3  # Max calls allowed in half-open state


class CircuitBreaker:
    """
    Circuit breaker implementation for external service calls.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Service is failing, requests are rejected immediately
    - HALF_OPEN: Testing if service has recovered
    """
    
    _instances: dict[str, "CircuitBreaker"] = {}
    _class_lock = threading.Lock()
    
    def __init__(
        self,
        name: str,
        config: Optional[CircuitBreakerConfig] = None,
    ):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.stats = CircuitStats()
        self._lock = asyncio.Lock()
        self._half_open_calls = 0
        self._state_changed_at = time.time()
    
    @classmethod
    def get(cls, name: str, config: Optional[CircuitBreakerConfig] = None) -> "CircuitBreaker":
        """Get or create a circuit breaker by name (thread-safe)."""
        with cls._class_lock:
            if name not in cls._instances:
                cls._instances[name] = CircuitBreaker(name, config)
            return cls._instances[name]
    
    @classmethod
    def reset_all(cls):
        """Reset all circuit breakers (for testing)."""
        with cls._class_lock:
            cls._instances.clear()
    
    async def call(
        self,
        func: Callable[..., Any],
        *args,
        fallback: Optional[Callable[..., Any]] = None,
        **kwargs,
    ) -> Any:
        """
        Execute a function through the circuit breaker.
        
        The lock is held for the entire duration including func() execution
        to prevent multiple concurrent calls in HALF_OPEN state.
        """
        async with self._lock:
            if not self._should_allow_request():
                self.stats.rejected_calls += 1
                logger.warning(f"Circuit '{self.name}' is OPEN, rejecting request")
                if fallback:
                    return await fallback(*args, **kwargs) if asyncio.iscoroutinefunction(fallback) else fallback(*args, **kwargs)
                raise CircuitOpenError(f"Circuit breaker '{self.name}' is open")

            try:
                self.stats.total_calls += 1
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)

                self._record_success_locked()
                return result

            except Exception as e:
                self._record_failure_locked()
                raise

    def _should_allow_request(self) -> bool:
        """Determine if a request should be allowed through.
        
        MUST be called while holding self._lock.
        """
        now = time.time()
        
        if self.state == CircuitState.CLOSED:
            return True
        
        if self.state == CircuitState.OPEN:
            # Check if timeout has passed
            if now - self._state_changed_at >= self.config.timeout_seconds:
                self._transition_to(CircuitState.HALF_OPEN)
                return True
            return False
        
        if self.state == CircuitState.HALF_OPEN:
            # Allow limited calls in half-open state
            if self._half_open_calls < self.config.half_open_max_calls:
                self._half_open_calls += 1
                return True
            return False
        
        return True
    
    def _record_success_locked(self):
        """Record a successful call.  MUST be called while holding self._lock."""
        self.stats.successes += 1
        self.stats.last_success_time = time.time()
        self.stats.consecutive_successes += 1
        self.stats.consecutive_failures = 0
        
        if self.state == CircuitState.HALF_OPEN:
            if self.stats.consecutive_successes >= self.config.success_threshold:
                self._transition_to(CircuitState.CLOSED)

    def _record_failure_locked(self):
        """Record a failed call.  MUST be called while holding self._lock."""
        self.stats.failures += 1
        self.stats.last_failure_time = time.time()
        self.stats.consecutive_failures += 1
        self.stats.consecutive_successes = 0
        
        if self.state == CircuitState.CLOSED:
            if self.stats.consecutive_failures >= self.config.failure_threshold:
                self._transition_to(CircuitState.OPEN)
        
        elif self.state == CircuitState.HALF_OPEN:
            # Any failure in half-open goes back to open
            self._transition_to(CircuitState.OPEN)

    # Keep async wrappers for backward compatibility with any external callers
    async def _record_success(self):
        async with self._lock:
            self._record_success_locked()

    async def _record_failure(self):
        async with self._lock:
            self._record_failure_locked()
    
    def _transition_to(self, new_state: CircuitState):
        """Transition to a new state."""
        old_state = self.state
        self.state = new_state
        self._state_changed_at = time.time()
        
        if new_state == CircuitState.HALF_OPEN:
            self._half_open_calls = 0
        
        if new_state == CircuitState.CLOSED:
            self.stats.consecutive_failures = 0
        
        logger.info(f"Circuit '{self.name}' transitioned: {old_state.value} -> {new_state.value}")
    
    def get_status(self) -> dict[str, Any]:
        """Get current circuit breaker status."""
        return {
            "name": self.name,
            "state": self.state.value,
            "stats": {
                "total_calls": self.stats.total_calls,
                "failures": self.stats.failures,
                "successes": self.stats.successes,
                "consecutive_failures": self.stats.consecutive_failures,
                "rejected_calls": self.stats.rejected_calls,
            },
            "config": {
                "failure_threshold": self.config.failure_threshold,
                "timeout_seconds": self.config.timeout_seconds,
            },
        }
    
    def reset(self):
        """Manually reset the circuit breaker."""
        self.state = CircuitState.CLOSED
        self.stats = CircuitStats()
        self._half_open_calls = 0
        self._state_changed_at = time.time()
        logger.info(f"Circuit '{self.name}' manually reset")


class CircuitOpenError(Exception):
    """Raised when a circuit breaker is open."""
    pass


def circuit_breaker(
    name: str,
    failure_threshold: int = 5,
    timeout_seconds: float = 60.0,
    fallback: Optional[Callable] = None,
):
    """
    Decorator to wrap an async function with a circuit breaker.
    
    Usage:
        @circuit_breaker("yfinance", failure_threshold=3, timeout_seconds=30)
        async def fetch_stock_data(ticker: str):
            ...
    """
    config = CircuitBreakerConfig(
        failure_threshold=failure_threshold,
        timeout_seconds=timeout_seconds,
    )
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        cb = CircuitBreaker.get(name, config)
        
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            return await cb.call(func, *args, fallback=fallback, **kwargs)
        
        return wrapper
    
    return decorator
