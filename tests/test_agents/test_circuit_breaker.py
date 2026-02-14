"""Tests for src.core.circuit_breaker — circuit breaker for external services."""

import asyncio
import pytest
from src.core.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState


@pytest.fixture
def breaker():
    """Fresh circuit breaker for each test."""
    cb = CircuitBreaker(
        "test_service",
        CircuitBreakerConfig(
            failure_threshold=3,
            timeout_seconds=0.5,  # short for tests
            success_threshold=2,
        ),
    )
    return cb


class TestCircuitBreaker:
    @pytest.mark.asyncio
    async def test_starts_closed(self, breaker):
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_opens_after_threshold_failures(self, breaker):
        async def failing():
            raise RuntimeError("boom")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(failing)

        assert breaker.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_open_circuit_uses_fallback(self, breaker):
        async def failing():
            raise RuntimeError("boom")

        # Trip the breaker
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(failing)

        # Now with fallback
        result = await breaker.call(failing, fallback=lambda: "fallback_value")
        assert result == "fallback_value"

    @pytest.mark.asyncio
    async def test_successful_call_stays_closed(self, breaker):
        async def success():
            return "ok"

        result = await breaker.call(success)
        assert result == "ok"
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_half_open_after_timeout(self, breaker):
        async def failing():
            raise RuntimeError("boom")

        # Trip the breaker
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(failing)

        assert breaker.state == CircuitState.OPEN

        # Wait for timeout
        await asyncio.sleep(0.6)

        # Should transition to HALF_OPEN on next call
        async def success():
            return "recovered"

        result = await breaker.call(success)
        assert result == "recovered"

    def test_get_status(self, breaker):
        status = breaker.get_status()
        assert status["name"] == "test_service"
        assert status["state"] == "CLOSED"
        assert status["stats"]["failures"] == 0

    def test_singleton_registry(self):
        """CircuitBreaker.get() returns same instance for same name."""
        cb1 = CircuitBreaker.get("singleton_test")
        cb2 = CircuitBreaker.get("singleton_test")
        assert cb1 is cb2
