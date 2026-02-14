"""Tests for src.rl.environment — RL trading environment."""

import numpy as np
import pandas as pd
import pytest


def _make_price_data(rows: int = 200) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(rows) * 0.5)
    return pd.DataFrame(
        {
            "Open": close - np.random.rand(rows) * 0.3,
            "High": close + np.random.rand(rows) * 0.5,
            "Low": close - np.random.rand(rows) * 0.5,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 50_000_000, size=rows),
        },
    )


class TestTradingEnvironment:
    def test_reset_starts_at_step_zero(self):
        from src.rl.environment import TradingEnvironment

        env = TradingEnvironment(data=_make_price_data())
        obs, info = env.reset()
        assert env.current_step == 0, "Reset should set current_step to 0"

    def test_observation_shape(self):
        from src.rl.environment import TradingEnvironment

        env = TradingEnvironment(data=_make_price_data())
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape

    def test_step_advances(self):
        from src.rl.environment import TradingEnvironment

        env = TradingEnvironment(data=_make_price_data())
        env.reset()
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.current_step >= 1

    def test_episode_terminates(self):
        from src.rl.environment import TradingEnvironment

        data = _make_price_data(rows=30)
        env = TradingEnvironment(data=data)
        env.reset()

        done = False
        steps = 0
        while not done and steps < 1000:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
            steps += 1

        assert done, "Episode should terminate within the data length"
