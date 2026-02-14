"""
Custom Gymnasium trading environment for paper trading validation.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

logger = logging.getLogger(__name__)


class TradingEnvironment(gym.Env):
    """
    Gymnasium environment for simulated paper trading.

    State: [technical_features(30) + portfolio_features(5)] = 35 dims
    Action: continuous [-1, 1] where -1=100% short, 0=flat, 1=100% long
    Reward: multi-objective (returns + sharpe - drawdown - turnover)
    """

    metadata = {"render_modes": ["human"]}

    # M7: Named reward-shaping constants (previously magic numbers)
    REWARD_RETURN_SCALE = 100.0
    REWARD_SHARPE_LOOKBACK = 20
    REWARD_SHARPE_WEIGHT = 0.1
    REWARD_DRAWDOWN_WEIGHT = 0.5
    REWARD_DRAWDOWN_THRESHOLD = 0.05
    REWARD_TXCOST_WEIGHT = 10.0

    def __init__(
        self,
        data: pd.DataFrame,
        initial_balance: float = 100000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        feature_columns: Optional[list[str]] = None,
    ):
        super().__init__()

        self.data = data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.slippage = slippage

        # Prepare features
        if feature_columns:
            self.features = data[feature_columns].values.astype(np.float32)
        else:
            self.features = self._prepare_default_features()

        # Replace NaN/inf
        self.features = np.nan_to_num(self.features, nan=0.0, posinf=1.0, neginf=-1.0)

        self.state_dim = self.features.shape[1] + 5  # + portfolio features

        # Spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.state_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32,
        )

        # State variables
        self.current_step = 0
        self.position = 0.0
        self.portfolio_value = initial_balance
        self.cash = initial_balance
        self.peak_value = initial_balance
        self.returns_history: list[float] = []
        self.trade_log: list[dict] = []
        self.total_trades = 0

    def _prepare_default_features(self) -> np.ndarray:
        """Compute basic features from OHLCV data."""
        close = self.data["Close"]
        high = self.data["High"]
        low = self.data["Low"]
        volume = self.data["Volume"]

        features = pd.DataFrame(index=self.data.index)

        # Returns
        for p in [1, 2, 3, 5, 10, 20]:
            features[f"ret_{p}d"] = close.pct_change(p)

        # Moving averages ratios
        for w in [5, 10, 20, 50]:
            features[f"sma_{w}_ratio"] = close / close.rolling(w).mean() - 1

        # Volatility
        features["vol_5d"] = close.pct_change().rolling(5).std()
        features["vol_20d"] = close.pct_change().rolling(20).std()

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        features["rsi_14"] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        features["macd"] = ema12 - ema26
        features["macd_signal"] = features["macd"].ewm(span=9).mean()

        # BB %B
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        features["bb_pct"] = (close - (sma20 - 2 * std20)) / (4 * std20 + 1e-10)

        # Volume ratio
        features["vol_ratio"] = volume / (volume.rolling(20).mean() + 1)

        # High-low range
        features["hl_ratio"] = (high - low) / (close + 1e-10)

        return features.fillna(0).values.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Start at step 0 for proper RL episode initialization
        self.current_step = 0
        self.position = 0.0
        self.portfolio_value = self.initial_balance
        self.cash = self.initial_balance
        self.peak_value = self.initial_balance
        self.returns_history = []
        self.trade_log = []
        self.total_trades = 0
        return self._get_state(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        target_position = float(np.clip(action[0], -1.0, 1.0))

        current_price = float(self.data["Close"].iloc[self.current_step])
        next_step = min(self.current_step + 1, len(self.data) - 1)
        next_price = float(self.data["Close"].iloc[next_step])

        # Execute trade with slippage + transaction cost
        position_change = abs(target_position - self.position)
        trade_cost = position_change * self.portfolio_value * self.transaction_cost
        # Slippage: adverse price movement proportional to position change
        slippage_cost = position_change * self.portfolio_value * self.slippage

        if position_change > 0.01:
            self.total_trades += 1

        self.position = target_position

        # Calculate return
        price_return = (next_price - current_price) / max(current_price, 1e-8)
        position_return = self.position * price_return
        old_portfolio_value = self.portfolio_value
        self.portfolio_value = self.portfolio_value * (1 + position_return) - trade_cost - slippage_cost
        # Floor portfolio value at 1.0 to prevent negative values corrupting reward signal
        self.portfolio_value = max(self.portfolio_value, 1.0)
        self.peak_value = max(self.peak_value, self.portfolio_value)

        daily_return = position_return - (trade_cost + slippage_cost) / max(old_portfolio_value, 1)
        self.returns_history.append(daily_return)

        # Log trade
        cumulative_return = (self.portfolio_value / self.initial_balance - 1)
        drawdown = (self.peak_value - self.portfolio_value) / self.peak_value

        self.trade_log.append({
            "step": self.current_step,
            "action": round(target_position, 4),
            "price": round(current_price, 2),
            "position": round(self.position, 4),
            "portfolio_value": round(self.portfolio_value, 2),
            "daily_return": round(daily_return, 6),
            "cumulative_return": round(cumulative_return, 6),
            "drawdown": round(drawdown, 6),
        })

        # Calculate reward
        reward = self._calculate_reward(daily_return, trade_cost, drawdown)

        self.current_step += 1
        done = self.current_step >= len(self.data) - 1
        truncated = False

        return self._get_state(), reward, done, truncated, self._get_info()

    def _calculate_reward(self, daily_return: float, trade_cost: float, drawdown: float) -> float:
        # M7: Use named constants instead of magic numbers
        reward = daily_return * self.REWARD_RETURN_SCALE

        # Sharpe component (rolling)
        if len(self.returns_history) >= self.REWARD_SHARPE_LOOKBACK:
            recent = np.array(self.returns_history[-self.REWARD_SHARPE_LOOKBACK:])
            sharpe = np.sqrt(252) * recent.mean() / (recent.std() + 1e-8)
            reward += self.REWARD_SHARPE_WEIGHT * sharpe

        # Drawdown penalty
        reward -= self.REWARD_DRAWDOWN_WEIGHT * max(0, drawdown - self.REWARD_DRAWDOWN_THRESHOLD)

        # Transaction cost penalty
        reward -= trade_cost / self.initial_balance * self.REWARD_TXCOST_WEIGHT

        return float(reward)

    def _get_state(self) -> np.ndarray:
        step = min(self.current_step, len(self.features) - 1)
        market_features = self.features[step]

        portfolio_features = np.array([
            self.position,
            (self.portfolio_value / self.initial_balance) - 1,  # cumulative return
            (self.peak_value - self.portfolio_value) / self.peak_value,  # drawdown
            float(self.total_trades) / max(self.current_step + 1, 1),  # trade frequency
            np.mean(self.returns_history[-20:]) if len(self.returns_history) >= 20 else 0.0,
        ], dtype=np.float32)

        return np.concatenate([market_features, portfolio_features])

    def _get_info(self) -> dict:
        total_return = (self.portfolio_value / self.initial_balance - 1)
        max_drawdown = 0.0
        if self.trade_log:
            max_drawdown = max(t["drawdown"] for t in self.trade_log)

        sharpe = 0.0
        if len(self.returns_history) >= 20:
            rets = np.array(self.returns_history)
            sharpe = float(np.sqrt(252) * rets.mean() / (rets.std() + 1e-8))

        return {
            "portfolio_value": self.portfolio_value,
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe,
            "total_trades": self.total_trades,
            "daily_return": self.returns_history[-1] if self.returns_history else 0.0,
        }
