"""
RL Training Callbacks - Custom callbacks for monitoring PPO training.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

logger = logging.getLogger(__name__)


class PerformanceTrackingCallback(BaseCallback):
    """
    Tracks training performance and saves best model checkpoint.
    Logs portfolio return, Sharpe ratio, and trade count.
    """

    def __init__(
        self,
        check_freq: int = 10000,
        save_path: Optional[str] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path
        self.best_mean_return = -np.inf
        self.episode_returns = []
        self.episode_sharpes = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            infos = self.locals.get("infos", [])
            if infos:
                returns = [i.get("total_return", 0) for i in infos if "total_return" in i]
                sharpes = [i.get("sharpe_ratio", 0) for i in infos if "sharpe_ratio" in i]
                trades = [i.get("total_trades", 0) for i in infos if "total_trades" in i]

                if returns:
                    mean_return = np.mean(returns)
                    mean_sharpe = np.mean(sharpes) if sharpes else 0
                    mean_trades = np.mean(trades) if trades else 0

                    logger.info(
                        f"Step {self.n_calls}: "
                        f"Return={mean_return:.4f} | "
                        f"Sharpe={mean_sharpe:.3f} | "
                        f"Trades={mean_trades:.0f}"
                    )

                    self.episode_returns.append(mean_return)
                    self.episode_sharpes.append(mean_sharpe)

                    # Save best model
                    if mean_return > self.best_mean_return and self.save_path:
                        self.best_mean_return = mean_return
                        self.model.save(self.save_path)
                        logger.info(f"New best model saved: return={mean_return:.4f}")

        return True

    def get_training_summary(self) -> dict:
        return {
            "total_steps": self.n_calls,
            "best_return": float(self.best_mean_return),
            "final_return": float(self.episode_returns[-1]) if self.episode_returns else 0.0,
            "avg_return": float(np.mean(self.episode_returns)) if self.episode_returns else 0.0,
            "avg_sharpe": float(np.mean(self.episode_sharpes)) if self.episode_sharpes else 0.0,
        }


class EarlyStoppingCallback(BaseCallback):
    """Stop training if no improvement after patience steps."""

    def __init__(self, check_freq: int = 20000, patience: int = 5, min_delta: float = 0.001):
        super().__init__(verbose=0)
        self.check_freq = check_freq
        self.patience = patience
        self.min_delta = min_delta
        self.best_return = -np.inf
        self.no_improve_count = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            infos = self.locals.get("infos", [])
            returns = [i.get("total_return", 0) for i in infos if "total_return" in i]

            if returns:
                current = np.mean(returns)
                if current > self.best_return + self.min_delta:
                    self.best_return = current
                    self.no_improve_count = 0
                else:
                    self.no_improve_count += 1

                if self.no_improve_count >= self.patience:
                    logger.info(f"Early stopping at step {self.n_calls}")
                    return False

        return True
