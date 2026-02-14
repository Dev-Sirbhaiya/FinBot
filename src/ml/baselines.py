"""
Baseline Evaluator - Standard baselines to benchmark ML model performance.

Every model should be compared against simple baselines to confirm it
adds value.  If a model can't beat buy-and-hold or naive momentum,
it should not be deployed.

Baselines included:
1. Buy-and-hold: always predict UP
2. Naive momentum: predict direction of last N-day return
3. Mean reversion: predict opposite of last N-day return
4. Random (coin flip): 50/50 UP/DOWN
5. Always FLAT: predict zero return
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class BaselineEvaluator:
    """
    Evaluates standard baselines against the same target as the ML models.

    All baselines use only information available at prediction time
    (no look-ahead bias).
    """

    def evaluate_all(
        self,
        y_true: np.ndarray,
        X: Optional[np.ndarray] = None,
        returns_history: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Run all baselines against the true target values.

        Args:
            y_true: True forward returns (the target variable)
            X: Feature matrix (for momentum baseline — uses return features)
            returns_history: Historical daily returns for momentum baselines

        Returns:
            Dict of baseline_name → {mse, direction_accuracy, mean_pred}
        """
        results = {}

        results["buy_and_hold"] = self._evaluate_baseline(
            y_true, self._buy_and_hold(y_true)
        )
        results["always_flat"] = self._evaluate_baseline(
            y_true, self._always_flat(y_true)
        )
        results["random_50_50"] = self._evaluate_baseline(
            y_true, self._random_baseline(y_true)
        )

        if returns_history is not None and len(returns_history) >= len(y_true):
            # Use the returns up to (but not including) each prediction point
            results["naive_momentum_5d"] = self._evaluate_baseline(
                y_true, self._naive_momentum(returns_history, y_true, 5)
            )
            results["naive_momentum_20d"] = self._evaluate_baseline(
                y_true, self._naive_momentum(returns_history, y_true, 20)
            )
            results["mean_reversion_5d"] = self._evaluate_baseline(
                y_true, self._mean_reversion(returns_history, y_true, 5)
            )

        return results

    def compare_model_vs_baselines(
        self,
        model_mse: float,
        model_dir_accuracy: float,
        baselines: Dict[str, Dict[str, float]],
    ) -> Dict[str, Any]:
        """
        Compare a model's performance against all baselines.

        Returns summary including whether the model beats each baseline
        on MSE and directional accuracy.
        """
        comparison = {}
        beats_all_mse = True
        beats_all_dir = True

        for name, metrics in baselines.items():
            better_mse = model_mse < metrics["mse"]
            better_dir = model_dir_accuracy > metrics["direction_accuracy"]
            comparison[name] = {
                "baseline_mse": metrics["mse"],
                "baseline_dir_acc": metrics["direction_accuracy"],
                "model_beats_mse": better_mse,
                "model_beats_dir_acc": better_dir,
            }
            if not better_mse:
                beats_all_mse = False
            if not better_dir:
                beats_all_dir = False

        return {
            "comparisons": comparison,
            "beats_all_baselines_mse": beats_all_mse,
            "beats_all_baselines_dir": beats_all_dir,
            "recommendation": (
                "DEPLOY" if beats_all_mse and beats_all_dir
                else "REVIEW" if beats_all_mse or beats_all_dir
                else "DO_NOT_DEPLOY"
            ),
        }

    # ── Baseline strategies ───────────────────────────────────────

    @staticmethod
    def _buy_and_hold(y_true: np.ndarray) -> np.ndarray:
        """Always predict a small positive return (long-run market average).
        Uses a fixed prior (historical market avg ~0.04% daily) to avoid
        look-ahead bias from peeking at y_true."""
        # Long-run daily equity return ≈ 8% annual / 252 trading days
        market_avg_daily_return = 0.0003
        return np.full_like(y_true, market_avg_daily_return)

    @staticmethod
    def _always_flat(y_true: np.ndarray) -> np.ndarray:
        """Always predict zero return."""
        return np.zeros_like(y_true)

    @staticmethod
    def _random_baseline(
        y_true: np.ndarray, seed: int = 42,
    ) -> np.ndarray:
        """Random predictions using expanding-window mean/std (no future leak)."""
        rng = np.random.default_rng(seed)
        preds = np.zeros(len(y_true))
        for i in range(len(y_true)):
            if i < 2:
                # Not enough history, predict zero
                preds[i] = 0.0
            else:
                # Use only data up to (but not including) index i
                past = y_true[:i]
                preds[i] = rng.normal(loc=np.mean(past), scale=max(np.std(past), 1e-6))
        return preds

    @staticmethod
    def _naive_momentum(
        returns_history: np.ndarray,
        y_true: np.ndarray,
        lookback: int = 5,
    ) -> np.ndarray:
        """
        Predict forward return = dampened trailing return.

        Uses only past information at each step (no look-ahead).
        """
        n = len(y_true)
        preds = np.zeros(n)
        offset = len(returns_history) - n

        for i in range(n):
            hist_idx = offset + i
            if hist_idx >= lookback:
                trailing = returns_history[hist_idx - lookback: hist_idx]
                preds[i] = float(np.mean(trailing)) * 0.5  # dampen
            else:
                preds[i] = 0.0

        return preds

    @staticmethod
    def _mean_reversion(
        returns_history: np.ndarray,
        y_true: np.ndarray,
        lookback: int = 5,
    ) -> np.ndarray:
        """Predict opposite of recent trend (mean-reversion)."""
        momentum = BaselineEvaluator._naive_momentum(
            returns_history, y_true, lookback
        )
        return -momentum

    # ── Scoring ───────────────────────────────────────────────────

    @staticmethod
    def _evaluate_baseline(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """Compute MSE and directional accuracy for a baseline."""
        mse = float(np.mean((y_true - y_pred) ** 2))

        # Directional accuracy: did we predict the sign correctly?
        true_dir = np.sign(y_true)
        pred_dir = np.sign(y_pred)
        correct = np.sum(true_dir == pred_dir)
        dir_accuracy = float(correct / max(len(y_true), 1))

        return {
            "mse": round(mse, 8),
            "direction_accuracy": round(dir_accuracy, 4),
            "mean_pred": round(float(np.mean(y_pred)), 6),
            "std_pred": round(float(np.std(y_pred)), 6),
        }
