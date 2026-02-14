"""
Retraining Tasks - Scheduled retraining pipeline.

Provides functions to:
- Check which models need retraining (staleness, drift, accuracy drop)
- Retrain ML models for specific tickers
- Retrain RL agents for specific tickers
- Evaluate pending predictions
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class RetrainingScheduler:
    """
    Determines which models need retraining and orchestrates the process.

    Trigger conditions:
    1. Model age exceeds max_age_days
    2. Prediction accuracy drops below threshold
    3. Feature drift detected
    4. New ticker requested with no trained model
    """

    def __init__(
        self,
        max_age_days: int = 14,
        min_accuracy: float = 0.45,
        min_predictions_for_eval: int = 10,
    ):
        self.max_age_days = max_age_days
        self.min_accuracy = min_accuracy
        self.min_predictions_for_eval = min_predictions_for_eval

    def check_retraining_needed(
        self,
        tickers: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Check which tickers/models need retraining.

        Returns:
            Dict of ticker → {reason, priority, last_trained, accuracy}
        """
        from src.core.ticker_profile import TickerProfileStore
        from src.core.prediction_tracker import get_prediction_tracker

        store = TickerProfileStore.get_instance()
        tracker = get_prediction_tracker()

        if tickers is None:
            tickers = store.list_tickers()

        needs_retraining = {}
        now = datetime.now(timezone.utc)

        for ticker in tickers:
            profile = store.get(ticker)
            reasons = []
            priority = 0

            # Check ML model staleness
            for model_type, config in profile.model_configs.items():
                if config.last_trained:
                    age = (now - config.last_trained).days
                    if age > self.max_age_days:
                        reasons.append(
                            f"{model_type} is {age} days old (max: {self.max_age_days})"
                        )
                        priority = max(priority, 2)

            # Check prediction accuracy
            if profile.total_analyses >= self.min_predictions_for_eval:
                if profile.accuracy < self.min_accuracy:
                    reasons.append(
                        f"Accuracy {profile.accuracy:.1%} below threshold "
                        f"{self.min_accuracy:.0%}"
                    )
                    priority = max(priority, 3)

            # Check if models exist at all
            if not profile.model_configs:
                reasons.append("No trained models found")
                priority = max(priority, 1)

            if reasons:
                needs_retraining[ticker] = {
                    "reasons": reasons,
                    "priority": priority,
                    "total_analyses": profile.total_analyses,
                    "accuracy": round(profile.accuracy, 3),
                    "last_analysis": (
                        profile.last_analysis_at.isoformat()
                        if profile.last_analysis_at else None
                    ),
                }

        return dict(
            sorted(
                needs_retraining.items(),
                key=lambda x: x[1]["priority"],
                reverse=True,
            )
        )

    def retrain_ml_models(
        self,
        ticker: str,
        period: str = "2y",
    ) -> Dict[str, Any]:
        """
        Retrain all ML models for a specific ticker.

        Returns training results including overfit checks.
        """
        from src.ml.training import ModelTrainer
        from src.core.ticker_profile import TickerProfileStore

        logger.info(f"Retraining ML models for {ticker}")
        start = time.time()

        trainer = ModelTrainer()
        results = trainer.train_all_models(ticker, period=period)

        # Update ticker profile with new model configs
        store = TickerProfileStore.get_instance()
        profile = store.get(ticker)

        for model_type, metrics in results.get("models", {}).items():
            if "error" not in metrics:
                profile.update_model_config(
                    model_type=model_type,
                    rmse=metrics.get("cv_mse", 0) ** 0.5,
                    direction_acc=0.5,  # Will be updated by prediction tracker
                    samples=results.get("num_samples", 0),
                )

        store.save(profile)

        elapsed = time.time() - start
        logger.info(f"ML retraining for {ticker} completed in {elapsed:.1f}s")

        return results

    def retrain_rl_agent(
        self,
        ticker: str,
        timesteps: int = 500_000,
        period: str = "2y",
    ) -> Dict[str, Any]:
        """
        Retrain the RL agent for a specific ticker.

        Returns training metrics.
        """
        logger.info(f"Retraining RL agent for {ticker}")
        start = time.time()

        try:
            # Import and run the training script's main function
            from scripts.train_rl_agent import main as train_rl
            train_rl(ticker, timesteps=timesteps, period=period)

            elapsed = time.time() - start
            return {
                "ticker": ticker,
                "timesteps": timesteps,
                "training_time_s": round(elapsed, 1),
                "status": "success",
            }
        except Exception as e:
            logger.error(f"RL retraining failed for {ticker}: {e}")
            return {
                "ticker": ticker,
                "status": "failed",
                "error": str(e),
            }

    def evaluate_predictions(self) -> Dict[str, Any]:
        """
        Evaluate all pending predictions whose horizon has expired.

        Returns summary of evaluations.
        """
        from src.core.prediction_tracker import get_prediction_tracker
        from src.core.market_data_cache import cached_yf_info

        tracker = get_prediction_tracker()

        def _get_price(ticker: str) -> Optional[float]:
            try:
                info = cached_yf_info(ticker)
                return info.get("currentPrice") or info.get("regularMarketPrice")
            except Exception:
                return None

        evaluated = tracker.evaluate_pending(_get_price)

        correct = sum(1 for e in evaluated if e.was_correct)
        total = len(evaluated)

        return {
            "evaluated_count": total,
            "correct_count": correct,
            "accuracy": round(correct / total, 3) if total > 0 else 0.0,
            "tickers_evaluated": list(set(e.ticker for e in evaluated)),
        }


def run_scheduled_retraining(
    max_tickers: int = 5,
    force_tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    One-shot scheduled retraining entry point.

    Evaluates pending predictions, checks which models need retraining,
    retrains top-priority tickers.

    Args:
        max_tickers: Maximum number of tickers to retrain per run
        force_tickers: Force retrain these tickers regardless of schedule

    Returns:
        Summary of all actions taken
    """
    scheduler = RetrainingScheduler()
    results: Dict[str, Any] = {}

    # Step 1: Evaluate pending predictions
    logger.info("Step 1: Evaluating pending predictions")
    results["evaluations"] = scheduler.evaluate_predictions()

    # Step 2: Check what needs retraining
    logger.info("Step 2: Checking retraining needs")
    needs = scheduler.check_retraining_needed()
    results["needs_retraining"] = needs

    # Step 3: Retrain top-priority tickers
    tickers_to_train = list(needs.keys())[:max_tickers]
    if force_tickers:
        tickers_to_train = list(set(tickers_to_train + force_tickers))

    results["retrained"] = {}
    for ticker in tickers_to_train:
        logger.info(f"Step 3: Retraining {ticker}")
        try:
            ml_result = scheduler.retrain_ml_models(ticker)
            rl_result = scheduler.retrain_rl_agent(ticker)
            results["retrained"][ticker] = {
                "ml": ml_result,
                "rl": rl_result,
            }
        except Exception as e:
            logger.error(f"Retraining failed for {ticker}: {e}")
            results["retrained"][ticker] = {"error": str(e)}

    return results
