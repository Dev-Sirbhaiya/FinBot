"""
Prediction Tracker - Track predictions vs actual outcomes for continual learning.

Records every prediction the system makes and, once the prediction horizon
expires, scores it against reality.  This drives:
- Agent weight adjustments (via AgentWeightManager)
- Ticker profile accuracy stats
- Model retraining triggers
- Confidence calibration
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PredictionRecord(BaseModel):
    """A single recorded prediction with its outcome."""

    prediction_id: str
    ticker: str
    task_id: Optional[str] = None

    # What was predicted
    recommendation: str  # BUY, HOLD, SELL
    confidence: float
    predicted_direction: Optional[str] = None  # UP, DOWN, FLAT
    predicted_return_pct: Optional[float] = None
    horizon_days: int = 5

    # Who contributed
    agent_votes: Dict[str, str] = Field(default_factory=dict)  # agent → vote
    ml_prediction: Optional[str] = None  # UP/DOWN/FLAT
    rl_validation_passed: Optional[bool] = None
    debate_recommendation: Optional[str] = None  # BUY/HOLD/SELL (debate-only rec)
    blending_weights: Dict[str, float] = Field(default_factory=dict)  # weights used

    # Price at prediction time
    price_at_prediction: Optional[float] = None
    predicted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Outcome (filled in later)
    price_at_evaluation: Optional[float] = None
    actual_return_pct: Optional[float] = None
    actual_direction: Optional[str] = None
    was_correct: Optional[bool] = None
    evaluated_at: Optional[datetime] = None

    # Scoring details
    direction_correct: Optional[bool] = None
    confidence_error: Optional[float] = None  # |confidence - accuracy|

    def evaluate(
        self,
        actual_price: float,
    ):
        """Score this prediction against the actual outcome."""
        if self.price_at_prediction is None or self.price_at_prediction == 0:
            logger.warning(f"Cannot evaluate {self.prediction_id}: no reference price")
            return

        self.price_at_evaluation = actual_price
        self.actual_return_pct = (
            (actual_price - self.price_at_prediction) / self.price_at_prediction
        ) * 100

        # Direction
        if self.actual_return_pct > 0.5:
            self.actual_direction = "UP"
        elif self.actual_return_pct < -0.5:
            self.actual_direction = "DOWN"
        else:
            self.actual_direction = "FLAT"

        # Correctness: BUY correct if UP, SELL correct if DOWN, HOLD if FLAT
        rec_map = {"BUY": "UP", "SELL": "DOWN", "HOLD": "FLAT"}
        expected_dir = rec_map.get(self.recommendation, "FLAT")
        self.direction_correct = self.actual_direction == expected_dir

        # Also mark a BUY as correct if price went up at all (and vice versa)
        if self.recommendation == "BUY":
            self.was_correct = self.actual_return_pct > 0
        elif self.recommendation == "SELL":
            self.was_correct = self.actual_return_pct < 0
        else:
            self.was_correct = abs(self.actual_return_pct) < 2.0

        # Confidence calibration error: |confidence - actual_accuracy|
        # A well-calibrated model has this close to 0
        actual_acc = 1.0 if self.was_correct else 0.0
        self.confidence_error = round(abs(self.confidence - actual_acc), 4)

        self.evaluated_at = datetime.now(timezone.utc)


class PredictionTracker:
    """
    Persistent tracker for predictions and their outcomes.

    Stores predictions as JSONL files, one per day.
    Provides methods to evaluate pending predictions and compute accuracy stats.
    """

    _instance: Optional["PredictionTracker"] = None
    _instance_lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._dir = data_dir or Path("data/predictions")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._pending: List[PredictionRecord] = []
        self._lock = threading.Lock()
        self._load_pending()

    @classmethod
    def get_instance(cls, data_dir: Optional[Path] = None) -> "PredictionTracker":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = PredictionTracker(data_dir)
            return cls._instance

    @classmethod
    def reset(cls):
        with cls._instance_lock:
            cls._instance = None

    # ── Record a new prediction ───────────────────────────────────

    def record(self, prediction: PredictionRecord):
        """Record a new prediction for later evaluation."""
        # Normalize ticker to uppercase for consistent lookups
        prediction.ticker = prediction.ticker.upper()
        with self._lock:
            self._pending.append(prediction)
        self._append_to_file(prediction, "pending")
        logger.info(
            f"Recorded prediction {prediction.prediction_id}: "
            f"{prediction.ticker} {prediction.recommendation} "
            f"({prediction.confidence:.0%})"
        )

    # ── Evaluate pending predictions ──────────────────────────────

    def evaluate_pending(
        self,
        price_fetcher,
    ) -> List[PredictionRecord]:
        """
        Evaluate all pending predictions whose horizon has elapsed.

        Args:
            price_fetcher: Callable(ticker) → current price (float)

        Returns:
            List of newly evaluated predictions
        """
        now = datetime.now(timezone.utc)
        evaluated = []

        # Phase 1: Identify expired predictions (under lock, fast)
        with self._lock:
            expired = []
            still_pending = []
            for pred in self._pending:
                elapsed = (now - pred.predicted_at).days
                if elapsed >= pred.horizon_days:
                    expired.append(pred)
                else:
                    still_pending.append(pred)

        # Phase 2: Fetch prices OUTSIDE lock (network I/O, can be slow)
        prices: Dict[str, Optional[float]] = {}
        for pred in expired:
            if pred.ticker not in prices:
                try:
                    prices[pred.ticker] = price_fetcher(pred.ticker)
                except Exception as e:
                    logger.warning(f"Price fetch failed for {pred.ticker}: {e}")
                    prices[pred.ticker] = None

        # Phase 3: Evaluate with fetched prices (under lock, fast)
        with self._lock:
            # Preserve any predictions added via record() between Phase 1 and Phase 3
            new_since_phase1 = [
                p for p in self._pending
                if p not in expired and p not in still_pending
            ]

            for pred in expired:
                current_price = prices.get(pred.ticker)
                if current_price and current_price > 0:
                    pred.evaluate(current_price)
                    evaluated.append(pred)
                    self._append_to_file(pred, "evaluated")
                else:
                    still_pending.append(pred)

            self._pending = still_pending + new_since_phase1

            # Persist under lock so _save_pending reads consistent state
            self._save_pending()

        # Update agent weights based on outcomes
        self._update_agent_weights(evaluated)

        # Update RL weight learner (signal-level accuracy)
        self._update_weight_learner(evaluated)

        # Update ticker profiles
        self._update_ticker_profiles(evaluated)

        # Auto-fit confidence calibrator with accumulated data
        self._auto_fit_calibrator(evaluated)

        return evaluated

    # ── Accuracy stats ────────────────────────────────────────────

    def get_accuracy_stats(
        self,
        ticker: Optional[str] = None,
        last_n: int = 50,
    ) -> Dict[str, Any]:
        """Get accuracy statistics from evaluated predictions."""
        records = self._load_evaluated(ticker=ticker, last_n=last_n)

        if not records:
            return {"total": 0, "accuracy": 0.0, "message": "No evaluated predictions"}

        correct = sum(1 for r in records if r.was_correct)
        total = len(records)

        by_rec = {}
        for rec_type in ("BUY", "SELL", "HOLD"):
            subset = [r for r in records if r.recommendation == rec_type]
            if subset:
                sub_correct = sum(1 for r in subset if r.was_correct)
                by_rec[rec_type] = {
                    "total": len(subset),
                    "correct": sub_correct,
                    "accuracy": round(sub_correct / len(subset), 3),
                }

        return {
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 3),
            "by_recommendation": by_rec,
            "avg_confidence": round(
                sum(r.confidence for r in records) / total, 3
            ),
            "avg_return_pct": round(
                sum(r.actual_return_pct or 0 for r in records) / total, 3
            ),
        }

    # ── Internal helpers ──────────────────────────────────────────

    def _append_to_file(self, record: PredictionRecord, category: str):
        date_str = record.predicted_at.strftime("%Y-%m-%d")
        path = self._dir / f"{category}_{date_str}.jsonl"
        try:
            with open(path, "a") as f:
                f.write(record.model_dump_json() + "\n")
        except Exception as e:
            logger.error(f"Failed to write prediction record: {e}")

    def _load_pending(self):
        """Load all pending prediction files."""
        pending = []
        for path in sorted(self._dir.glob("pending_*.jsonl")):
            try:
                for line in path.read_text().splitlines():
                    if line.strip():
                        pending.append(PredictionRecord(**json.loads(line)))
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")
        self._pending = pending

    def _save_pending(self):
        """Rewrite pending files from in-memory state (atomic)."""
        # Group by date
        by_date: Dict[str, List[PredictionRecord]] = {}
        for pred in self._pending:
            date_str = pred.predicted_at.strftime("%Y-%m-%d")
            by_date.setdefault(date_str, []).append(pred)

        # Remove old pending files
        for path in self._dir.glob("pending_*.jsonl"):
            try:
                path.unlink()
            except Exception:
                pass

        # Write current pending atomically per date file
        for date_str, preds in by_date.items():
            target = self._dir / f"pending_{date_str}.jsonl"
            try:
                fd, tmp_path = tempfile.mkstemp(
                    dir=str(self._dir), suffix=".tmp"
                )
                with os.fdopen(fd, "w") as f:
                    for pred in preds:
                        f.write(pred.model_dump_json() + "\n")
                os.replace(tmp_path, str(target))
            except Exception as e:
                logger.error(f"Failed to save pending predictions: {e}")
                # Clean up temp file if it exists
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def _load_evaluated(
        self,
        ticker: Optional[str] = None,
        last_n: int = 50,
    ) -> List[PredictionRecord]:
        """Load evaluated predictions from disk."""
        records = []
        for path in sorted(self._dir.glob("evaluated_*.jsonl"), reverse=True):
            try:
                for line in path.read_text().splitlines():
                    if line.strip():
                        rec = PredictionRecord(**json.loads(line))
                        if ticker and rec.ticker != ticker.upper():
                            continue
                        records.append(rec)
                        if len(records) >= last_n:
                            return records
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")
        return records

    def _auto_fit_calibrator(self, evaluated: List[PredictionRecord]):
        """Auto-fit the confidence calibrator after batch evaluation."""
        if len(evaluated) < 10:
            return  # Need minimum samples for meaningful calibration
        try:
            from src.ml.calibration import fit_calibrator_from_predictions
            fit_calibrator_from_predictions(evaluated)
            logger.info(
                f"Auto-fitted confidence calibrator with {len(evaluated)} predictions"
            )
        except Exception as e:
            logger.warning(f"Failed to auto-fit calibrator: {e}")

    def _update_agent_weights(self, evaluated: List[PredictionRecord]):
        """Update agent weights based on prediction outcomes."""
        if not evaluated:
            return

        try:
            from src.core.agent_weights import AgentWeightManager
            manager = AgentWeightManager.get_instance()

            for pred in evaluated:
                if pred.was_correct is None:
                    continue
                for agent_name, vote in pred.agent_votes.items():
                    # Agent was correct if its vote matches the actual direction
                    rec_map = {"BUY": "UP", "SELL": "DOWN", "HOLD": "FLAT"}
                    agent_expected = rec_map.get(vote, "FLAT")
                    agent_correct = agent_expected == pred.actual_direction
                    manager.record_prediction_outcome(
                        agent_name, agent_correct, ticker=pred.ticker,
                        return_pct=pred.actual_return_pct or 0.0,
                    )
        except Exception as e:
            logger.warning(f"Failed to update agent weights: {e}")

    def _update_weight_learner(self, evaluated: List[PredictionRecord]):
        """Feed prediction outcomes to the RL weight learner for signal blending."""
        if not evaluated:
            return

        try:
            from src.rl.weight_learner import get_weight_learner
            learner = get_weight_learner()

            for pred in evaluated:
                if pred.actual_direction is None:
                    continue

                # Determine what each signal predicted:
                # Debate direction from debate_recommendation or fallback to blended
                rec_to_dir = {"BUY": "UP", "SELL": "DOWN", "HOLD": "FLAT"}
                debate_rec = pred.debate_recommendation or pred.recommendation
                debate_dir = rec_to_dir.get(debate_rec, "FLAT")

                # ML direction from ml_prediction field
                ml_dir = pred.ml_prediction or "FLAT"

                # RL direction: if RL validation passed, it agrees with debate
                if pred.rl_validation_passed is True:
                    rl_dir = debate_dir
                elif pred.rl_validation_passed is False:
                    # RL disagreed — invert the debate direction
                    invert = {"UP": "DOWN", "DOWN": "UP", "FLAT": "FLAT"}
                    rl_dir = invert.get(debate_dir, "FLAT")
                else:
                    rl_dir = "FLAT"  # RL was not available

                learner.record_outcome(
                    ticker=pred.ticker,
                    debate_direction=debate_dir,
                    ml_direction=ml_dir,
                    rl_direction=rl_dir,
                    actual_direction=pred.actual_direction,
                    debate_confidence=pred.confidence,
                    ml_confidence=0.5,
                    rl_confidence=0.5 if pred.rl_validation_passed is not None else 0.0,
                )
        except Exception as e:
            logger.warning(f"Failed to update weight learner: {e}")

    def _update_ticker_profiles(self, evaluated: List[PredictionRecord]):
        """Update ticker profiles with prediction outcomes."""
        if not evaluated:
            return

        try:
            from src.core.ticker_profile import TickerProfileStore
            store = TickerProfileStore.get_instance()

            for pred in evaluated:
                if pred.was_correct is None:
                    continue
                profile = store.get(pred.ticker)
                profile.record_outcome(pred.was_correct)
                store.save(profile)
        except Exception as e:
            logger.warning(f"Failed to update ticker profiles: {e}")


# ── Convenience ───────────────────────────────────────────────────

def get_prediction_tracker() -> PredictionTracker:
    """Get the global prediction tracker."""
    return PredictionTracker.get_instance()
