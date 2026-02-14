"""
RL Weight Learner — Learns optimal blending weights using prediction outcomes.

The standard orchestrator uses fixed weights (Debate 50%, ML 30%, RL 20%).
This module learns from historical prediction outcomes to find the optimal
weights PER TICKER, improving accuracy over time.

Architecture:
- Tracks every prediction and its outcome (correct/incorrect)
- Uses an exponentially-weighted moving average (EWMA) of accuracy per signal
- Adjusts blending weights proportionally to each signal's recent accuracy
- Falls back to default weights when insufficient data exists

The learned weights are persisted to disk and loaded at startup so the system
improves across restarts.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default blending weights (fallback when no learned data exists)
DEFAULT_WEIGHTS = {
    "debate": 0.50,
    "ml": 0.30,
    "rl": 0.20,
}

# Minimum weight floor — no signal drops below this
MIN_WEIGHT = 0.10
# Maximum weight ceiling — no single signal dominates completely
MAX_WEIGHT = 0.70
# Minimum observations before adjusting weights from defaults
MIN_OBSERVATIONS = 5
# EWMA decay factor (0.9 = recent predictions matter more)
EWMA_ALPHA = 0.1  # higher = more weight on recent


@dataclass
class SignalOutcome:
    """Record of a single signal's prediction vs actual outcome."""
    timestamp: str
    ticker: str
    signal_name: str  # "debate", "ml", "rl"
    predicted_direction: str  # "UP", "DOWN", "FLAT"
    actual_direction: str  # "UP", "DOWN", "FLAT"
    was_correct: bool
    confidence: float


@dataclass
class TickerWeightState:
    """Learned weight state for a specific ticker."""
    ticker: str
    weights: dict[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())
    signal_accuracy: dict[str, float] = field(
        default_factory=lambda: {"debate": 0.5, "ml": 0.5, "rl": 0.5}
    )
    total_observations: int = 0
    last_updated: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "weights": self.weights,
            "signal_accuracy": self.signal_accuracy,
            "total_observations": self.total_observations,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TickerWeightState":
        return cls(
            ticker=data["ticker"],
            weights=data.get("weights", DEFAULT_WEIGHTS.copy()),
            signal_accuracy=data.get("signal_accuracy", {"debate": 0.5, "ml": 0.5, "rl": 0.5}),
            total_observations=data.get("total_observations", 0),
            last_updated=data.get("last_updated"),
        )


class RLWeightLearner:
    """
    Learns optimal blending weights from prediction outcomes.

    Flow:
    1. After each prediction, record_outcome() is called with what each signal predicted
    2. After the prediction horizon expires and actual direction is known,
       evaluate_outcome() updates the EWMA accuracy for each signal
    3. Weights are recalculated proportionally to accuracy
    4. The orchestrator uses get_weights(ticker) to get learned weights
    """

    _instance: Optional["RLWeightLearner"] = None
    _lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._data_dir = data_dir or Path("data/rl_weights")
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._states: dict[str, TickerWeightState] = {}
        self._file_lock = threading.Lock()
        self._load_all()

    @classmethod
    def get_instance(cls, data_dir: Optional[Path] = None) -> "RLWeightLearner":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(data_dir)
            return cls._instance

    @classmethod
    def reset(cls):
        with cls._lock:
            cls._instance = None

    def _load_all(self):
        """Load all persisted weight states from disk."""
        for f in self._data_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                state = TickerWeightState.from_dict(data)
                self._states[state.ticker.upper()] = state
            except Exception as e:
                logger.warning(f"Failed to load weight state {f}: {e}")

    def _save_state(self, ticker: str):
        """Persist weight state for a ticker."""
        ticker = ticker.upper()
        state = self._states.get(ticker)
        if not state:
            return
        with self._file_lock:
            path = self._data_dir / f"{ticker}.json"
            path.write_text(json.dumps(state.to_dict(), indent=2))

    def get_weights(self, ticker: str) -> dict[str, float]:
        """
        Get the current learned weights for a ticker.
        Returns default weights if insufficient data.
        """
        ticker = ticker.upper()
        state = self._states.get(ticker)
        if state is None or state.total_observations < MIN_OBSERVATIONS:
            return DEFAULT_WEIGHTS.copy()
        return state.weights.copy()

    def get_state(self, ticker: str) -> Optional[TickerWeightState]:
        """Get full state for a ticker (for API/debugging)."""
        return self._states.get(ticker.upper())

    def record_outcome(
        self,
        ticker: str,
        debate_direction: str,
        ml_direction: str,
        rl_direction: str,
        actual_direction: str,
        debate_confidence: float = 0.5,
        ml_confidence: float = 0.5,
        rl_confidence: float = 0.5,
    ):
        """
        Record a prediction outcome and update weights.

        Called after a prediction's horizon expires and the actual
        price direction is known.
        """
        ticker = ticker.upper()
        state = self._states.get(ticker)
        if state is None:
            state = TickerWeightState(ticker=ticker)
            self._states[ticker] = state

        # Check correctness of each signal
        signals = {
            "debate": (debate_direction, debate_confidence),
            "ml": (ml_direction, ml_confidence),
            "rl": (rl_direction, rl_confidence),
        }

        for signal_name, (predicted, confidence) in signals.items():
            was_correct = (predicted == actual_direction)

            # Update EWMA accuracy
            old_acc = state.signal_accuracy.get(signal_name, 0.5)
            new_acc = old_acc * (1 - EWMA_ALPHA) + (1.0 if was_correct else 0.0) * EWMA_ALPHA
            state.signal_accuracy[signal_name] = round(new_acc, 4)

        state.total_observations += 1
        state.last_updated = datetime.now(timezone.utc).isoformat()

        # Recalculate weights proportional to accuracy
        self._recalculate_weights(state)

        # Persist
        self._save_state(ticker)

        logger.debug(
            f"Weight learner updated for {ticker}: "
            f"weights={state.weights}, acc={state.signal_accuracy}, "
            f"n={state.total_observations}"
        )

    def _recalculate_weights(self, state: TickerWeightState):
        """Recalculate weights proportional to signal accuracy."""
        if state.total_observations < MIN_OBSERVATIONS:
            state.weights = DEFAULT_WEIGHTS.copy()
            return

        # Raw weights proportional to accuracy
        raw = {k: max(v, 0.01) for k, v in state.signal_accuracy.items()}
        total = sum(raw.values())
        normalized = {k: v / total for k, v in raw.items()}

        # Clamp to [MIN_WEIGHT, MAX_WEIGHT]
        clamped = {}
        for k, v in normalized.items():
            clamped[k] = max(MIN_WEIGHT, min(MAX_WEIGHT, v))

        # Renormalize after clamping so they sum to 1.0
        clamp_total = sum(clamped.values())
        state.weights = {k: round(v / clamp_total, 3) for k, v in clamped.items()}

    def get_all_states(self) -> list[dict]:
        """Get all ticker weight states (for admin API)."""
        return [s.to_dict() for s in self._states.values()]


def get_weight_learner(data_dir: Optional[Path] = None) -> RLWeightLearner:
    """Get the global weight learner instance."""
    return RLWeightLearner.get_instance(data_dir)
