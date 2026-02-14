"""
Ticker Profile - Per-ticker specialization state.

Maintains a persistent profile for each ticker that tracks:
- Historical analysis results and accuracies
- Sector/industry classification for feature routing
- Best-performing model configurations per ticker
- Custom thresholds learned from past predictions
- Agent weight overrides tuned for the specific ticker
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TickerModelConfig(BaseModel):
    """Best-performing model configuration for a ticker."""

    model_type: str  # lstm, transformer, xgboost, random_forest, prophet
    best_lookback_days: int = 252
    best_horizon_days: int = 5
    validation_rmse: float = 0.0
    validation_direction_acc: float = 0.5
    last_trained: Optional[datetime] = None
    training_samples: int = 0


class TickerProfile(BaseModel):
    """
    Persistent profile for a single ticker.

    Accumulates intelligence about the ticker over time so the system
    becomes increasingly specialised without overfitting.
    """

    ticker: str
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap_category: Optional[str] = None  # mega, large, mid, small, micro

    # ── Agent weight overrides (learned from accuracy tracking) ────
    agent_weight_overrides: Dict[str, float] = Field(default_factory=dict)

    # ── Model performance per model type ──────────────────────────
    model_configs: Dict[str, TickerModelConfig] = Field(default_factory=dict)

    # ── Learned thresholds ────────────────────────────────────────
    typical_daily_volatility: float = 0.0
    typical_volume: float = 0.0
    mean_analyst_target_gap: float = 0.0  # avg % diff between price & target

    # ── Analysis history (compact) ────────────────────────────────
    total_analyses: int = 0
    correct_predictions: int = 0
    last_analysis_at: Optional[datetime] = None
    last_recommendation: Optional[str] = None

    # ── Creation / update timestamps ──────────────────────────────
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # ── Convenience properties ────────────────────────────────────
    @property
    def accuracy(self) -> float:
        if self.total_analyses == 0:
            return 0.0
        return self.correct_predictions / self.total_analyses

    def record_analysis(
        self,
        recommendation: str,
        model_metrics: Optional[Dict[str, float]] = None,
    ):
        """Record a new analysis run for this ticker."""
        self.total_analyses += 1
        self.last_analysis_at = datetime.now(timezone.utc)
        self.last_recommendation = recommendation
        self.updated_at = datetime.now(timezone.utc)

    def record_outcome(self, was_correct: bool):
        """Record whether the last prediction was correct."""
        if was_correct:
            self.correct_predictions += 1
        self.updated_at = datetime.now(timezone.utc)

    def update_model_config(
        self,
        model_type: str,
        rmse: float,
        direction_acc: float,
        lookback: int = 252,
        horizon: int = 5,
        samples: int = 0,
    ):
        """Update the best-known configuration for a model type."""
        self.model_configs[model_type] = TickerModelConfig(
            model_type=model_type,
            best_lookback_days=lookback,
            best_horizon_days=horizon,
            validation_rmse=rmse,
            validation_direction_acc=direction_acc,
            last_trained=datetime.now(timezone.utc),
            training_samples=samples,
        )
        self.updated_at = datetime.now(timezone.utc)

    def update_market_stats(
        self,
        volatility: float,
        volume: float,
        sector: Optional[str] = None,
        industry: Optional[str] = None,
        market_cap_category: Optional[str] = None,
    ):
        """Update market statistics for this ticker."""
        self.typical_daily_volatility = volatility
        self.typical_volume = volume
        if sector:
            self.sector = sector
        if industry:
            self.industry = industry
        if market_cap_category:
            self.market_cap_category = market_cap_category
        self.updated_at = datetime.now(timezone.utc)


class TickerProfileStore:
    """
    Thread-safe store for ticker profiles.

    Profiles are persisted to disk as JSON and loaded lazily on first access.
    """

    _instance: Optional["TickerProfileStore"] = None
    _instance_lock = threading.Lock()

    def __init__(self, profile_dir: Optional[Path] = None):
        self._dir = profile_dir or Path("data/ticker_profiles")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, TickerProfile] = {}
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls, profile_dir: Optional[Path] = None) -> "TickerProfileStore":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = TickerProfileStore(profile_dir)
            return cls._instance

    @classmethod
    def reset(cls):
        with cls._instance_lock:
            cls._instance = None

    # ── Public API ────────────────────────────────────────────────

    def get(self, ticker: str) -> TickerProfile:
        """Get or create a profile for a ticker."""
        ticker = ticker.upper()
        # H22: Hold lock across the entire get-or-load cycle to
        # prevent two threads from loading and overwriting each other.
        with self._lock:
            if ticker in self._cache:
                return self._cache[ticker]

            # Try loading from disk (under the same lock)
            profile = self._load(ticker)
            if profile is None:
                profile = TickerProfile(ticker=ticker)

            self._cache[ticker] = profile
            return profile

    def save(self, profile: TickerProfile):
        """Persist a profile to disk."""
        ticker = profile.ticker.upper()
        with self._lock:
            self._cache[ticker] = profile
        self._persist(profile)

    def list_tickers(self) -> list[str]:
        """List all tickers with profiles on disk."""
        return [
            p.stem.upper()
            for p in self._dir.glob("*.json")
        ]

    # ── Internals ─────────────────────────────────────────────────

    def _path(self, ticker: str) -> Path:
        return self._dir / f"{ticker.upper()}.json"

    def _load(self, ticker: str) -> Optional[TickerProfile]:
        path = self._path(ticker)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return TickerProfile(**data)
        except Exception as e:
            logger.warning(f"Failed to load ticker profile for {ticker}: {e}")
            return None

    def _persist(self, profile: TickerProfile):
        path = self._path(profile.ticker)
        try:
            path.write_text(profile.model_dump_json(indent=2))
        except Exception as e:
            logger.error(f"Failed to save ticker profile for {profile.ticker}: {e}")


# ── Convenience ───────────────────────────────────────────────────
def get_ticker_profile(ticker: str) -> TickerProfile:
    """Get the profile for a ticker (creates if new)."""
    return TickerProfileStore.get_instance().get(ticker)


def save_ticker_profile(profile: TickerProfile):
    """Persist a ticker profile."""
    TickerProfileStore.get_instance().save(profile)
