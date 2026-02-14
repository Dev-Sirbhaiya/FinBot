"""
Risk Governance Module — Centralized risk monitoring, limits, and alerts.

Aggregates risk metrics across tickers using standalone tools from
risk_agent.py, tracks risk limits and exposure, and generates alerts
when thresholds are breached.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Risk Limits ───────────────────────────────────────────────────

@dataclass
class RiskLimit:
    """A single risk limit / threshold."""
    metric: str           # e.g. "var_95", "max_drawdown", "volatility", "beta"
    threshold: float      # breach level
    direction: str        # "above" or "below"
    severity: str         # "warning", "critical"
    description: str = ""

    def is_breached(self, value: float) -> bool:
        if self.direction == "above":
            return value > self.threshold
        return value < self.threshold

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "threshold": self.threshold,
            "direction": self.direction,
            "severity": self.severity,
            "description": self.description,
        }


DEFAULT_RISK_LIMITS = [
    RiskLimit("var_95", 3.0, "above", "warning", "Daily VaR exceeds 3%"),
    RiskLimit("var_95", 5.0, "above", "critical", "Daily VaR exceeds 5%"),
    RiskLimit("max_drawdown", -15.0, "below", "warning", "Max drawdown exceeds 15%"),
    RiskLimit("max_drawdown", -25.0, "below", "critical", "Max drawdown exceeds 25%"),
    RiskLimit("volatility", 40.0, "above", "warning", "Annualized volatility exceeds 40%"),
    RiskLimit("volatility", 60.0, "above", "critical", "Annualized volatility exceeds 60%"),
    RiskLimit("beta", 2.0, "above", "warning", "Beta exceeds 2.0"),
    RiskLimit("beta", 3.0, "above", "critical", "Beta exceeds 3.0"),
    RiskLimit("current_drawdown", -10.0, "below", "warning", "Currently in >10% drawdown"),
    RiskLimit("current_drawdown", -20.0, "below", "critical", "Currently in >20% drawdown"),
]


# ── Alert ─────────────────────────────────────────────────────────

@dataclass
class RiskAlert:
    """Risk limit breach alert."""
    ticker: str
    metric: str
    value: float
    threshold: float
    severity: str
    message: str
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "metric": self.metric,
            "value": round(self.value, 3),
            "threshold": self.threshold,
            "severity": self.severity,
            "message": self.message,
            "timestamp": self.timestamp,
        }


# ── Ticker Risk Profile ──────────────────────────────────────────

@dataclass
class TickerRiskProfile:
    """Aggregated risk profile for a single ticker."""
    ticker: str
    # VaR
    var_95: float = 0.0
    var_99: float = 0.0
    cvar: float = 0.0
    # Volatility
    daily_volatility: float = 0.0
    annualized_volatility: float = 0.0
    volatility_regime: str = "NORMAL"
    volatility_trend: str = "STABLE"
    # Drawdowns
    current_drawdown: float = 0.0
    max_drawdown: float = 0.0
    from_52w_high: float = 0.0
    # Beta
    beta: float = 1.0
    correlation: float = 0.0
    alpha: float = 0.0
    # Overall
    risk_score: float = 50.0  # 0-100
    risk_rating: str = "MODERATE"
    # Alerts
    alerts: list[RiskAlert] = field(default_factory=list)
    # Metadata
    computed_at: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "var_95": round(self.var_95, 3),
            "var_99": round(self.var_99, 3),
            "cvar": round(self.cvar, 3),
            "daily_volatility": round(self.daily_volatility, 3),
            "annualized_volatility": round(self.annualized_volatility, 2),
            "volatility_regime": self.volatility_regime,
            "volatility_trend": self.volatility_trend,
            "current_drawdown": round(self.current_drawdown, 2),
            "max_drawdown": round(self.max_drawdown, 2),
            "from_52w_high": round(self.from_52w_high, 2),
            "beta": round(self.beta, 3),
            "correlation": round(self.correlation, 3),
            "alpha": round(self.alpha, 3),
            "risk_score": round(self.risk_score, 1),
            "risk_rating": self.risk_rating,
            "alerts": [a.to_dict() for a in self.alerts],
            "computed_at": self.computed_at,
            "errors": self.errors,
        }


# ── Risk Governance Engine ────────────────────────────────────────

class RiskGovernanceEngine:
    """
    Centralized risk governance engine.

    - Computes per-ticker risk profiles by calling standalone risk tools
    - Checks risk limits and generates alerts
    - Portfolio-level aggregation across all tracked tickers
    - Persists latest snapshot to disk
    """

    _instance: Optional["RiskGovernanceEngine"] = None
    _lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._data_dir = data_dir or Path("data/risk_governance")
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._limits = list(DEFAULT_RISK_LIMITS)
        self._profiles: dict[str, TickerRiskProfile] = {}
        self._alerts: list[RiskAlert] = []

    @classmethod
    def get_instance(cls) -> "RiskGovernanceEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = RiskGovernanceEngine()
            return cls._instance

    # ── Risk Profile Computation ─────────────────────────────────

    async def compute_risk_profile(self, ticker: str) -> TickerRiskProfile:
        """Compute a full risk profile for a ticker using standalone tools."""
        from src.agents.risk_agent import (
            calculate_var,
            calculate_volatility,
            calculate_drawdowns,
            calculate_beta_and_correlation,
        )

        ticker = ticker.upper()
        profile = TickerRiskProfile(
            ticker=ticker,
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

        # Run all risk computations concurrently
        var_task = calculate_var.ainvoke({"ticker": ticker, "confidence": 0.95, "lookback_days": 252})
        vol_task = calculate_volatility.ainvoke({"ticker": ticker})
        dd_task = calculate_drawdowns.ainvoke({"ticker": ticker})
        beta_task = calculate_beta_and_correlation.ainvoke({"ticker": ticker, "benchmark": "SPY"})

        results = await asyncio.gather(var_task, vol_task, dd_task, beta_task, return_exceptions=True)

        # Parse VaR
        var_data = results[0] if not isinstance(results[0], Exception) else {}
        if isinstance(var_data, dict) and "error" not in var_data:
            profile.var_95 = var_data.get("historical_var", 0)
            profile.cvar = var_data.get("expected_shortfall", 0) or 0
        elif isinstance(results[0], Exception):
            profile.errors.append(f"VaR: {results[0]}")

        # 99% VaR (second call)
        try:
            var99 = await calculate_var.ainvoke({"ticker": ticker, "confidence": 0.99, "lookback_days": 252})
            if isinstance(var99, dict) and "error" not in var99:
                profile.var_99 = var99.get("historical_var", 0)
        except Exception as e:
            profile.errors.append(f"VaR99: {e}")

        # Parse volatility
        vol_data = results[1] if not isinstance(results[1], Exception) else {}
        if isinstance(vol_data, dict) and "error" not in vol_data:
            profile.daily_volatility = vol_data.get("daily_volatility", 0)
            profile.annualized_volatility = vol_data.get("annualized_volatility", 0)
            profile.volatility_regime = vol_data.get("volatility_regime", "NORMAL")
            profile.volatility_trend = vol_data.get("volatility_trend", "STABLE")
        elif isinstance(results[1], Exception):
            profile.errors.append(f"Volatility: {results[1]}")

        # Parse drawdowns
        dd_data = results[2] if not isinstance(results[2], Exception) else {}
        if isinstance(dd_data, dict) and "error" not in dd_data:
            profile.current_drawdown = dd_data.get("current_drawdown_pct", 0)
            profile.max_drawdown = dd_data.get("max_drawdown_pct", 0)
            profile.from_52w_high = dd_data.get("from_52w_high_pct", 0)
        elif isinstance(results[2], Exception):
            profile.errors.append(f"Drawdown: {results[2]}")

        # Parse beta
        beta_data = results[3] if not isinstance(results[3], Exception) else {}
        if isinstance(beta_data, dict) and "error" not in beta_data:
            profile.beta = beta_data.get("beta", 1.0)
            profile.correlation = beta_data.get("correlation", 0)
            profile.alpha = beta_data.get("alpha_annualized", 0)
        elif isinstance(results[3], Exception):
            profile.errors.append(f"Beta: {results[3]}")

        # Compute risk score
        profile.risk_score = self._compute_risk_score(profile)
        profile.risk_rating = self._score_to_rating(profile.risk_score)

        # Check limits
        profile.alerts = self._check_limits(profile)
        self._alerts.extend(profile.alerts)

        # Cache
        self._profiles[ticker] = profile
        self._save_profile(profile)

        return profile

    async def compute_portfolio_risk(
        self, tickers: list[str]
    ) -> dict[str, Any]:
        """Compute risk profiles for multiple tickers and aggregate."""
        profiles = await asyncio.gather(
            *[self.compute_risk_profile(t) for t in tickers],
            return_exceptions=True,
        )

        valid_profiles: list[TickerRiskProfile] = []
        profile_dicts = []
        for p in profiles:
            if isinstance(p, TickerRiskProfile):
                valid_profiles.append(p)
                profile_dicts.append(p.to_dict())

        # Aggregate
        if valid_profiles:
            avg_var = np.mean([p.var_95 for p in valid_profiles])
            max_var = max(p.var_95 for p in valid_profiles)
            avg_vol = np.mean([p.annualized_volatility for p in valid_profiles])
            avg_beta = np.mean([p.beta for p in valid_profiles])
            avg_score = np.mean([p.risk_score for p in valid_profiles])
            worst_dd = min(p.max_drawdown for p in valid_profiles)
            total_alerts = sum(len(p.alerts) for p in valid_profiles)
        else:
            avg_var = max_var = avg_vol = avg_beta = avg_score = worst_dd = 0
            total_alerts = 0

        return {
            "tickers": [t.upper() for t in tickers],
            "profiles": profile_dicts,
            "portfolio_summary": {
                "avg_var_95": round(float(avg_var), 3),
                "max_var_95": round(float(max_var), 3),
                "avg_volatility": round(float(avg_vol), 2),
                "avg_beta": round(float(avg_beta), 3),
                "worst_max_drawdown": round(float(worst_dd), 2),
                "avg_risk_score": round(float(avg_score), 1),
                "portfolio_risk_rating": self._score_to_rating(float(avg_score)),
                "total_alerts": total_alerts,
            },
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }

    # ── Limits ────────────────────────────────────────────────────

    def get_limits(self) -> list[dict]:
        return [l.to_dict() for l in self._limits]

    def set_limit(
        self,
        metric: str,
        threshold: float,
        direction: str = "above",
        severity: str = "warning",
        description: str = "",
    ) -> dict:
        """Add or update a risk limit."""
        # Remove existing same-metric-severity limit
        self._limits = [
            l for l in self._limits
            if not (l.metric == metric and l.severity == severity)
        ]
        new_limit = RiskLimit(metric, threshold, direction, severity, description)
        self._limits.append(new_limit)
        return new_limit.to_dict()

    def _check_limits(self, profile: TickerRiskProfile) -> list[RiskAlert]:
        """Check all limits against a risk profile."""
        alerts = []
        metric_values = {
            "var_95": profile.var_95,
            "var_99": profile.var_99,
            "max_drawdown": profile.max_drawdown,
            "current_drawdown": profile.current_drawdown,
            "volatility": profile.annualized_volatility,
            "beta": profile.beta,
        }

        for limit in self._limits:
            value = metric_values.get(limit.metric)
            if value is not None and limit.is_breached(value):
                alerts.append(RiskAlert(
                    ticker=profile.ticker,
                    metric=limit.metric,
                    value=value,
                    threshold=limit.threshold,
                    severity=limit.severity,
                    message=limit.description or f"{limit.metric} breached {limit.direction} {limit.threshold}",
                ))
        return alerts

    # ── Alerts ────────────────────────────────────────────────────

    def get_alerts(
        self,
        ticker: Optional[str] = None,
        severity: Optional[str] = None,
    ) -> list[dict]:
        alerts = self._alerts
        if ticker:
            alerts = [a for a in alerts if a.ticker == ticker.upper()]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        return [a.to_dict() for a in alerts]

    def clear_alerts(self, ticker: Optional[str] = None):
        if ticker:
            self._alerts = [a for a in self._alerts if a.ticker != ticker.upper()]
        else:
            self._alerts = []

    # ── Cached Profiles ───────────────────────────────────────────

    def get_cached_profile(self, ticker: str) -> Optional[dict]:
        p = self._profiles.get(ticker.upper())
        if p:
            return p.to_dict()
        # Try loading from disk
        path = self._data_dir / f"{ticker.upper()}_profile.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        return None

    # ── Scoring ───────────────────────────────────────────────────

    def _compute_risk_score(self, profile: TickerRiskProfile) -> float:
        """Compute a 0-100 risk score from profile metrics."""
        score = 0.0
        # VaR component (0-25 pts)
        score += min(25, profile.var_95 * 5)
        # Volatility component (0-25 pts)
        score += min(25, profile.annualized_volatility * 0.5)
        # Drawdown component (0-25 pts)
        score += min(25, abs(profile.max_drawdown) * 0.8)
        # Beta component (0-15 pts)
        score += min(15, max(0, (profile.beta - 1.0)) * 10)
        # Regime penalty (0-10 pts)
        regime_penalty = {
            "LOW": 0, "NORMAL": 2, "HIGH": 6, "EXTREME": 10,
        }
        score += regime_penalty.get(profile.volatility_regime, 2)
        return min(100, score)

    def _score_to_rating(self, score: float) -> str:
        if score >= 75:
            return "EXTREME"
        elif score >= 50:
            return "HIGH"
        elif score >= 25:
            return "MODERATE"
        return "LOW"

    def _save_profile(self, profile: TickerRiskProfile):
        path = self._data_dir / f"{profile.ticker}_profile.json"
        try:
            path.write_text(json.dumps(profile.to_dict(), indent=2))
        except Exception as e:
            logger.error(f"Failed to save risk profile: {e}")
