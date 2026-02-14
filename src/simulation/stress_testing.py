"""
Stress Testing Module — Scenario-based stress tests for portfolio resilience.

Runs historical and hypothetical scenarios against a ticker to measure
how the portfolio/recommendation would behave under adverse conditions.

Built-in scenarios:
  1. Market Crash (2008-like: -38% over 3 months)
  2. Flash Crash (sudden -10% single-day)
  3. Sector Rotation (gradual -15% over 6 weeks)
  4. Interest Rate Shock (vol spike + -8% drawdown)
  5. Black Swan (fat-tail: -20% in 3 days)
  6. Slow Bleed (-25% over 6 months, low vol)
  7. V-Shape Recovery (crash then recovery)
  8. Custom (user-defined shock parameters)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Scenario Definitions ─────────────────────────────────────────

@dataclass
class StressScenario:
    """Definition of a stress test scenario."""
    name: str
    description: str
    shock_pct: float           # total price shock (e.g. -0.38 = -38%)
    duration_days: int         # over how many days the shock unfolds
    volatility_multiplier: float  # how much vol increases (1.0 = no change)
    recovery_pct: float        # recovery after shock (0.0 = none, 0.5 = 50% recovery)
    recovery_days: int         # days for recovery phase
    shock_profile: str         # "linear", "exponential", "sudden", "vshape"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "shock_pct": self.shock_pct,
            "duration_days": self.duration_days,
            "volatility_multiplier": self.volatility_multiplier,
            "recovery_pct": self.recovery_pct,
            "recovery_days": self.recovery_days,
            "shock_profile": self.shock_profile,
        }


BUILT_IN_SCENARIOS: dict[str, StressScenario] = {
    "market_crash": StressScenario(
        name="Market Crash (2008-style)",
        description="Severe bear market: -38% over 3 months with 3x volatility",
        shock_pct=-0.38, duration_days=63, volatility_multiplier=3.0,
        recovery_pct=0.15, recovery_days=30, shock_profile="exponential",
    ),
    "flash_crash": StressScenario(
        name="Flash Crash",
        description="Sudden single-day crash of -10% with extreme vol spike",
        shock_pct=-0.10, duration_days=1, volatility_multiplier=5.0,
        recovery_pct=0.60, recovery_days=5, shock_profile="sudden",
    ),
    "sector_rotation": StressScenario(
        name="Sector Rotation",
        description="Gradual sector selloff: -15% over 6 weeks",
        shock_pct=-0.15, duration_days=30, volatility_multiplier=1.5,
        recovery_pct=0.0, recovery_days=0, shock_profile="linear",
    ),
    "rate_shock": StressScenario(
        name="Interest Rate Shock",
        description="Sudden rate hike impact: -8% drawdown with elevated volatility",
        shock_pct=-0.08, duration_days=10, volatility_multiplier=2.0,
        recovery_pct=0.30, recovery_days=20, shock_profile="exponential",
    ),
    "black_swan": StressScenario(
        name="Black Swan Event",
        description="Extreme tail event: -20% in 3 days",
        shock_pct=-0.20, duration_days=3, volatility_multiplier=6.0,
        recovery_pct=0.25, recovery_days=15, shock_profile="sudden",
    ),
    "slow_bleed": StressScenario(
        name="Slow Bleed",
        description="Prolonged decline: -25% over 6 months with normal volatility",
        shock_pct=-0.25, duration_days=126, volatility_multiplier=1.2,
        recovery_pct=0.0, recovery_days=0, shock_profile="linear",
    ),
    "v_recovery": StressScenario(
        name="V-Shape Recovery",
        description="Sharp -15% crash followed by full recovery in 2 weeks",
        shock_pct=-0.15, duration_days=5, volatility_multiplier=4.0,
        recovery_pct=1.0, recovery_days=14, shock_profile="vshape",
    ),
}


# ── Stress Test Result ────────────────────────────────────────────

@dataclass
class StressTestResult:
    """Result of running a stress test on a ticker."""
    ticker: str
    scenario_name: str
    scenario: dict
    # Portfolio impact
    pre_stress_price: float = 0.0
    post_stress_price: float = 0.0
    max_drawdown_pct: float = 0.0
    final_return_pct: float = 0.0
    # Risk metrics under stress
    stressed_var_95: float = 0.0
    stressed_volatility: float = 0.0
    stressed_sharpe: float = 0.0
    # Recovery
    days_to_recover: int = 0
    recovery_pct: float = 0.0
    # Position impact
    recommendation_before: str = "HOLD"
    recommendation_after: str = "HOLD"
    confidence_before: float = 0.5
    confidence_after: float = 0.5
    # Risk assessment
    risk_rating: str = "MODERATE"  # LOW, MODERATE, HIGH, EXTREME
    risk_score: float = 0.0       # 0-100
    # Simulated path
    price_path: list[float] = field(default_factory=list)
    date_labels: list[str] = field(default_factory=list)
    # Metadata
    computed_at: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "scenario_name": self.scenario_name,
            "scenario": self.scenario,
            "pre_stress_price": round(self.pre_stress_price, 2),
            "post_stress_price": round(self.post_stress_price, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "final_return_pct": round(self.final_return_pct, 4),
            "stressed_var_95": round(self.stressed_var_95, 4),
            "stressed_volatility": round(self.stressed_volatility, 4),
            "stressed_sharpe": round(self.stressed_sharpe, 4),
            "days_to_recover": self.days_to_recover,
            "recovery_pct": round(self.recovery_pct, 4),
            "recommendation_before": self.recommendation_before,
            "recommendation_after": self.recommendation_after,
            "confidence_before": round(self.confidence_before, 3),
            "confidence_after": round(self.confidence_after, 3),
            "risk_rating": self.risk_rating,
            "risk_score": round(self.risk_score, 1),
            "price_path": [round(p, 2) for p in self.price_path],
            "date_labels": self.date_labels,
            "computed_at": self.computed_at,
            "errors": self.errors,
        }


# ── Stress Testing Engine ────────────────────────────────────────

class StressTestEngine:
    """
    Runs scenario-based stress tests against a ticker.

    Flow:
    1. Fetch current price and recent history
    2. Compute baseline risk metrics (VaR, vol, drawdown)
    3. Generate synthetic stressed price path
    4. Recompute risk metrics on stressed path
    5. Assess impact on recommendation and confidence
    6. Assign a risk rating score
    """

    def __init__(self, results_dir: Optional[Path] = None):
        self._results_dir = results_dir or Path("data/stress_tests")
        self._results_dir.mkdir(parents=True, exist_ok=True)

    def list_scenarios(self) -> list[dict]:
        """List all available stress test scenarios."""
        return [
            {"id": k, **v.to_dict()}
            for k, v in BUILT_IN_SCENARIOS.items()
        ]

    async def run_stress_test(
        self,
        ticker: str,
        scenario_id: str = "market_crash",
        custom_shock_pct: Optional[float] = None,
        custom_duration_days: Optional[int] = None,
    ) -> StressTestResult:
        """Run a stress test scenario against a ticker."""
        ticker = ticker.upper()

        # Get scenario
        if scenario_id == "custom":
            scenario = StressScenario(
                name="Custom Scenario",
                description=f"Custom shock: {(custom_shock_pct or -0.1)*100:.0f}% over {custom_duration_days or 10} days",
                shock_pct=custom_shock_pct or -0.10,
                duration_days=custom_duration_days or 10,
                volatility_multiplier=2.0,
                recovery_pct=0.0,
                recovery_days=0,
                shock_profile="linear",
            )
        else:
            scenario = BUILT_IN_SCENARIOS.get(scenario_id)
            if not scenario:
                scenario = BUILT_IN_SCENARIOS["market_crash"]

        result = StressTestResult(
            ticker=ticker,
            scenario_name=scenario.name,
            scenario=scenario.to_dict(),
            computed_at=datetime.now(timezone.utc).isoformat(),
        )

        try:
            # Fetch historical data
            prices, dates = await self._fetch_prices(ticker, days=252)
            if len(prices) < 30:
                result.errors.append("Insufficient historical data")
                return result

            current_price = prices[-1]
            result.pre_stress_price = current_price

            # Baseline metrics
            returns = np.diff(prices) / prices[:-1]
            baseline_vol = float(np.std(returns) * np.sqrt(252))
            baseline_var = float(np.percentile(returns, 5) * np.sqrt(5))

            # Generate stressed price path
            stressed_prices = self._generate_stress_path(
                current_price, scenario, baseline_vol
            )
            result.price_path = [current_price] + stressed_prices
            result.date_labels = [f"T+{i}" for i in range(len(result.price_path))]

            # Post-stress metrics
            min_price = min(stressed_prices)
            final_price = stressed_prices[-1]
            result.post_stress_price = final_price
            result.max_drawdown_pct = (current_price - min_price) / current_price
            result.final_return_pct = (final_price - current_price) / current_price

            # Stressed risk metrics
            stressed_returns = np.diff([current_price] + stressed_prices) / np.array(
                [current_price] + stressed_prices[:-1]
            )
            result.stressed_volatility = float(
                np.std(stressed_returns) * np.sqrt(252)
            )
            result.stressed_var_95 = float(
                np.percentile(stressed_returns, 5) * np.sqrt(5)
            ) if len(stressed_returns) > 5 else baseline_var * scenario.volatility_multiplier

            avg_ret = np.mean(stressed_returns) if len(stressed_returns) > 0 else 0
            std_ret = np.std(stressed_returns) if len(stressed_returns) > 1 else 1
            result.stressed_sharpe = float(
                np.sqrt(252) * avg_ret / (std_ret + 1e-8)
            )

            # Recovery analysis
            recovery_idx = next(
                (i for i, p in enumerate(stressed_prices) if p >= current_price),
                -1,
            )
            if recovery_idx >= 0:
                result.days_to_recover = recovery_idx + 1
                result.recovery_pct = 1.0
            else:
                result.days_to_recover = len(stressed_prices)
                result.recovery_pct = max(
                    0, (final_price - min_price) / (current_price - min_price + 1e-8)
                )

            # Impact on recommendation
            result.recommendation_before = self._price_to_rec(returns[-5:])
            result.confidence_before = min(0.9, 0.4 + abs(np.mean(returns[-5:])) * 20)
            result.recommendation_after = self._stress_rec(result.final_return_pct)
            result.confidence_after = max(
                0.1, result.confidence_before * (1 - abs(result.max_drawdown_pct))
            )

            # Risk score (0-100, higher = more dangerous)
            result.risk_score = self._compute_risk_score(result)
            result.risk_rating = self._score_to_rating(result.risk_score)

            # Save
            self._save_result(result)

        except Exception as e:
            logger.error(f"Stress test failed for {ticker}: {e}")
            result.errors.append(str(e))

        return result

    async def run_all_scenarios(self, ticker: str) -> list[StressTestResult]:
        """Run all built-in scenarios for a ticker."""
        results = []
        for scenario_id in BUILT_IN_SCENARIOS:
            result = await self.run_stress_test(ticker, scenario_id)
            results.append(result)
        return results

    def _generate_stress_path(
        self,
        start_price: float,
        scenario: StressScenario,
        baseline_vol: float,
    ) -> list[float]:
        """Generate a synthetic stressed price path."""
        rng = np.random.default_rng(42)  # reproducible
        prices = []
        price = start_price
        total_days = scenario.duration_days + scenario.recovery_days

        for day in range(1, total_days + 1):
            if day <= scenario.duration_days:
                # Shock phase
                progress = day / scenario.duration_days
                if scenario.shock_profile == "sudden":
                    # All shock on first day(s)
                    daily_shock = scenario.shock_pct / max(scenario.duration_days, 1)
                elif scenario.shock_profile == "exponential":
                    # Accelerating decline
                    daily_shock = scenario.shock_pct * (
                        2 * progress / scenario.duration_days
                    )
                else:
                    # Linear
                    daily_shock = scenario.shock_pct / scenario.duration_days

                vol = baseline_vol * scenario.volatility_multiplier / np.sqrt(252)
                noise = rng.normal(0, vol)
                daily_return = daily_shock + noise
            else:
                # Recovery phase
                if scenario.recovery_days > 0:
                    target_price = start_price * (
                        1 + scenario.shock_pct * (1 - scenario.recovery_pct)
                    )
                    remaining = total_days - day + 1
                    recovery_step = (target_price - price) / (remaining * price + 1e-8)
                    vol = baseline_vol * 1.5 / np.sqrt(252)
                    noise = rng.normal(0, vol)
                    daily_return = recovery_step + noise
                else:
                    daily_return = 0.0

            price = price * (1 + daily_return)
            price = max(price, start_price * 0.01)  # floor at 1% of start
            prices.append(price)

        return prices

    def _price_to_rec(self, recent_returns: np.ndarray) -> str:
        momentum = float(np.mean(recent_returns))
        if momentum > 0.005:
            return "BUY"
        elif momentum < -0.005:
            return "SELL"
        return "HOLD"

    def _stress_rec(self, final_return: float) -> str:
        if final_return < -0.10:
            return "SELL"
        elif final_return < -0.03:
            return "HOLD"
        return "BUY"

    def _compute_risk_score(self, result: StressTestResult) -> float:
        """Compute a 0-100 risk score from stress test results."""
        score = 0.0
        # Drawdown severity (0-40 points)
        score += min(40, abs(result.max_drawdown_pct) * 100)
        # Volatility spike (0-20 points)
        score += min(20, result.stressed_volatility * 10)
        # VaR severity (0-20 points)
        score += min(20, abs(result.stressed_var_95) * 50)
        # Recovery (0-20 points): slower recovery = more risk
        if result.days_to_recover > 0 and result.recovery_pct < 1.0:
            score += min(20, (1 - result.recovery_pct) * 20)
        return min(100, score)

    def _score_to_rating(self, score: float) -> str:
        if score >= 75:
            return "EXTREME"
        elif score >= 50:
            return "HIGH"
        elif score >= 25:
            return "MODERATE"
        return "LOW"

    async def _fetch_prices(
        self, ticker: str, days: int
    ) -> tuple[list[float], list[str]]:
        """Fetch historical prices."""
        import asyncio
        import yfinance as yf
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            None, lambda: yf.download(ticker, period=f"{days}d", progress=False)
        )
        if data.empty:
            return [], []
        prices = data["Close"].values.flatten().tolist()
        dates = [d.strftime("%Y-%m-%d") for d in data.index]
        return prices, dates

    def _save_result(self, result: StressTestResult):
        path = self._results_dir / f"{result.ticker}_{result.scenario_name.replace(' ', '_')}.json"
        try:
            path.write_text(json.dumps(result.to_dict(), indent=2))
        except Exception as e:
            logger.error(f"Failed to save stress test result: {e}")

    def get_latest_results(self, ticker: str) -> list[dict]:
        """Load all saved stress test results for a ticker."""
        results = []
        for f in sorted(self._results_dir.glob(f"{ticker.upper()}_*.json")):
            try:
                results.append(json.loads(f.read_text()))
            except Exception:
                pass
        return results
