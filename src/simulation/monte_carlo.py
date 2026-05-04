"""
Monte Carlo Simulation — GBM-based price path simulation.

Calibrates drift (mu) and volatility (sigma) from historical close prices,
then runs N independent Geometric Brownian Motion paths over a forecast horizon.

Outputs: percentile bands, mean path, VaR, Expected Shortfall, prob of gain,
and a sample of individual paths for charting.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path("data/monte_carlo")


@dataclass
class MonteCarloResult:
    ticker: str
    current_price: float
    forecast_days: int
    num_simulations: int
    mu_annual: float
    sigma_annual: float
    history_days_used: int

    percentile_5: list[float]
    percentile_25: list[float]
    percentile_50: list[float]
    percentile_75: list[float]
    percentile_95: list[float]
    mean_path: list[float]

    terminal_mean: float
    terminal_std: float
    terminal_min: float
    terminal_max: float

    var_95_pct: float
    var_99_pct: float
    expected_shortfall_95_pct: float
    prob_gain_pct: float
    expected_return_pct: float

    sample_paths: list[list[float]]
    run_at: str

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "current_price": self.current_price,
            "forecast_days": self.forecast_days,
            "num_simulations": self.num_simulations,
            "calibration": {
                "mu_annual": round(self.mu_annual, 6),
                "sigma_annual": round(self.sigma_annual, 6),
                "history_days_used": self.history_days_used,
            },
            "percentile_paths": {
                "p5": [round(p, 4) for p in self.percentile_5],
                "p25": [round(p, 4) for p in self.percentile_25],
                "p50": [round(p, 4) for p in self.percentile_50],
                "p75": [round(p, 4) for p in self.percentile_75],
                "p95": [round(p, 4) for p in self.percentile_95],
                "mean": [round(p, 4) for p in self.mean_path],
            },
            "terminal_stats": {
                "mean": round(self.terminal_mean, 4),
                "std": round(self.terminal_std, 4),
                "min": round(self.terminal_min, 4),
                "max": round(self.terminal_max, 4),
            },
            "risk_metrics": {
                "var_95_pct": round(self.var_95_pct, 4),
                "var_99_pct": round(self.var_99_pct, 4),
                "expected_shortfall_95_pct": round(self.expected_shortfall_95_pct, 4),
                "prob_gain_pct": round(self.prob_gain_pct, 2),
                "expected_return_pct": round(self.expected_return_pct, 4),
            },
            "sample_paths": [[round(p, 4) for p in path] for path in self.sample_paths],
            "run_at": self.run_at,
        }


class MonteCarloEngine:
    """
    GBM Monte Carlo price simulator.

    Uses historical log returns to estimate annualised drift (mu) and
    volatility (sigma), then simulates N independent daily price paths.
    No ML — pure stochastic process.
    """

    def __init__(self, output_dir: str | Path = DATA_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        ticker: str,
        forecast_days: int = 30,
        num_simulations: int = 1000,
        history_days: int = 252,
        num_sample_paths: int = 20,
        seed: Optional[int] = None,
    ) -> MonteCarloResult:
        """
        Simulate future price paths using Geometric Brownian Motion.

        Args:
            ticker: Stock ticker symbol.
            forecast_days: Trading days to project forward.
            num_simulations: Number of independent GBM paths.
            history_days: Historical days used to calibrate mu/sigma.
            num_sample_paths: How many individual paths to return for charting.
            seed: RNG seed for reproducibility (None = random).
        """
        prices = self._fetch_prices(ticker, history_days)
        current_price = float(prices[-1])

        log_returns = np.diff(np.log(prices))
        mu_daily = float(np.mean(log_returns))
        sigma_daily = float(np.std(log_returns, ddof=1))

        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((num_simulations, forecast_days))

        # GBM: S(t+1) = S(t) * exp((mu - 0.5*sigma^2) + sigma*Z)
        daily_factors = np.exp(
            (mu_daily - 0.5 * sigma_daily**2) + sigma_daily * Z
        )

        # paths[:, 0] = S0; paths[:, 1:] = cumulative product of daily factors
        paths = np.empty((num_simulations, forecast_days + 1))
        paths[:, 0] = current_price
        paths[:, 1:] = current_price * np.cumprod(daily_factors, axis=1)

        pcts = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
        mean_path = np.mean(paths, axis=0)

        terminal = paths[:, -1]
        terminal_returns = (terminal - current_price) / current_price

        var_95 = float(-np.percentile(terminal_returns, 5))
        var_99 = float(-np.percentile(terminal_returns, 1))
        tail_mask = terminal_returns <= np.percentile(terminal_returns, 5)
        es_95 = float(-np.mean(terminal_returns[tail_mask])) if tail_mask.any() else var_95

        sample_idx = np.linspace(0, num_simulations - 1, min(num_sample_paths, num_simulations), dtype=int)

        result = MonteCarloResult(
            ticker=ticker,
            current_price=current_price,
            forecast_days=forecast_days,
            num_simulations=num_simulations,
            mu_annual=mu_daily * 252,
            sigma_annual=sigma_daily * np.sqrt(252),
            history_days_used=len(log_returns),
            percentile_5=pcts[0].tolist(),
            percentile_25=pcts[1].tolist(),
            percentile_50=pcts[2].tolist(),
            percentile_75=pcts[3].tolist(),
            percentile_95=pcts[4].tolist(),
            mean_path=mean_path.tolist(),
            terminal_mean=float(np.mean(terminal)),
            terminal_std=float(np.std(terminal)),
            terminal_min=float(np.min(terminal)),
            terminal_max=float(np.max(terminal)),
            var_95_pct=var_95 * 100,
            var_99_pct=var_99 * 100,
            expected_shortfall_95_pct=es_95 * 100,
            prob_gain_pct=float(np.mean(terminal > current_price)) * 100,
            expected_return_pct=float(np.mean(terminal_returns)) * 100,
            sample_paths=paths[sample_idx].tolist(),
            run_at=datetime.now(timezone.utc).isoformat(),
        )

        self._save(result)
        return result

    def get_latest_result(self, ticker: str) -> Optional[dict]:
        """Return the most recent saved result for ticker, or None."""
        files = sorted(self.output_dir.glob(f"{ticker}_*.json"))
        if not files:
            return None
        return json.loads(files[-1].read_text())

    def _fetch_prices(self, ticker: str, history_days: int) -> np.ndarray:
        import yfinance as yf

        period = self._days_to_period(history_days)
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty or len(df) < 30:
            raise ValueError(f"Insufficient price history for {ticker} ({len(df)} rows fetched)")

        close = df["Close"].squeeze().dropna().values
        return close.astype(float)

    @staticmethod
    def _days_to_period(days: int) -> str:
        if days >= 1825:
            return "5y"
        if days >= 1095:
            return "3y"
        if days >= 730:
            return "2y"
        if days >= 365:
            return "1y"
        if days >= 180:
            return "6mo"
        return "3mo"

    def _save(self, result: MonteCarloResult) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"{result.ticker}_{stamp}.json"
        path.write_text(json.dumps(result.to_dict(), indent=2))
        logger.info("Monte Carlo result saved to %s", path)
