"""
Market EDA — Exploratory Data Analysis for financial time series.

Provides JSON-serializable dicts for use by the dashboard API.
All computations are point-in-time safe (no look-ahead).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MarketEDA:
    """
    Exploratory data analysis for a single ticker's price history.

    All outputs are JSON-serializable Python primitives for easy API delivery.
    """

    def __init__(self, data: pd.DataFrame, ticker: str = ""):
        """
        Args:
            data: Clean OHLCV DataFrame with DatetimeIndex.
            ticker: Ticker symbol (for labeling).
        """
        if data.empty:
            raise ValueError("EDA requires non-empty price data")
        self.data = data.copy()
        self.ticker = ticker
        self._returns = data["Close"].pct_change().dropna()

    # ── Return Distribution ───────────────────────────────────────

    def return_distribution(self) -> dict[str, Any]:
        """
        Compute return distribution statistics.

        Returns:
            mean, std, skew, kurtosis, percentiles, histogram bins.
        """
        r = self._returns
        pct = np.percentile(r, [1, 5, 10, 25, 50, 75, 90, 95, 99])

        # Histogram (20 bins)
        hist, edges = np.histogram(r, bins=20)
        histogram = [
            {"bin_center": round(float((edges[i] + edges[i + 1]) / 2), 5), "count": int(hist[i])}
            for i in range(len(hist))
        ]

        return {
            "ticker": self.ticker,
            "n_observations": len(r),
            "mean_daily_return": round(float(r.mean()), 6),
            "std_daily_return": round(float(r.std()), 6),
            "annualized_return": round(float(r.mean() * 252), 4),
            "annualized_volatility": round(float(r.std() * np.sqrt(252)), 4),
            "skewness": round(float(r.skew()), 4),
            "kurtosis": round(float(r.kurtosis()), 4),
            "percentiles": {
                "p1": round(float(pct[0]), 5),
                "p5": round(float(pct[1]), 5),
                "p10": round(float(pct[2]), 5),
                "p25": round(float(pct[3]), 5),
                "p50": round(float(pct[4]), 5),
                "p75": round(float(pct[5]), 5),
                "p90": round(float(pct[6]), 5),
                "p95": round(float(pct[7]), 5),
                "p99": round(float(pct[8]), 5),
            },
            "histogram": histogram,
        }

    # ── Autocorrelation ───────────────────────────────────────────

    def autocorrelation(self, max_lags: int = 20) -> dict[str, Any]:
        """Return autocorrelation of daily returns at lags 1..max_lags."""
        r = self._returns
        acf = [round(float(r.autocorr(lag=lag)), 4) for lag in range(1, max_lags + 1)]

        # Ljung-Box approximate critical value (95%): ±1.96/sqrt(n)
        critical = round(1.96 / np.sqrt(len(r)), 4)

        return {
            "ticker": self.ticker,
            "lags": list(range(1, max_lags + 1)),
            "acf": acf,
            "critical_value_95": critical,
            "mean_reversion_signal": acf[0] < -critical if acf else False,
            "momentum_signal": acf[0] > critical if acf else False,
        }

    # ── Regime Detection ─────────────────────────────────────────

    def regime_stats(self) -> dict[str, Any]:
        """
        Simple 3-regime classification using rolling volatility.

        Regimes: LOW_VOL, NORMAL, HIGH_VOL based on 20-day vol z-score.
        """
        r = self._returns
        roll_vol = r.rolling(20).std() * np.sqrt(252)
        roll_vol = roll_vol.dropna()

        mean_vol = float(roll_vol.mean())
        std_vol = float(roll_vol.std())

        z_scores = (roll_vol - mean_vol) / (std_vol + 1e-10)

        low_mask = z_scores < -0.5
        high_mask = z_scores > 0.5
        normal_mask = ~(low_mask | high_mask)

        def regime_return(mask: pd.Series) -> float:
            idx = roll_vol[mask].index
            matched = r.reindex(idx)
            if len(matched) < 5:
                return 0.0
            return round(float(matched.mean() * 252), 4)

        # Current regime
        current_z = float(z_scores.iloc[-1]) if len(z_scores) > 0 else 0.0
        if current_z > 0.5:
            current_regime = "HIGH_VOL"
        elif current_z < -0.5:
            current_regime = "LOW_VOL"
        else:
            current_regime = "NORMAL"

        # Recent vol trend
        recent_vol = roll_vol.iloc[-5:].mean() if len(roll_vol) >= 5 else roll_vol.mean()
        vol_trend = "rising" if recent_vol > roll_vol.mean() else "falling"

        return {
            "ticker": self.ticker,
            "current_regime": current_regime,
            "current_vol_zscore": round(current_z, 3),
            "current_annualized_vol": round(float(roll_vol.iloc[-1]) if len(roll_vol) > 0 else 0.0, 4),
            "vol_trend": vol_trend,
            "regime_breakdown": {
                "low_vol_pct": round(float(low_mask.mean()) * 100, 1),
                "normal_pct": round(float(normal_mask.mean()) * 100, 1),
                "high_vol_pct": round(float(high_mask.mean()) * 100, 1),
            },
            "regime_returns": {
                "low_vol_ann_return": regime_return(low_mask),
                "normal_ann_return": regime_return(normal_mask),
                "high_vol_ann_return": regime_return(high_mask),
            },
            "rolling_vol_series": [
                {"date": str(d.date()), "vol": round(float(v), 4)}
                for d, v in roll_vol.items()
            ][-60:],  # last 60 data points for chart
        }

    # ── Rolling Correlations ──────────────────────────────────────

    def rolling_correlation(
        self,
        benchmark_returns: pd.Series,
        window: int = 60,
    ) -> dict[str, Any]:
        """Compute rolling correlation between ticker and a benchmark."""
        r = self._returns
        aligned = r.align(benchmark_returns, join="inner")
        if len(aligned[0]) < window:
            return {"error": "Insufficient data for rolling correlation"}

        roll_corr = aligned[0].rolling(window).corr(aligned[1]).dropna()

        return {
            "ticker": self.ticker,
            "window": window,
            "current_correlation": round(float(roll_corr.iloc[-1]), 3),
            "mean_correlation": round(float(roll_corr.mean()), 3),
            "series": [
                {"date": str(d.date()), "correlation": round(float(v), 3)}
                for d, v in roll_corr.items()
            ][-120:],
        }

    # ── Price Series ─────────────────────────────────────────────

    def price_series(self, normalized: bool = True) -> list[dict[str, Any]]:
        """
        Return indexed price series for charting.

        Args:
            normalized: If True, normalize to 100 at start.
        """
        close = self.data["Close"]
        if normalized:
            close = close / close.iloc[0] * 100

        return [
            {"date": str(d.date()), "price": round(float(v), 4)}
            for d, v in close.items()
        ]

    # ── Full EDA Report ───────────────────────────────────────────

    def full_report(self) -> dict[str, Any]:
        """Run all EDA analyses and return combined report."""
        try:
            dist = self.return_distribution()
        except Exception as e:
            dist = {"error": str(e)}

        try:
            acf = self.autocorrelation()
        except Exception as e:
            acf = {"error": str(e)}

        try:
            regime = self.regime_stats()
        except Exception as e:
            regime = {"error": str(e)}

        try:
            prices = self.price_series()
        except Exception as e:
            prices = []

        return {
            "ticker": self.ticker,
            "return_distribution": dist,
            "autocorrelation": acf,
            "regime_analysis": regime,
            "price_series": prices,
        }


# ── Cross-ticker Heatmap ──────────────────────────────────────────


def compute_correlation_matrix(
    returns_df: pd.DataFrame,
    method: str = "pearson",
) -> dict[str, Any]:
    """
    Compute correlation matrix for a multi-ticker returns DataFrame.

    Args:
        returns_df: Wide DataFrame with columns = tickers, rows = dates.
        method: 'pearson' or 'spearman'.

    Returns:
        JSON-serializable dict with tickers list and correlation matrix.
    """
    clean = returns_df.dropna(how="all").ffill(limit=3)
    corr = clean.corr(method=method)

    tickers = list(corr.columns)
    matrix = []
    for i, t1 in enumerate(tickers):
        row = []
        for j, t2 in enumerate(tickers):
            val = float(corr.loc[t1, t2]) if t1 in corr.index and t2 in corr.columns else 0.0
            row.append(round(val, 3))
        matrix.append(row)

    return {
        "tickers": tickers,
        "matrix": matrix,
        "method": method,
        "n_observations": len(clean),
    }
