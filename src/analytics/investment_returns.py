"""
Investment Return Analysis — Sector, geographic, and factor attribution.

Aggregates return analytics across tickers for dashboard visualizations.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ReturnAnalyzer:
    """
    Aggregates investment returns across tickers, sectors, and geographies.
    """

    def __init__(self, pipeline=None):
        """
        Args:
            pipeline: FinancialDataPipeline instance (injected for data access).
        """
        self._pipeline = pipeline

    def _get_pipeline(self):
        if self._pipeline is None:
            from src.data.pipeline import FinancialDataPipeline
            self._pipeline = FinancialDataPipeline()
        return self._pipeline

    def multi_ticker_summary(
        self,
        tickers: list[str],
        period: str = "1y",
    ) -> dict[str, Any]:
        """
        Compute return metrics for a list of tickers for comparison charts.
        """
        pipeline = self._get_pipeline()
        summaries = []

        for ticker in tickers:
            try:
                s = pipeline.summarize(ticker, period)
                if "error" not in s:
                    summaries.append({
                        "ticker": ticker,
                        "long_name": s["metadata"].get("long_name", ticker),
                        "sector": s["metadata"].get("sector", "Unknown"),
                        "geography": s["metadata"].get("geography", "Unknown"),
                        "total_return_pct": s["return_metrics"]["total_return_pct"],
                        "annualized_return_pct": s["return_metrics"]["annualized_return_pct"],
                        "sharpe_ratio": s["risk_metrics"]["sharpe_ratio"],
                        "max_drawdown_pct": s["risk_metrics"]["max_drawdown_pct"],
                        "volatility_pct": s["risk_metrics"]["annualized_volatility_pct"],
                        "win_rate_pct": s["risk_metrics"]["win_rate_pct"],
                        "beta_vs_spy": s["risk_metrics"].get("beta_vs_spy"),
                        "current_price": s["return_metrics"]["current_price"],
                    })
            except Exception as e:
                logger.warning(f"Failed to summarize {ticker}: {e}")

        # Sort by annualized return descending
        summaries.sort(key=lambda x: x["annualized_return_pct"], reverse=True)

        return {
            "period": period,
            "tickers_analyzed": len(summaries),
            "summaries": summaries,
            "chart_data": {
                "labels": [s["ticker"] for s in summaries],
                "total_returns": [s["total_return_pct"] for s in summaries],
                "sharpe_ratios": [s["sharpe_ratio"] for s in summaries],
                "max_drawdowns": [s["max_drawdown_pct"] for s in summaries],
                "volatilities": [s["volatility_pct"] for s in summaries],
            },
        }

    def sector_attribution(self, period: str = "1y") -> dict[str, Any]:
        """
        Compute sector-level return attribution using sector ETFs.
        """
        pipeline = self._get_pipeline()
        sector_data = pipeline.get_sector_returns(period)

        return {
            "period": period,
            "sectors": sector_data,
            "chart_data": {
                "labels": [s["sector"] for s in sector_data],
                "returns": [s["total_return_pct"] for s in sector_data],
                "sharpe_ratios": [s["sharpe_ratio"] for s in sector_data],
                "volatilities": [s["volatility_pct"] for s in sector_data],
                "max_drawdowns": [s["max_drawdown_pct"] for s in sector_data],
            },
            "best_sector": sector_data[0]["sector"] if sector_data else None,
            "worst_sector": sector_data[-1]["sector"] if sector_data else None,
        }

    def geographic_returns(
        self,
        tickers: list[str],
        period: str = "1y",
    ) -> dict[str, Any]:
        """
        Aggregate returns by geography for dashboard map/bar chart.
        """
        pipeline = self._get_pipeline()
        geo_buckets: dict[str, list[float]] = {}

        for ticker in tickers:
            try:
                s = pipeline.summarize(ticker, period)
                if "error" in s:
                    continue
                geo = s["metadata"].get("geography", "Unknown")
                ret = s["return_metrics"]["annualized_return_pct"]
                if geo not in geo_buckets:
                    geo_buckets[geo] = []
                geo_buckets[geo].append(ret)
            except Exception:
                pass

        geo_summary = [
            {
                "geography": geo,
                "avg_return_pct": round(float(np.mean(rets)), 2),
                "n_tickers": len(rets),
                "max_return_pct": round(float(max(rets)), 2),
                "min_return_pct": round(float(min(rets)), 2),
            }
            for geo, rets in geo_buckets.items()
        ]
        geo_summary.sort(key=lambda x: x["avg_return_pct"], reverse=True)

        return {
            "period": period,
            "geographic_returns": geo_summary,
            "chart_data": {
                "labels": [g["geography"] for g in geo_summary],
                "avg_returns": [g["avg_return_pct"] for g in geo_summary],
                "n_tickers": [g["n_tickers"] for g in geo_summary],
            },
        }

    def factor_exposure(
        self,
        tickers: list[str],
        period: str = "1y",
    ) -> dict[str, Any]:
        """
        Estimate factor exposures: market beta, size, momentum.
        """
        pipeline = self._get_pipeline()
        factors = []

        spy_data = pipeline.fetch_ohlcv("SPY", period)
        qqq_data = pipeline.fetch_ohlcv("QQQ", period)
        spy_ret = spy_data["Close"].pct_change().dropna() if not spy_data.empty else pd.Series()
        qqq_ret = qqq_data["Close"].pct_change().dropna() if not qqq_data.empty else pd.Series()

        for ticker in tickers:
            raw = pipeline.fetch_ohlcv(ticker, period)
            if raw.empty:
                continue
            df = pipeline.clean(raw)
            ret = df["Close"].pct_change().dropna()

            # Market beta
            beta_market = None
            if len(spy_ret) > 20:
                aligned = ret.align(spy_ret, join="inner")
                if len(aligned[0]) > 20:
                    cov = np.cov(aligned[0], aligned[1])
                    beta_market = round(float(cov[0, 1] / (cov[1, 1] + 1e-10)), 3)

            # Tech beta (QQQ)
            beta_tech = None
            if len(qqq_ret) > 20:
                aligned = ret.align(qqq_ret, join="inner")
                if len(aligned[0]) > 20:
                    cov = np.cov(aligned[0], aligned[1])
                    beta_tech = round(float(cov[0, 1] / (cov[1, 1] + 1e-10)), 3)

            # Momentum (12-1 month return)
            momentum = None
            if len(ret) >= 252:
                momentum = round(float(ret.iloc[-252:-21].sum() * 100), 2)

            factors.append({
                "ticker": ticker,
                "beta_market": beta_market,
                "beta_tech": beta_tech,
                "momentum_12_1": momentum,
            })

        return {
            "period": period,
            "factor_exposures": factors,
        }
