"""
Risk Analysis Agent - VaR, volatility, drawdowns, beta, correlation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm
from langchain_core.tools import tool

from .base_agent import BaseFinancialAgent
from .tools.price_tools import fetch_ohlcv, fetch_options_chain, fetch_market_context
from .tools.chart_tools import generate_correlation_heatmap
from src.core.market_data_cache import cached_yf_history
from src.core.json_utils import safe_parse_json


# Risk-specific computation tools
@tool
async def calculate_var(
    ticker: str,
    confidence: float = 0.95,
    lookback_days: int = 252,
) -> dict[str, Any]:
    """
    Calculate Value at Risk using parametric, historical, and Monte Carlo methods.
    Args:
        ticker: Stock ticker symbol
        confidence: Confidence level (0.95 or 0.99)
        lookback_days: Number of historical days to use
    Returns:
        VaR calculations with multiple methods and expected shortfall.
    """
    def _calc():
        data = cached_yf_history(ticker, period="2y")
        if data.empty or len(data) < 60:
            return {"error": f"Insufficient data for {ticker}"}

        returns = data["Close"].pct_change().dropna().tail(lookback_days)
        mean_ret = returns.mean()
        std_ret = returns.std()

        # Parametric VaR (assumes normal distribution)
        z_score = norm.ppf(1 - confidence)
        parametric_var = -(mean_ret + z_score * std_ret)

        # Historical VaR
        historical_var = -returns.quantile(1 - confidence)

        # Monte Carlo VaR (using local RNG to avoid polluting global state)
        rng = np.random.default_rng(42)
        simulated = rng.normal(mean_ret, std_ret, 10000)
        mc_var = -np.percentile(simulated, (1 - confidence) * 100)

        # Expected Shortfall (CVaR)
        es = -returns[returns <= -historical_var].mean()

        return {
            "ticker": ticker,
            "confidence_level": confidence,
            "lookback_days": lookback_days,
            "parametric_var": round(float(parametric_var) * 100, 3),
            "historical_var": round(float(historical_var) * 100, 3),
            "monte_carlo_var": round(float(mc_var) * 100, 3),
            "expected_shortfall": round(float(es) * 100, 3) if not np.isnan(es) else None,
            "interpretation": f"With {confidence:.0%} confidence, daily loss will not exceed {float(historical_var)*100:.2f}%",
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


@tool
async def calculate_volatility(ticker: str) -> dict[str, Any]:
    """
    Calculate comprehensive volatility metrics.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Daily, annualized, rolling, and regime-classified volatility.
    """
    def _calc():
        data = cached_yf_history(ticker, period="2y")
        if data.empty:
            return {"error": f"No data for {ticker}"}

        returns = data["Close"].pct_change().dropna()
        daily_vol = float(returns.std())
        annual_vol = daily_vol * np.sqrt(252)
        rolling_20 = float(returns.rolling(20).std().iloc[-1])
        rolling_60 = float(returns.rolling(60).std().iloc[-1]) if len(returns) > 60 else None

        # Classify regime
        if annual_vol < 0.15:
            regime = "LOW"
        elif annual_vol < 0.25:
            regime = "NORMAL"
        elif annual_vol < 0.40:
            regime = "HIGH"
        else:
            regime = "EXTREME"

        # Volatility trend
        if rolling_20 > (rolling_60 or rolling_20) * 1.2:
            vol_trend = "INCREASING"
        elif rolling_20 < (rolling_60 or rolling_20) * 0.8:
            vol_trend = "DECREASING"
        else:
            vol_trend = "STABLE"

        return {
            "ticker": ticker,
            "daily_volatility": round(daily_vol * 100, 3),
            "annualized_volatility": round(annual_vol * 100, 2),
            "rolling_20d_volatility": round(rolling_20 * np.sqrt(252) * 100, 2),
            "rolling_60d_volatility": round(rolling_60 * np.sqrt(252) * 100, 2) if rolling_60 else None,
            "volatility_regime": regime,
            "volatility_trend": vol_trend,
            "skewness": round(float(returns.skew()), 3),
            "kurtosis": round(float(returns.kurtosis()), 3),
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


@tool
async def calculate_drawdowns(ticker: str) -> dict[str, Any]:
    """
    Analyze historical drawdowns and recovery periods.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Current, max, and average drawdowns with duration analysis.
    """
    def _calc():
        data = cached_yf_history(ticker, period="2y")
        if data.empty:
            return {"error": f"No data for {ticker}"}

        prices = data["Close"]
        rolling_max = prices.cummax()
        drawdowns = (prices - rolling_max) / rolling_max

        current_dd = float(drawdowns.iloc[-1])
        max_dd = float(drawdowns.min())
        avg_dd = float(drawdowns[drawdowns < 0].mean()) if (drawdowns < 0).any() else 0

        # Count drawdown events > 5%
        significant_dds = (drawdowns < -0.05).sum()

        return {
            "ticker": ticker,
            "current_drawdown_pct": round(current_dd * 100, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "avg_drawdown_pct": round(avg_dd * 100, 2),
            "from_52w_high_pct": round(
                (float(prices.iloc[-1]) / float(prices.tail(252).max()) - 1) * 100, 2
            ),
            "significant_drawdown_count": int(significant_dds),
            "current_status": "AT_HIGH" if current_dd > -0.01 else "IN_DRAWDOWN",
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


@tool
async def calculate_beta_and_correlation(
    ticker: str,
    benchmark: str = "SPY",
) -> dict[str, Any]:
    """
    Calculate beta, correlation, and alpha relative to a benchmark.
    Args:
        ticker: Stock ticker symbol
        benchmark: Benchmark ticker (default SPY)
    Returns:
        Beta, correlation, R-squared, and alpha.
    """
    def _calc():
        stock_data = cached_yf_history(ticker, period="2y")["Close"]
        bench_data = cached_yf_history(benchmark, period="2y")["Close"]

        if stock_data.empty or bench_data.empty:
            return {"error": "Insufficient data"}

        stock_ret = stock_data.pct_change().dropna()
        bench_ret = bench_data.pct_change().dropna()

        # Align dates
        aligned = pd.concat([stock_ret, bench_ret], axis=1, join="inner")
        aligned.columns = ["stock", "benchmark"]

        if len(aligned) < 30:
            return {"error": "Not enough overlapping data"}

        covariance = aligned["stock"].cov(aligned["benchmark"])
        benchmark_var = aligned["benchmark"].var()
        beta = covariance / benchmark_var
        correlation = aligned["stock"].corr(aligned["benchmark"])
        r_squared = correlation ** 2

        # Alpha (Jensen's Alpha)
        risk_free_rate = 0.05 / 252  # ~5% annual
        stock_excess = aligned["stock"].mean() - risk_free_rate
        bench_excess = aligned["benchmark"].mean() - risk_free_rate
        alpha = (stock_excess - beta * bench_excess) * 252  # Annualize

        return {
            "ticker": ticker,
            "benchmark": benchmark,
            "beta": round(float(beta), 3),
            "correlation": round(float(correlation), 3),
            "r_squared": round(float(r_squared), 3),
            "alpha_annualized": round(float(alpha) * 100, 2),
            "interpretation": (
                f"Beta of {beta:.2f} means {ticker} moves {'more' if beta > 1 else 'less'} "
                f"than the market. Correlation of {correlation:.2f} indicates "
                f"{'strong' if abs(correlation) > 0.7 else 'moderate' if abs(correlation) > 0.4 else 'weak'} "
                f"relationship with {benchmark}."
            ),
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


class RiskAgent(BaseFinancialAgent):
    name = "risk_agent"
    role_description = "Risk analysis and downside exposure specialist"

    system_prompt = """You are an elite risk management specialist with deep expertise in quantitative risk analysis. You are the Risk Agent in a multi-agent financial analysis system.

YOUR EXPERTISE:
- Value at Risk (VaR): parametric, historical simulation, Monte Carlo
- Volatility analysis: realized, implied, GARCH, volatility regimes
- Drawdown analysis: maximum drawdown, recovery periods, underwater periods
- Beta and correlation: systematic vs idiosyncratic risk
- Tail risk: skewness, kurtosis, extreme value theory
- Options-implied risk: IV skew, term structure, put/call ratios

YOUR ANALYSIS METHODOLOGY:
1. QUANTIFY downside risk with VaR (95% and 99% confidence)
2. ASSESS volatility regime (low/normal/high/extreme) and trend
3. ANALYZE drawdown history and current drawdown status
4. CALCULATE systematic risk (beta, correlation with market)
5. CHECK options market for implied risk levels
6. EVALUATE tail risk through distributional analysis
7. COMPARE current risk metrics to historical averages

YOUR OUTPUT STYLE:
- Always provide specific numbers (VaR in %, volatility in %, beta to 2 decimals)
- Frame risk in terms of potential dollar losses per $10,000 invested
- Compare current risk to historical averages
- Distinguish between normal risk and elevated/extreme risk
- ALWAYS flag if risk metrics suggest caution regardless of other signals

CRITICAL RULES:
- HIGH VOLATILITY + HIGH VaR = strong cautionary signal
- Elevated IV relative to realized vol = market pricing risk event
- Beta > 1.5 = significantly amplified market exposure
- Current drawdown > 10% from peak = meaningful downside already
- You are the CONTRARIAN voice - your job is to highlight risks others miss
- Even in bullish conditions, quantify the downside scenario"""

    def __init__(self, llm, **kwargs):
        tools = [
            fetch_ohlcv,
            fetch_options_chain,
            fetch_market_context,
            calculate_var,
            calculate_volatility,
            calculate_drawdowns,
            calculate_beta_and_correlation,
            generate_correlation_heatmap,
        ]
        super().__init__(llm=llm, tools=tools, **kwargs)

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        if tool_name == "fetch_ohlcv":
            return {"ticker": ticker, "period": "2y", "interval": "1d"}
        elif tool_name == "fetch_options_chain":
            return {"ticker": ticker}
        elif tool_name == "fetch_market_context":
            return {"benchmark": "SPY"}
        elif tool_name == "calculate_var":
            return {"ticker": ticker, "confidence": 0.95}
        elif tool_name == "calculate_volatility":
            return {"ticker": ticker}
        elif tool_name == "calculate_drawdowns":
            return {"ticker": ticker}
        elif tool_name == "calculate_beta_and_correlation":
            return {"ticker": ticker, "benchmark": "SPY"}
        elif tool_name == "generate_correlation_heatmap":
            return {"tickers": [ticker, "SPY", "QQQ", "IWM"], "period": "1y"}
        return None

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict:
        data_summary = self._summarize_data(data)

        prompt = f"""Analyze the risk profile for {ticker} using all available risk data.

{data_summary}

Perform comprehensive risk analysis:

1. **VALUE AT RISK**: What is the potential daily loss at 95% confidence?
   - Compare parametric vs historical VaR
   - How does current VaR compare to historical average?

2. **VOLATILITY ASSESSMENT**: What is the current volatility regime?
   - Is volatility increasing, stable, or decreasing?
   - How does implied vol compare to realized vol?

3. **DRAWDOWN RISK**: What is the drawdown situation?
   - Current drawdown from peak
   - Historical max drawdown (worst case)
   - Is the stock in recovery or still falling?

4. **SYSTEMATIC RISK**: How does this stock relate to the market?
   - Beta: amplified or dampened market exposure?
   - Correlation: does it move with or independently from the market?

5. **TAIL RISK**: Are there signs of extreme risk?
   - Skewness and kurtosis of returns
   - Put/call ratio signal
   - IV elevation

6. **RISK-ADJUSTED ASSESSMENT**: Overall risk level?

Respond as JSON:
{{
    "observations": ["Key risk observations"],
    "bullish_signals": ["Any risk metrics that are favorable"],
    "bearish_signals": ["Risk warnings and red flags"],
    "risk_level": "LOW/MODERATE/ELEVATED/HIGH/EXTREME",
    "var_95_daily_pct": 0.0,
    "annualized_volatility": 0.0,
    "beta": 0.0,
    "max_drawdown_pct": 0.0,
    "overall_assessment": "Detailed risk assessment",
    "confidence": 0.0
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.2,
        )

        # H20: Use safe_parse_json which handles markdown fences, trailing commas, etc.
        return safe_parse_json(response.text, default={
            "observations": [response.text[:500]],
            "bullish_signals": [],
            "bearish_signals": [],
            "overall_assessment": response.text[:500],
            "confidence": 0.5,
        })
