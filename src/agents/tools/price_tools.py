"""
Price data collection tools - OHLCV, intraday, options, market indices.
Primary: yfinance (free). Uses cached_yf_history to avoid redundant API calls.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from langchain_core.tools import tool

from src.core.market_data_cache import cached_yf_history

logger = logging.getLogger(__name__)


@tool
async def fetch_ohlcv(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> dict[str, Any]:
    """
    Fetch OHLCV (Open, High, Low, Close, Volume) data for a stock ticker.
    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA', 'AAPL')
        period: Data period - 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max
        interval: Data interval - 1m, 5m, 15m, 1h, 1d, 1wk, 1mo
    Returns:
        Dictionary with OHLCV bars, stats, and metadata.
    """

    def _fetch():
        df = cached_yf_history(ticker, period=period, interval=interval)
        if df.empty:
            return None
        return df

    loop = asyncio.get_running_loop()
    df = await loop.run_in_executor(None, _fetch)

    if df is None:
        return {"error": f"No data found for ticker {ticker}", "ticker": ticker}

    bars = []
    for idx, row in df.iterrows():
        bars.append({
            "date": idx.isoformat(),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })

    close_prices = df["Close"]
    returns = close_prices.pct_change().dropna()

    # Safe price change calculations with proper length checks
    def safe_price_change(prices, periods: int) -> float:
        """Calculate price change safely, handling gaps and insufficient data."""
        if len(prices) <= periods:
            return 0.0
        try:
            # Use iloc with proper bounds checking
            current = float(prices.iloc[-1])
            past = float(prices.iloc[-(periods + 1)])
            if past == 0:
                return 0.0
            return round((current / past - 1) * 100, 2)
        except (IndexError, ZeroDivisionError):
            return 0.0

    return {
        "ticker": ticker,
        "period": period,
        "interval": interval,
        "bars_count": len(bars),
        "bars": bars[-252:],  # Limit to last 252 trading days
        "latest_price": round(float(close_prices.iloc[-1]), 2),
        "price_change_1d": round(float(returns.iloc[-1] * 100), 2) if len(returns) > 0 else 0,
        "price_change_5d": safe_price_change(close_prices, 5),
        "price_change_20d": safe_price_change(close_prices, 20),
        "high_52w": round(float(close_prices.tail(252).max()), 2),
        "low_52w": round(float(close_prices.tail(252).min()), 2),
        "avg_volume_20d": int(df["Volume"].tail(20).mean()),
        "source": "yfinance",
    }


@tool
async def fetch_intraday(ticker: str, interval: str = "5m") -> dict[str, Any]:
    """
    Fetch intraday price data for short-term analysis.
    Args:
        ticker: Stock ticker symbol
        interval: 1m, 5m, 15m, 30m, 1h
    Returns:
        Intraday OHLCV data.
    """

    def _fetch():
        df = cached_yf_history(ticker, period="5d", interval=interval)
        return df if not df.empty else None

    loop = asyncio.get_running_loop()
    df = await loop.run_in_executor(None, _fetch)

    if df is None:
        return {"error": f"No intraday data for {ticker}"}

    bars = []
    for idx, row in df.iterrows():
        bars.append({
            "date": idx.isoformat(),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        })

    return {
        "ticker": ticker,
        "interval": interval,
        "bars_count": len(bars),
        "bars": bars,
        "source": "yfinance",
    }


@tool
async def fetch_options_chain(ticker: str) -> dict[str, Any]:
    """
    Fetch options chain data for implied volatility and sentiment analysis.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Options data including IV, put/call ratio, and key strikes.
    """

    def _fetch():
        from src.core.market_data_cache import cached_yf_ticker
        stock = cached_yf_ticker(ticker)
        expirations = stock.options
        if not expirations:
            return None

        # Get nearest expiration
        nearest_exp = expirations[0]
        chain = stock.option_chain(nearest_exp)
        return {
            "expirations": list(expirations[:5]),
            "nearest_expiration": nearest_exp,
            "calls": chain.calls.to_dict("records") if not chain.calls.empty else [],
            "puts": chain.puts.to_dict("records") if not chain.puts.empty else [],
        }

    loop = asyncio.get_running_loop()
    data = await loop.run_in_executor(None, _fetch)

    if data is None:
        return {"error": f"No options data for {ticker}"}

    # Calculate put/call ratio and IV stats
    calls = data.get("calls", [])
    puts = data.get("puts", [])

    total_call_volume = sum(c.get("volume", 0) or 0 for c in calls)
    total_put_volume = sum(p.get("volume", 0) or 0 for p in puts)
    put_call_ratio = total_put_volume / max(total_call_volume, 1)

    call_ivs = [c.get("impliedVolatility", 0) for c in calls if c.get("impliedVolatility")]
    put_ivs = [p.get("impliedVolatility", 0) for p in puts if p.get("impliedVolatility")]
    avg_iv = np.mean(call_ivs + put_ivs) if (call_ivs or put_ivs) else 0

    return {
        "ticker": ticker,
        "nearest_expiration": data["nearest_expiration"],
        "put_call_ratio": round(float(put_call_ratio), 3),
        "avg_implied_volatility": round(float(avg_iv), 4),
        "total_call_volume": int(total_call_volume),
        "total_put_volume": int(total_put_volume),
        "total_call_oi": sum(c.get("openInterest", 0) or 0 for c in calls),
        "total_put_oi": sum(p.get("openInterest", 0) or 0 for p in puts),
        "num_expirations": len(data.get("expirations", [])),
        "source": "yfinance",
    }


@tool
async def fetch_market_context(benchmark: str = "SPY") -> dict[str, Any]:
    """
    Fetch broad market context - SPY, VIX, sector ETFs.
    Args:
        benchmark: Benchmark ticker (default SPY)
    Returns:
        Market context including VIX, sector performance, and market regime.
    """

    def _fetch():
        results = {}

        # Benchmark
        spy_hist = cached_yf_history(benchmark, period="3mo")
        if not spy_hist.empty:
            spy_close = spy_hist["Close"]
            results["benchmark"] = {
                "ticker": benchmark,
                "price": round(float(spy_close.iloc[-1]), 2),
                "change_1d": round(float(spy_close.pct_change().iloc[-1] * 100), 2),
                "change_5d": round(float((spy_close.iloc[-1] / spy_close.iloc[-6] - 1) * 100), 2) if len(spy_close) > 5 else 0,
                "change_20d": round(float((spy_close.iloc[-1] / spy_close.iloc[-21] - 1) * 100), 2) if len(spy_close) > 20 else 0,
            }

        # VIX
        vix_hist = cached_yf_history("^VIX", period="1mo")
        if not vix_hist.empty:
            vix_close = vix_hist["Close"]
            current_vix = float(vix_close.iloc[-1])
            results["vix"] = {
                "current": round(current_vix, 2),
                "change_1d": round(float(vix_close.pct_change().iloc[-1] * 100), 2),
                "regime": (
                    "low" if current_vix < 15
                    else "normal" if current_vix < 20
                    else "elevated" if current_vix < 30
                    else "high" if current_vix < 40
                    else "extreme"
                ),
            }

        # Sector ETFs
        sectors = {
            "XLK": "Technology", "XLF": "Financials", "XLV": "Healthcare",
            "XLE": "Energy", "XLI": "Industrials", "XLY": "Cons. Discretionary",
            "XLP": "Cons. Staples", "XLU": "Utilities", "XLRE": "Real Estate",
            "XLC": "Communication", "XLB": "Materials",
        }
        sector_perf = {}
        for etf, name in sectors.items():
            try:
                hist = cached_yf_history(etf, period="1mo")
                if not hist.empty:
                    ret = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
                    sector_perf[name] = round(float(ret), 2)
            except Exception:
                continue

        results["sector_performance_1m"] = sector_perf

        return results

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _fetch)


# Collect all tools for registration
PRICE_TOOLS = [fetch_ohlcv, fetch_intraday, fetch_options_chain, fetch_market_context]
