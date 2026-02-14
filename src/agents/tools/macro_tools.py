"""
Macroeconomic data tools.
Free sources: FRED (with free API key), World Bank API, US Treasury API.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from config.settings import get_datasource_settings
from src.core.http_retry import get_with_retry
from src.core.market_data_cache import cached_yf_history

logger = logging.getLogger(__name__)


@tool
async def fetch_macro_indicators() -> dict[str, Any]:
    """
    Fetch key macroeconomic indicators - interest rates, inflation, GDP, unemployment.
    Returns:
        Dictionary of macro indicators from FRED and other free sources.
    """
    settings = get_datasource_settings()
    results = {}

    # FRED data (free with API key)
    if settings.fred_api_key:
        try:
            fred_data = await _fetch_fred_indicators(settings.fred_api_key)
            results.update(fred_data)
        except Exception as e:
            logger.warning(f"FRED fetch failed: {e}")

    # US Treasury rates (always free)
    try:
        treasury = await _fetch_treasury_rates()
        results["treasury_rates"] = treasury
    except Exception as e:
        logger.warning(f"Treasury rates fetch failed: {e}")

    # Fallback to yfinance for some macro data
    if not results:
        try:
            results = await _fetch_macro_from_yfinance()
        except Exception as e:
            logger.warning(f"yfinance macro fallback failed: {e}")

    results["source"] = "fred+treasury+yfinance"
    return results


async def _fetch_fred_indicators(api_key: str) -> dict:
    """Fetch from FRED API."""
    series_ids = {
        "fed_funds_rate": "FEDFUNDS",
        "cpi_yoy": "CPIAUCSL",
        "gdp_growth": "A191RL1Q225SBEA",
        "unemployment_rate": "UNRATE",
        "consumer_sentiment": "UMCSENT",
        "yield_10y": "DGS10",
        "yield_2y": "DGS2",
        "yield_spread_10y_2y": "T10Y2Y",
        "industrial_production": "INDPRO",
        "retail_sales": "RSXFS",
        "housing_starts": "HOUST",
        "m2_money_supply": "M2SL",
    }

    results = {}
    async with httpx.AsyncClient(timeout=15) as client:
        for name, series_id in series_ids.items():
            try:
                resp = await get_with_retry(
                    client,
                    "https://api.stlouisfed.org/fred/series/observations",
                    params={
                        "series_id": series_id,
                        "api_key": api_key,
                        "file_type": "json",
                        "sort_order": "desc",
                        "limit": 1,
                    },
                )
                data = resp.json()
                observations = data.get("observations", [])
                if observations:
                    value = observations[0].get("value", ".")
                    if value != ".":
                        results[name] = {
                            "value": float(value),
                            "date": observations[0].get("date"),
                        }
            except Exception as e:
                logger.debug(f"FRED {series_id} failed: {e}")

    return results


async def _fetch_treasury_rates() -> dict:
    """Fetch US Treasury rates (free, no API key)."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await get_with_retry(
            client,
            "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
            "/v2/accounting/od/avg_interest_rates",
            params={"sort": "-record_date", "page[size]": 20},
        )
        data = resp.json()

    rates = {}
    for record in data.get("data", []):
        security = record.get("security_desc", "")
        rate = record.get("avg_interest_rate_amt")
        if rate:
            rates[security] = float(rate)

    return rates


async def _fetch_macro_from_yfinance() -> dict:
    """Fallback: use yfinance for some macro proxies."""

    def _get():
        results = {}
        # 10Y Treasury Yield
        try:
            hist = cached_yf_history("^TNX", period="5d")
            if not hist.empty:
                results["yield_10y"] = {"value": round(float(hist["Close"].iloc[-1]), 2)}
        except Exception as e:
            logger.debug(f"yfinance ^TNX fetch failed: {e}")

        # Dollar Index
        try:
            hist = cached_yf_history("DX-Y.NYB", period="5d")
            if not hist.empty:
                results["dollar_index"] = {"value": round(float(hist["Close"].iloc[-1]), 2)}
        except Exception as e:
            logger.debug(f"yfinance DX-Y.NYB fetch failed: {e}")

        # Gold
        try:
            hist = cached_yf_history("GC=F", period="5d")
            if not hist.empty:
                results["gold_price"] = {"value": round(float(hist["Close"].iloc[-1]), 2)}
        except Exception as e:
            logger.debug(f"yfinance GC=F fetch failed: {e}")

        return results

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get)


@tool
async def fetch_sector_performance(period: str = "1mo") -> dict[str, Any]:
    """
    Fetch sector ETF performance for market context.
    Args:
        period: Time period (1d, 5d, 1mo, 3mo, 6mo, 1y)
    Returns:
        Performance of each sector ETF over the specified period.
    """
    import yfinance as yf

    sectors = {
        "XLK": "Technology",
        "XLF": "Financials",
        "XLV": "Healthcare",
        "XLE": "Energy",
        "XLI": "Industrials",
        "XLY": "Consumer Discretionary",
        "XLP": "Consumer Staples",
        "XLU": "Utilities",
        "XLRE": "Real Estate",
        "XLC": "Communication Services",
        "XLB": "Materials",
    }

    def _fetch():
        perf = {}
        for etf, name in sectors.items():
            try:
                hist = cached_yf_history(etf, period=period)
                if not hist.empty:
                    ret = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
                    perf[name] = {
                        "etf": etf,
                        "return_pct": round(float(ret), 2),
                        "latest_price": round(float(hist["Close"].iloc[-1]), 2),
                    }
            except Exception:
                continue
        return perf

    loop = asyncio.get_running_loop()
    perf = await loop.run_in_executor(None, _fetch)

    # Sort by performance
    sorted_sectors = dict(
        sorted(perf.items(), key=lambda x: x[1]["return_pct"], reverse=True)
    )

    return {
        "period": period,
        "sectors": sorted_sectors,
        "best_sector": next(iter(sorted_sectors)) if sorted_sectors else None,
        "worst_sector": list(sorted_sectors.keys())[-1] if sorted_sectors else None,
        "source": "yfinance",
    }


MACRO_TOOLS = [fetch_macro_indicators, fetch_sector_performance]
