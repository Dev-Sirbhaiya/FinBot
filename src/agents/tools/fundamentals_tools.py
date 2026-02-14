"""
Fundamental analysis tools - financial statements, ratios, DCF, SEC filings.
Primary: yfinance + SEC EDGAR (both free).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import numpy as np
import yfinance as yf
import httpx
from langchain_core.tools import tool

from src.core.market_data_cache import cached_yf_ticker, cached_yf_info

logger = logging.getLogger(__name__)


def _safe_float(v) -> Optional[float]:
    """Safely convert a value to float, returning None for NaN or non-numeric."""
    try:
        fv = float(v)
        return None if np.isnan(fv) else fv
    except (TypeError, ValueError):
        return None


@tool
async def fetch_financial_statements(ticker: str) -> dict[str, Any]:
    """
    Fetch comprehensive financial statements (income, balance sheet, cash flow).
    Args:
        ticker: Stock ticker symbol
    Returns:
        Annual and quarterly financial statements with key line items.
    """

    def _fetch():
        stock = cached_yf_ticker(ticker)
        result = {"ticker": ticker}

        # Income Statement
        inc = stock.income_stmt
        if inc is not None and not inc.empty:
            result["income_statement"] = {
                str(col.date()): {k: _safe_float(v) for k, v in inc[col].items()}
                for col in inc.columns[:4]
            }

        # Balance Sheet
        bs = stock.balance_sheet
        if bs is not None and not bs.empty:
            result["balance_sheet"] = {
                str(col.date()): {k: _safe_float(v) for k, v in bs[col].items()}
                for col in bs.columns[:4]
            }

        # Cash Flow
        cf = stock.cashflow
        if cf is not None and not cf.empty:
            result["cash_flow"] = {
                str(col.date()): {k: _safe_float(v) for k, v in cf[col].items()}
                for col in cf.columns[:4]
            }

        return result

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _fetch)


@tool
async def fetch_company_profile(ticker: str) -> dict[str, Any]:
    """
    Fetch company profile, sector, industry, and key stats.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Company profile with sector, industry, market cap, employees, and description.
    """

    def _fetch():
        info = cached_yf_info(ticker)
        return {
            "ticker": ticker,
            "name": info.get("longName", ""),
            "sector": info.get("sector", ""),
            "industry": info.get("industry", ""),
            "market_cap": info.get("marketCap"),
            "enterprise_value": info.get("enterpriseValue"),
            "employees": info.get("fullTimeEmployees"),
            "description": info.get("longBusinessSummary", "")[:500],
            "website": info.get("website", ""),
            "country": info.get("country", ""),
            "exchange": info.get("exchange", ""),
            "currency": info.get("currency", "USD"),
            "current_price": info.get("currentPrice"),
            "previous_close": info.get("previousClose"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "price_to_book": info.get("priceToBook"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "profit_margins": info.get("profitMargins"),
            "return_on_equity": info.get("returnOnEquity"),
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "free_cash_flow": info.get("freeCashflow"),
            "operating_cash_flow": info.get("operatingCashflow"),
            "total_debt": info.get("totalDebt"),
            "total_cash": info.get("totalCash"),
            "source": "yfinance",
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _fetch)


@tool
async def calculate_financial_ratios(ticker: str) -> dict[str, Any]:
    """
    Calculate comprehensive financial ratios from the latest statements.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Profitability, liquidity, solvency, valuation, and efficiency ratios.
    """

    def _fetch():
        stock = cached_yf_ticker(ticker)
        info = stock.info
        inc = stock.income_stmt
        bs = stock.balance_sheet

        ratios = {"ticker": ticker}

        # From yfinance info (pre-calculated)
        ratios["profitability"] = {
            "gross_margin": info.get("grossMargins"),
            "operating_margin": info.get("operatingMargins"),
            "net_margin": info.get("profitMargins"),
            "roe": info.get("returnOnEquity"),
            "roa": info.get("returnOnAssets"),
        }

        ratios["valuation"] = {
            "pe_trailing": info.get("trailingPE"),
            "pe_forward": info.get("forwardPE"),
            "peg_ratio": info.get("pegRatio"),
            "price_to_book": info.get("priceToBook"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "ev_to_revenue": info.get("enterpriseToRevenue"),
        }

        ratios["growth"] = {
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            "earnings_quarterly_growth": info.get("earningsQuarterlyGrowth"),
        }

        # Calculate from statements
        if bs is not None and not bs.empty:
            latest_bs = bs.iloc[:, 0]
            total_assets = latest_bs.get("Total Assets", 0)
            current_assets = latest_bs.get("Current Assets", 0)
            current_liabilities = latest_bs.get("Current Liabilities", 0)
            total_debt = latest_bs.get("Total Debt", 0)
            stockholder_equity = latest_bs.get("Stockholders Equity", 0)
            inventory = latest_bs.get("Inventory", 0)

            ratios["liquidity"] = {
                "current_ratio": round(current_assets / max(current_liabilities, 1), 2)
                if current_assets and current_liabilities else None,
                "quick_ratio": round(
                    (current_assets - (inventory or 0)) / max(current_liabilities, 1), 2
                )
                if current_assets and current_liabilities else None,
            }

            ratios["solvency"] = {
                "debt_to_equity": round(total_debt / max(stockholder_equity, 1), 2)
                if total_debt and stockholder_equity else None,
                "debt_to_assets": round(total_debt / max(total_assets, 1), 2)
                if total_debt and total_assets else None,
            }

        return ratios

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _fetch)


@tool
async def calculate_dcf_valuation(
    ticker: str,
    growth_rate: float = 0.10,
    terminal_growth: float = 0.025,
    discount_rate: float = 0.10,
    projection_years: int = 5,
) -> dict[str, Any]:
    """
    Perform Discounted Cash Flow (DCF) valuation.
    Args:
        ticker: Stock ticker symbol
        growth_rate: Projected FCF growth rate (default 10%)
        terminal_growth: Terminal growth rate (default 2.5%)
        discount_rate: WACC / discount rate (default 10%)
        projection_years: Number of years to project (default 5)
    Returns:
        DCF fair value, upside/downside, and sensitivity analysis.
    """

    def _calc():
        stock = cached_yf_ticker(ticker)
        info = stock.info
        cf = stock.cashflow

        if cf is None or cf.empty:
            return {"error": f"No cash flow data for {ticker}"}

        # Get Free Cash Flow
        latest_cf = cf.iloc[:, 0]
        operating_cf = latest_cf.get("Operating Cash Flow", 0)
        capex = abs(latest_cf.get("Capital Expenditure", 0))
        fcf = operating_cf - capex if operating_cf else 0

        if not fcf or fcf <= 0:
            fcf = info.get("freeCashflow", 0)

        if not fcf or fcf <= 0:
            return {"error": f"Cannot calculate DCF: FCF is {fcf}"}

        shares_outstanding = info.get("sharesOutstanding", 0)
        current_price = info.get("currentPrice", 0)
        total_debt = info.get("totalDebt", 0) or 0
        total_cash = info.get("totalCash", 0) or 0
        net_debt = total_debt - total_cash

        if not shares_outstanding or not current_price:
            return {"error": "Missing shares outstanding or current price"}

        # Project FCF
        projected_fcf = []
        for year in range(1, projection_years + 1):
            projected = fcf * (1 + growth_rate) ** year
            projected_fcf.append(projected)

        # Terminal Value
        terminal_value = (
            projected_fcf[-1] * (1 + terminal_growth)
        ) / (discount_rate - terminal_growth)

        # Discount back to present
        pv_fcf = sum(
            cf / (1 + discount_rate) ** (i + 1)
            for i, cf in enumerate(projected_fcf)
        )
        pv_terminal = terminal_value / (1 + discount_rate) ** projection_years

        enterprise_value = pv_fcf + pv_terminal
        equity_value = enterprise_value - net_debt
        fair_value_per_share = equity_value / shares_outstanding

        # Sensitivity analysis
        sensitivity = {}
        for dr in [discount_rate - 0.02, discount_rate, discount_rate + 0.02]:
            for tg in [terminal_growth - 0.01, terminal_growth, terminal_growth + 0.01]:
                if dr <= tg:
                    continue
                pv = sum(
                    projected_fcf[i] / (1 + dr) ** (i + 1) for i in range(len(projected_fcf))
                )
                tv = projected_fcf[-1] * (1 + tg) / (dr - tg)
                pv_tv = tv / (1 + dr) ** projection_years
                ev = pv + pv_tv
                fv = (ev - net_debt) / shares_outstanding
                sensitivity[f"dr={dr:.0%}_tg={tg:.1%}"] = round(fv, 2)

        return {
            "ticker": ticker,
            "fair_value_per_share": round(fair_value_per_share, 2),
            "current_price": round(current_price, 2),
            "upside_downside_pct": round((fair_value_per_share / current_price - 1) * 100, 2),
            "enterprise_value": round(enterprise_value / 1e9, 2),  # in billions
            "equity_value": round(equity_value / 1e9, 2),
            "base_fcf": round(fcf / 1e6, 2),  # in millions
            "projected_fcf_millions": [round(f / 1e6, 2) for f in projected_fcf],
            "terminal_value_billions": round(terminal_value / 1e9, 2),
            "assumptions": {
                "growth_rate": growth_rate,
                "terminal_growth": terminal_growth,
                "discount_rate": discount_rate,
                "projection_years": projection_years,
            },
            "sensitivity": sensitivity,
            "source": "yfinance + dcf_model",
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


@tool
async def fetch_sec_filings(
    ticker: str,
    filing_types: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Fetch recent SEC filings from EDGAR.
    Args:
        ticker: Stock ticker symbol
        filing_types: Types of filings to fetch (e.g., ['10-K', '10-Q', '8-K']). Default: all.
    Returns:
        List of recent SEC filings with dates, types, and URLs.
    """
    if filing_types is None:
        filing_types = ["10-K", "10-Q", "8-K"]

    # Get CIK number from SEC
    async with httpx.AsyncClient(
        timeout=15,
        headers={"User-Agent": "MAIS research@mais.ai"},
    ) as client:
        # H19: Removed dead efts.sec.gov request (response was never used)
        # Use company tickers JSON for CIK lookup
        try:
            tickers_resp = await client.get(
                "https://www.sec.gov/files/company_tickers.json"
            )
            tickers_resp.raise_for_status()
            tickers_data = tickers_resp.json()

            cik = None
            for entry in tickers_data.values():
                if entry.get("ticker", "").upper() == ticker.upper():
                    cik = str(entry["cik_str"]).zfill(10)
                    break

            if not cik:
                return {"error": f"CIK not found for {ticker}", "ticker": ticker}

            # Fetch submissions
            sub_resp = await client.get(
                f"https://data.sec.gov/submissions/CIK{cik}.json"
            )
            sub_resp.raise_for_status()
            sub_data = sub_resp.json()

        except Exception as e:
            return {"error": f"SEC EDGAR lookup failed: {e}", "ticker": ticker}

    filings = []
    recent = sub_data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    for i in range(min(len(forms), 50)):
        if filing_types and forms[i] not in filing_types:
            continue
        accession_clean = accessions[i].replace("-", "")
        filings.append({
            "form_type": forms[i],
            "filing_date": dates[i],
            "accession_number": accessions[i],
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{accession_clean}/{primary_docs[i]}",
        })

    return {
        "ticker": ticker,
        "cik": cik,
        "company_name": sub_data.get("name", ""),
        "filings_count": len(filings),
        "filings": filings[:20],
        "source": "sec_edgar",
    }


@tool
async def fetch_earnings_history(ticker: str) -> dict[str, Any]:
    """
    Fetch earnings history and surprises.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Quarterly earnings with actual vs estimate and surprise percentage.
    """

    def _fetch():
        stock = cached_yf_ticker(ticker)
        earnings = stock.earnings_history
        if earnings is not None and not earnings.empty:
            records = []
            for _, row in earnings.iterrows():
                records.append({
                    "quarter": str(row.get("Quarter", "")),
                    "eps_estimate": float(row["epsEstimate"]) if row.get("epsEstimate") else None,
                    "eps_actual": float(row["epsActual"]) if row.get("epsActual") else None,
                    "surprise_pct": float(row["surprisePercent"]) if row.get("surprisePercent") else None,
                })
            return records
        return []

    loop = asyncio.get_running_loop()
    records = await loop.run_in_executor(None, _fetch)

    beats = sum(1 for r in records if r.get("surprise_pct") and r["surprise_pct"] > 0)
    misses = sum(1 for r in records if r.get("surprise_pct") and r["surprise_pct"] < 0)

    return {
        "ticker": ticker,
        "quarters": records,
        "beat_count": beats,
        "miss_count": misses,
        "beat_ratio": round(beats / max(len(records), 1), 2),
        "source": "yfinance",
    }


FUNDAMENTALS_TOOLS = [
    fetch_financial_statements,
    fetch_company_profile,
    calculate_financial_ratios,
    calculate_dcf_valuation,
    fetch_sec_filings,
    fetch_earnings_history,
]
