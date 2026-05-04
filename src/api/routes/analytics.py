"""
Analytics API Routes — EDA, feature importance, sector/geographic returns.

Endpoints:
  GET /analytics/{ticker}/eda       — full EDA report (distribution, regime, ACF)
  GET /analytics/{ticker}/features  — top return drivers by correlation
  GET /analytics/{ticker}/summary   — investment return summary
  GET /analytics/market/heatmap     — cross-ticker correlation matrix
  GET /analytics/market/live-tickers — live price + 1d change for homepage ticker strip
  GET /analytics/sectors/returns    — sector ETF performance breakdown
  GET /analytics/tickers/compare    — multi-ticker return comparison
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from src.core.error_sanitizer import sanitize_error_message

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics")

TICKER_PATTERN = re.compile(r"^\$?[A-Z]{1,5}([.-][A-Z]{1,2})?$", re.IGNORECASE)

DEFAULT_WATCHLIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "BRK-B", "SPY"]


def _validate_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise HTTPException(status_code=400, detail=f"Invalid ticker: {ticker}")
    return ticker


def _get_pipeline():
    from src.data.pipeline import FinancialDataPipeline
    return FinancialDataPipeline()


# ── Per-Ticker EDA ────────────────────────────────────────────────


@router.get("/{ticker}/eda")
async def get_ticker_eda(
    ticker: str,
    period: str = Query(default="2y", regex=r"^\d+(d|mo|y)$"),
):
    """
    Full exploratory data analysis for a ticker:
    return distribution, autocorrelation, volatility regimes, price series.
    """
    ticker = _validate_ticker(ticker)
    try:
        from src.analytics.eda import MarketEDA
        import asyncio

        pipeline = _get_pipeline()
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, pipeline.fetch_ohlcv, ticker, period)

        if data.empty:
            raise HTTPException(status_code=404, detail=f"No price data for {ticker}")

        data = pipeline.clean(data)
        eda = MarketEDA(data, ticker=ticker)
        return eda.full_report()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"EDA failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/{ticker}/features")
async def get_ticker_features(
    ticker: str,
    period: str = Query(default="2y", regex=r"^\d+(d|mo|y)$"),
    top_n: int = Query(default=20, ge=5, le=50),
    horizon: int = Query(default=5, ge=1, le=30, description="Prediction horizon in days"),
):
    """
    Top return drivers by statistical correlation analysis.
    Shows which features most strongly predict forward returns.
    """
    ticker = _validate_ticker(ticker)
    try:
        import asyncio
        from src.analytics.feature_importance import ReturnDriverAnalyzer
        from src.ml.features import FeatureEngineer

        pipeline = _get_pipeline()
        loop = asyncio.get_running_loop()

        def _compute():
            data = pipeline.fetch_ohlcv(ticker, period)
            if data.empty:
                return None
            data = pipeline.clean(data)
            if len(data) < 60:
                return None
            fe = FeatureEngineer(lookback_window=60, prediction_horizon=horizon)
            features, _ = fe.build_features(data, inference=True)
            analyzer = ReturnDriverAnalyzer(prediction_horizon=horizon)
            return analyzer.analyze(features, data["Close"], top_n=top_n)

        result = await loop.run_in_executor(None, _compute)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Insufficient data for {ticker}")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Feature analysis failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/{ticker}/summary")
async def get_ticker_summary(
    ticker: str,
    period: str = Query(default="2y", regex=r"^\d+(d|mo|y)$"),
):
    """
    Comprehensive investment return summary for a single ticker:
    returns, risk metrics, sector, geography, current price.
    """
    ticker = _validate_ticker(ticker)
    try:
        import asyncio
        pipeline = _get_pipeline()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, pipeline.summarize, ticker, period)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Summary failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── Cross-Ticker Analysis ─────────────────────────────────────────


@router.get("/market/live-tickers")
async def get_live_tickers():
    """
    Current price + 1-day change for the homepage ticker strip.
    Uses cached_yf_history with 5-minute TTL — no auth required.
    """
    import asyncio
    from src.core.market_data_cache import cached_yf_history

    STRIP_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "BTC-USD", "GLD", "^VIX"]

    def _fetch_one(symbol: str) -> dict | None:
        try:
            df = cached_yf_history(symbol, period="5d", interval="1d")
            if df is None or len(df) < 2:
                return None
            close = df["Close"].dropna()
            if len(close) < 2:
                return None
            price = round(float(close.iloc[-1]), 2)
            prev = round(float(close.iloc[-2]), 2)
            change_pct = round((price - prev) / prev * 100, 2) if prev != 0 else 0.0
            return {
                "symbol": symbol.replace("-USD", ""),
                "price": price,
                "change": f"{'+' if change_pct >= 0 else ''}{change_pct}%",
                "up": change_pct >= 0,
            }
        except Exception:
            return None

    import concurrent.futures
    loop = asyncio.get_running_loop()

    # Fetch all tickers in parallel with a hard 8-second wall-clock cap
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(STRIP_TICKERS)) as pool:
        futures = {pool.submit(_fetch_one, s): s for s in STRIP_TICKERS}
        done, _ = await loop.run_in_executor(
            None,
            lambda: concurrent.futures.wait(futures, timeout=8),
        )

    results = []
    for future in futures:
        if future in done:
            result = future.result()
            if result:
                results.append(result)

    return results


@router.get("/market/heatmap")
async def get_correlation_heatmap(
    tickers: Optional[str] = Query(
        default=None,
        description="Comma-separated tickers. Defaults to major tech+market.",
    ),
    period: str = Query(default="1y", regex=r"^\d+(d|mo|y)$"),
    method: str = Query(default="pearson", regex=r"^(pearson|spearman)$"),
):
    """
    Cross-ticker correlation matrix for the heatmap chart.
    """
    ticker_list = (
        [t.strip().upper() for t in tickers.split(",") if t.strip()]
        if tickers else DEFAULT_WATCHLIST
    )

    try:
        import asyncio
        from src.analytics.eda import compute_correlation_matrix

        pipeline = _get_pipeline()
        loop = asyncio.get_running_loop()

        dataset = await loop.run_in_executor(None, pipeline.build_dataset, ticker_list, period, False)
        if dataset.empty:
            raise HTTPException(status_code=404, detail="No data available for requested tickers")

        result = compute_correlation_matrix(dataset, method=method)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Heatmap failed: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/sectors/returns")
async def get_sector_returns(
    period: str = Query(default="1y", regex=r"^\d+(d|mo|y)$"),
):
    """
    Sector ETF performance breakdown for the sector chart.
    Returns performance sorted best→worst.
    """
    try:
        import asyncio
        pipeline = _get_pipeline()
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, pipeline.get_sector_returns, period)
        return {
            "period": period,
            "sectors": results,
            "chart_data": {
                "labels": [s["sector"] for s in results],
                "returns": [s["total_return_pct"] for s in results],
                "sharpe_ratios": [s["sharpe_ratio"] for s in results],
                "volatilities": [s["volatility_pct"] for s in results],
            },
        }
    except Exception as e:
        logger.error(f"Sector returns failed: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/tickers/compare")
async def compare_tickers(
    tickers: str = Query(
        default="AAPL,MSFT,GOOGL,AMZN,NVDA",
        description="Comma-separated tickers to compare",
    ),
    period: str = Query(default="1y", regex=r"^\d+(d|mo|y)$"),
):
    """
    Multi-ticker return comparison for the asset performance chart.
    """
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not ticker_list:
        raise HTTPException(status_code=400, detail="No valid tickers provided")

    try:
        import asyncio
        from src.analytics.investment_returns import ReturnAnalyzer

        pipeline = _get_pipeline()
        analyzer = ReturnAnalyzer(pipeline=pipeline)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, analyzer.multi_ticker_summary, ticker_list, period
        )
        return result
    except Exception as e:
        logger.error(f"Ticker comparison failed: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/geographic/returns")
async def get_geographic_returns(
    tickers: Optional[str] = Query(
        default=None,
        description="Comma-separated tickers. Defaults to major index proxies.",
    ),
    period: str = Query(default="1y", regex=r"^\d+(d|mo|y)$"),
):
    """
    Geographic return distribution for the map/bar chart.
    """
    ticker_list = (
        [t.strip().upper() for t in tickers.split(",") if t.strip()]
        if tickers
        else ["SPY", "EWJ", "EWG", "EWU", "EWC", "EWA", "MCHI", "EWZ", "EWY", "EWI"]
    )

    try:
        import asyncio
        from src.analytics.investment_returns import ReturnAnalyzer

        pipeline = _get_pipeline()
        analyzer = ReturnAnalyzer(pipeline=pipeline)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, analyzer.geographic_returns, ticker_list, period
        )
        return result
    except Exception as e:
        logger.error(f"Geographic returns failed: {e}")
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
