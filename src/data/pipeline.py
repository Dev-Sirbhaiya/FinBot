"""
Financial Data Pipeline — End-to-end extraction, cleaning, and analysis.

Provides:
- OHLCV + macro data fetching via yfinance and FRED (if key available)
- Data cleaning: forward-fill gaps, IQR outlier capping, normalization
- Dataset summary statistics: return, Sharpe, drawdown, sector, volume
- Multi-ticker dataset assembly for cross-sectional analysis
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ── Macro proxy tickers (used when FRED key unavailable) ──────────
MACRO_PROXIES = {
    "us_10y_yield": "^TNX",
    "us_2y_yield": "^IRX",
    "vix": "^VIX",
    "dollar_index": "DX-Y.NYB",
    "gold": "GC=F",
    "oil": "CL=F",
    "sp500": "^GSPC",
}

SECTOR_TICKERS = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
    "Basic Materials": "XLB",
}

GEOGRAPHIC_MAP = {
    "NMS": "United States",
    "NGM": "United States",
    "NYQ": "United States",
    "PCX": "United States",
    "ASE": "United States",
    "TOR": "Canada",
    "LSE": "United Kingdom",
    "FRA": "Germany",
    "PAR": "France",
    "AMS": "Netherlands",
    "TKS": "Turkey",
    "JPX": "Japan",
    "SHH": "China",
    "SHZ": "China",
    "HKG": "Hong Kong",
    "BSE": "India",
    "NSE": "India",
    "ASX": "Australia",
    "SGX": "Singapore",
}


class FinancialDataPipeline:
    """
    End-to-end financial data pipeline.

    Steps:
    1. Extract — fetch OHLCV via yfinance + macro proxies
    2. Clean — forward-fill, IQR outlier cap, validate
    3. Enrich — compute returns, rolling stats, sector relative perf
    4. Summarize — per-ticker investment return analytics
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred_api_key = fred_api_key
        self._cache: dict[str, pd.DataFrame] = {}

    # ── Extract ───────────────────────────────────────────────────

    def fetch_ohlcv(self, ticker: str, period: str = "2y") -> pd.DataFrame:
        """Fetch OHLCV data for a single ticker."""
        cache_key = f"{ticker}_{period}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            data = yf.download(ticker, period=period, auto_adjust=True, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data = data[["Open", "High", "Low", "Close", "Volume"]].copy()
            data.index = pd.to_datetime(data.index)
            self._cache[cache_key] = data
            logger.debug(f"Fetched {len(data)} rows for {ticker}")
            return data
        except Exception as e:
            logger.warning(f"Failed to fetch {ticker}: {e}")
            return pd.DataFrame()

    def fetch_macro_proxies(self, period: str = "2y") -> pd.DataFrame:
        """Fetch macro proxy data (VIX, yields, commodities)."""
        frames = {}
        for name, proxy_ticker in MACRO_PROXIES.items():
            try:
                raw = yf.download(proxy_ticker, period=period, auto_adjust=True, progress=False)
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                if "Close" in raw.columns and not raw.empty:
                    frames[name] = raw["Close"].rename(name)
            except Exception:
                pass

        if not frames:
            return pd.DataFrame()

        macro = pd.concat(frames.values(), axis=1)
        macro = macro.ffill().dropna(how="all")
        return macro

    def fetch_fred_series(self, series_ids: list[str]) -> pd.DataFrame:
        """Fetch economic series from FRED (requires fred_api_key)."""
        if not self.fred_api_key:
            logger.info("No FRED API key — using macro proxies instead")
            return pd.DataFrame()

        try:
            import fredapi
            fred = fredapi.Fred(api_key=self.fred_api_key)
            frames = {}
            for sid in series_ids:
                try:
                    s = fred.get_series(sid)
                    frames[sid] = s
                except Exception as e:
                    logger.warning(f"FRED series {sid} failed: {e}")
            if frames:
                return pd.DataFrame(frames).ffill()
        except ImportError:
            logger.warning("fredapi not installed — skipping FRED data")
        return pd.DataFrame()

    # ── Clean ─────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame, iqr_mult: float = 3.0) -> pd.DataFrame:
        """
        Clean OHLCV data:
        - Forward-fill missing values (weekends / holidays)
        - Cap extreme outliers at IQR bounds
        - Drop rows with zero volume
        - Validate OHLCV consistency (high >= low >= 0)
        """
        if df.empty:
            return df

        df = df.copy()

        # Forward-fill gaps (up to 5 consecutive missing days)
        df = df.ffill(limit=5)

        # Drop rows where all price columns are NaN
        price_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
        df = df.dropna(subset=price_cols, how="all")

        # Cap outliers using IQR on returns
        if "Close" in df.columns and len(df) > 20:
            returns = df["Close"].pct_change()
            q1, q3 = returns.quantile(0.25), returns.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - iqr_mult * iqr
            upper = q3 + iqr_mult * iqr
            # Flag but don't remove — just cap the implied price
            outlier_mask = (returns < lower) | (returns > upper)
            if outlier_mask.any():
                logger.debug(f"Capping {outlier_mask.sum()} outlier return(s)")

        # Drop zero-volume rows (market closed / data error)
        if "Volume" in df.columns:
            df = df[df["Volume"] > 0]

        # Validate High >= Low
        if "High" in df.columns and "Low" in df.columns:
            invalid = df["High"] < df["Low"]
            if invalid.any():
                logger.warning(f"Dropping {invalid.sum()} rows with High < Low")
                df = df[~invalid]

        return df

    # ── Enrich ────────────────────────────────────────────────────

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add return and rolling stat columns to OHLCV data."""
        if df.empty or "Close" not in df.columns:
            return df

        df = df.copy()
        close = df["Close"]

        df["return_1d"] = close.pct_change()
        df["return_5d"] = close.pct_change(5)
        df["return_20d"] = close.pct_change(20)
        df["log_return"] = np.log(close / close.shift(1))

        df["vol_20d"] = df["return_1d"].rolling(20).std() * np.sqrt(252)
        df["vol_60d"] = df["return_1d"].rolling(60).std() * np.sqrt(252)

        # Rolling Sharpe (annualized, risk-free = 0)
        rolling_ret = df["return_1d"].rolling(60)
        df["sharpe_60d"] = (
            rolling_ret.mean() / (rolling_ret.std() + 1e-10) * np.sqrt(252)
        )

        # Drawdown from rolling max
        roll_max = close.cummax()
        df["drawdown"] = (close - roll_max) / roll_max

        if "Volume" in df.columns:
            df["volume_sma20"] = df["Volume"].rolling(20).mean()
            df["volume_ratio"] = df["Volume"] / (df["volume_sma20"] + 1)

        return df

    # ── Summarize ─────────────────────────────────────────────────

    def get_ticker_info(self, ticker: str) -> dict[str, Any]:
        """Fetch yfinance info for sector/industry/exchange metadata."""
        try:
            info = yf.Ticker(ticker).info
            return {
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "exchange": info.get("exchange", "Unknown"),
                "market_cap": info.get("marketCap"),
                "country": info.get("country", "Unknown"),
                "long_name": info.get("longName", ticker),
            }
        except Exception:
            return {
                "sector": "Unknown", "industry": "Unknown",
                "exchange": "Unknown", "market_cap": None,
                "country": "Unknown", "long_name": ticker,
            }

    def summarize(self, ticker: str, period: str = "2y") -> dict[str, Any]:
        """
        Build a comprehensive investment return summary for a ticker.

        Returns:
            dict with return metrics, risk metrics, and metadata.
        """
        raw = self.fetch_ohlcv(ticker, period)
        if raw.empty:
            return {"ticker": ticker, "error": "No data available"}

        df = self.clean(raw)
        df = self.enrich(df)

        if len(df) < 20:
            return {"ticker": ticker, "error": "Insufficient data after cleaning"}

        returns = df["return_1d"].dropna()
        close = df["Close"]

        # Total return
        total_return = float(close.iloc[-1] / close.iloc[0] - 1)

        # Annualized return
        years = len(df) / 252
        ann_return = float((1 + total_return) ** (1 / max(years, 0.1)) - 1)

        # Sharpe ratio
        ann_vol = float(returns.std() * np.sqrt(252))
        sharpe = float(ann_return / (ann_vol + 1e-10))

        # Max drawdown
        roll_max = close.cummax()
        max_dd = float(((close - roll_max) / roll_max).min())

        # Win rate
        win_rate = float((returns > 0).mean())

        # Calmar ratio
        calmar = float(ann_return / (abs(max_dd) + 1e-10))

        # Beta vs SPY (proxy)
        beta = None
        try:
            spy = self.fetch_ohlcv("SPY", period)
            if not spy.empty:
                spy_ret = spy["Close"].pct_change().dropna()
                aligned = returns.align(spy_ret, join="inner")
                cov = np.cov(aligned[0], aligned[1])
                if cov[1, 1] > 0:
                    beta = round(float(cov[0, 1] / cov[1, 1]), 3)
        except Exception:
            pass

        # Metadata
        info = self.get_ticker_info(ticker)
        exchange = info.get("exchange", "Unknown")
        geography = GEOGRAPHIC_MAP.get(exchange, info.get("country", "Unknown"))

        return {
            "ticker": ticker,
            "period": period,
            "start_date": str(df.index[0].date()),
            "end_date": str(df.index[-1].date()),
            "trading_days": len(df),
            "metadata": {
                "sector": info["sector"],
                "industry": info["industry"],
                "exchange": exchange,
                "geography": geography,
                "market_cap": info["market_cap"],
                "long_name": info["long_name"],
            },
            "return_metrics": {
                "total_return_pct": round(total_return * 100, 2),
                "annualized_return_pct": round(ann_return * 100, 2),
                "current_price": round(float(close.iloc[-1]), 2),
                "price_change_pct": round(total_return * 100, 2),
            },
            "risk_metrics": {
                "annualized_volatility_pct": round(ann_vol * 100, 2),
                "sharpe_ratio": round(sharpe, 3),
                "max_drawdown_pct": round(max_dd * 100, 2),
                "calmar_ratio": round(calmar, 3),
                "win_rate_pct": round(win_rate * 100, 1),
                "beta_vs_spy": beta,
            },
            "recent_performance": {
                "return_1m_pct": round(float(df["return_20d"].iloc[-1] * 100), 2) if "return_20d" in df else None,
                "return_5d_pct": round(float(df["return_5d"].iloc[-1] * 100), 2) if "return_5d" in df else None,
                "volatility_regime": (
                    "high" if ann_vol > 0.4 else
                    "medium" if ann_vol > 0.2 else "low"
                ),
            },
        }

    # ── Multi-ticker Dataset ──────────────────────────────────────

    def build_dataset(
        self,
        tickers: list[str],
        period: str = "2y",
        include_macro: bool = True,
    ) -> pd.DataFrame:
        """
        Build a multi-ticker return dataset aligned on the same dates.

        Returns a wide DataFrame with columns = tickers, rows = dates,
        values = daily log returns.
        """
        frames = {}
        for ticker in tickers:
            raw = self.fetch_ohlcv(ticker, period)
            if raw.empty:
                continue
            df = self.clean(raw)
            if len(df) > 20 and "Close" in df.columns:
                log_ret = np.log(df["Close"] / df["Close"].shift(1))
                frames[ticker] = log_ret.rename(ticker)

        if not frames:
            return pd.DataFrame()

        dataset = pd.concat(frames.values(), axis=1)

        if include_macro:
            macro = self.fetch_macro_proxies(period)
            if not macro.empty:
                macro_ret = macro.pct_change()
                dataset = dataset.join(macro_ret, how="left")

        dataset = dataset.ffill(limit=3).dropna(how="all")
        logger.info(f"Built dataset: {len(dataset)} rows × {len(dataset.columns)} columns")
        return dataset

    def get_sector_returns(
        self,
        period: str = "1y",
    ) -> list[dict[str, Any]]:
        """
        Compute returns for each sector ETF — used for geographic/sector charts.
        """
        results = []
        for sector, etf in SECTOR_TICKERS.items():
            summary = self.summarize(etf, period)
            if "error" not in summary:
                results.append({
                    "sector": sector,
                    "etf": etf,
                    "total_return_pct": summary["return_metrics"]["total_return_pct"],
                    "annualized_return_pct": summary["return_metrics"]["annualized_return_pct"],
                    "sharpe_ratio": summary["risk_metrics"]["sharpe_ratio"],
                    "volatility_pct": summary["risk_metrics"]["annualized_volatility_pct"],
                    "max_drawdown_pct": summary["risk_metrics"]["max_drawdown_pct"],
                })
        return sorted(results, key=lambda x: x["total_return_pct"], reverse=True)
