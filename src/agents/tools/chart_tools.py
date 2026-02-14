"""
Chart generation tools using Plotly.
Generates candlestick charts, indicator charts, heatmaps as PNG bytes.
"""

from __future__ import annotations

import asyncio
import io
import logging
from typing import Any, Optional

import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import ta as ta_lib
from plotly.subplots import make_subplots
from langchain_core.tools import tool

from src.core.market_data_cache import cached_yf_history

logger = logging.getLogger(__name__)


def _add_indicator_trace(
    fig: go.Figure,
    data: pd.DataFrame,
    indicator: str,
    row: int = 1,
    col: int = 1,
) -> None:
    """Add a technical indicator trace to the figure."""
    close = data["Close"]
    high = data["High"]
    low = data["Low"]

    if indicator == "sma_20":
        fig.add_trace(go.Scatter(x=data.index, y=close.rolling(20).mean(),
                                  name="SMA 20", line=dict(color="orange", width=1)), row=row, col=col)
    elif indicator == "sma_50":
        fig.add_trace(go.Scatter(x=data.index, y=close.rolling(50).mean(),
                                  name="SMA 50", line=dict(color="blue", width=1)), row=row, col=col)
    elif indicator == "sma_200":
        fig.add_trace(go.Scatter(x=data.index, y=close.rolling(200).mean(),
                                  name="SMA 200", line=dict(color="red", width=1.5)), row=row, col=col)
    elif indicator == "ema_12":
        fig.add_trace(go.Scatter(x=data.index, y=close.ewm(span=12).mean(),
                                  name="EMA 12", line=dict(color="cyan", width=1, dash="dash")), row=row, col=col)
    elif indicator == "ema_26":
        fig.add_trace(go.Scatter(x=data.index, y=close.ewm(span=26).mean(),
                                  name="EMA 26", line=dict(color="magenta", width=1, dash="dash")), row=row, col=col)
    elif indicator == "bollinger_bands":
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        fig.add_trace(go.Scatter(x=data.index, y=bb_mid + 2 * bb_std,
                                  name="BB Upper", line=dict(color="gray", width=0.5)), row=row, col=col)
        fig.add_trace(go.Scatter(x=data.index, y=bb_mid - 2 * bb_std,
                                  name="BB Lower", line=dict(color="gray", width=0.5),
                                  fill="tonexty", fillcolor="rgba(128,128,128,0.1)"), row=row, col=col)


@tool
async def generate_candlestick_chart(
    ticker: str,
    period: str = "6mo",
    indicators: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Generate a candlestick chart with optional technical indicators as a PNG image.
    Args:
        ticker: Stock ticker symbol
        period: Data period (1mo, 3mo, 6mo, 1y)
        indicators: List of indicators to overlay (sma_20, sma_50, sma_200, ema_12, ema_26, bollinger_bands)
    Returns:
        Chart metadata and base64-encoded PNG image bytes.
    """
    if indicators is None:
        indicators = ["sma_20", "sma_50", "sma_200", "bollinger_bands"]

    def _generate():
        data = cached_yf_history(ticker, period=period)
        if data.empty:
            return None, None

        # Create figure with subplots: candlestick + volume
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.75, 0.25],
            subplot_titles=[f"{ticker} - Price Action", "Volume"],
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"],
            name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ), row=1, col=1)

        # Add indicators
        for ind in indicators:
            try:
                _add_indicator_trace(fig, data, ind, row=1, col=1)
            except Exception as e:
                logger.debug(f"Indicator {ind} failed: {e}")

        # Volume bars
        colors = ["#26a69a" if c >= o else "#ef5350"
                   for c, o in zip(data["Close"], data["Open"])]
        fig.add_trace(go.Bar(
            x=data.index, y=data["Volume"],
            marker_color=colors, name="Volume",
            showlegend=False,
        ), row=2, col=1)

        fig.update_layout(
            title=f"{ticker} Technical Chart",
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            height=800, width=1200,
            font=dict(size=12),
            showlegend=True,
            legend=dict(x=0.01, y=0.99),
        )

        img_bytes = fig.to_image(format="png", scale=2)
        return img_bytes, {
            "bars": len(data),
            "date_range": f"{data.index[0].date()} to {data.index[-1].date()}",
            "latest_close": round(float(data["Close"].iloc[-1]), 2),
        }

    loop = asyncio.get_running_loop()
    img_bytes, meta = await loop.run_in_executor(None, _generate)

    if img_bytes is None:
        return {"error": f"No chart data for {ticker}"}

    return {
        "ticker": ticker,
        "chart_type": "candlestick",
        "period": period,
        "indicators": indicators,
        "image_base64": base64.b64encode(img_bytes).decode(),
        "image_size_bytes": len(img_bytes),
        "metadata": meta,
    }


@tool
async def generate_indicator_chart(
    ticker: str,
    period: str = "6mo",
) -> dict[str, Any]:
    """
    Generate a multi-panel indicator chart (RSI, MACD, Volume).
    Args:
        ticker: Stock ticker symbol
        period: Data period
    Returns:
        Indicator chart as base64 PNG.
    """
    def _generate():
        data = cached_yf_history(ticker, period=period)
        if data.empty:
            return None

        close = data["Close"]

        fig = make_subplots(
            rows=4, cols=1, shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.4, 0.2, 0.2, 0.2],
            subplot_titles=[f"{ticker} Price", "RSI (14)", "MACD", "Volume"],
        )

        # Price
        fig.add_trace(go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"], name="Price",
        ), row=1, col=1)

        # RSI
        rsi = ta_lib.momentum.RSIIndicator(close, window=14).rsi()
        fig.add_trace(go.Scatter(x=data.index, y=rsi, name="RSI",
                                  line=dict(color="purple")), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

        # MACD
        macd_ind = ta_lib.trend.MACD(close)
        fig.add_trace(go.Scatter(x=data.index, y=macd_ind.macd(), name="MACD",
                                  line=dict(color="blue")), row=3, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=macd_ind.macd_signal(), name="Signal",
                                  line=dict(color="orange")), row=3, col=1)
        macd_hist = macd_ind.macd_diff()
        colors = ["green" if v >= 0 else "red" for v in macd_hist]
        fig.add_trace(go.Bar(x=data.index, y=macd_hist, name="Histogram",
                              marker_color=colors), row=3, col=1)

        # Volume
        fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume",
                              marker_color="rgba(100,100,200,0.5)"), row=4, col=1)

        fig.update_layout(
            template="plotly_dark", height=1000, width=1200,
            xaxis_rangeslider_visible=False, showlegend=False,
        )

        return fig.to_image(format="png", scale=2)

    loop = asyncio.get_running_loop()
    img_bytes = await loop.run_in_executor(None, _generate)

    if img_bytes is None:
        return {"error": f"No data for {ticker}"}

    return {
        "ticker": ticker,
        "chart_type": "indicators",
        "period": period,
        "panels": ["price", "rsi", "macd", "volume"],
        "image_base64": base64.b64encode(img_bytes).decode(),
        "image_size_bytes": len(img_bytes),
    }


@tool
async def generate_correlation_heatmap(
    tickers: list[str],
    period: str = "1y",
) -> dict[str, Any]:
    """
    Generate a correlation heatmap between multiple tickers.
    Args:
        tickers: List of ticker symbols
        period: Data period
    Returns:
        Correlation matrix and heatmap image.
    """
    def _generate():
        data = {}
        for t in tickers:
            hist = cached_yf_history(t, period=period)
            if not hist.empty:
                data[t] = hist["Close"]

        if len(data) < 2:
            return None, None

        df = pd.DataFrame(data).pct_change().dropna()
        corr = df.corr()

        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu_r",
            zmin=-1, zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 12},
        ))

        fig.update_layout(
            title="Correlation Matrix",
            template="plotly_dark",
            height=600, width=700,
        )

        img_bytes = fig.to_image(format="png", scale=2)
        return img_bytes, corr.to_dict()

    loop = asyncio.get_running_loop()
    img_bytes, corr_data = await loop.run_in_executor(None, _generate)

    if img_bytes is None:
        return {"error": "Not enough data for correlation"}

    return {
        "tickers": tickers,
        "chart_type": "correlation_heatmap",
        "correlation_matrix": corr_data,
        "image_base64": base64.b64encode(img_bytes).decode(),
    }


CHART_TOOLS = [generate_candlestick_chart, generate_indicator_chart, generate_correlation_heatmap]
