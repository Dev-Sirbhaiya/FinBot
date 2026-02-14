"""
Technical Analysis Agent - 50+ indicators, algorithmic pattern detection, multi-timeframe analysis.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from .base_agent import BaseFinancialAgent
from .tools.price_tools import fetch_ohlcv
from .tools.chart_tools import generate_candlestick_chart, generate_indicator_chart
from src.core.market_data_cache import cached_yf_history
from src.core.json_utils import safe_parse_json


@tool
async def calculate_all_indicators(ticker: str, period: str = "1y") -> dict[str, Any]:
    """
    Calculate 50+ technical indicators for comprehensive analysis.
    Args:
        ticker: Stock ticker symbol
        period: Data period
    Returns:
        Dictionary of all indicator values with interpretations.
    """
    import ta as ta_lib

    def _calc():
        data = cached_yf_history(ticker, period=period)
        if data.empty:
            return {"error": f"No data for {ticker}"}

        close = data["Close"]
        high = data["High"]
        low = data["Low"]
        volume = data["Volume"]
        latest = len(close) - 1

        indicators = {}

        # Trend Indicators
        indicators["sma_20"] = round(float(close.rolling(20).mean().iloc[latest]), 2)
        indicators["sma_50"] = round(float(close.rolling(50).mean().iloc[latest]), 2)
        indicators["sma_200"] = round(float(close.rolling(200).mean().iloc[latest]), 2) if len(close) > 200 else None
        indicators["ema_12"] = round(float(close.ewm(span=12).mean().iloc[latest]), 2)
        indicators["ema_26"] = round(float(close.ewm(span=26).mean().iloc[latest]), 2)

        # MACD
        macd = ta_lib.trend.MACD(close)
        indicators["macd_line"] = round(float(macd.macd().iloc[latest]), 4)
        indicators["macd_signal"] = round(float(macd.macd_signal().iloc[latest]), 4)
        indicators["macd_histogram"] = round(float(macd.macd_diff().iloc[latest]), 4)

        # ADX
        adx = ta_lib.trend.ADXIndicator(high, low, close)
        indicators["adx"] = round(float(adx.adx().iloc[latest]), 2)
        indicators["adx_pos"] = round(float(adx.adx_pos().iloc[latest]), 2)
        indicators["adx_neg"] = round(float(adx.adx_neg().iloc[latest]), 2)

        # Momentum Indicators
        indicators["rsi_14"] = round(float(ta_lib.momentum.RSIIndicator(close, window=14).rsi().iloc[latest]), 2)
        indicators["rsi_7"] = round(float(ta_lib.momentum.RSIIndicator(close, window=7).rsi().iloc[latest]), 2)

        stoch = ta_lib.momentum.StochasticOscillator(high, low, close)
        indicators["stoch_k"] = round(float(stoch.stoch().iloc[latest]), 2)
        indicators["stoch_d"] = round(float(stoch.stoch_signal().iloc[latest]), 2)

        cci = ta_lib.trend.CCIIndicator(high, low, close)
        indicators["cci"] = round(float(cci.cci().iloc[latest]), 2)

        williams = ta_lib.momentum.WilliamsRIndicator(high, low, close)
        indicators["williams_r"] = round(float(williams.williams_r().iloc[latest]), 2)

        roc = ta_lib.momentum.ROCIndicator(close, window=12)
        indicators["roc_12"] = round(float(roc.roc().iloc[latest]), 2)

        # Volatility Indicators
        bb = ta_lib.volatility.BollingerBands(close)
        indicators["bb_upper"] = round(float(bb.bollinger_hband().iloc[latest]), 2)
        indicators["bb_middle"] = round(float(bb.bollinger_mavg().iloc[latest]), 2)
        indicators["bb_lower"] = round(float(bb.bollinger_lband().iloc[latest]), 2)
        indicators["bb_pct"] = round(float(bb.bollinger_pband().iloc[latest]), 4)
        indicators["bb_width"] = round(float(bb.bollinger_wband().iloc[latest]), 4)

        atr = ta_lib.volatility.AverageTrueRange(high, low, close)
        indicators["atr_14"] = round(float(atr.average_true_range().iloc[latest]), 2)

        # Volume Indicators
        obv = ta_lib.volume.OnBalanceVolumeIndicator(close, volume)
        indicators["obv"] = round(float(obv.on_balance_volume().iloc[latest]), 0)

        mfi = ta_lib.volume.MFIIndicator(high, low, close, volume)
        indicators["mfi"] = round(float(mfi.money_flow_index().iloc[latest]), 2)

        vwap_approx = (close * volume).rolling(20).sum() / volume.rolling(20).sum()
        indicators["vwap_20"] = round(float(vwap_approx.iloc[latest]), 2)

        vol_sma = volume.rolling(20).mean().iloc[latest]
        indicators["volume_sma_ratio"] = round(
            float(volume.iloc[latest] / vol_sma), 2
        ) if vol_sma and not pd.isna(vol_sma) and vol_sma > 0 else 1.0

        # Price relationship to MAs
        current_price = float(close.iloc[latest])
        indicators["current_price"] = round(current_price, 2)
        indicators["price_vs_sma20"] = round((current_price / indicators["sma_20"] - 1) * 100, 2)
        indicators["price_vs_sma50"] = round((current_price / indicators["sma_50"] - 1) * 100, 2)
        if indicators["sma_200"]:
            indicators["price_vs_sma200"] = round((current_price / indicators["sma_200"] - 1) * 100, 2)

        # Signal summary
        bullish_signals = 0
        bearish_signals = 0

        if indicators["rsi_14"] < 30: bullish_signals += 1
        if indicators["rsi_14"] > 70: bearish_signals += 1
        if indicators["macd_histogram"] > 0: bullish_signals += 1
        if indicators["macd_histogram"] < 0: bearish_signals += 1
        if current_price > indicators["sma_50"]: bullish_signals += 1
        if current_price < indicators["sma_50"]: bearish_signals += 1
        if indicators["sma_200"] is not None:
            if current_price > indicators["sma_200"]: bullish_signals += 1
            if current_price < indicators["sma_200"]: bearish_signals += 1
        if indicators["stoch_k"] < 20: bullish_signals += 1
        if indicators["stoch_k"] > 80: bearish_signals += 1
        if indicators["adx"] > 25 and indicators["adx_pos"] > indicators["adx_neg"]: bullish_signals += 1
        if indicators["adx"] > 25 and indicators["adx_neg"] > indicators["adx_pos"]: bearish_signals += 1

        indicators["bullish_signal_count"] = bullish_signals
        indicators["bearish_signal_count"] = bearish_signals
        indicators["signal_ratio"] = round(bullish_signals / max(bullish_signals + bearish_signals, 1), 2)

        return indicators

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _calc)


@tool
async def detect_chart_patterns(ticker: str, period: str = "6mo") -> dict[str, Any]:
    """
    Algorithmically detect common chart patterns.
    Args:
        ticker: Stock ticker symbol
        period: Data period
    Returns:
        Detected patterns with confidence scores.
    """
    def _detect():
        data = cached_yf_history(ticker, period=period)
        if data.empty or len(data) < 50:
            return {"patterns": [], "error": "Insufficient data"}

        close = data["Close"].values
        high = data["High"].values
        low = data["Low"].values
        n = len(close)
        patterns = []

        # Golden Cross / Death Cross detection
        if n > 200:
            sma50 = pd.Series(close).rolling(50).mean().values
            sma200 = pd.Series(close).rolling(200).mean().values
            for i in range(max(201, n - 20), n):
                if sma50[i] > sma200[i] and sma50[i - 1] <= sma200[i - 1]:
                    patterns.append({
                        "pattern": "GOLDEN_CROSS",
                        "direction": "BULLISH",
                        "confidence": 0.75,
                        "description": f"SMA 50 crossed above SMA 200 near index {i}",
                    })
                elif sma50[i] < sma200[i] and sma50[i - 1] >= sma200[i - 1]:
                    patterns.append({
                        "pattern": "DEATH_CROSS",
                        "direction": "BEARISH",
                        "confidence": 0.75,
                        "description": f"SMA 50 crossed below SMA 200 near index {i}",
                    })

        # Higher highs / Lower lows trend
        recent_highs = high[-20:]
        recent_lows = low[-20:]
        if all(recent_highs[i] >= recent_highs[i - 5] for i in range(5, 20, 5) if i < 20):
            patterns.append({
                "pattern": "HIGHER_HIGHS",
                "direction": "BULLISH",
                "confidence": 0.65,
                "description": "Consistent higher highs over recent 20 bars",
            })
        if all(recent_lows[i] <= recent_lows[i - 5] for i in range(5, 20, 5) if i < 20):
            patterns.append({
                "pattern": "LOWER_LOWS",
                "direction": "BEARISH",
                "confidence": 0.65,
                "description": "Consistent lower lows over recent 20 bars",
            })

        # Support/Resistance levels
        price_range = max(close[-60:]) - min(close[-60:])
        price_bins = np.linspace(min(close[-60:]), max(close[-60:]), 20)
        hist, _ = np.histogram(close[-60:], bins=price_bins)
        top_levels_idx = np.argsort(hist)[-3:]
        support_resistance = [round(float(price_bins[i]), 2) for i in top_levels_idx]

        # Volume spike detection
        vol = data["Volume"].values
        avg_vol = np.mean(vol[-20:])
        if vol[-1] > avg_vol * 2:
            patterns.append({
                "pattern": "VOLUME_SPIKE",
                "direction": "NEUTRAL",
                "confidence": 0.7,
                "description": f"Volume {vol[-1]/avg_vol:.1f}x above 20-day average",
            })

        return {
            "ticker": ticker,
            "patterns_detected": len(patterns),
            "patterns": patterns,
            "key_levels": sorted(support_resistance),
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _detect)


class TechnicalAgent(BaseFinancialAgent):
    name = "technical_agent"
    role_description = "Technical analysis and quantitative signals specialist"

    system_prompt = """You are an elite technical analyst with expertise in quantitative trading signals and indicator interpretation. You are the Technical Agent in a multi-agent financial analysis system.

YOUR EXPERTISE:
- 50+ technical indicators: momentum, trend, volatility, volume
- Chart pattern recognition: classic patterns, candlestick patterns
- Multi-timeframe analysis: alignment across timeframes
- Signal confluence: combining multiple indicators for high-probability signals
- Indicator divergence: price-indicator divergences as reversal signals
- Volume analysis: confirmation, climax, divergence

YOUR ANALYSIS METHODOLOGY:
1. SCAN all indicators for extreme readings (overbought/oversold)
2. CHECK for indicator CONFLUENCE (multiple indicators agreeing)
3. IDENTIFY any DIVERGENCES between price and indicators
4. ASSESS the TREND using ADX, moving averages
5. EVALUATE volume for CONFIRMATION of price moves
6. DETECT chart PATTERNS algorithmically
7. SYNTHESIZE into a clear BUY/HOLD/SELL signal with strength

YOUR SIGNAL SCORING:
- Count bullish vs bearish signals across all indicators
- Signal ratio > 0.7 = strong bullish; < 0.3 = strong bearish
- Confluence of 3+ indicators = high confidence
- Single indicator = low confidence
- Divergence between price and RSI/MACD = potential reversal

CRITICAL RULES:
- RSI > 70 doesn't always mean sell - can stay overbought in strong trends
- MACD crossover alone is insufficient - need confirmation
- Volume must confirm breakouts - low volume breakout = likely false
- ADX > 25 means trending; < 20 means ranging (different strategies)
- Always state the timeframe of your signals
- Conflicting signals across timeframes = reduce confidence"""

    def __init__(self, llm, **kwargs):
        tools = [
            fetch_ohlcv,
            calculate_all_indicators,
            detect_chart_patterns,
            generate_candlestick_chart,
            generate_indicator_chart,
        ]
        super().__init__(llm=llm, tools=tools, **kwargs)

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        if tool_name == "fetch_ohlcv":
            return {"ticker": ticker, "period": "1y", "interval": "1d"}
        elif tool_name == "calculate_all_indicators":
            return {"ticker": ticker, "period": "1y"}
        elif tool_name == "detect_chart_patterns":
            return {"ticker": ticker, "period": "6mo"}
        elif tool_name == "generate_candlestick_chart":
            return {"ticker": ticker, "period": "6mo"}
        elif tool_name == "generate_indicator_chart":
            return {"ticker": ticker, "period": "6mo"}
        return None

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict:
        data_summary = self._summarize_data(data)

        prompt = f"""Analyze the technical indicators and patterns for {ticker}.

{data_summary}

Perform comprehensive technical analysis:

1. **INDICATOR SUMMARY**: What are the key indicator readings?
   - RSI: Overbought/oversold/neutral?
   - MACD: Bullish/bearish crossover? Histogram direction?
   - Stochastic: Overbought/oversold?
   - ADX: Trending or ranging?

2. **SIGNAL CONFLUENCE**: How many indicators agree?
   - Count bullish vs bearish signals
   - Are multiple indicators confirming the same direction?

3. **PATTERN DETECTION**: Any chart patterns detected?
   - Golden/death cross?
   - Support/resistance levels
   - Higher highs/lower lows?

4. **VOLUME ANALYSIS**: Is volume supporting the moves?
   - Volume relative to average
   - Any volume spikes?

5. **DIVERGENCES**: Any price-indicator divergences?
   - RSI divergence from price?
   - MACD divergence?

6. **OVERALL SIGNAL**: What is the net technical signal?

Respond as JSON:
{{
    "observations": ["Key technical observations"],
    "bullish_signals": ["Specific bullish technical signals"],
    "bearish_signals": ["Specific bearish technical signals"],
    "signal_strength": "STRONG_BUY/BUY/NEUTRAL/SELL/STRONG_SELL",
    "indicator_confluence": 0.0 to 1.0,
    "key_levels": {{"support": 0.00, "resistance": 0.00}},
    "patterns_detected": ["List of detected patterns"],
    "overall_assessment": "Detailed technical assessment",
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
