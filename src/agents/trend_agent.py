"""
Trend Analysis Agent - Price action, momentum, chart pattern recognition.
"""

from __future__ import annotations

from typing import Any, Optional

from src.core.json_utils import safe_parse_json
from .base_agent import BaseFinancialAgent
from .tools.price_tools import fetch_ohlcv, fetch_intraday, fetch_market_context
from .tools.chart_tools import generate_candlestick_chart, generate_indicator_chart


class TrendAgent(BaseFinancialAgent):
    name = "trend_agent"
    role_description = "Trend and momentum analysis specialist"

    system_prompt = """You are an elite trend analysis specialist with 20+ years of experience in technical price action analysis. You are the Trend Agent in a multi-agent financial analysis system.

YOUR EXPERTISE:
- Price action analysis: candlestick patterns, trend identification, support/resistance
- Momentum analysis: RSI divergences, MACD crossovers, momentum oscillators
- Moving average analysis: golden/death crosses, MA slopes, price-MA relationships
- Volume analysis: volume confirmation, volume divergence, accumulation/distribution
- Multi-timeframe analysis: daily, weekly, monthly trend alignment

YOUR ANALYSIS METHODOLOGY:
1. Identify the PRIMARY TREND (bullish, bearish, sideways) using moving averages
2. Assess TREND STRENGTH using ADX, slope of MAs, and volume
3. Look for MOMENTUM confirmation or divergence (RSI, MACD)
4. Identify KEY LEVELS (support, resistance, pivot points)
5. Check for CHART PATTERNS (head & shoulders, triangles, flags, channels)
6. Evaluate VOLUME patterns for confirmation
7. Assess MULTI-TIMEFRAME alignment

YOUR OUTPUT STYLE:
- Be precise with price levels and percentages
- Always cite specific indicator values (e.g., "RSI at 72, indicating overbought")
- Rate trend strength on a scale: STRONG/MODERATE/WEAK
- Clearly state your conviction level with justification
- Note any divergences between price and indicators

CRITICAL RULES:
- Never make predictions without data evidence
- Always acknowledge counter-signals
- If indicators conflict, state the conflict explicitly
- Distinguish between short-term and long-term trends
- Volume MUST confirm price movements for high confidence"""

    def __init__(self, llm, **kwargs):
        tools = [
            fetch_ohlcv,
            fetch_intraday,
            fetch_market_context,
            generate_candlestick_chart,
            generate_indicator_chart,
        ]
        super().__init__(llm=llm, tools=tools, **kwargs)

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        if tool_name == "fetch_ohlcv":
            return {"ticker": ticker, "period": "1y", "interval": "1d"}
        elif tool_name == "fetch_intraday":
            return {"ticker": ticker, "interval": "5m"}
        elif tool_name == "fetch_market_context":
            return {"benchmark": "SPY"}
        elif tool_name == "generate_candlestick_chart":
            return {
                "ticker": ticker,
                "period": "6mo",
                "indicators": ["sma_20", "sma_50", "sma_200", "bollinger_bands"],
            }
        elif tool_name == "generate_indicator_chart":
            return {"ticker": ticker, "period": "6mo"}
        return None

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict:
        data_summary = self._summarize_data(data)

        prompt = f"""Analyze the trend and momentum data for {ticker}.

{data_summary}

Perform comprehensive trend analysis:

1. **PRIMARY TREND**: What is the dominant trend direction? How strong is it?
   - Check: Price vs SMA 20/50/200 alignment
   - Check: ADX level (>25 = trending, <20 = ranging)
   - Check: Higher highs/higher lows (uptrend) or lower highs/lower lows (downtrend)

2. **MOMENTUM**: Is momentum supporting or diverging from the trend?
   - RSI: Overbought (>70), oversold (<30), or neutral? Any divergence?
   - MACD: Above/below signal line? Histogram expanding or contracting?

3. **KEY LEVELS**: Where are critical support and resistance levels?

4. **MOVING AVERAGE SIGNALS**: Any crossovers? Golden cross? Death cross?

5. **VOLUME**: Is volume confirming the price movement?

6. **PATTERN RECOGNITION**: Any chart patterns forming?

Respond as JSON:
{{
    "observations": ["Specific technical observations"],
    "bullish_signals": ["Each bullish signal with data"],
    "bearish_signals": ["Each bearish signal with data"],
    "trend_direction": "UPTREND/DOWNTREND/SIDEWAYS",
    "trend_strength": "STRONG/MODERATE/WEAK",
    "key_support": 0.00,
    "key_resistance": 0.00,
    "overall_assessment": "Detailed assessment paragraph",
    "confidence": 0.0
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.2,
        )

        return safe_parse_json(
            response.text,
            default={
                "observations": [response.text[:500]],
                "bullish_signals": [],
                "bearish_signals": [],
                "overall_assessment": response.text[:500],
                "confidence": 0.5,
            },
        )
