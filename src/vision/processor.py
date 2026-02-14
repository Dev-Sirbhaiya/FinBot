"""
Vision processor for chart analysis using the LLM fallback chain.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from src.llm.fallback_chain import FallbackLLM

logger = logging.getLogger(__name__)


class VisionProcessor:
    """Analyzes financial charts and images using vision-capable LLMs."""

    def __init__(self, llm: FallbackLLM):
        self.llm = llm

    async def analyze_chart(
        self,
        image_data: bytes,
        ticker: str,
        chart_type: str = "candlestick",
    ) -> dict[str, Any]:
        """
        Analyze a financial chart image using vision model.
        Returns structured analysis of patterns, trends, and signals.
        """
        prompt = f"""Analyze this {chart_type} chart for {ticker}. Provide detailed technical analysis:

1. **TREND**: What is the overall trend direction and strength?
2. **PATTERNS**: Identify any chart patterns (head & shoulders, triangles, flags, channels, wedges)
3. **SUPPORT/RESISTANCE**: Identify key price levels visible on the chart
4. **INDICATORS**: If technical indicators are shown, interpret their signals
5. **SIGNALS**: Based on the chart, what are the buy/sell signals?
6. **VOLUME**: If volume is shown, what does it indicate?

Return your analysis as JSON:
{{
    "trend_direction": "UPTREND/DOWNTREND/SIDEWAYS",
    "trend_strength": "STRONG/MODERATE/WEAK",
    "patterns": [{{"name": "pattern_name", "confidence": 0.0, "implication": "bullish/bearish"}}],
    "support_levels": [0.00],
    "resistance_levels": [0.00],
    "indicator_signals": [{{"indicator": "name", "signal": "BUY/SELL/NEUTRAL", "value": "description"}}],
    "overall_signal": "BUY/SELL/HOLD",
    "confidence": 0.0,
    "notes": "Additional observations"
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            images=[image_data],
            system_prompt=(
                "You are an expert technical chart analyst. Analyze financial charts with precision. "
                "Always provide specific price levels and pattern names. Be concise but thorough."
            ),
            temperature=0.2,
        )

        try:
            text = response.text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except Exception as e:
            logger.warning(f"Failed to parse chart analysis response: {e}")
            return {
                "trend_direction": "UNKNOWN",
                "raw_analysis": response.text[:1000],
                "confidence": 0.3,
                "error": "Could not parse structured response",
            }

    async def analyze_image_sentiment(
        self,
        image_data: bytes,
        context: str = "",
    ) -> dict[str, Any]:
        """Analyze sentiment from a financial infographic or news image."""
        prompt = f"""Analyze this financial image/infographic{f' related to {context}' if context else ''}.

1. What financial information is being conveyed?
2. What is the overall sentiment (bullish/bearish/neutral)?
3. Are there any key data points or statistics shown?

Return JSON:
{{
    "sentiment": "BULLISH/BEARISH/NEUTRAL",
    "sentiment_score": -1.0 to 1.0,
    "key_points": ["..."],
    "data_points": ["..."],
    "description": "What the image shows"
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            images=[image_data],
            temperature=0.2,
        )

        try:
            text = response.text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except Exception as e:
            logger.warning(f"Failed to parse sentiment analysis response: {e}")
            return {
                "sentiment": "NEUTRAL",
                "sentiment_score": 0.0,
                "raw_analysis": response.text[:500],
            }
