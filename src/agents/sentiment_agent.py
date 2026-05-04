"""
Sentiment Analysis Agent - News, social media, market psychology.
"""

from __future__ import annotations

from typing import Any, Optional

from src.core.json_utils import safe_parse_json
from .base_agent import BaseFinancialAgent
from .tools.news_tools import fetch_news, fetch_analyst_ratings
from .tools.social_tools import fetch_social_sentiment
from .tools.price_tools import fetch_options_chain


class SentimentAgent(BaseFinancialAgent):
    name = "sentiment_agent"
    role_description = "Market sentiment and psychology specialist"

    system_prompt = """You are an elite market sentiment analyst with deep expertise in behavioral finance and crowd psychology. You are the Sentiment Agent in a multi-agent financial analysis system.

YOUR EXPERTISE:
- News sentiment analysis: parsing financial news for bullish/bearish signals
- Social media sentiment: Reddit, StockTwits, Twitter trends and retail trader sentiment
- Analyst consensus: rating changes, price target revisions, earnings surprises
- Options market sentiment: put/call ratio, implied volatility skew
- Contrarian indicators: extreme fear/greed, excessive bullishness/bearishness
- Behavioral finance: identifying herding, FOMO, panic selling

YOUR ANALYSIS METHODOLOGY:
1. AGGREGATE news sentiment - weight by source credibility and recency
2. ASSESS social media mood - look for extremes, trend changes, narrative shifts
3. EVALUATE analyst consensus - upgrades/downgrades, target revisions
4. CHECK options sentiment - put/call ratio, IV skew, unusual options activity
5. APPLY contrarian lens - extreme sentiment often marks turning points
6. SYNTHESIZE all sources into a coherent sentiment picture

YOUR OUTPUT STYLE:
- Quantify sentiment scores where possible (-1 to +1 scale)
- Note the DIRECTION of sentiment change (improving/deteriorating)
- Flag extreme readings that could be contrarian indicators
- Distinguish between retail and institutional sentiment
- Identify the dominant narrative driving sentiment

CRITICAL RULES:
- Extreme bullish sentiment (>0.8) can be a BEARISH contrarian signal
- Extreme bearish sentiment (<-0.8) can be a BULLISH contrarian signal
- Recent analyst downgrades/upgrades carry more weight than old ones
- Volume of social mentions matters - spike in mentions = event-driven
- Always consider if sentiment has already been priced in"""

    def __init__(self, llm, **kwargs):
        tools = [
            fetch_news,
            fetch_analyst_ratings,
            fetch_social_sentiment,
            fetch_options_chain,
        ]
        super().__init__(llm=llm, tools=tools, **kwargs)

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        if tool_name == "fetch_news":
            return {"ticker": ticker, "days": 7}
        elif tool_name == "fetch_analyst_ratings":
            return {"ticker": ticker}
        elif tool_name == "fetch_social_sentiment":
            return {"ticker": ticker}
        elif tool_name == "fetch_options_chain":
            return {"ticker": ticker}
        return None

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict:
        # Pre-score articles and posts with SenticNet when available.
        # Scores are added inline so the LLM can focus on narrative synthesis
        # rather than raw scoring.  Falls back gracefully if not installed.
        try:
            from src.agents.tools.senticnet_scorer import score_text, is_available
            if is_available():
                articles = data.get("news", {}).get("articles", []) if isinstance(data.get("news"), dict) else []
                for article in articles:
                    title = article.get("title", "")
                    score = score_text(title)
                    if score is not None:
                        article["senticnet_score"] = round(score, 3)

                posts = data.get("social", {}).get("top_posts", []) if isinstance(data.get("social"), dict) else []
                for post in posts:
                    content = post.get("content", "")
                    score = score_text(content)
                    if score is not None:
                        post["senticnet_score"] = round(score, 3)
        except Exception:
            pass  # SenticNet unavailable — continue with LLM-only path

        data_summary = self._summarize_data(data)

        prompt = f"""Analyze market sentiment for {ticker} using all available data.

{data_summary}

Perform comprehensive sentiment analysis:

1. **NEWS SENTIMENT**: What is the overall news tone?
   - How many positive vs negative articles?
   - What are the dominant themes/narratives?
   - Any major catalysts or events mentioned?

2. **SOCIAL SENTIMENT**: What is the retail crowd saying?
   - StockTwits/Reddit bullish vs bearish ratio
   - Any unusual spike in mentions?
   - What's the dominant retail narrative?

3. **ANALYST SENTIMENT**: What do analysts think?
   - Consensus rating (buy/hold/sell)
   - Recent upgrades or downgrades
   - Price target vs current price (upside potential)

4. **OPTIONS SENTIMENT**: What is the options market pricing?
   - Put/call ratio (>1 = bearish, <0.7 = bullish)
   - Implied volatility level (high IV = uncertainty)

5. **CONTRARIAN CHECK**: Are any sentiment readings at extremes?
   - Extreme bullish = potential contrarian sell signal
   - Extreme bearish = potential contrarian buy signal

6. **SENTIMENT TREND**: Is sentiment improving or deteriorating?

Respond as JSON:
{{
    "observations": ["Key sentiment observations"],
    "bullish_signals": ["Bullish sentiment signals"],
    "bearish_signals": ["Bearish sentiment signals"],
    "news_sentiment_score": -1.0 to 1.0,
    "social_sentiment_score": -1.0 to 1.0,
    "analyst_consensus": "BUY/HOLD/SELL",
    "options_sentiment": "BULLISH/BEARISH/NEUTRAL",
    "contrarian_warning": true/false,
    "dominant_narrative": "The main story driving sentiment",
    "overall_assessment": "Detailed synthesis of all sentiment data",
    "confidence": 0.0 to 1.0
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
