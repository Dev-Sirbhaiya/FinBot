"""
Social media sentiment tools.
Free: StockTwits (no key needed).
Optional: Reddit (PRAW with API key).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from config.settings import get_datasource_settings
from src.core.http_retry import get_with_retry

logger = logging.getLogger(__name__)

# Keyword fallback for when SenticNet is unavailable
BULLISH_KEYWORDS = frozenset(["bull", "buy", "long", "moon", "calls", "upside", "breakout"])
BEARISH_KEYWORDS = frozenset(["bear", "sell", "short", "puts", "crash", "dump", "downside"])


def _keyword_sentiment(text: str) -> str:
    """Keyword-based sentiment (legacy fallback)."""
    t = text.lower()
    bull_score = sum(1 for w in BULLISH_KEYWORDS if w in t)
    bear_score = sum(1 for w in BEARISH_KEYWORDS if w in t)
    if bull_score > bear_score:
        return "bullish"
    elif bear_score > bull_score:
        return "bearish"
    return "neutral"


def _senticnet_sentiment(text: str) -> str:
    """SenticNet-based sentiment when available; falls back to keyword method."""
    try:
        from src.agents.tools.senticnet_scorer import score_text
        score = score_text(text)
        if score is not None:
            if score > 0.05:
                return "bullish"
            elif score < -0.05:
                return "bearish"
            return "neutral"
    except Exception:
        pass
    return _keyword_sentiment(text)

# M37: Module-level Reddit client cache
_reddit_client = None
_reddit_client_key = None


@tool
async def fetch_social_sentiment(ticker: str) -> dict[str, Any]:
    """
    Fetch social media sentiment from multiple platforms.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Aggregated social sentiment from StockTwits and optionally Reddit.
    """
    all_posts = []
    sources_used = []
    errors = []

    # StockTwits (always free)
    try:
        st_data = await _fetch_stocktwits(ticker)
        all_posts.extend(st_data)
        sources_used.append("stocktwits")
    except Exception as e:
        errors.append(f"StockTwits: {e}")

    # Reddit (if configured)
    settings = get_datasource_settings()
    if settings.reddit_client_id and settings.reddit_client_secret:
        try:
            reddit_data = await _fetch_reddit(ticker, settings)
            all_posts.extend(reddit_data)
            sources_used.append("reddit")
        except Exception as e:
            errors.append(f"Reddit: {e}")

    # Calculate aggregate sentiment
    bullish_count = sum(1 for p in all_posts if p.get("sentiment") == "bullish")
    bearish_count = sum(1 for p in all_posts if p.get("sentiment") == "bearish")
    total = len(all_posts)

    if total > 0:
        bullish_ratio = bullish_count / total
        bearish_ratio = bearish_count / total
        sentiment_score = bullish_ratio - bearish_ratio  # -1 to 1
    else:
        bullish_ratio = bearish_ratio = 0
        sentiment_score = 0

    return {
        "ticker": ticker,
        "total_posts": total,
        "sentiment_score": round(sentiment_score, 3),
        "bullish_ratio": round(bullish_ratio, 3),
        "bearish_ratio": round(bearish_ratio, 3),
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "neutral_count": total - bullish_count - bearish_count,
        "sources_used": sources_used,
        "top_posts": sorted(all_posts, key=lambda x: x.get("score", 0), reverse=True)[:10],
        "errors": errors if errors else None,
    }


async def _fetch_stocktwits(ticker: str) -> list[dict]:
    """Fetch from StockTwits API (free, no key needed)."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await get_with_retry(
            client,
            f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json",
        )
        data = resp.json()

    posts = []
    for msg in data.get("messages", []):
        sentiment = None
        if msg.get("entities", {}).get("sentiment"):
            sentiment = msg["entities"]["sentiment"].get("basic", "").lower()
            if sentiment not in ("bullish", "bearish"):
                sentiment = "neutral"

        posts.append({
            "platform": "stocktwits",
            "content": msg.get("body", ""),
            "author": msg.get("user", {}).get("username", ""),
            "score": msg.get("likes", {}).get("total", 0) if msg.get("likes") else 0,
            "sentiment": sentiment,
            "created_at": msg.get("created_at"),
        })

    return posts


async def _fetch_reddit(ticker: str, settings) -> list[dict]:
    """Fetch from Reddit using PRAW."""
    import asyncio

    def _get():
        import praw

        global _reddit_client, _reddit_client_key
        cache_key = (settings.reddit_client_id, settings.reddit_client_secret)
        if _reddit_client is None or _reddit_client_key != cache_key:
            _reddit_client = praw.Reddit(
                client_id=settings.reddit_client_id,
                client_secret=settings.reddit_client_secret,
                user_agent=settings.reddit_user_agent,
            )
            _reddit_client_key = cache_key

        reddit = _reddit_client

        posts = []
        subreddits = ["wallstreetbets", "stocks", "investing", "stockmarket"]

        for sub_name in subreddits:
            try:
                subreddit = reddit.subreddit(sub_name)
                for post in subreddit.search(
                    f"${ticker}", time_filter="week", limit=15
                ):
                    text = f"{post.title} {post.selftext}"
                    sentiment = _senticnet_sentiment(text)

                    posts.append({
                        "platform": "reddit",
                        "subreddit": sub_name,
                        "content": f"{post.title}\n{post.selftext[:500]}",
                        "author": str(post.author),
                        "score": post.score,
                        "comments_count": post.num_comments,
                        "sentiment": sentiment,
                        "created_at": datetime.fromtimestamp(post.created_utc, tz=timezone.utc).isoformat(),
                        "url": f"https://reddit.com{post.permalink}",
                    })
            except Exception as e:
                logger.debug(f"Reddit r/{sub_name} search failed: {e}")

        return posts

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _get)


SOCIAL_TOOLS = [fetch_social_sentiment]
