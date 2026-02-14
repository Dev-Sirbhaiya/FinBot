"""
News data collection tools.
Free sources: Finnhub news, GDELT, SEC EDGAR press releases.
Optional: NewsAPI (requires key).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from config.settings import get_datasource_settings
from src.core.http_retry import get_with_retry
from src.core.market_data_cache import cached_yf_info, cached_yf_ticker

logger = logging.getLogger(__name__)


def _get_company_name(ticker: str) -> str:
    """Get company name for search queries."""
    try:
        info = cached_yf_info(ticker)
        return info.get("longName", info.get("shortName", ticker))
    except Exception:
        return ticker


@tool
async def fetch_news(ticker: str, days: int = 7) -> dict[str, Any]:
    """
    Fetch recent news articles about a stock from multiple free sources.
    Args:
        ticker: Stock ticker symbol
        days: Number of days to look back
    Returns:
        List of news articles with titles, summaries, sources, and sentiment data.
    """
    articles = []
    errors = []

    # Source 1: Finnhub Company News (free with API key)
    settings = get_datasource_settings()
    if settings.finnhub_api_key:
        try:
            articles.extend(await _fetch_finnhub_news(ticker, days, settings.finnhub_api_key))
        except Exception as e:
            errors.append(f"Finnhub: {e}")

    # Source 2: yfinance news (always free)
    try:
        articles.extend(await _fetch_yfinance_news(ticker))
    except Exception as e:
        errors.append(f"yfinance: {e}")

    # Source 3: NewsAPI (if configured)
    if settings.newsapi_key:
        try:
            articles.extend(await _fetch_newsapi(ticker, days, settings.newsapi_key))
        except Exception as e:
            errors.append(f"NewsAPI: {e}")

    # Source 4: GDELT (free)
    try:
        articles.extend(await _fetch_gdelt_news(ticker, days))
    except Exception as e:
        errors.append(f"GDELT: {e}")

    # Deduplicate by title similarity
    seen_titles = set()
    unique_articles = []
    for article in articles:
        title_key = article.get("title", "").lower()[:50]
        if title_key not in seen_titles:
            seen_titles.add(title_key)
            unique_articles.append(article)

    return {
        "ticker": ticker,
        "articles_count": len(unique_articles),
        "articles": unique_articles[:30],  # Limit to 30
        "sources_used": list({a.get("source", "unknown") for a in unique_articles}),
        "errors": errors if errors else None,
        "lookback_days": days,
    }


async def _fetch_yfinance_news(ticker: str) -> list[dict]:
    """Fetch news from yfinance (always available)."""
    def _get():
        stock = cached_yf_ticker(ticker)
        return stock.news or []

    loop = asyncio.get_running_loop()
    news_items = await loop.run_in_executor(None, _get)

    articles = []
    for item in news_items:
        articles.append({
            "title": item.get("title", ""),
            "summary": item.get("summary", ""),
            "source": item.get("publisher", "Yahoo Finance"),
            "url": item.get("link", ""),
            "published_at": datetime.fromtimestamp(item.get("providerPublishTime", 0), tz=timezone.utc).isoformat()
            if item.get("providerPublishTime") else None,
            "image_url": item.get("thumbnail", {}).get("resolutions", [{}])[0].get("url")
            if item.get("thumbnail") else None,
            "data_source": "yfinance",
        })
    return articles


async def _fetch_finnhub_news(ticker: str, days: int, api_key: str) -> list[dict]:
    """Fetch from Finnhub Company News API."""
    today = datetime.now()
    from_date = (today - timedelta(days=days)).strftime("%Y-%m-%d")
    to_date = today.strftime("%Y-%m-%d")

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await get_with_retry(
            client,
            "https://finnhub.io/api/v1/company-news",
            params={"symbol": ticker, "from": from_date, "to": to_date, "token": api_key},
        )
        data = resp.json()

    articles = []
    for item in data[:20]:
        articles.append({
            "title": item.get("headline", ""),
            "summary": item.get("summary", ""),
            "source": item.get("source", "Finnhub"),
            "url": item.get("url", ""),
            "published_at": datetime.fromtimestamp(item.get("datetime", 0), tz=timezone.utc).isoformat(),
            "image_url": item.get("image"),
            "data_source": "finnhub",
        })
    return articles


async def _fetch_newsapi(ticker: str, days: int, api_key: str) -> list[dict]:
    """Fetch from NewsAPI."""
    company_name = _get_company_name(ticker)
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await get_with_retry(
            client,
            "https://newsapi.org/v2/everything",
            params={
                "q": f'"{ticker}" OR "{company_name}"',
                "from": from_date,
                "language": "en",
                "sortBy": "relevancy",
                "pageSize": 20,
                "apiKey": api_key,
            },
        )
        data = resp.json()

    articles = []
    for item in data.get("articles", []):
        articles.append({
            "title": item.get("title", ""),
            "summary": item.get("description", ""),
            "source": item.get("source", {}).get("name", "NewsAPI"),
            "url": item.get("url", ""),
            "published_at": item.get("publishedAt"),
            "image_url": item.get("urlToImage"),
            "data_source": "newsapi",
        })
    return articles


async def _fetch_gdelt_news(ticker: str, days: int) -> list[dict]:
    """Fetch from GDELT Project (free, no API key)."""
    company_name = _get_company_name(ticker)
    query = f"{ticker} OR {company_name}"

    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": query,
                    "mode": "artlist",
                    "maxrecords": 15,
                    "format": "json",
                    "timespan": f"{days}d",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.debug(f"GDELT fetch failed: {e}")
            return []

    articles = []
    for item in data.get("articles", []):
        articles.append({
            "title": item.get("title", ""),
            "summary": "",
            "source": item.get("domain", "GDELT"),
            "url": item.get("url", ""),
            "published_at": item.get("seendate"),
            "image_url": item.get("socialimage"),
            "data_source": "gdelt",
        })
    return articles


@tool
async def fetch_analyst_ratings(ticker: str) -> dict[str, Any]:
    """
    Fetch analyst ratings and price targets.
    Args:
        ticker: Stock ticker symbol
    Returns:
        Analyst consensus, price targets, and recent rating changes.
    """
    def _get():
        stock = cached_yf_ticker(ticker)
        recommendations = stock.recommendations
        info = stock.info
        return recommendations, info

    loop = asyncio.get_running_loop()
    recommendations, info = await loop.run_in_executor(None, _get)

    result = {
        "ticker": ticker,
        "target_mean_price": info.get("targetMeanPrice"),
        "target_high_price": info.get("targetHighPrice"),
        "target_low_price": info.get("targetLowPrice"),
        "target_median_price": info.get("targetMedianPrice"),
        "recommendation_key": info.get("recommendationKey", "none"),
        "number_of_analysts": info.get("numberOfAnalystOpinions", 0),
        "current_price": info.get("currentPrice"),
    }

    if result["target_mean_price"] and result["current_price"]:
        result["upside_pct"] = round(
            (result["target_mean_price"] / result["current_price"] - 1) * 100, 2
        )

    if recommendations is not None and not recommendations.empty:
        recent = recommendations.tail(10)
        result["recent_ratings"] = recent.to_dict("records")

    return result


NEWS_TOOLS = [fetch_news, fetch_analyst_ratings]
