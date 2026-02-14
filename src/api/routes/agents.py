"""
Agent Routes - Individual agent analysis and status endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_orchestrator
from src.api.schemas import AgentHealthResponse, AgentListResponse, SingleAgentRequestBody

logger = logging.getLogger(__name__)

router = APIRouter()

AGENT_INFO = {
    "trend_agent": {
        "name": "trend_agent",
        "display_name": "Trend Agent",
        "description": "Price action, momentum, chart pattern recognition specialist",
        "tools": ["fetch_ohlcv", "fetch_intraday", "fetch_market_context", "generate_candlestick_chart", "generate_indicator_chart"],
    },
    "sentiment_agent": {
        "name": "sentiment_agent",
        "display_name": "Sentiment Agent",
        "description": "Market psychology, news/social sentiment, contrarian signals specialist",
        "tools": ["fetch_news", "fetch_analyst_ratings", "fetch_social_sentiment", "fetch_options_chain"],
    },
    "risk_agent": {
        "name": "risk_agent",
        "display_name": "Risk Agent",
        "description": "Risk management, VaR, volatility, drawdown analysis specialist",
        "tools": ["fetch_ohlcv", "fetch_market_context", "calculate_var", "calculate_volatility", "calculate_drawdowns", "calculate_beta_and_correlation"],
    },
    "fundamentals_agent": {
        "name": "fundamentals_agent",
        "display_name": "Fundamentals Agent",
        "description": "Financial statements, DCF valuation, earnings analysis specialist",
        "tools": ["fetch_financial_statements", "fetch_company_profile", "calculate_financial_ratios", "calculate_dcf_valuation", "fetch_sec_filings", "fetch_earnings_history"],
    },
    "technical_agent": {
        "name": "technical_agent",
        "display_name": "Technical Agent",
        "description": "50+ technical indicators, pattern detection, signal generation specialist",
        "tools": ["fetch_ohlcv", "calculate_all_indicators", "detect_chart_patterns", "generate_indicator_chart"],
    },
}


@router.get(
    "/agents",
    response_model=AgentListResponse,
    summary="List all available agents",
)
async def list_agents():
    """List all available financial analysis agents with their details."""
    return AgentListResponse(agents=list(AGENT_INFO.values()))


@router.post(
    "/agents/{agent_name}/analyze",
    summary="Run a single agent analysis",
)
async def run_single_agent(agent_name: str, body: SingleAgentRequestBody):
    """Run a single agent's analysis for a ticker."""
    if agent_name not in AGENT_INFO:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found. Available: {list(AGENT_INFO.keys())}",
        )

    ticker = body.ticker.upper().strip()
    orchestrator = get_orchestrator()

    result = await orchestrator.run_single_agent(agent_name, ticker)
    if result is None:
        raise HTTPException(status_code=500, detail="Agent execution failed")

    return result.model_dump(mode="json")


@router.get(
    "/agents/{agent_name}/status",
    response_model=AgentHealthResponse,
    summary="Check agent health",
)
async def agent_health(agent_name: str):
    """Check health status of a specific agent."""
    if agent_name not in AGENT_INFO:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")

    from src.llm.fallback_chain import FallbackLLM
    llm = FallbackLLM()
    try:
        health = await llm.health_check()
    except Exception:
        health = {}

    any_healthy = any(health.values()) if health else False

    return AgentHealthResponse(
        agent_name=agent_name,
        status="healthy" if any_healthy else "degraded",
        llm_providers=health,
    )
