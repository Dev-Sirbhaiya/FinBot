"""
Pydantic schemas for all data types used across the MAIS system.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ============================================================================
# Enums
# ============================================================================

class Stance(str, Enum):
    STRONG_BULLISH = "STRONG_BULLISH"
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"
    STRONG_BEARISH = "STRONG_BEARISH"


class Recommendation(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


# Canonical mapping from Stance to Recommendation.
# Shared across debate engine, consensus builder, and orchestrator.
STANCE_TO_RECOMMENDATION: dict[str, str] = {
    "STRONG_BULLISH": "BUY",
    "BULLISH": "BUY",
    "NEUTRAL": "HOLD",
    "BEARISH": "SELL",
    "STRONG_BEARISH": "SELL",
}

# Canonical mapping from Recommendation to RL position.
REC_POSITION_MAP: dict[Recommendation, float] = {
    Recommendation.BUY: 1.0,
    Recommendation.HOLD: 0.0,
    Recommendation.SELL: -1.0,
}


class AnalysisStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AGENTS_COMPLETE = "AGENTS_COMPLETE"
    DEBATING = "DEBATING"
    PREDICTING = "PREDICTING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    FLAT = "FLAT"


# ============================================================================
# Market Data Schemas
# ============================================================================

class OHLCVBar(BaseModel):
    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class OHLCVData(BaseModel):
    ticker: str
    period: str
    interval: str
    bars: list[OHLCVBar]
    source: str = "yfinance"


class OptionsData(BaseModel):
    ticker: str
    expiration: datetime
    calls: list[dict[str, Any]]
    puts: list[dict[str, Any]]
    implied_volatility: Optional[float] = None


# ============================================================================
# News & Social Schemas
# ============================================================================

class NewsArticle(BaseModel):
    title: str
    content: Optional[str] = None
    summary: Optional[str] = None
    source: str
    url: Optional[str] = None
    image_url: Optional[str] = None
    published_at: Optional[datetime] = None
    sentiment_score: Optional[float] = None  # -1 to 1


class SocialPost(BaseModel):
    platform: str  # reddit, stocktwits, twitter
    content: str
    author: Optional[str] = None
    score: int = 0
    comments_count: int = 0
    url: Optional[str] = None
    image_url: Optional[str] = None
    created_at: Optional[datetime] = None
    sentiment_score: Optional[float] = None


class SentimentResult(BaseModel):
    overall_score: float = Field(ge=-1.0, le=1.0)
    positive_ratio: float
    negative_ratio: float
    neutral_ratio: float
    sample_size: int
    source: str
    details: Optional[list[dict[str, Any]]] = None


# ============================================================================
# Fundamentals Schemas
# ============================================================================

class FinancialStatement(BaseModel):
    ticker: str
    period: str  # annual, quarterly
    income_statement: dict[str, Any]
    balance_sheet: dict[str, Any]
    cash_flow: dict[str, Any]
    source: str = "yfinance"


class FinancialRatios(BaseModel):
    # Profitability
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    net_margin: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None
    roic: Optional[float] = None

    # Liquidity
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None

    # Solvency
    debt_to_equity: Optional[float] = None
    interest_coverage: Optional[float] = None

    # Valuation
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    peg_ratio: Optional[float] = None
    price_to_sales: Optional[float] = None
    price_to_fcf: Optional[float] = None


class DCFValuation(BaseModel):
    fair_value: float
    current_price: float
    upside_downside_pct: float
    enterprise_value: float
    equity_value: float
    wacc: float
    terminal_growth_rate: float
    projected_fcf: list[float]
    sensitivity_matrix: Optional[dict[str, Any]] = None


class SECFiling(BaseModel):
    filing_type: str  # 10-K, 10-Q, 8-K
    filed_date: datetime
    period_of_report: Optional[datetime] = None
    url: str
    summary: Optional[str] = None


# ============================================================================
# Technical Analysis Schemas
# ============================================================================

class TechnicalIndicators(BaseModel):
    ticker: str
    timestamp: datetime
    indicators: dict[str, float | None]


class ChartPattern(BaseModel):
    pattern_name: str  # head_and_shoulders, double_top, ascending_triangle, etc.
    confidence: float = Field(ge=0.0, le=1.0)
    direction: Direction
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    price_target: Optional[float] = None
    description: str = ""


class TradeSignal(BaseModel):
    signal_type: str  # buy, sell, hold
    strength: float = Field(ge=0.0, le=1.0)
    source: str  # indicator name or pattern
    price: Optional[float] = None
    description: str = ""


# ============================================================================
# Risk Schemas
# ============================================================================

class VaRResult(BaseModel):
    parametric_var: float
    historical_var: float
    monte_carlo_var: Optional[float] = None
    expected_shortfall: float
    confidence_level: float


class VolatilityMetrics(BaseModel):
    daily_volatility: float
    annualized_volatility: float
    rolling_volatility_20d: float
    rolling_volatility_60d: Optional[float] = None
    garch_volatility: Optional[float] = None
    volatility_regime: str  # low, normal, high, extreme


class DrawdownAnalysis(BaseModel):
    current_drawdown: float
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration_days: Optional[int] = None


class BetaCorrelation(BaseModel):
    beta: float
    correlation: float
    r_squared: float
    alpha: Optional[float] = None
    benchmark: str = "SPY"


# ============================================================================
# Agent Analysis Schemas
# ============================================================================

class AgentEvidence(BaseModel):
    description: str
    data_point: Optional[str] = None
    source: Optional[str] = None
    chart_ref: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class AgentAnalysis(BaseModel):
    agent_name: str
    ticker: str
    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    key_findings: list[str]
    evidence: list[AgentEvidence] = []
    charts: list[str] = []  # Chart image references
    tool_calls_log: list[dict[str, Any]] = []
    execution_time_seconds: float = 0.0
    llm_provider_used: str = ""


# ============================================================================
# Debate Schemas
# ============================================================================

class CounterArgument(BaseModel):
    challenger: str
    target: str
    stance_on_target: str  # AGREE, DISAGREE, PARTIALLY_AGREE
    argument: str
    evidence: list[str] = []


class DebateRound(BaseModel):
    round_number: int
    round_type: str  # POSITION, COUNTER, EVIDENCE, CONSENSUS
    entries: list[dict[str, Any]]


class ConsensusResult(BaseModel):
    recommendation: Recommendation
    confidence: float = Field(ge=0.0, le=1.0)
    vote_breakdown: dict[str, float]  # BUY/HOLD/SELL -> weighted votes
    dissenting_views: list[dict[str, Any]] = []
    key_arguments_for: list[str] = []
    key_arguments_against: list[str] = []


class DebateResult(BaseModel):
    ticker: str
    rounds: list[DebateRound]
    consensus: ConsensusResult
    agent_final_positions: dict[str, dict[str, Any]]
    total_rounds: int = 4


# ============================================================================
# ML Prediction Schemas
# ============================================================================

class ModelPrediction(BaseModel):
    model_name: str
    direction: Direction
    magnitude: float  # Predicted % change
    confidence: float = Field(ge=0.0, le=1.0)


class EnsemblePrediction(BaseModel):
    ticker: str
    prediction_horizon_days: int
    ensemble_direction: Direction
    ensemble_magnitude: float
    ensemble_confidence: float = Field(ge=0.0, le=1.0)
    model_predictions: list[ModelPrediction]
    model_weights: dict[str, float]
    prediction_std: float
    explanation: Optional[dict] = None


# ============================================================================
# RL Validation Schemas
# ============================================================================

class TradeLogEntry(BaseModel):
    step: int
    action: float
    confidence: float
    price: float
    position: float
    portfolio_value: float
    daily_return: float


class ValidationResult(BaseModel):
    ticker: str
    recommendation: Recommendation
    rl_avg_position: float
    rl_total_return: float
    rl_sharpe_ratio: Optional[float] = None
    rl_max_drawdown: float
    agreement_score: float
    validation_passed: bool
    trade_log: list[TradeLogEntry] = []
    reason: str = ""
    paper_portfolio_summary: Optional[dict] = None


# ============================================================================
# API Schemas
# ============================================================================

class AnalysisRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    depth: str = Field(default="standard")  # quick, standard, comprehensive
    enable_ml: bool = True
    enable_rl_validation: bool = True
    agents: Optional[list[str]] = None  # None = all agents


class TaskResponse(BaseModel):
    task_id: str
    status: AnalysisStatus
    ticker: str
    websocket_url: str
    created_at: datetime


class ProgressEvent(BaseModel):
    task_id: str
    event_type: str  # agent_started, agent_completed, debate_started, etc.
    agent_name: Optional[str] = None
    status: AnalysisStatus
    progress_pct: float = Field(ge=0.0, le=100.0)
    message: str
    data: Optional[dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FullAnalysisResult(BaseModel):
    task_id: str
    ticker: str
    status: AnalysisStatus
    recommendation: Optional[Recommendation] = None
    confidence: Optional[float] = None

    agent_analyses: list[AgentAnalysis] = []
    debate_result: Optional[DebateResult] = None
    ml_prediction: Optional[EnsemblePrediction] = None
    rl_validation: Optional[ValidationResult] = None

    # Transparency: how the final recommendation was blended from LLM+ML+RL
    blending_details: Optional[dict[str, Any]] = None

    charts: list[str] = []
    memo_url: Optional[str] = None
    pdf_url: Optional[str] = None

    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_execution_time_seconds: Optional[float] = None
    error_message: Optional[str] = None
