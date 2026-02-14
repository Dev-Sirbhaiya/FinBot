"""
Decision Report Snapshot — Point-in-time, immutable decision card.

Freezes ALL state at the moment of report generation:
  - market data window (prices, volumes)
  - portfolio state (paper trading positions)
  - agent outputs (stances, reasoning)
  - model versions & predictions
  - configuration / risk constraints
  - blending weights & guard rails

Every report is checksummed (SHA-256) and stored immutably.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Frozen Data Structures ────────────────────────────────────────

class FrozenMarketData(BaseModel):
    """Snapshot of market data at report time."""
    ticker: str
    current_price: float = 0.0
    prices_5d: list[float] = []          # last 5 daily closes
    prices_20d: list[float] = []         # last 20 daily closes
    prices_60d: list[float] = []         # last 60 daily closes
    volumes_20d: list[float] = []        # last 20 daily volumes
    dates_60d: list[str] = []            # date labels
    daily_returns_60d: list[float] = []  # daily returns
    high_52w: float = 0.0
    low_52w: float = 0.0
    vwap_20d: float = 0.0


class FrozenAgentOutput(BaseModel):
    """Frozen agent analysis at report time."""
    agent_name: str
    display_name: str
    stance: str
    confidence: float
    reasoning: str
    key_findings: list[str] = []
    evidence_count: int = 0
    execution_time_seconds: float = 0.0
    llm_provider: str = ""


class FrozenMLPrediction(BaseModel):
    """Frozen ML prediction at report time."""
    ensemble_direction: str = "FLAT"
    ensemble_magnitude: float = 0.0
    ensemble_confidence: float = 0.0
    prediction_horizon_days: int = 5
    prediction_std: float = 0.0
    model_predictions: list[dict] = []    # per-model {name, direction, magnitude, confidence}
    model_weights: dict[str, float] = {}
    model_versions: dict[str, str] = {}   # model_name → version hash


class FrozenRLValidation(BaseModel):
    """Frozen RL validation at report time."""
    validation_passed: bool = False
    agreement_score: float = 0.0
    rl_total_return: float = 0.0
    rl_sharpe_ratio: Optional[float] = None
    rl_max_drawdown: float = 0.0
    rl_avg_position: float = 0.0
    reason: str = ""
    trade_log: list[dict] = []


class FrozenRiskMetrics(BaseModel):
    """Frozen risk metrics at report time."""
    var_95_pct: float = 0.0
    var_99_pct: float = 0.0
    cvar_pct: float = 0.0
    annualized_volatility_pct: float = 0.0
    volatility_regime: str = "NORMAL"
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    beta: float = 1.0
    overall_risk_level: str = "MODERATE"
    risk_score: float = 50.0


class FrozenBlending(BaseModel):
    """Frozen blending details at report time."""
    recommendation: str = "HOLD"
    confidence: float = 0.5
    blended_score: float = 0.0
    weights: dict[str, float] = {}  # debate, ml, rl
    debate_signal: float = 0.0
    ml_signal: float = 0.0
    rl_signal: float = 0.0
    guards_applied: dict[str, bool] = {}


class FrozenPortfolioState(BaseModel):
    """Frozen paper trading portfolio at report time."""
    portfolio_value: float = 100_000.0
    cash: float = 100_000.0
    total_return_pct: float = 0.0
    open_positions: int = 0
    total_trades: int = 0
    win_rate: float = 0.0
    max_drawdown_pct: float = 0.0


class CounterfactualScenario(BaseModel):
    """A single what-if scenario result."""
    scenario_name: str
    condition: str            # "If volatility increases by 30%..."
    original_action: str      # "BUY"
    changed_action: str       # "HOLD"
    action_changed: bool
    confidence_delta: float   # how much confidence changed
    explanation: str          # human-readable explanation
    risk_impact: str          # "INCREASED" / "DECREASED" / "UNCHANGED"


class ChartData(BaseModel):
    """A generated chart (base64 PNG)."""
    chart_id: str
    chart_type: str           # price_decisions, equity_curve, drawdown, returns_dist, volatility_regime, etc.
    title: str
    base64_png: str
    width: int = 1000
    height: int = 500


# ── Main Decision Report ──────────────────────────────────────────

class DecisionReport(BaseModel):
    """
    Immutable, point-in-time decision snapshot.

    Once generated, this is locked — no re-computation, no overwriting.
    Suitable for institutional audit and compliance review.
    """
    # Identity
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ticker: str
    task_id: Optional[str] = None
    mode: str = "SNAPSHOT"  # SNAPSHOT or LIVE

    # Timestamp lock
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    data_window_start: Optional[str] = None
    data_window_end: Optional[str] = None

    # ── Decision Summary ──
    action: str = "HOLD"             # BUY / SELL / HOLD
    confidence: float = 0.5
    confidence_label: str = "Moderate"
    strength: str = "MODERATE"       # STRONG / MODERATE / WEAK
    rationale: str = ""

    # ── Frozen State ──
    market_data: Optional[FrozenMarketData] = None
    agent_outputs: list[FrozenAgentOutput] = []
    ml_prediction: Optional[FrozenMLPrediction] = None
    rl_validation: Optional[FrozenRLValidation] = None
    risk_metrics: Optional[FrozenRiskMetrics] = None
    blending: Optional[FrozenBlending] = None
    portfolio: Optional[FrozenPortfolioState] = None

    # ── Key Decision Drivers ──
    top_signals: list[str] = []      # top 5 reasons for the decision
    regime_context: str = ""         # e.g. "Low volatility, bullish momentum"

    # ── Evaluation Metrics (Paper Trading) ──
    paper_pnl_pct: float = 0.0
    paper_max_drawdown_pct: float = 0.0
    paper_sharpe_proxy: Optional[float] = None
    paper_turnover: int = 0
    transaction_costs_pct: float = 0.0

    # ── Counterfactual Analysis ──
    counterfactuals: list[CounterfactualScenario] = []

    # ── Charts ──
    charts: list[ChartData] = []

    # ── Integrity ──
    checksum: Optional[str] = None
    model_versions: dict[str, str] = {}
    config_snapshot: dict[str, Any] = {}

    def compute_checksum(self) -> str:
        """SHA-256 checksum over all data fields (excluding checksum itself and charts)."""
        data = self.model_dump(exclude={"checksum", "charts"})
        raw = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def finalize(self) -> "DecisionReport":
        """Lock the report with a checksum. Must be called before storage."""
        self.checksum = self.compute_checksum()
        return self

    def verify_integrity(self) -> bool:
        """Verify the report hasn't been tampered with."""
        return self.checksum == self.compute_checksum()
