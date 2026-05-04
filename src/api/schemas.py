"""
API Request/Response schemas - Pydantic v2 models for the FastAPI endpoints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ============================================================================
# Requests
# ============================================================================

class AnalysisRequestBody(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, description="Stock ticker symbol")
    depth: str = Field(default="standard", pattern=r"^(quick|standard|comprehensive)$", description="Analysis depth: quick, standard, comprehensive")
    enable_ml: bool = Field(default=True, description="Enable ML ensemble prediction")
    enable_rl_validation: bool = Field(default=True, description="Enable RL paper trading validation")
    agents: Optional[list[str]] = Field(default=None, description="Specific agents to run (None = all)")

    model_config = {"json_schema_extra": {"examples": [{"ticker": "NVDA", "depth": "standard"}]}}


class SingleAgentRequestBody(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)


class DebateRequestBody(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    task_id: Optional[str] = Field(default=None, description="Existing task_id with agent results")


class PredictionRequestBody(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)


class PaperTradeRequestBody(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    recommendation: str = Field(description="BUY, HOLD, or SELL")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ExecuteTradeRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    direction: str = Field(description="BUY, SELL, or HOLD")
    quantity: float = Field(gt=0, description="Number of shares")
    price: Optional[float] = Field(default=None, ge=0.01, description="Execution price; fetches live price if omitted")


class DataSourceToggleBody(BaseModel):
    enabled: bool


# ============================================================================
# Responses
# ============================================================================

class TaskCreatedResponse(BaseModel):
    task_id: str = Field(description="Unique identifier for the analysis task")
    ticker: str = Field(description="Stock ticker symbol being analyzed")
    status: str = Field(description="Current task status: PENDING, RUNNING, COMPLETED, FAILED")
    websocket_url: str = Field(description="WebSocket URL for real-time progress updates")
    created_at: datetime = Field(description="Timestamp when the task was created")


class TaskStatusResponse(BaseModel):
    task_id: str = Field(description="Unique identifier for the analysis task")
    ticker: str = Field(description="Stock ticker symbol being analyzed")
    status: str = Field(description="Current task status")
    progress_pct: float = Field(description="Progress percentage (0-100)")
    message: str = Field(description="Human-readable progress message")
    created_at: datetime = Field(description="When the task was created")
    updated_at: datetime = Field(description="Last update timestamp")
    has_result: bool = Field(description="Whether the full analysis result is available")


class TaskListResponse(BaseModel):
    tasks: list[TaskStatusResponse]
    total: int


class AgentListResponse(BaseModel):
    agents: list[dict[str, Any]]


class AgentHealthResponse(BaseModel):
    agent_name: str
    status: str
    llm_providers: dict[str, bool]


class DataSourceInfo(BaseModel):
    name: str
    category: str
    enabled: bool
    requires_key: bool
    has_key: bool
    priority: int
    rate_limit: Optional[str] = None


class DataSourceListResponse(BaseModel):
    sources: list[DataSourceInfo]


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_providers: dict[str, bool]
    services: dict[str, str]


class ErrorResponse(BaseModel):
    detail: str
    error_code: Optional[str] = None
