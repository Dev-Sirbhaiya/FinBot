"""
SQLAlchemy ORM models for MAIS database.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from .database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    ticker = Column(String(10), nullable=False, index=True)
    status = Column(
        String(20), nullable=False, default="PENDING",
        index=True,
    )  # PENDING, RUNNING, AGENTS_COMPLETE, DEBATING, PREDICTING, VALIDATING, COMPLETED, FAILED
    recommendation = Column(String(20))  # BUY, HOLD, SELL
    confidence = Column(Float)
    error_message = Column(Text)

    # Full results
    agent_summary = Column(JSONB)
    debate_summary = Column(JSONB)
    ml_prediction = Column(JSONB)
    rl_validation = Column(JSONB)
    memo_data = Column(JSONB)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    completed_at = Column(DateTime(timezone=True))

    # Relationships
    agent_analyses = relationship("AgentAnalysis", back_populates="analysis", cascade="all, delete-orphan")
    debate_logs = relationship("DebateLog", back_populates="analysis", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="analysis", cascade="all, delete-orphan")
    paper_trades = relationship("PaperTrade", back_populates="analysis", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_analyses_ticker_created", "ticker", "created_at"),
    )


class AgentAnalysis(Base):
    __tablename__ = "agent_analyses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"), nullable=False)
    agent_name = Column(String(50), nullable=False)
    position = Column(String(30), nullable=False)  # STRONG_BULLISH, BULLISH, NEUTRAL, BEARISH, STRONG_BEARISH
    confidence = Column(Float, nullable=False)
    reasoning = Column(Text)
    key_findings = Column(JSONB)
    evidence = Column(JSONB)
    charts = Column(JSONB)  # References to generated chart images
    tool_calls = Column(JSONB)  # Log of tools the agent used
    llm_provider_used = Column(String(20))
    execution_time_seconds = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    analysis = relationship("Analysis", back_populates="agent_analyses")

    __table_args__ = (
        Index("idx_agent_analyses_analysis", "analysis_id"),
        Index("idx_agent_analyses_name", "agent_name"),  # M16: filter by agent
    )


class DebateLog(Base):
    __tablename__ = "debate_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"), nullable=False)
    round_number = Column(Integer, nullable=False)
    round_type = Column(String(30), nullable=False)  # POSITION, COUNTER, EVIDENCE, CONSENSUS
    agent_name = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    stance = Column(String(30))
    confidence = Column(Float)
    target_agent = Column(String(50))  # For counter-arguments
    evidence_refs = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    analysis = relationship("Analysis", back_populates="debate_logs")

    __table_args__ = (
        Index("idx_debate_logs_analysis_round", "analysis_id", "round_number"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"), nullable=False)
    ticker = Column(String(10), nullable=False)
    model_name = Column(String(50), nullable=False)  # lstm, transformer, xgboost, random_forest, prophet, ensemble
    direction = Column(String(10))  # UP, DOWN, FLAT
    magnitude = Column(Float)  # Predicted % change
    confidence = Column(Float)
    prediction_horizon_days = Column(Integer)
    features_used = Column(JSONB)
    model_weights = Column(JSONB)  # For ensemble
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    analysis = relationship("Analysis", back_populates="predictions")

    __table_args__ = (
        Index("idx_predictions_ticker_model", "ticker", "model_name"),
        Index("idx_predictions_ticker", "ticker"),  # M16: filter by ticker only
    )


class PaperTrade(Base):
    __tablename__ = "paper_trades"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"), nullable=False)
    ticker = Column(String(10), nullable=False)
    step = Column(Integer, nullable=False)
    action = Column(Float, nullable=False)  # -1 to 1 (position sizing)
    action_confidence = Column(Float)
    price = Column(Float, nullable=False)
    position = Column(Float, nullable=False)
    portfolio_value = Column(Float, nullable=False)
    daily_return = Column(Float)
    cumulative_return = Column(Float)
    drawdown = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    analysis = relationship("Analysis", back_populates="paper_trades")

    __table_args__ = (
        Index("idx_paper_trades_analysis", "analysis_id"),
        Index("idx_paper_trades_ticker", "ticker"),  # M16: query by ticker
    )


class DataCache(Base):
    __tablename__ = "data_cache"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    cache_key = Column(String(255), nullable=False, unique=True, index=True)
    data_type = Column(String(50), nullable=False)  # price, news, social, fundamentals, etc.
    ticker = Column(String(10), index=True)
    data = Column(JSONB, nullable=False)
    source = Column(String(50))
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("idx_cache_key_expires", "cache_key", "expires_at"),
        Index("idx_cache_expires", "expires_at"),  # M16: cleanup expired entries
    )
