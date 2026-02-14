"""
Debate engine data models.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from src.data.schemas import Recommendation


class PositionStatement(BaseModel):
    agent_name: str
    stance: str
    confidence: float
    key_argument: str
    supporting_evidence: list[str]
    risks: list[str]
    raw_text: str


class CounterArgument(BaseModel):
    challenger_name: str
    target_name: str
    challenge: str
    counter_evidence: list[str]
    risk_missed: str
    raw_text: str


class EvidencePresentation(BaseModel):
    agent_name: str
    rebuttals: list[str]
    strongest_evidence: str
    updated_confidence: float
    raw_text: str


class FinalVote(BaseModel):
    agent_name: str
    vote: Recommendation
    confidence: float
    key_reason: str
    dissent_note: str


class DebateRoundResult(BaseModel):
    round_number: int
    round_type: str
    entries: list[dict]


class ConsensusResult(BaseModel):
    recommendation: Recommendation
    confidence: float = Field(ge=0.0, le=1.0)
    vote_breakdown: dict[str, float]
    dissenting_views: list[dict]
    key_arguments_for: list[str]
    key_arguments_against: list[str]
    winning_margin: float


class FullDebateResult(BaseModel):
    ticker: str
    rounds: list[DebateRoundResult]
    consensus: ConsensusResult
    agent_final_positions: dict[str, dict]
    total_rounds: int = 4
