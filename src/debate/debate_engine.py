"""
Multi-Agent Debate Engine - 4-round structured debate with consensus formation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from src.agents.base_agent import BaseFinancialAgent
from src.data.schemas import AgentAnalysis, Recommendation
from .consensus import ConsensusBuilder
from .schemas import (
    ConsensusResult,
    CounterArgument,
    DebateRoundResult,
    EvidencePresentation,
    FinalVote,
    FullDebateResult,
    PositionStatement,
)

logger = logging.getLogger(__name__)


class DebateEngine:
    """
    Orchestrates a 4-round debate between financial agents.

    Round 1: Position Statements - each agent presents their analysis
    Round 2: Counter-Arguments - agents challenge each other
    Round 3: Evidence Synthesis - agents respond with evidence
    Round 4: Consensus Formation - weighted voting
    """

    # Per-round timeout (seconds).  Each agent call inside a round
    # is individually wrapped in asyncio.wait_for with this budget.
    ROUND_TIMEOUT = 60

    def __init__(self, agents: list[BaseFinancialAgent]):
        self.agents = {agent.name: agent for agent in agents}
        self.consensus_builder = ConsensusBuilder()
        self.debate_log: list[DebateRoundResult] = []

    async def run_debate(
        self,
        ticker: str,
        agent_analyses: list[AgentAnalysis],
    ) -> FullDebateResult:
        """Run the complete 4-round debate."""
        self.debate_log = []
        analyses = {a.agent_name: a for a in agent_analyses}

        logger.info(f"Starting debate for {ticker} with {len(self.agents)} agents")

        # Round 1: Position Statements
        positions = await self._round_1_positions(ticker, analyses)

        # Round 2: Counter-Arguments
        counter_args = await self._round_2_counters(ticker, positions, analyses)

        # Round 3: Evidence Synthesis
        evidence = await self._round_3_evidence(ticker, analyses, counter_args)

        # Round 4: Consensus Formation
        votes, consensus = await self._round_4_consensus(ticker, analyses)

        return FullDebateResult(
            ticker=ticker,
            rounds=self.debate_log,
            consensus=consensus,
            agent_final_positions={
                v.agent_name: {
                    "vote": v.vote.value,
                    "confidence": v.confidence,
                    "key_reason": v.key_reason,
                    "dissent": v.dissent_note,
                }
                for v in votes
            },
        )

    async def _round_1_positions(
        self, ticker: str, analyses: dict[str, AgentAnalysis]
    ) -> dict[str, PositionStatement]:
        """Round 1: Each agent presents their position (parallel)."""
        logger.info("Debate Round 1: Position Statements")

        async def _get_position(name: str, agent: BaseFinancialAgent) -> tuple[str, PositionStatement]:
            analysis = analyses.get(name)
            if not analysis:
                return name, None
            try:
                text = await asyncio.wait_for(
                    agent.generate_position_statement(ticker, analysis),
                    timeout=self.ROUND_TIMEOUT,
                )
                return name, PositionStatement(
                    agent_name=name,
                    stance=analysis.stance.value,
                    confidence=analysis.confidence,
                    key_argument=analysis.key_findings[0] if analysis.key_findings else "",
                    supporting_evidence=analysis.key_findings[:3],
                    risks=[],
                    raw_text=text,
                )
            except Exception as e:
                logger.warning(f"Round 1 - {name} failed: {e}")
                return name, PositionStatement(
                    agent_name=name,
                    stance=analysis.stance.value,
                    confidence=analysis.confidence,
                    key_argument=analysis.reasoning[:200],
                    supporting_evidence=analysis.key_findings[:3],
                    risks=[],
                    raw_text=analysis.reasoning,
                )

        results = await asyncio.gather(
            *[_get_position(name, agent) for name, agent in self.agents.items()]
        )
        positions = {name: pos for name, pos in results if pos is not None}

        self.debate_log.append(DebateRoundResult(
            round_number=1,
            round_type="POSITION",
            entries=[p.model_dump() for p in positions.values()],
        ))
        return positions

    async def _round_2_counters(
        self,
        ticker: str,
        positions: dict[str, PositionStatement],
        analyses: dict[str, AgentAnalysis],
    ) -> list[CounterArgument]:
        """Round 2: Agents challenge each other's positions (parallel)."""
        logger.info("Debate Round 2: Counter-Arguments")

        async def _get_counter(
            challenger_name: str,
            challenger: BaseFinancialAgent,
            target_name: str,
            target_position: PositionStatement,
            challenger_analysis: AgentAnalysis,
        ) -> CounterArgument | None:
            try:
                text = await asyncio.wait_for(
                    challenger.generate_counter_argument(
                        target_agent=target_name,
                        target_position=target_position.raw_text,
                        own_analysis=challenger_analysis,
                    ),
                    timeout=self.ROUND_TIMEOUT,
                )
                return CounterArgument(
                    challenger_name=challenger_name,
                    target_name=target_name,
                    challenge=text[:500],
                    counter_evidence=[],
                    risk_missed="",
                    raw_text=text,
                )
            except Exception as e:
                logger.warning(f"Round 2 - {challenger_name} vs {target_name} failed: {e}")
                return None

        # Build all challenger-target pairs
        tasks = []
        for challenger_name, challenger in self.agents.items():
            challenger_analysis = analyses.get(challenger_name)
            if not challenger_analysis:
                continue
            targets = self._get_opposing_agents(
                challenger_name, positions, max_targets=2
            )
            for target_name in targets:
                target_position = positions.get(target_name)
                if not target_position:
                    continue
                tasks.append(_get_counter(
                    challenger_name, challenger, target_name,
                    target_position, challenger_analysis,
                ))

        results = await asyncio.gather(*tasks)
        counter_args = [r for r in results if r is not None]

        self.debate_log.append(DebateRoundResult(
            round_number=2,
            round_type="COUNTER",
            entries=[c.model_dump() for c in counter_args],
        ))
        return counter_args

    async def _round_3_evidence(
        self,
        ticker: str,
        analyses: dict[str, AgentAnalysis],
        counter_args: list[CounterArgument],
    ) -> dict[str, EvidencePresentation]:
        """Round 3: Agents present evidence responding to challenges (parallel)."""
        logger.info("Debate Round 3: Evidence Synthesis")

        async def _get_evidence(name: str, agent: BaseFinancialAgent) -> tuple[str, EvidencePresentation | None]:
            analysis = analyses.get(name)
            if not analysis:
                return name, None

            challenges = [
                ca.raw_text for ca in counter_args if ca.target_name == name
            ]
            if not challenges:
                challenges = ["No direct challenges received."]

            try:
                text = await asyncio.wait_for(
                    agent.present_evidence(ticker, analysis, challenges),
                    timeout=self.ROUND_TIMEOUT,
                )
                return name, EvidencePresentation(
                    agent_name=name,
                    rebuttals=[],
                    strongest_evidence="",
                    updated_confidence=analysis.confidence,
                    raw_text=text,
                )
            except Exception as e:
                logger.warning(f"Round 3 - {name} failed: {e}")
                return name, None

        results = await asyncio.gather(
            *[_get_evidence(name, agent) for name, agent in self.agents.items()]
        )
        evidence = {name: ev for name, ev in results if ev is not None}

        self.debate_log.append(DebateRoundResult(
            round_number=3,
            round_type="EVIDENCE",
            entries=[e.model_dump() for e in evidence.values()],
        ))
        return evidence

    async def _round_4_consensus(
        self,
        ticker: str,
        analyses: dict[str, AgentAnalysis],
    ) -> tuple[list[FinalVote], ConsensusResult]:
        """Round 4: Final voting and consensus formation (parallel)."""
        logger.info("Debate Round 4: Consensus Formation")

        # Build debate summary for agents
        debate_summary = self._build_debate_summary()

        # H9: Run all agent votes in parallel (like Rounds 1-3)
        async def _get_vote(name: str, agent: BaseFinancialAgent) -> FinalVote | None:
            analysis = analyses.get(name)
            if not analysis:
                return None
            try:
                vote_data = await asyncio.wait_for(
                    agent.cast_final_vote(ticker, debate_summary, analysis),
                    timeout=self.ROUND_TIMEOUT,
                )
                vote_str = vote_data.get("final_vote", "HOLD").upper()
                try:
                    vote_rec = Recommendation(vote_str)
                except ValueError:
                    vote_rec = Recommendation.HOLD

                return FinalVote(
                    agent_name=name,
                    vote=vote_rec,
                    confidence=min(max(vote_data.get("final_confidence", 0.5), 0.0), 1.0),
                    key_reason=vote_data.get("key_reason", ""),
                    dissent_note=vote_data.get("dissent_note", ""),
                )
            except Exception as e:
                logger.warning(f"Round 4 - {name} voting failed: {e}")
                from src.data.schemas import STANCE_TO_RECOMMENDATION
                vote = Recommendation(STANCE_TO_RECOMMENDATION.get(analysis.stance.value, "HOLD"))
                return FinalVote(
                    agent_name=name,
                    vote=vote,
                    confidence=analysis.confidence,
                    key_reason=analysis.key_findings[0] if analysis.key_findings else "",
                    dissent_note="",
                )

        results = await asyncio.gather(
            *[_get_vote(name, agent) for name, agent in self.agents.items()]
        )
        votes = [v for v in results if v is not None]

        consensus = self.consensus_builder.build_consensus(votes)

        self.debate_log.append(DebateRoundResult(
            round_number=4,
            round_type="CONSENSUS",
            entries=[v.model_dump() for v in votes] + [consensus.model_dump()],
        ))

        return votes, consensus

    def _get_opposing_agents(
        self,
        agent_name: str,
        positions: dict[str, PositionStatement],
        max_targets: int = 2,
    ) -> list[str]:
        """Find agents with most opposing positions."""
        own = positions.get(agent_name)
        if not own:
            return []

        stance_score = {
            "STRONG_BULLISH": 2, "BULLISH": 1, "NEUTRAL": 0,
            "BEARISH": -1, "STRONG_BEARISH": -2,
        }
        own_score = stance_score.get(own.stance, 0)

        others = []
        for name, pos in positions.items():
            if name == agent_name:
                continue
            their_score = stance_score.get(pos.stance, 0)
            distance = abs(own_score - their_score)
            others.append((name, distance))

        others.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in others[:max_targets]]

    def _build_debate_summary(self) -> str:
        """Build a text summary of all debate rounds for Round 4."""
        parts = []
        for round_result in self.debate_log:
            parts.append(f"\n--- Round {round_result.round_number}: {round_result.round_type} ---")
            for entry in round_result.entries:
                agent = entry.get("agent_name", entry.get("challenger_name", "Unknown"))
                raw = entry.get("raw_text", str(entry))[:300]
                parts.append(f"[{agent}]: {raw}")
        return "\n".join(parts)
