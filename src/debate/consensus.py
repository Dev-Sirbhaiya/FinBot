"""
Consensus formation - weighted voting and dissent documentation.
Uses dynamic agent weights that can be configured and updated based on performance.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.data.schemas import Recommendation
from .schemas import ConsensusResult, FinalVote

logger = logging.getLogger(__name__)


class ConsensusBuilder:
    """
    Builds consensus from agent votes using weighted voting.
    
    Weight calculation:
    - Uses dynamic weights from AgentWeightManager (configurable and learnable)
    - Falls back to default weights if manager unavailable
    - Formula: effective_weight = agent_confidence * 0.6 + dynamic_weight * 0.4
    
    Guards:
    - Minimum winning margin: if margin < MIN_MARGIN, recommendation → HOLD
    - Minimum confidence threshold: if no vote exceeds MIN_CONFIDENCE, → HOLD
    """
    
    # Fallback weights used only if AgentWeightManager is unavailable
    _DEFAULT_WEIGHTS = {
        "trend_agent": 1.0,
        "sentiment_agent": 0.8,
        "risk_agent": 1.1,
        "fundamentals_agent": 1.0,
        "technical_agent": 0.9,
    }
    
    # Minimum winning margin — below this, no actionable recommendation
    MIN_MARGIN = 0.05
    # Minimum winner share to issue a non-HOLD recommendation
    MIN_CONFIDENCE = 0.35
    # Filter near-zero-confidence votes from failed/timed-out agents
    MIN_VOTE_CONFIDENCE = 0.05
    
    def __init__(self):
        self._weight_manager = None
        self._load_weight_manager()
    
    def _load_weight_manager(self):
        """Load the dynamic weight manager if available."""
        try:
            from src.core.agent_weights import AgentWeightManager
            self._weight_manager = AgentWeightManager.get_instance()
        except ImportError:
            logger.warning("AgentWeightManager not available, using default weights")
        except Exception as e:
            logger.warning(f"Failed to load AgentWeightManager: {e}, using default weights")
    
    def get_agent_weight(self, agent_name: str) -> float:
        """Get the weight for an agent from dynamic manager or fallback."""
        if self._weight_manager:
            return self._weight_manager.get_weight(agent_name)
        return self._DEFAULT_WEIGHTS.get(agent_name, 1.0)
    
    def get_all_weights(self) -> dict[str, float]:
        """Get all agent weights for transparency."""
        if self._weight_manager:
            return self._weight_manager.get_all_weights()
        return self._DEFAULT_WEIGHTS.copy()

    def build_consensus(self, votes: list[FinalVote]) -> ConsensusResult:
        if not votes:
            return ConsensusResult(
                recommendation=Recommendation.HOLD,
                confidence=0.0,
                vote_breakdown={"BUY": 0, "HOLD": 0, "SELL": 0},
                dissenting_views=[],
                key_arguments_for=[],
                key_arguments_against=[],
                winning_margin=0.0,
            )

        # C6: Filter out near-zero-confidence votes (failed / timed-out agents)
        # to prevent them from biasing the consensus toward HOLD.
        valid_votes = [v for v in votes if v.confidence >= self.MIN_VOTE_CONFIDENCE]
        if not valid_votes:
            # All agents failed — default to HOLD with zero confidence
            return ConsensusResult(
                recommendation=Recommendation.HOLD,
                confidence=0.0,
                vote_breakdown={"BUY": 0, "HOLD": 0, "SELL": 0},
                dissenting_views=[],
                key_arguments_for=[],
                key_arguments_against=[],
                winning_margin=0.0,
            )

        # Calculate weighted votes
        # M10: Derive tally keys from Recommendation enum to stay in sync
        tally = {r.value: 0.0 for r in Recommendation}
        total_weight = 0.0
        weighted_confidence_sum = 0.0

        for vote in valid_votes:
            # Use dynamic agent weight from weight manager
            agent_weight = self.get_agent_weight(vote.agent_name)
            weight = vote.confidence * 0.6 + agent_weight * 0.4
            tally[vote.vote.value] += weight
            total_weight += weight
            weighted_confidence_sum += vote.confidence * weight

        # Normalize tally to get shares
        if total_weight > 0:
            for k in tally:
                tally[k] = round(tally[k] / total_weight, 3)

        # Determine winner — in case of tie, prefer HOLD (conservative)
        sorted_cats = sorted(tally.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_cats) >= 2 and abs(sorted_cats[0][1] - sorted_cats[1][1]) < 1e-6:
            # Tie: default to HOLD
            winner = "HOLD"
            logger.info(f"Consensus tie between {sorted_cats[0][0]} and {sorted_cats[1][0]}, defaulting to HOLD")
        else:
            winner = sorted_cats[0][0]
        recommendation = Recommendation(winner)

        # C5: Confidence = weighted mean of raw agent confidences (not the
        # normalized tally share, which can be 100% even with low-confidence agents).
        confidence = round(weighted_confidence_sum / total_weight, 3) if total_weight > 0 else 0.0

        # Calculate margin
        sorted_votes = sorted(tally.values(), reverse=True)
        winning_margin = sorted_votes[0] - sorted_votes[1] if len(sorted_votes) > 1 else 1.0

        # Guard: enforce minimum margin and confidence thresholds
        if winning_margin < self.MIN_MARGIN and winner != "HOLD":
            logger.info(
                f"Consensus margin {winning_margin:.3f} < {self.MIN_MARGIN}: "
                f"downgrading {winner}→HOLD"
            )
            winner = "HOLD"
            recommendation = Recommendation.HOLD
            # Recalculate margin after downgrade — use abs() to keep margin non-negative
            winning_margin = abs(tally["HOLD"] - max(
                v for k, v in tally.items() if k != "HOLD"
            )) if any(k != "HOLD" for k in tally) else 1.0

        if confidence < self.MIN_CONFIDENCE and winner != "HOLD":
            logger.info(
                f"Consensus confidence {confidence:.3f} < {self.MIN_CONFIDENCE}: "
                f"downgrading {winner}→HOLD"
            )
            winner = "HOLD"
            recommendation = Recommendation.HOLD
            winning_margin = abs(tally["HOLD"] - max(
                v for k, v in tally.items() if k != "HOLD"
            )) if any(k != "HOLD" for k in tally) else 1.0

        # Collect dissenting views
        dissenting = []
        for vote in votes:
            if vote.vote.value != winner and vote.dissent_note:
                dissenting.append({
                    "agent": vote.agent_name,
                    "vote": vote.vote.value,
                    "reason": vote.dissent_note,
                    "confidence": vote.confidence,
                })

        # Collect key arguments
        args_for = [
            vote.key_reason for vote in votes
            if vote.vote.value == winner and vote.key_reason
        ]
        args_against = [
            vote.key_reason for vote in votes
            if vote.vote.value != winner and vote.key_reason
        ]

        return ConsensusResult(
            recommendation=recommendation,
            confidence=round(confidence, 3),
            vote_breakdown=tally,
            dissenting_views=dissenting,
            key_arguments_for=args_for[:3],
            key_arguments_against=args_against[:3],
            winning_margin=round(winning_margin, 3),
        )
