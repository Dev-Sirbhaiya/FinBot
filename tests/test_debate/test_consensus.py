"""Tests for src.debate.consensus — dynamic agent weights in consensus building."""

import pytest
from unittest.mock import patch, MagicMock
from src.data.schemas import Recommendation, Stance, AgentAnalysis


class TestConsensusWeights:
    """Verify that ConsensusBuilder uses dynamic weights from AgentWeightManager."""

    def _make_analysis(self, agent_name: str, stance: Stance, confidence: float) -> AgentAnalysis:
        return AgentAnalysis(
            agent_name=agent_name,
            ticker="TEST",
            stance=stance,
            confidence=confidence,
            reasoning="test",
            key_findings=["test"],
        )

    def test_get_agent_weight_uses_manager(self):
        """Weight manager should be consulted for agent weights."""
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        weight = builder.get_agent_weight("technical_agent")
        assert isinstance(weight, float)
        assert weight > 0

    def test_get_all_weights_returns_dict(self):
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        weights = builder.get_all_weights()
        assert isinstance(weights, dict)
        assert len(weights) > 0

    def test_unanimous_bullish_gives_buy(self):
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        analyses = [
            self._make_analysis("technical_agent", Stance.STRONG_BULLISH, 0.9),
            self._make_analysis("sentiment_agent", Stance.BULLISH, 0.8),
            self._make_analysis("fundamentals_agent", Stance.BULLISH, 0.85),
            self._make_analysis("risk_agent", Stance.BULLISH, 0.7),
            self._make_analysis("trend_agent", Stance.STRONG_BULLISH, 0.9),
        ]
        votes = {a.agent_name: {"vote": "BUY", "confidence": a.confidence} for a in analyses}
        result = builder.build_consensus(analyses, votes)
        assert result.recommendation == Recommendation.BUY

    def test_unanimous_bearish_gives_sell(self):
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        analyses = [
            self._make_analysis("technical_agent", Stance.STRONG_BEARISH, 0.9),
            self._make_analysis("sentiment_agent", Stance.BEARISH, 0.8),
            self._make_analysis("fundamentals_agent", Stance.BEARISH, 0.85),
            self._make_analysis("risk_agent", Stance.BEARISH, 0.7),
            self._make_analysis("trend_agent", Stance.STRONG_BEARISH, 0.9),
        ]
        votes = {a.agent_name: {"vote": "SELL", "confidence": a.confidence} for a in analyses}
        result = builder.build_consensus(analyses, votes)
        assert result.recommendation == Recommendation.SELL

    def test_mixed_signals_gives_hold(self):
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        analyses = [
            self._make_analysis("technical_agent", Stance.BULLISH, 0.5),
            self._make_analysis("sentiment_agent", Stance.BEARISH, 0.5),
            self._make_analysis("fundamentals_agent", Stance.NEUTRAL, 0.5),
        ]
        votes = {
            "technical_agent": {"vote": "BUY", "confidence": 0.5},
            "sentiment_agent": {"vote": "SELL", "confidence": 0.5},
            "fundamentals_agent": {"vote": "HOLD", "confidence": 0.5},
        }
        result = builder.build_consensus(analyses, votes)
        assert result.recommendation == Recommendation.HOLD

    def test_failed_agents_excluded(self):
        """Agents with confidence=0.0 should have no impact on consensus."""
        from src.debate.consensus import ConsensusBuilder

        builder = ConsensusBuilder()
        analyses = [
            self._make_analysis("technical_agent", Stance.STRONG_BULLISH, 0.9),
            self._make_analysis("sentiment_agent", Stance.NEUTRAL, 0.0),  # failed
        ]
        votes = {
            "technical_agent": {"vote": "BUY", "confidence": 0.9},
            "sentiment_agent": {"vote": "HOLD", "confidence": 0.0},
        }
        result = builder.build_consensus(analyses, votes)
        # The strong bullish agent should dominate
        assert result.confidence > 0.5
