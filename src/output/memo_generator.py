"""
Investment Memo Generator - Produces structured investment memo from analysis results.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from src.data.schemas import (
    AgentAnalysis,
    DebateResult,
    Direction,
    EnsemblePrediction,
    FullAnalysisResult,
    Recommendation,
    ValidationResult,
)

logger = logging.getLogger(__name__)


class InvestmentMemoGenerator:
    """
    Generates a structured investment memo from the full analysis pipeline results.
    Output is a dict that can be rendered to JSON, HTML, or PDF.
    """

    def generate_memo(self, result: FullAnalysisResult) -> dict[str, Any]:
        """Generate the complete investment memo."""
        memo = {
            "meta": self._build_meta(result),
            "executive_summary": self._build_executive_summary(result),
            "agent_analyses": self._build_agent_section(result.agent_analyses),
            "debate_summary": self._build_debate_section(result.debate_result),
            "ml_predictions": self._build_ml_section(result.ml_prediction),
            "rl_validation": self._build_rl_section(result.rl_validation),
            "risk_assessment": self._build_risk_section(result),
            "recommendation": self._build_recommendation(result),
        }
        return memo

    def _build_meta(self, result: FullAnalysisResult) -> dict[str, Any]:
        return {
            "ticker": result.ticker,
            "task_id": result.task_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "analysis_duration_seconds": result.total_execution_time_seconds,
            "status": result.status.value,
            "num_agents": len(result.agent_analyses),
        }

    def _build_executive_summary(self, result: FullAnalysisResult) -> dict[str, Any]:
        rec = result.recommendation.value if result.recommendation else "N/A"
        conf = result.confidence or 0.0

        # Build rationale from top arguments
        rationale_parts = []
        if result.debate_result and result.debate_result.consensus:
            for arg in result.debate_result.consensus.key_arguments_for[:2]:
                rationale_parts.append(arg)

        if result.ml_prediction:
            ml_dir = result.ml_prediction.ensemble_direction.value
            ml_mag = result.ml_prediction.ensemble_magnitude
            rationale_parts.append(
                f"ML ensemble predicts {ml_dir} movement of {ml_mag:.1f}% "
                f"(confidence: {result.ml_prediction.ensemble_confidence:.0%})"
            )

        rl_status = "N/A"
        if result.rl_validation:
            if result.rl_validation.validation_passed:
                rl_status = f"Passed (agreement: {result.rl_validation.agreement_score:.0%})"
            else:
                rl_status = f"Failed - {result.rl_validation.reason}"

        return {
            "ticker": result.ticker,
            "recommendation": rec,
            "confidence": round(conf, 3),
            "confidence_label": self._confidence_label(conf),
            "rationale": " | ".join(rationale_parts) if rationale_parts else "Insufficient data",
            "rl_validation_status": rl_status,
        }

    def _build_agent_section(self, analyses: list[AgentAnalysis]) -> list[dict[str, Any]]:
        sections = []
        for a in analyses:
            sections.append({
                "agent_name": a.agent_name,
                "display_name": a.agent_name.replace("_", " ").title(),
                "stance": a.stance.value,
                "confidence": round(a.confidence, 3),
                "reasoning": a.reasoning,
                "key_findings": a.key_findings,
                "evidence_count": len(a.evidence),
                "charts": a.charts,
                "execution_time": a.execution_time_seconds,
                "llm_provider": a.llm_provider_used,
            })
        return sections

    def _build_debate_section(self, debate: Optional[DebateResult]) -> dict[str, Any]:
        if not debate:
            return {"status": "skipped", "rounds": [], "consensus": None}

        rounds_summary = []
        for r in debate.rounds:
            rounds_summary.append({
                "round": r.round_number,
                "type": r.round_type,
                "num_entries": len(r.entries),
                "highlights": self._extract_round_highlights(r.entries),
            })

        return {
            "status": "completed",
            "total_rounds": debate.total_rounds,
            "rounds": rounds_summary,
            "consensus": {
                "recommendation": debate.consensus.recommendation.value,
                "confidence": debate.consensus.confidence,
                "vote_breakdown": debate.consensus.vote_breakdown,
                "key_arguments_for": debate.consensus.key_arguments_for,
                "key_arguments_against": debate.consensus.key_arguments_against,
                "dissenting_views": debate.consensus.dissenting_views,
            },
            "agent_final_positions": debate.agent_final_positions,
        }

    def _build_ml_section(self, prediction: Optional[EnsemblePrediction]) -> dict[str, Any]:
        if not prediction:
            return {"status": "skipped"}

        models = []
        for m in prediction.model_predictions:
            models.append({
                "model": m.model_name,
                "direction": m.direction.value,
                "magnitude": m.magnitude,
                "confidence": m.confidence,
            })

        return {
            "status": "completed",
            "horizon_days": prediction.prediction_horizon_days,
            "ensemble_direction": prediction.ensemble_direction.value,
            "ensemble_magnitude": prediction.ensemble_magnitude,
            "ensemble_confidence": prediction.ensemble_confidence,
            "prediction_std": prediction.prediction_std,
            "model_weights": prediction.model_weights,
            "models": models,
            "model_agreement": self._calculate_model_agreement(prediction),
        }

    def _build_rl_section(self, validation: Optional[ValidationResult]) -> dict[str, Any]:
        if not validation:
            return {"status": "skipped"}

        return {
            "status": "completed",
            "validation_passed": validation.validation_passed,
            "agreement_score": validation.agreement_score,
            "rl_avg_position": validation.rl_avg_position,
            "rl_total_return": validation.rl_total_return,
            "rl_sharpe_ratio": validation.rl_sharpe_ratio,
            "rl_max_drawdown": validation.rl_max_drawdown,
            "reason": validation.reason,
            "num_trades": len(validation.trade_log),
            "trade_log_summary": [
                {
                    "step": t.step,
                    "action": t.action,
                    "price": t.price,
                    "portfolio_value": t.portfolio_value,
                }
                for t in validation.trade_log[:20]
            ],
        }

    def _build_risk_section(self, result: FullAnalysisResult) -> dict[str, Any]:
        risk_data = {"overall_risk_level": "MODERATE"}

        # Extract risk from risk agent
        risk_agent = next(
            (a for a in result.agent_analyses if a.agent_name == "risk_agent"), None
        )
        if risk_agent:
            risk_data["risk_agent_stance"] = risk_agent.stance.value
            risk_data["risk_confidence"] = risk_agent.confidence
            risk_data["key_risks"] = risk_agent.key_findings

            # Determine risk level from stance and confidence
            if risk_agent.stance.value in ("STRONG_BEARISH", "BEARISH") and risk_agent.confidence > 0.7:
                risk_data["overall_risk_level"] = "HIGH"
            elif risk_agent.confidence < 0.3:
                risk_data["overall_risk_level"] = "UNCERTAIN"
            elif risk_agent.stance.value in ("STRONG_BULLISH", "BULLISH"):
                risk_data["overall_risk_level"] = "LOW"

        # RL drawdown risk
        if result.rl_validation:
            risk_data["max_simulated_drawdown"] = result.rl_validation.rl_max_drawdown
            if result.rl_validation.rl_max_drawdown > 0.1:
                risk_data["overall_risk_level"] = "HIGH"

        return risk_data

    def _build_recommendation(self, result: FullAnalysisResult) -> dict[str, Any]:
        rec = result.recommendation.value if result.recommendation else "HOLD"
        conf = result.confidence or 0.0

        # Check component alignment
        components_agree = 0
        total_components = 0

        if result.debate_result:
            total_components += 1
            if result.debate_result.consensus.recommendation.value == rec:
                components_agree += 1

        if result.ml_prediction:
            total_components += 1
            ml_rec = self._direction_to_rec(result.ml_prediction.ensemble_direction)
            if ml_rec == rec:
                components_agree += 1

        if result.rl_validation:
            total_components += 1
            if result.rl_validation.validation_passed:
                components_agree += 1

        alignment = components_agree / max(total_components, 1)

        return {
            "recommendation": rec,
            "confidence": round(conf, 3),
            "confidence_label": self._confidence_label(conf),
            "component_alignment": round(alignment, 2),
            "components_agree": components_agree,
            "total_components": total_components,
            "strength": self._recommendation_strength(conf, alignment),
        }

    def _confidence_label(self, conf: float) -> str:
        if conf >= 0.8:
            return "Very High"
        elif conf >= 0.65:
            return "High"
        elif conf >= 0.5:
            return "Moderate"
        elif conf >= 0.35:
            return "Low"
        return "Very Low"

    def _recommendation_strength(self, conf: float, alignment: float) -> str:
        score = conf * 0.6 + alignment * 0.4
        if score >= 0.75:
            return "STRONG"
        elif score >= 0.5:
            return "MODERATE"
        return "WEAK"

    def _direction_to_rec(self, direction: Direction) -> str:
        return {
            Direction.UP: "BUY",
            Direction.DOWN: "SELL",
            Direction.FLAT: "HOLD",
        }.get(direction, "HOLD")

    def _calculate_model_agreement(self, prediction: EnsemblePrediction) -> float:
        if not prediction.model_predictions:
            return 0.0
        directions = [m.direction for m in prediction.model_predictions]
        majority = max(set(directions), key=directions.count)
        return sum(1 for d in directions if d == majority) / len(directions)

    def _extract_round_highlights(self, entries: list[dict]) -> list[str]:
        highlights = []
        for entry in entries[:3]:
            agent = entry.get("agent_name", entry.get("challenger_name", ""))
            raw = entry.get("raw_text", entry.get("challenge", ""))
            if raw:
                highlights.append(f"{agent}: {str(raw)[:150]}")
        return highlights
