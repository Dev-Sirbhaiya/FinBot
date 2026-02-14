"""
Master Orchestrator - Coordinates the full MAIS analysis pipeline.

Runs 5 agents in parallel → debate → ML prediction → RL validation → blended output.

ARCHITECTURE (post-P0 fix):
- Final recommendation is a *weighted blend* of LLM debate consensus,
  ML ensemble prediction, and RL paper-trading validation.
- RL validation_passed=False can downgrade or veto a recommendation.
- Risk agent's analysis can veto/downgrade aggressive recommendations.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from src.debate.schemas import FullDebateResult

from config.settings import get_app_settings, get_llm_settings, get_ml_settings
from src.agents.base_agent import BaseFinancialAgent
from src.agents.trend_agent import TrendAgent
from src.agents.sentiment_agent import SentimentAgent
from src.agents.risk_agent import RiskAgent
from src.agents.fundamentals_agent import FundamentalsAgent
from src.agents.technical_agent import TechnicalAgent
from src.core.error_sanitizer import sanitize_error_message
from src.data.schemas import (
    AgentAnalysis,
    AnalysisStatus,
    DebateResult,
    Direction,
    EnsemblePrediction,
    FullAnalysisResult,
    ProgressEvent,
    Recommendation,
    STANCE_TO_RECOMMENDATION,
    Stance,
    ValidationResult,
)
from src.debate.debate_engine import DebateEngine
from src.llm.fallback_chain import FallbackLLM
from src.ml.ensemble import EnsembleMetaLearner
from src.rl.validator import PaperTradingValidator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline stage progress weights — replaces hardcoded magic numbers.
# Each stage has a start percentage and an end percentage so progress
# reporting is driven by configuration rather than scattered literals.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PipelineStage:
    """Defines progress boundaries for a pipeline stage."""
    name: str
    start_pct: float
    end_pct: float

class PipelineStages:
    """Centralised definition of pipeline stage progress weights."""
    AGENTS      = PipelineStage("agents",      0,  30)
    DEBATE      = PipelineStage("debate",     30,  55)
    ML_PREDICT  = PipelineStage("ml_predict", 55,  75)
    RL_VALIDATE = PipelineStage("rl_validate",75,  90)
    FINALISE    = PipelineStage("finalise",   90, 100)


class MasterOrchestrator:
    """
    Orchestrates the complete MAIS analysis pipeline:
    1. Run all 5 agents in parallel
    2. Run multi-round debate
    3. Run ML prediction ensemble
    4. Validate via RL paper trading
    5. Generate outputs (memo, PDF, charts)
    """

    def __init__(self):
        self.settings = get_app_settings()
        self.llm = FallbackLLM()

        # Initialize agents
        self.agents: list[BaseFinancialAgent] = [
            TrendAgent(llm=self.llm),
            SentimentAgent(llm=self.llm),
            RiskAgent(llm=self.llm),
            FundamentalsAgent(llm=self.llm),
            TechnicalAgent(llm=self.llm),
        ]

        # ML and RL components
        ml_settings = get_ml_settings()
        self.ml_ensemble = EnsembleMetaLearner(device=ml_settings.device)
        self.rl_validator = PaperTradingValidator(device=ml_settings.device)

    async def run_full_analysis(
        self,
        ticker: str,
        task_id: Optional[str] = None,
        depth: str = "standard",
        enable_ml: bool = True,
        enable_rl_validation: bool = True,
        selected_agents: Optional[list[str]] = None,
        progress_callback: Optional[Callable[[ProgressEvent], Any]] = None,
    ) -> FullAnalysisResult:
        """
        Run the complete analysis pipeline for a ticker.
        Returns a FullAnalysisResult with all components.
        """
        task_id = task_id or str(uuid.uuid4())
        start_time = time.time()
        S = PipelineStages  # alias for readability

        result = FullAnalysisResult(
            task_id=task_id,
            ticker=ticker.upper(),
            status=AnalysisStatus.PENDING,
        )

        try:
            # Step 1: Run agents in parallel
            await self._emit_progress(task_id, ticker, AnalysisStatus.RUNNING, S.AGENTS.start_pct, "Starting agent analyses...", progress_callback=progress_callback)
            agent_analyses = await self._run_agents(task_id, ticker, selected_agents, progress_callback=progress_callback)
            result.agent_analyses = agent_analyses
            result.status = AnalysisStatus.AGENTS_COMPLETE
            await self._emit_progress(task_id, ticker, AnalysisStatus.AGENTS_COMPLETE, S.AGENTS.end_pct, f"All {len(agent_analyses)} agents completed", progress_callback=progress_callback)

            # Step 2: Run debate
            await self._emit_progress(task_id, ticker, AnalysisStatus.DEBATING, S.DEBATE.start_pct, "Starting multi-agent debate...", progress_callback=progress_callback)
            debate_result = await self._run_debate(task_id, ticker, agent_analyses)
            result.debate_result = self._convert_debate_result(debate_result)
            # Store debate consensus temporarily — final recommendation is blended later
            debate_rec = debate_result.consensus.recommendation
            debate_conf = debate_result.consensus.confidence
            debate_margin = getattr(debate_result.consensus, 'winning_margin', 0.0) or 0.0
            await self._emit_progress(task_id, ticker, AnalysisStatus.DEBATING, S.DEBATE.end_pct, f"Debate complete: {debate_rec.value}", progress_callback=progress_callback)

            # Step 3: ML prediction
            ml_prediction = None
            if enable_ml:
                await self._emit_progress(task_id, ticker, AnalysisStatus.PREDICTING, S.ML_PREDICT.start_pct, "Running ML ensemble prediction (first run may auto-train models)...", progress_callback=progress_callback)
                ml_prediction = await self._run_ml_prediction(task_id, ticker, agent_analyses)
                result.ml_prediction = ml_prediction
                await self._emit_progress(task_id, ticker, AnalysisStatus.PREDICTING, S.ML_PREDICT.end_pct, f"ML prediction: {ml_prediction.ensemble_direction.value}", progress_callback=progress_callback)

            # Step 4: RL validation (using debate rec as initial hypothesis)
            rl_validation = None
            if enable_rl_validation:
                await self._emit_progress(task_id, ticker, AnalysisStatus.VALIDATING, S.RL_VALIDATE.start_pct, "Running RL validation (first run may auto-train agent)...", progress_callback=progress_callback)
                rl_validation = await self._run_rl_validation(task_id, ticker, debate_rec, debate_conf)
                result.rl_validation = rl_validation
                status_msg = "passed" if rl_validation.validation_passed else "failed"
                await self._emit_progress(task_id, ticker, AnalysisStatus.VALIDATING, S.RL_VALIDATE.end_pct, f"RL validation {status_msg}", progress_callback=progress_callback)

            # Step 5: BLEND final recommendation from debate + ML + RL
            blended = self._blend_recommendation(
                debate_rec=debate_rec,
                debate_conf=debate_conf,
                debate_margin=debate_margin,
                ml_prediction=ml_prediction,
                rl_validation=rl_validation,
                agent_analyses=agent_analyses,
            )
            result.recommendation = blended["recommendation"]
            result.confidence = blended["confidence"]
            result.blending_details = blended  # stored for transparency

            # Done
            result.status = AnalysisStatus.COMPLETED
            result.total_execution_time_seconds = round(time.time() - start_time, 2)

            from datetime import datetime, timezone
            result.completed_at = datetime.now(timezone.utc)

            # Record prediction for continual learning
            self._record_prediction(result, agent_analyses)

            await self._emit_progress(task_id, ticker, AnalysisStatus.COMPLETED, S.FINALISE.end_pct, "Analysis complete", progress_callback=progress_callback)
            logger.info(f"Full analysis for {ticker} completed in {result.total_execution_time_seconds}s")

        except Exception as e:
            logger.error(f"Analysis pipeline failed for {ticker}: {e}")
            result.status = AnalysisStatus.FAILED
            result.error_message = sanitize_error_message(str(e))
            result.total_execution_time_seconds = round(time.time() - start_time, 2)
            await self._emit_progress(
                task_id, ticker, AnalysisStatus.FAILED, 0,
                f"Analysis failed: {sanitize_error_message(str(e))}",
                progress_callback=progress_callback,
            )

        return result

    async def _run_agents(
        self,
        task_id: str,
        ticker: str,
        selected_agents: Optional[list[str]] = None,
        progress_callback: Optional[Callable[[ProgressEvent], Any]] = None,
    ) -> list[AgentAnalysis]:
        """Run selected agents in parallel."""
        agents_to_run = self.agents
        if selected_agents:
            agents_to_run = [a for a in self.agents if a.name in selected_agents]

        if not agents_to_run:
            agents_to_run = self.agents

        async def run_single_agent(agent: BaseFinancialAgent) -> AgentAnalysis:
            agent_name = agent.name
            try:
                await self._emit_progress(
                    task_id, ticker, AnalysisStatus.RUNNING, 5,
                    f"Agent {agent_name} started", agent_name=agent_name,
                    progress_callback=progress_callback,
                )
                result = await asyncio.wait_for(
                    agent.analyze(ticker),
                    timeout=self.settings.analysis_timeout_seconds,
                )
                await self._emit_progress(
                    task_id, ticker, AnalysisStatus.RUNNING, 25,
                    f"Agent {agent_name} completed: {result.stance.value}",
                    agent_name=agent_name,
                    progress_callback=progress_callback,
                )
                return result
            except asyncio.TimeoutError:
                logger.warning(f"Agent {agent_name} timed out for {ticker}")
                return AgentAnalysis(
                    agent_name=agent_name,
                    ticker=ticker,
                    stance=Stance.NEUTRAL,
                    confidence=0.0,
                    reasoning=f"Agent timed out after {self.settings.analysis_timeout_seconds}s",
                    key_findings=["Analysis timed out — results excluded from consensus"],
                )
            except Exception as e:
                logger.error(f"Agent {agent_name} failed for {ticker}: {e}")
                return AgentAnalysis(
                    agent_name=agent_name,
                    ticker=ticker,
                    stance=Stance.NEUTRAL,
                    confidence=0.0,
                    reasoning="Agent encountered an internal error",
                    key_findings=["Agent failed — results excluded from consensus"],
                )

        results = await asyncio.gather(
            *[run_single_agent(agent) for agent in agents_to_run],
            return_exceptions=False,
        )

        return list(results)

    async def _run_debate(
        self,
        task_id: str,
        ticker: str,
        agent_analyses: list[AgentAnalysis],
    ) -> "FullDebateResult":
        """Run the 4-round debate."""
        # Only include agents that produced valid analyses
        valid_analyses = [a for a in agent_analyses if a.confidence > 0.1]

        if len(valid_analyses) < 2:
            logger.warning("Not enough valid analyses for debate, using all")
            valid_analyses = agent_analyses

        # Map agents for debate engine
        agent_map = {a.name: a for a in self.agents}
        debate_agents = [agent_map[a.agent_name] for a in valid_analyses if a.agent_name in agent_map]

        debate_engine = DebateEngine(agents=debate_agents)

        try:
            return await asyncio.wait_for(
                debate_engine.run_debate(ticker, valid_analyses),
                timeout=self.settings.analysis_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("Debate timed out, using simple consensus")
            return self._fallback_consensus(ticker, valid_analyses)
        except Exception as e:
            logger.error(f"Debate failed: {e}")
            return self._fallback_consensus(ticker, valid_analyses)

    async def _run_ml_prediction(
        self,
        task_id: str,
        ticker: str,
        agent_analyses: list[AgentAnalysis],
    ) -> EnsemblePrediction:
        """Run ML ensemble prediction."""
        try:
            return await asyncio.wait_for(
                self.ml_ensemble.predict(ticker, agent_analyses),
                timeout=self.settings.analysis_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("ML prediction timed out")
            return self.ml_ensemble._empty_prediction(ticker)
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            return self.ml_ensemble._empty_prediction(ticker)

    async def _run_rl_validation(
        self,
        task_id: str,
        ticker: str,
        recommendation: Recommendation,
        confidence: float,
    ) -> ValidationResult:
        """Run RL paper trading validation."""
        try:
            return await asyncio.wait_for(
                self.rl_validator.validate(ticker, recommendation, confidence),
                timeout=self.settings.analysis_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("RL validation timed out")
            return ValidationResult(
                ticker=ticker,
                recommendation=recommendation,
                rl_avg_position=0.0,
                rl_total_return=0.0,
                rl_max_drawdown=0.0,
                agreement_score=0.5,
                validation_passed=False,
                reason="Validation timed out",
            )
        except Exception as e:
            logger.error(f"RL validation failed: {e}")
            return ValidationResult(
                ticker=ticker,
                recommendation=recommendation,
                rl_avg_position=0.0,
                rl_total_return=0.0,
                rl_max_drawdown=0.0,
                agreement_score=0.5,
                validation_passed=False,
                reason="Validation encountered an internal error",
            )

    # ------------------------------------------------------------------
    # P0 FIX: Blended recommendation from LLM debate + ML + RL
    # ------------------------------------------------------------------
    def _blend_recommendation(
        self,
        debate_rec: Recommendation,
        debate_conf: float,
        debate_margin: float,
        ml_prediction: Optional[EnsemblePrediction],
        rl_validation: Optional[ValidationResult],
        agent_analyses: list[AgentAnalysis],
    ) -> dict[str, Any]:
        """
        Produces a final recommendation by *blending* three independent signals:

        1. **LLM debate consensus** (weight 0.50) - domain-expert reasoning
        2. **ML ensemble prediction** (weight 0.30) - quantitative forecast
        3. **RL paper-trading validation** (weight 0.20) - forward simulation

        Additional guards:
        - Risk agent veto: if risk_agent stance is STRONG_BEARISH and rec is BUY
          → downgrade to HOLD.
        - RL veto: if validation_passed=False AND RL return < -5%
          → downgrade confidence by 40% and potentially change recommendation.
        - Minimum margin: if debate winning margin < 0.05 → force HOLD.
        """
        # --- Signal extraction ---
        # 1. Debate signal
        REC_SCORES = {Recommendation.BUY: 1.0, Recommendation.HOLD: 0.0, Recommendation.SELL: -1.0}
        debate_signal = REC_SCORES[debate_rec]

        # 2. ML signal
        ml_signal = 0.0
        ml_conf = 0.0
        ml_available = False
        if ml_prediction and ml_prediction.ensemble_direction != Direction.FLAT:
            dir_score = {Direction.UP: 1.0, Direction.DOWN: -1.0, Direction.FLAT: 0.0}
            ml_signal = dir_score[ml_prediction.ensemble_direction]
            ml_conf = ml_prediction.ensemble_confidence
            ml_available = True

        # 3. RL signal
        rl_signal = 0.0
        rl_conf = 0.0
        rl_available = False
        if rl_validation:
            rl_available = True
            # RL signal: directional agreement with positive return
            if rl_validation.rl_total_return > 0.01:
                rl_signal = 1.0 if rl_validation.agreement_score > 0.5 else -0.5
            elif rl_validation.rl_total_return < -0.01:
                rl_signal = -1.0 if rl_validation.agreement_score < 0.5 else -0.5
            rl_conf = min(0.9, abs(rl_validation.rl_total_return) * 5 + 0.3)

        # --- Dynamic weight redistribution ---
        # Use RL-learned weights if available, otherwise fall back to defaults.
        # When ML or RL is disabled/unavailable, redistribute their weight to debate.
        try:
            from src.rl.weight_learner import get_weight_learner
            learned = get_weight_learner().get_weights(
                agent_analyses[0].ticker if agent_analyses else "UNKNOWN"
            )
            W_DEBATE_BASE = learned["debate"]
            W_ML_BASE = learned["ml"]
            W_RL_BASE = learned["rl"]
        except Exception:
            W_DEBATE_BASE, W_ML_BASE, W_RL_BASE = 0.50, 0.30, 0.20

        if ml_available and rl_available:
            W_DEBATE, W_ML, W_RL = W_DEBATE_BASE, W_ML_BASE, W_RL_BASE
        elif ml_available and not rl_available:
            # Redistribute RL weight proportionally
            total = W_DEBATE_BASE + W_ML_BASE
            W_DEBATE = W_DEBATE_BASE / total if total > 0 else 0.60
            W_ML = W_ML_BASE / total if total > 0 else 0.40
            W_RL = 0.00
        elif not ml_available and rl_available:
            total = W_DEBATE_BASE + W_RL_BASE
            W_DEBATE = W_DEBATE_BASE / total if total > 0 else 0.70
            W_ML = 0.00
            W_RL = W_RL_BASE / total if total > 0 else 0.30
        else:
            W_DEBATE, W_ML, W_RL = 1.00, 0.00, 0.00

        blended_score = (
            W_DEBATE * debate_signal * debate_conf
            + W_ML * ml_signal * ml_conf
            + W_RL * rl_signal * rl_conf
        )

        # Map blended score to recommendation
        if blended_score > 0.15:
            final_rec = Recommendation.BUY
        elif blended_score < -0.15:
            final_rec = Recommendation.SELL
        else:
            final_rec = Recommendation.HOLD

        # --- Confidence calculation ---
        # Only include confidences from available signals
        raw_conf = W_DEBATE * debate_conf
        if ml_available:
            raw_conf += W_ML * ml_conf
        if rl_available:
            raw_conf += W_RL * rl_conf
        final_conf = min(0.95, max(0.1, raw_conf))

        # --- Guard: minimum debate margin ---
        MIN_MARGIN = 0.05
        margin_too_low = debate_margin < MIN_MARGIN
        if margin_too_low and final_rec != Recommendation.HOLD:
            logger.info(
                f"Debate margin {debate_margin:.3f} < {MIN_MARGIN}: "
                f"downgrading {final_rec.value}→HOLD"
            )
            final_rec = Recommendation.HOLD
            final_conf *= 0.7

        # --- Guard: RL veto ---
        rl_vetoed = False
        if rl_validation and not rl_validation.validation_passed:
            if rl_validation.rl_total_return < -0.05:
                logger.info(
                    f"RL veto: validation failed with return "
                    f"{rl_validation.rl_total_return:.2%} → downgrading"
                )
                rl_vetoed = True
                final_conf *= 0.6
                if final_rec == Recommendation.BUY:
                    final_rec = Recommendation.HOLD
                elif final_rec == Recommendation.SELL:
                    final_rec = Recommendation.HOLD

        # --- Guard: Risk agent veto ---
        risk_vetoed = False
        risk_analysis = next(
            (a for a in agent_analyses if a.agent_name == "risk_agent"), None
        )
        if risk_analysis and risk_analysis.stance == Stance.STRONG_BEARISH:
            if final_rec == Recommendation.BUY:
                logger.info("Risk agent STRONG_BEARISH veto: BUY→HOLD")
                risk_vetoed = True
                final_rec = Recommendation.HOLD
                final_conf *= 0.7

        final_conf = round(min(0.95, max(0.1, final_conf)), 3)

        return {
            "recommendation": final_rec,
            "confidence": final_conf,
            "blended_score": round(blended_score, 4),
            "debate_signal": round(debate_signal * debate_conf, 4),
            "ml_signal": round(ml_signal * ml_conf, 4),
            "rl_signal": round(rl_signal * rl_conf, 4),
            "weights": {"debate": W_DEBATE, "ml": W_ML, "rl": W_RL},
            "debate_recommendation": debate_rec.value,
            "debate_confidence": round(debate_conf, 3),
            "debate_margin": round(debate_margin, 3),
            "ml_direction": ml_prediction.ensemble_direction.value if ml_prediction else None,
            "ml_confidence": round(ml_conf, 3),
            "rl_validation_passed": rl_validation.validation_passed if rl_validation else None,
            "rl_total_return": round(rl_validation.rl_total_return, 4) if rl_validation else None,
            "guards_applied": {
                "margin_too_low": margin_too_low,
                "rl_vetoed": rl_vetoed,
                "risk_vetoed": risk_vetoed,
            },
        }

    def _fallback_consensus(self, ticker: str, analyses: list[AgentAnalysis]) -> "FullDebateResult":
        """Plurality vote when debate fails."""
        from src.debate.schemas import ConsensusResult, DebateRoundResult, FullDebateResult
        from src.data.schemas import STANCE_TO_RECOMMENDATION

        # Map stances to recommendation categories
        tally = {"BUY": 0, "HOLD": 0, "SELL": 0}
        for a in analyses:
            cat = STANCE_TO_RECOMMENDATION.get(a.stance.value, "HOLD")
            tally[cat] += 1

        total = max(len(analyses), 1)

        # Plurality: whoever has the most votes wins
        winner = max(tally, key=tally.get)
        rec = Recommendation(winner)

        avg_conf = sum(a.confidence for a in analyses) / total

        consensus = ConsensusResult(
            recommendation=rec,
            confidence=round(avg_conf, 3),
            vote_breakdown={
                "BUY": tally["BUY"] / total,
                "HOLD": tally["HOLD"] / total,
                "SELL": tally["SELL"] / total,
            },
            dissenting_views=[],
            key_arguments_for=[a.key_findings[0] for a in analyses if a.key_findings][:3],
            key_arguments_against=[],
            winning_margin=abs(max(tally.values()) - sorted(tally.values())[-2]) / total if total > 0 else 0.0,
        )

        return FullDebateResult(
            ticker=ticker,
            rounds=[],
            consensus=consensus,
            agent_final_positions={
                a.agent_name: {
                    "vote": STANCE_TO_RECOMMENDATION.get(a.stance.value, "HOLD"),
                    "confidence": a.confidence,
                }
                for a in analyses
            },
        )

    def _convert_debate_result(self, debate_result: "FullDebateResult") -> DebateResult:
        """Convert FullDebateResult to the API DebateResult schema."""
        from src.data.schemas import ConsensusResult as APIConsensus, DebateRound

        rounds = []
        for r in debate_result.rounds:
            rounds.append(DebateRound(
                round_number=r.round_number,
                round_type=r.round_type,
                entries=r.entries,
            ))

        consensus = APIConsensus(
            recommendation=debate_result.consensus.recommendation,
            confidence=debate_result.consensus.confidence,
            vote_breakdown=debate_result.consensus.vote_breakdown,
            dissenting_views=debate_result.consensus.dissenting_views,
            key_arguments_for=debate_result.consensus.key_arguments_for,
            key_arguments_against=debate_result.consensus.key_arguments_against,
        )

        return DebateResult(
            ticker=debate_result.ticker,
            rounds=rounds,
            consensus=consensus,
            agent_final_positions=debate_result.agent_final_positions,
        )

    async def _emit_progress(
        self,
        task_id: str,
        ticker: str,
        status: AnalysisStatus,
        progress_pct: float,
        message: str,
        agent_name: Optional[str] = None,
        progress_callback: Optional[Callable[[ProgressEvent], Any]] = None,
    ):
        """Emit a progress event if a callback is registered."""
        if progress_callback:
            event = ProgressEvent(
                task_id=task_id,
                event_type=f"status_{status.value.lower()}",
                agent_name=agent_name,
                status=status,
                progress_pct=progress_pct,
                message=message,
            )
            try:
                result = progress_callback(event)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.warning(f"Progress callback error: {e}")

    async def run_single_agent(
        self,
        agent_name: str,
        ticker: str,
    ) -> Optional[AgentAnalysis]:
        """Run a single named agent for testing or targeted analysis."""
        agent_map = {a.name: a for a in self.agents}
        agent = agent_map.get(agent_name)
        if not agent:
            return None
        return await agent.analyze(ticker)

    def get_agent_names(self) -> list[str]:
        """Return list of available agent names."""
        return [a.name for a in self.agents]

    def _record_prediction(
        self,
        result: FullAnalysisResult,
        agent_analyses: list[AgentAnalysis],
    ):
        """Record the prediction for continual learning tracking."""
        try:
            from src.core.prediction_tracker import PredictionRecord, get_prediction_tracker
            from src.core.market_data_cache import cached_yf_info

            tracker = get_prediction_tracker()

            # Try to get current price
            price = None
            try:
                info = cached_yf_info(result.ticker)
                price = info.get("currentPrice") or info.get("regularMarketPrice")
            except Exception as e:
                logger.debug(f"Could not fetch current price for {result.ticker}: {e}")

            # Build agent votes map
            agent_votes = {}
            for a in agent_analyses:
                agent_votes[a.agent_name] = STANCE_TO_RECOMMENDATION.get(
                    a.stance.value, "HOLD"
                )

            record = PredictionRecord(
                prediction_id=result.task_id,
                ticker=result.ticker,
                task_id=result.task_id,
                recommendation=result.recommendation.value if result.recommendation else "HOLD",
                confidence=result.confidence or 0.5,
                predicted_direction=(
                    result.ml_prediction.ensemble_direction.value
                    if result.ml_prediction else None
                ),
                agent_votes=agent_votes,
                ml_prediction=(
                    result.ml_prediction.ensemble_direction.value
                    if result.ml_prediction else None
                ),
                rl_validation_passed=(
                    result.rl_validation.validation_passed
                    if result.rl_validation else None
                ),
                debate_recommendation=(
                    result.blending_details.get("debate_recommendation")
                    if result.blending_details else None
                ),
                blending_weights=(
                    result.blending_details.get("weights", {})
                    if result.blending_details else {}
                ),
                price_at_prediction=price,
            )
            tracker.record(record)
        except Exception as e:
            logger.warning(f"Failed to record prediction: {e}")
