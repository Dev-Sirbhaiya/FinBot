"""
Decision Report Generator — Orchestrates point-in-time report creation.

On user request:
  1. Fetches and freezes all current state (market data, predictions, etc.)
  2. Computes risk metrics
  3. Runs counterfactual scenarios
  4. Generates all charts
  5. Produces an immutable, checksummed DecisionReport
  6. Stores in ReportStore

Can operate in two modes:
  - From a completed analysis (task_id) — uses cached pipeline results
  - Fresh (ticker only) — runs risk metrics + ML prediction on the spot
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from src.reports.snapshot import (
    ChartData,
    CounterfactualScenario,
    DecisionReport,
    FrozenAgentOutput,
    FrozenBlending,
    FrozenMarketData,
    FrozenMLPrediction,
    FrozenPortfolioState,
    FrozenRiskMetrics,
    FrozenRLValidation,
)

logger = logging.getLogger(__name__)


class DecisionReportGenerator:
    """
    Generates bank-grade, point-in-time decision reports.

    Usage:
        gen = DecisionReportGenerator()

        # From a completed analysis task
        report = await gen.generate_from_task(task_id)

        # Fresh report for a ticker (runs ML + risk on the spot)
        report = await gen.generate_fresh(ticker)
    """

    async def generate_from_task(
        self,
        task_id: str,
        mode: str = "SNAPSHOT",
    ) -> DecisionReport:
        """Generate a report from an existing analysis task."""
        from src.api.dependencies import get_task_manager

        task_manager = get_task_manager()
        task_state = await task_manager.get_task(task_id)
        if not task_state or not task_state.result:
            raise ValueError(f"Task {task_id} not found or has no result")

        result = task_state.result
        if result.status.value not in ("completed", "COMPLETED"):
            raise ValueError(f"Task {task_id} is not completed (status: {result.status.value})")

        ticker = result.ticker

        # 1. Freeze market data
        market_data = await self._freeze_market_data(ticker)

        # 2. Freeze agent outputs
        agent_outputs = [
            FrozenAgentOutput(
                agent_name=a.agent_name,
                display_name=a.agent_name.replace("_", " ").title(),
                stance=a.stance.value,
                confidence=a.confidence,
                reasoning=a.reasoning,
                key_findings=a.key_findings,
                evidence_count=len(a.evidence),
                execution_time_seconds=a.execution_time_seconds,
                llm_provider=a.llm_provider_used,
            )
            for a in result.agent_analyses
        ]

        # 3. Freeze ML prediction
        ml_pred = None
        if result.ml_prediction:
            p = result.ml_prediction
            ml_pred = FrozenMLPrediction(
                ensemble_direction=p.ensemble_direction.value,
                ensemble_magnitude=p.ensemble_magnitude,
                ensemble_confidence=p.ensemble_confidence,
                prediction_horizon_days=p.prediction_horizon_days,
                prediction_std=p.prediction_std,
                model_predictions=[
                    {
                        "name": m.model_name,
                        "model_name": m.model_name,
                        "direction": m.direction.value,
                        "magnitude": m.magnitude,
                        "confidence": m.confidence,
                    }
                    for m in p.model_predictions
                ],
                model_weights=p.model_weights,
            )

        # 4. Freeze RL validation
        rl_val = None
        if result.rl_validation:
            rv = result.rl_validation
            rl_val = FrozenRLValidation(
                validation_passed=rv.validation_passed,
                agreement_score=rv.agreement_score,
                rl_total_return=rv.rl_total_return,
                rl_sharpe_ratio=rv.rl_sharpe_ratio,
                rl_max_drawdown=rv.rl_max_drawdown,
                rl_avg_position=rv.rl_avg_position,
                reason=rv.reason,
                trade_log=[
                    {
                        "step": t.step,
                        "action": t.action,
                        "price": t.price,
                        "portfolio_value": t.portfolio_value,
                        "daily_return": t.daily_return,
                    }
                    for t in rv.trade_log[:100]
                ],
            )

        # 5. Freeze blending
        blending = None
        bd = result.blending_details
        if bd:
            blending = FrozenBlending(
                recommendation=bd.get("recommendation", "HOLD"),
                confidence=bd.get("confidence", 0.5),
                blended_score=bd.get("blended_score", 0.0),
                weights=bd.get("weights", {}),
                debate_signal=bd.get("debate_signal", 0.0),
                ml_signal=bd.get("ml_signal", 0.0),
                rl_signal=bd.get("rl_signal", 0.0),
                guards_applied=bd.get("guards_applied", {}),
            )
            # Handle Recommendation enum
            rec_val = bd.get("recommendation", "HOLD")
            if hasattr(rec_val, "value"):
                blending.recommendation = rec_val.value

        # 6. Freeze risk metrics
        risk_metrics = await self._compute_risk_snapshot(ticker)

        # 7. Portfolio state
        portfolio = self._freeze_portfolio(result.rl_validation)

        # 8. Build decision info
        rec = result.recommendation.value if result.recommendation else "HOLD"
        conf = result.confidence or 0.5

        # Top signals
        top_signals = self._extract_top_signals(result)

        # Regime context
        regime = risk_metrics.volatility_regime if risk_metrics else "NORMAL"
        trend = "bullish" if rec == "BUY" else "bearish" if rec == "SELL" else "neutral"
        regime_context = f"{regime} volatility regime, {trend} momentum"

        # Paper trading metrics
        paper_pnl = 0.0
        paper_dd = 0.0
        paper_sharpe = None
        paper_turnover = 0
        tx_costs = 0.0
        if result.rl_validation:
            paper_pnl = result.rl_validation.rl_total_return * 100
            paper_dd = result.rl_validation.rl_max_drawdown * 100
            paper_sharpe = result.rl_validation.rl_sharpe_ratio
            paper_turnover = len(result.rl_validation.trade_log)
            tx_costs = paper_turnover * 0.1  # 10bps per trade

        report = DecisionReport(
            ticker=ticker,
            task_id=task_id,
            mode=mode,
            action=rec,
            confidence=conf,
            confidence_label=self._conf_label(conf),
            strength=self._strength(conf, agent_outputs, ml_pred),
            rationale=self._build_rationale(result),
            market_data=market_data,
            agent_outputs=agent_outputs,
            ml_prediction=ml_pred,
            rl_validation=rl_val,
            risk_metrics=risk_metrics,
            blending=blending,
            portfolio=portfolio,
            top_signals=top_signals,
            regime_context=regime_context,
            paper_pnl_pct=round(paper_pnl, 2),
            paper_max_drawdown_pct=round(paper_dd, 2),
            paper_sharpe_proxy=paper_sharpe,
            paper_turnover=paper_turnover,
            transaction_costs_pct=round(tx_costs, 3),
            data_window_start=market_data.dates_60d[0] if market_data and market_data.dates_60d else None,
            data_window_end=market_data.dates_60d[-1] if market_data and market_data.dates_60d else None,
        )

        # 9. Counterfactual analysis
        from src.reports.counterfactual import generate_counterfactuals
        report.counterfactuals = generate_counterfactuals(report)

        # 10. Generate charts (run in executor — kaleido uses asyncio.run() internally,
        #     which conflicts with the running FastAPI event loop if called directly)
        from src.reports.charts import generate_all_charts
        loop = asyncio.get_running_loop()
        report.charts = await loop.run_in_executor(None, generate_all_charts, report)

        # 11. Finalize and store
        report.finalize()
        from src.reports.store import ReportStore
        ReportStore.get_instance().save(report)

        # 12. Audit
        self._audit_report(report)

        return report

    async def generate_fresh(
        self,
        ticker: str,
        mode: str = "SNAPSHOT",
    ) -> DecisionReport:
        """Generate a report without a prior analysis — runs risk + ML on the spot."""
        ticker = ticker.upper()

        # Market data
        market_data = await self._freeze_market_data(ticker)

        # Risk metrics
        risk_metrics = await self._compute_risk_snapshot(ticker)

        # Try ML prediction
        ml_pred = None
        try:
            from src.ml.ensemble import EnsembleMetaLearner
            ensemble = EnsembleMetaLearner()
            prediction = await ensemble.predict(ticker)
            if prediction:
                ml_pred = FrozenMLPrediction(
                    ensemble_direction=prediction.ensemble_direction.value,
                    ensemble_magnitude=prediction.ensemble_magnitude,
                    ensemble_confidence=prediction.ensemble_confidence,
                    prediction_horizon_days=prediction.prediction_horizon_days,
                    prediction_std=prediction.prediction_std,
                    model_predictions=[
                        {
                            "name": m.model_name,
                            "model_name": m.model_name,
                            "direction": m.direction.value,
                            "magnitude": m.magnitude,
                            "confidence": m.confidence,
                        }
                        for m in prediction.model_predictions
                    ],
                    model_weights=prediction.model_weights,
                )
        except Exception as e:
            logger.warning(f"ML prediction failed for {ticker}: {e}")

        # Derive action from available signals
        action = "HOLD"
        confidence = 0.5
        if ml_pred:
            dir_val = ml_pred.ensemble_direction
            if isinstance(dir_val, str):
                d = dir_val
            else:
                d = dir_val.value if hasattr(dir_val, "value") else str(dir_val)
            if d == "UP":
                action = "BUY"
            elif d == "DOWN":
                action = "SELL"
            confidence = ml_pred.ensemble_confidence

        report = DecisionReport(
            ticker=ticker,
            mode=mode,
            action=action,
            confidence=confidence,
            confidence_label=self._conf_label(confidence),
            strength=self._strength(confidence, [], ml_pred),
            rationale=f"Fresh analysis based on ML prediction and risk assessment for {ticker}.",
            market_data=market_data,
            ml_prediction=ml_pred,
            risk_metrics=risk_metrics,
            regime_context=f"{risk_metrics.volatility_regime if risk_metrics else 'NORMAL'} volatility regime",
            data_window_start=market_data.dates_60d[0] if market_data and market_data.dates_60d else None,
            data_window_end=market_data.dates_60d[-1] if market_data and market_data.dates_60d else None,
        )

        from src.reports.counterfactual import generate_counterfactuals
        report.counterfactuals = generate_counterfactuals(report)

        from src.reports.charts import generate_all_charts
        loop = asyncio.get_running_loop()
        report.charts = await loop.run_in_executor(None, generate_all_charts, report)

        report.finalize()
        from src.reports.store import ReportStore
        ReportStore.get_instance().save(report)
        self._audit_report(report)

        return report

    # ── Data Freezing Helpers ─────────────────────────────────────

    async def _freeze_market_data(self, ticker: str) -> FrozenMarketData:
        """Fetch and freeze market data snapshot."""
        try:
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(None, self._fetch_prices, ticker)
            return data
        except Exception as e:
            logger.warning(f"Market data freeze failed for {ticker}: {e}")
            return FrozenMarketData(ticker=ticker)

    def _fetch_prices(self, ticker: str) -> FrozenMarketData:
        from src.core.market_data_cache import cached_yf_history
        df = cached_yf_history(ticker, period="1y")
        if df.empty:
            return FrozenMarketData(ticker=ticker)

        closes = df["Close"].values.flatten().tolist()
        volumes = df["Volume"].values.flatten().tolist() if "Volume" in df.columns else []
        dates = [d.strftime("%Y-%m-%d") for d in df.index]

        returns_60d = []
        if len(closes) > 1:
            all_returns = [
                (closes[i] - closes[i - 1]) / closes[i - 1]
                for i in range(1, len(closes))
            ]
            returns_60d = all_returns[-60:]

        current = closes[-1] if closes else 0
        high_52w = max(closes[-252:]) if len(closes) >= 252 else max(closes) if closes else 0
        low_52w = min(closes[-252:]) if len(closes) >= 252 else min(closes) if closes else 0

        return FrozenMarketData(
            ticker=ticker,
            current_price=current,
            prices_5d=closes[-5:],
            prices_20d=closes[-20:],
            prices_60d=closes[-60:],
            volumes_20d=volumes[-20:] if volumes else [],
            dates_60d=dates[-60:],
            daily_returns_60d=returns_60d,
            high_52w=high_52w,
            low_52w=low_52w,
        )

    async def _compute_risk_snapshot(self, ticker: str) -> Optional[FrozenRiskMetrics]:
        """Compute and freeze risk metrics."""
        try:
            from src.risk.governance import RiskGovernanceEngine
            engine = RiskGovernanceEngine.get_instance()
            profile = await engine.compute_risk_profile(ticker)
            return FrozenRiskMetrics(
                var_95_pct=profile.var_95,
                var_99_pct=profile.var_99,
                cvar_pct=profile.cvar,
                annualized_volatility_pct=profile.annualized_volatility,
                volatility_regime=profile.volatility_regime,
                current_drawdown_pct=profile.current_drawdown,
                max_drawdown_pct=profile.max_drawdown,
                beta=profile.beta,
                overall_risk_level=profile.risk_rating,
                risk_score=profile.risk_score,
            )
        except Exception as e:
            logger.warning(f"Risk snapshot failed for {ticker}: {e}")
            return None

    def _freeze_portfolio(self, rl_validation) -> Optional[FrozenPortfolioState]:
        if not rl_validation:
            return None
        ps = rl_validation.paper_portfolio_summary
        if not ps:
            return FrozenPortfolioState(
                portfolio_value=100_000,
                total_return_pct=rl_validation.rl_total_return * 100,
                max_drawdown_pct=rl_validation.rl_max_drawdown * 100,
            )
        return FrozenPortfolioState(
            portfolio_value=ps.get("portfolio_value", 100_000),
            cash=ps.get("cash", 0),
            total_return_pct=ps.get("total_return_pct", 0),
            open_positions=ps.get("open_positions", 0),
            total_trades=ps.get("total_trades", 0),
            win_rate=ps.get("win_rate", 0),
            max_drawdown_pct=ps.get("max_drawdown_pct", 0),
        )

    # ── Decision Helpers ──────────────────────────────────────────

    def _extract_top_signals(self, result) -> list[str]:
        signals = []
        # From debate key arguments
        if result.debate_result and result.debate_result.consensus:
            for arg in result.debate_result.consensus.key_arguments_for[:2]:
                signals.append(arg[:120])
        # From ML
        if result.ml_prediction:
            d = result.ml_prediction.ensemble_direction.value
            m = result.ml_prediction.ensemble_magnitude
            signals.append(
                f"ML ensemble predicts {d} ({m:+.1f}%) with "
                f"{result.ml_prediction.ensemble_confidence:.0%} confidence"
            )
        # From RL
        if result.rl_validation:
            if result.rl_validation.validation_passed:
                signals.append(
                    f"RL validation passed (return: {result.rl_validation.rl_total_return:+.1%})"
                )
            else:
                signals.append(f"RL validation failed: {result.rl_validation.reason[:80]}")
        return signals[:5]

    def _build_rationale(self, result) -> str:
        parts = []
        if result.debate_result and result.debate_result.consensus:
            c = result.debate_result.consensus
            parts.append(
                f"Debate consensus: {c.recommendation.value} ({c.confidence:.0%})"
            )
        if result.ml_prediction:
            p = result.ml_prediction
            parts.append(
                f"ML: {p.ensemble_direction.value} {p.ensemble_magnitude:+.1f}%"
            )
        if result.rl_validation:
            status = "passed" if result.rl_validation.validation_passed else "failed"
            parts.append(f"RL validation {status}")
        return " | ".join(parts) if parts else "Insufficient data for rationale."

    def _conf_label(self, conf: float) -> str:
        if conf >= 0.8:
            return "Very High"
        elif conf >= 0.65:
            return "High"
        elif conf >= 0.5:
            return "Moderate"
        elif conf >= 0.35:
            return "Low"
        return "Very Low"

    def _strength(self, conf, agents, ml_pred) -> str:
        score = conf * 0.6
        # Add agreement factor: count agents aligned with the recommendation direction
        if agents:
            stances = [a.stance if isinstance(a, FrozenAgentOutput) else a for a in agents]
            bullish = sum(1 for s in stances if s in ("BULLISH", "STRONG_BULLISH"))
            bearish = sum(1 for s in stances if s in ("BEARISH", "STRONG_BEARISH"))
            total = len(stances) or 1
            # Use the larger faction (bullish or bearish) so SELL recs aren't weaker
            aligned = max(bullish, bearish)
            score += (aligned / total) * 0.2
        if ml_pred and ml_pred.ensemble_confidence > 0.6:
            score += 0.2
        if score >= 0.7:
            return "STRONG"
        elif score >= 0.45:
            return "MODERATE"
        return "WEAK"

    def _audit_report(self, report: DecisionReport):
        try:
            from src.core.audit import audit_log
            audit_log(
                event_type="report_generated",
                component="DecisionReportGenerator",
                action="generate_report",
                ticker=report.ticker,
                task_id=report.task_id,
                output_summary={
                    "report_id": report.report_id,
                    "action": report.action,
                    "confidence": report.confidence,
                    "mode": report.mode,
                    "charts_count": len(report.charts),
                    "counterfactuals_count": len(report.counterfactuals),
                    "checksum": report.checksum,
                },
            )
        except Exception:
            pass  # Audit failures should never break report generation
