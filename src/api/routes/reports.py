"""
Reports API Routes — On-demand decision report generation, retrieval, and verification.

Endpoints:
  POST /reports/generate/{ticker}              - Generate a fresh report for a ticker
  POST /reports/generate-from-task/{task_id}   - Generate from an existing analysis task
  GET  /reports                                - List reports (with optional ticker filter)
  GET  /reports/{report_id}                    - Get full report
  GET  /reports/{report_id}/summary            - Get report summary (no charts)
  GET  /reports/{report_id}/charts             - Get all charts for a report
  GET  /reports/{report_id}/charts/{chart_type} - Get a specific chart
  GET  /reports/{report_id}/counterfactuals    - Get counterfactual analysis
  GET  /reports/{report_id}/verify             - Verify report integrity
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/reports", tags=["Reports"])


# ── Generation ────────────────────────────────────────────────────

@router.post("/generate/{ticker}")
async def generate_fresh_report(ticker: str):
    """Generate a fresh decision report for a ticker (runs ML + risk on the spot)."""
    ticker = ticker.upper().strip()
    if not ticker or len(ticker) > 10:
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")

    from src.reports.generator import DecisionReportGenerator

    gen = DecisionReportGenerator()
    try:
        report = await gen.generate_fresh(ticker)
        return _report_to_response(report)
    except Exception as e:
        logger.error(f"Report generation failed for {ticker}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")


@router.post("/generate-from-task/{task_id}")
async def generate_report_from_task(task_id: str):
    """Generate a decision report from an existing completed analysis task."""
    if not task_id:
        raise HTTPException(status_code=400, detail="task_id is required")

    from src.reports.generator import DecisionReportGenerator

    gen = DecisionReportGenerator()
    try:
        report = await gen.generate_from_task(task_id)
        return _report_to_response(report)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Report generation failed for task {task_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")


# ── Retrieval ─────────────────────────────────────────────────────

@router.get("")
async def list_reports(
    ticker: Optional[str] = Query(None, description="Filter by ticker"),
    limit: int = Query(50, ge=1, le=200, description="Max results"),
):
    """List reports, optionally filtered by ticker."""
    from src.reports.store import ReportStore

    store = ReportStore.get_instance()
    entries = store.list_reports(ticker=ticker.upper() if ticker else None, limit=limit)
    return {"reports": entries, "total": len(entries)}


@router.get("/{report_id}")
async def get_report(report_id: str):
    """Get a full decision report by ID (includes charts and counterfactuals)."""
    report = _load_report(report_id)
    return _report_to_response(report)


@router.get("/{report_id}/summary")
async def get_report_summary(report_id: str):
    """Get report summary without charts (lighter payload)."""
    report = _load_report(report_id)
    resp = _report_to_response(report)
    resp.pop("charts", None)
    return resp


@router.get("/{report_id}/charts")
async def get_report_charts(report_id: str):
    """Get all charts for a report."""
    report = _load_report(report_id)
    return {
        "report_id": report.report_id,
        "ticker": report.ticker,
        "charts": [
            {
                "chart_type": c.chart_type,
                "title": c.title,
                "description": c.description,
                "image_base64": c.image_base64,
                "format": c.format,
                "width": c.width,
                "height": c.height,
            }
            for c in report.charts
        ],
    }


@router.get("/{report_id}/charts/{chart_type}")
async def get_report_chart(report_id: str, chart_type: str):
    """Get a specific chart from a report."""
    report = _load_report(report_id)
    chart = next((c for c in report.charts if c.chart_type == chart_type), None)
    if not chart:
        available = [c.chart_type for c in report.charts]
        raise HTTPException(
            status_code=404,
            detail=f"Chart type '{chart_type}' not found. Available: {available}",
        )
    return {
        "chart_type": chart.chart_type,
        "title": chart.title,
        "description": chart.description,
        "image_base64": chart.image_base64,
        "format": chart.format,
        "width": chart.width,
        "height": chart.height,
    }


@router.get("/{report_id}/counterfactuals")
async def get_report_counterfactuals(report_id: str):
    """Get counterfactual analysis for a report."""
    report = _load_report(report_id)
    return {
        "report_id": report.report_id,
        "ticker": report.ticker,
        "action": report.action,
        "counterfactuals": [
            {
                "scenario_name": cf.scenario_name,
                "condition": cf.condition,
                "original_action": cf.original_action,
                "changed_action": cf.changed_action,
                "action_changed": cf.action_changed,
                "confidence_delta": cf.confidence_delta,
                "explanation": cf.explanation,
                "risk_impact": cf.risk_impact,
            }
            for cf in report.counterfactuals
        ],
    }


@router.get("/{report_id}/verify")
async def verify_report_integrity(report_id: str):
    """Verify the integrity (SHA-256 checksum) of a stored report."""
    from src.reports.store import ReportStore

    store = ReportStore.get_instance()
    try:
        is_valid = store.verify(report_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return {
        "report_id": report_id,
        "integrity_valid": is_valid,
        "verification": "SHA-256 checksum match" if is_valid else "CHECKSUM MISMATCH — possible tampering",
    }


# ── Helpers ───────────────────────────────────────────────────────

def _load_report(report_id: str):
    from src.reports.store import ReportStore

    store = ReportStore.get_instance()
    report = store.get(report_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return report


def _report_to_response(report) -> dict:
    """Convert a DecisionReport to a JSON-serializable response dict."""
    resp = {
        "report_id": report.report_id,
        "ticker": report.ticker,
        "task_id": report.task_id,
        "mode": report.mode,
        "generated_at": report.generated_at.isoformat() if report.generated_at else None,
        "action": report.action,
        "confidence": report.confidence,
        "confidence_label": report.confidence_label,
        "strength": report.strength,
        "rationale": report.rationale,
        "regime_context": report.regime_context,
        "top_signals": report.top_signals,
        "paper_pnl_pct": report.paper_pnl_pct,
        "paper_max_drawdown_pct": report.paper_max_drawdown_pct,
        "paper_sharpe_proxy": report.paper_sharpe_proxy,
        "paper_turnover": report.paper_turnover,
        "transaction_costs_pct": report.transaction_costs_pct,
        "data_window_start": report.data_window_start,
        "data_window_end": report.data_window_end,
        "checksum": report.checksum,
    }

    # Market data
    if report.market_data:
        md = report.market_data
        resp["market_data"] = {
            "ticker": md.ticker,
            "current_price": md.current_price,
            "high_52w": md.high_52w,
            "low_52w": md.low_52w,
            "prices_60d": md.prices_60d,
            "dates_60d": md.dates_60d,
            "daily_returns_60d": md.daily_returns_60d,
        }

    # Agent outputs
    if report.agent_outputs:
        resp["agent_outputs"] = [
            {
                "agent_name": a.agent_name,
                "display_name": a.display_name,
                "stance": a.stance,
                "confidence": a.confidence,
                "reasoning": a.reasoning,
                "key_findings": a.key_findings,
            }
            for a in report.agent_outputs
        ]

    # ML prediction
    if report.ml_prediction:
        mp = report.ml_prediction
        resp["ml_prediction"] = {
            "ensemble_direction": mp.ensemble_direction,
            "ensemble_magnitude": mp.ensemble_magnitude,
            "ensemble_confidence": mp.ensemble_confidence,
            "prediction_horizon_days": mp.prediction_horizon_days,
            "model_predictions": mp.model_predictions,
            "model_weights": mp.model_weights,
        }

    # RL validation
    if report.rl_validation:
        rv = report.rl_validation
        resp["rl_validation"] = {
            "validation_passed": rv.validation_passed,
            "agreement_score": rv.agreement_score,
            "rl_total_return": rv.rl_total_return,
            "rl_sharpe_ratio": rv.rl_sharpe_ratio,
            "rl_max_drawdown": rv.rl_max_drawdown,
            "reason": rv.reason,
        }

    # Risk metrics
    if report.risk_metrics:
        rm = report.risk_metrics
        resp["risk_metrics"] = {
            "var_95_pct": rm.var_95_pct,
            "var_99_pct": rm.var_99_pct,
            "cvar_pct": rm.cvar_pct,
            "annualized_volatility_pct": rm.annualized_volatility_pct,
            "volatility_regime": rm.volatility_regime,
            "current_drawdown_pct": rm.current_drawdown_pct,
            "max_drawdown_pct": rm.max_drawdown_pct,
            "beta": rm.beta,
            "overall_risk_level": rm.overall_risk_level,
            "risk_score": rm.risk_score,
        }

    # Blending
    if report.blending:
        bl = report.blending
        resp["blending"] = {
            "recommendation": bl.recommendation,
            "confidence": bl.confidence,
            "blended_score": bl.blended_score,
            "weights": bl.weights,
            "debate_signal": bl.debate_signal,
            "ml_signal": bl.ml_signal,
            "rl_signal": bl.rl_signal,
            "guards_applied": bl.guards_applied,
        }

    # Portfolio
    if report.portfolio:
        pf = report.portfolio
        resp["portfolio"] = {
            "portfolio_value": pf.portfolio_value,
            "cash": pf.cash,
            "total_return_pct": pf.total_return_pct,
            "open_positions": pf.open_positions,
            "total_trades": pf.total_trades,
            "win_rate": pf.win_rate,
            "max_drawdown_pct": pf.max_drawdown_pct,
        }

    # Charts
    resp["charts"] = [
        {
            "chart_type": c.chart_type,
            "title": c.title,
            "description": c.description,
            "image_base64": c.image_base64,
            "format": c.format,
            "width": c.width,
            "height": c.height,
        }
        for c in report.charts
    ]

    # Counterfactuals
    resp["counterfactuals"] = [
        {
            "scenario_name": cf.scenario_name,
            "condition": cf.condition,
            "original_action": cf.original_action,
            "changed_action": cf.changed_action,
            "action_changed": cf.action_changed,
            "confidence_delta": cf.confidence_delta,
            "explanation": cf.explanation,
            "risk_impact": cf.risk_impact,
        }
        for cf in report.counterfactuals
    ]

    return resp
