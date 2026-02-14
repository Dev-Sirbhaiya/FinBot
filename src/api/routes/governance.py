"""
Governance API Routes — Risk governance, stress testing, audit trail, explainability.

Endpoints:
  Risk:
    GET  /governance/risk/{ticker}          - Single ticker risk profile
    POST /governance/risk/portfolio         - Multi-ticker portfolio risk
    GET  /governance/risk/limits            - Current risk limits
    PUT  /governance/risk/limits            - Set a risk limit
    GET  /governance/alerts                 - Active risk alerts
    DELETE /governance/alerts               - Clear alerts

  Stress Testing:
    GET  /governance/stress/scenarios       - List available scenarios
    POST /governance/stress/{ticker}        - Run stress test
    POST /governance/stress/{ticker}/all    - Run all scenarios
    GET  /governance/stress/{ticker}/latest - Latest results

  Audit Trail:
    GET  /governance/audit/entries          - Query audit entries
    GET  /governance/audit/entry/{audit_id} - Single entry
    GET  /governance/audit/verify/{audit_id}- Verify integrity

  Explainability:
    POST /governance/explain/{ticker}       - Explain latest ML prediction
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Query

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/governance", tags=["Risk Governance"])


# ── Risk Governance ───────────────────────────────────────────────

@router.post("/risk/portfolio")
async def get_portfolio_risk(
    tickers: list[str] = Body(..., embed=True),
):
    """Compute portfolio-level risk across multiple tickers."""
    from src.risk.governance import RiskGovernanceEngine
    if not tickers:
        raise HTTPException(status_code=400, detail="Provide at least one ticker")
    engine = RiskGovernanceEngine.get_instance()
    try:
        result = await engine.compute_portfolio_risk(tickers[:20])  # cap at 20
        return result
    except Exception as e:
        logger.error(f"Portfolio risk failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/risk/limits")
async def get_risk_limits():
    """Get current risk limits / thresholds."""
    from src.risk.governance import RiskGovernanceEngine
    engine = RiskGovernanceEngine.get_instance()
    return {"limits": engine.get_limits()}


@router.put("/risk/limits")
async def set_risk_limit(
    metric: str,
    threshold: float,
    direction: str = "above",
    severity: str = "warning",
    description: str = "",
):
    """Add or update a risk limit."""
    from src.risk.governance import RiskGovernanceEngine
    engine = RiskGovernanceEngine.get_instance()
    result = engine.set_limit(metric, threshold, direction, severity, description)
    return {"status": "ok", "limit": result}


@router.get("/risk/{ticker}")
async def get_risk_profile(ticker: str):
    """Compute or retrieve the risk profile for a single ticker."""
    from src.risk.governance import RiskGovernanceEngine
    engine = RiskGovernanceEngine.get_instance()
    try:
        profile = await engine.compute_risk_profile(ticker)
        return profile.to_dict()
    except Exception as e:
        logger.error(f"Risk profile failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alerts")
async def get_alerts(
    ticker: Optional[str] = None,
    severity: Optional[str] = None,
):
    """Get active risk alerts."""
    from src.risk.governance import RiskGovernanceEngine
    engine = RiskGovernanceEngine.get_instance()
    alerts = engine.get_alerts(ticker=ticker, severity=severity)
    return {"alerts": alerts, "total": len(alerts)}


@router.delete("/alerts")
async def clear_alerts(ticker: Optional[str] = None):
    """Clear risk alerts (optionally for a specific ticker)."""
    from src.risk.governance import RiskGovernanceEngine
    engine = RiskGovernanceEngine.get_instance()
    engine.clear_alerts(ticker)
    return {"status": "cleared"}


# ── Stress Testing ────────────────────────────────────────────────

@router.get("/stress/scenarios")
async def list_stress_scenarios():
    """List all available stress test scenarios."""
    from src.simulation.stress_testing import StressTestEngine
    engine = StressTestEngine()
    return {"scenarios": engine.list_scenarios()}


@router.post("/stress/{ticker}")
async def run_stress_test(
    ticker: str,
    scenario_id: str = "market_crash",
    custom_shock_pct: Optional[float] = None,
    custom_duration_days: Optional[int] = None,
):
    """Run a specific stress test scenario on a ticker."""
    from src.simulation.stress_testing import StressTestEngine
    engine = StressTestEngine()
    try:
        result = await engine.run_stress_test(
            ticker, scenario_id, custom_shock_pct, custom_duration_days
        )
        return result.to_dict()
    except Exception as e:
        logger.error(f"Stress test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stress/{ticker}/all")
async def run_all_stress_tests(ticker: str):
    """Run all built-in stress test scenarios on a ticker."""
    from src.simulation.stress_testing import StressTestEngine
    engine = StressTestEngine()
    try:
        results = await engine.run_all_scenarios(ticker)
        return {
            "ticker": ticker.upper(),
            "results": [r.to_dict() for r in results],
            "total": len(results),
        }
    except Exception as e:
        logger.error(f"Stress tests failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stress/{ticker}/latest")
async def get_latest_stress_results(ticker: str):
    """Get the latest saved stress test results for a ticker."""
    from src.simulation.stress_testing import StressTestEngine
    engine = StressTestEngine()
    results = engine.get_latest_results(ticker)
    return {"ticker": ticker.upper(), "results": results, "total": len(results)}


# ── Audit Trail ───────────────────────────────────────────────────

@router.get("/audit/entries")
async def get_audit_entries(
    task_id: Optional[str] = None,
    ticker: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: int = Query(default=100, le=1000),
):
    """Query audit trail entries."""
    from src.core.audit import AuditLogger
    al = AuditLogger.get_instance()
    entries = al.get_entries(
        task_id=task_id,
        ticker=ticker,
        event_type=event_type,
    )
    # Most recent first, limited
    total = len(entries)
    entries = sorted(entries, key=lambda e: e.timestamp, reverse=True)[:limit]
    return {
        "entries": [e.model_dump(mode="json") for e in entries],
        "total": total,
    }


@router.get("/audit/entry/{audit_id}")
async def get_audit_entry(audit_id: str):
    """Get a specific audit entry by ID."""
    from src.core.audit import AuditLogger
    al = AuditLogger.get_instance()
    entries = al.get_entries()
    entry = next((e for e in entries if e.audit_id == audit_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Audit entry not found")
    return entry.model_dump(mode="json")


@router.get("/audit/verify/{audit_id}")
async def verify_audit_entry(audit_id: str):
    """Verify integrity of a specific audit entry."""
    from src.core.audit import AuditLogger
    al = AuditLogger.get_instance()
    entries = al.get_entries()
    entry = next((e for e in entries if e.audit_id == audit_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Audit entry not found")
    is_valid = al.verify_integrity(entry)
    return {
        "audit_id": audit_id,
        "integrity_valid": is_valid,
        "checksum": entry.checksum,
    }


@router.get("/audit/stats")
async def get_audit_stats():
    """Get audit trail statistics."""
    from src.core.audit import AuditLogger
    al = AuditLogger.get_instance()
    entries = al.get_entries()

    # Group by event type
    by_type: dict[str, int] = {}
    by_component: dict[str, int] = {}
    by_ticker: dict[str, int] = {}
    for e in entries:
        by_type[e.event_type] = by_type.get(e.event_type, 0) + 1
        by_component[e.component] = by_component.get(e.component, 0) + 1
        if e.ticker:
            by_ticker[e.ticker] = by_ticker.get(e.ticker, 0) + 1

    return {
        "total_entries": len(entries),
        "by_event_type": by_type,
        "by_component": by_component,
        "by_ticker": by_ticker,
    }


# ── Explainability ────────────────────────────────────────────────

@router.post("/explain/{ticker}")
async def explain_prediction(ticker: str):
    """
    Generate an explanation for the latest ML prediction on a ticker.

    Uses the EnsembleExplainer to produce feature attributions,
    model agreement analysis, and a human-readable narrative.
    """
    from src.ml.explainer import get_explainer
    from src.core.model_registry import ModelRegistry

    explainer = get_explainer()
    ticker = ticker.upper()

    # Try to get the latest prediction data from the ensemble
    try:
        from src.ml.ensemble import EnsembleMetaLearner
        ensemble = EnsembleMetaLearner()

        # Run a prediction (lightweight if models already loaded)
        prediction = await ensemble.predict(ticker)
        if prediction is None:
            raise HTTPException(
                status_code=404,
                detail=f"No ML prediction available for {ticker}. Run an analysis first.",
            )

        # Build model_predictions dict from the Pydantic EnsemblePrediction
        model_preds = {}
        raw_list = prediction.model_predictions  # list[ModelPrediction]
        weights = prediction.model_weights  # dict[str, float]
        for mp in raw_list:
            model_preds[mp.model_name] = {
                "direction": mp.direction.value if hasattr(mp.direction, 'value') else str(mp.direction),
                "confidence": mp.confidence,
                "weight": weights.get(mp.model_name, 1.0),
            }

        # Build feature importances if available
        feature_importances = {}
        for mp in raw_list:
            fi = getattr(mp, "feature_importances", None)
            if fi:
                feature_importances[mp.model_name] = fi

        explanation = explainer.explain_prediction(
            ticker=ticker,
            ensemble_direction=prediction.ensemble_direction.value if hasattr(prediction.ensemble_direction, 'value') else str(prediction.ensemble_direction),
            ensemble_confidence=prediction.ensemble_confidence,
            model_predictions=model_preds,
            feature_importances=feature_importances or None,
        )

        return explanation.to_dict()

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Explain prediction failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/explain/features")
async def get_feature_labels():
    """Get the human-readable feature label mapping."""
    from src.ml.explainer import EnsembleExplainer
    return {"features": EnsembleExplainer.FEATURE_LABELS}
