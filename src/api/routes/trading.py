"""
Trading Routes - RL paper trading validation and simulation endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_orchestrator, get_task_manager
from src.api.schemas import PaperTradeRequestBody
from src.data.schemas import Recommendation

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/validate",
    summary="Run RL paper trading validation",
)
async def run_validation(body: PaperTradeRequestBody):
    """Run RL paper trading validation for a given ticker and recommendation."""
    ticker = body.ticker.upper().strip()

    try:
        rec = Recommendation(body.recommendation.upper())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid recommendation: {body.recommendation}. Use BUY, HOLD, or SELL.",
        )

    orchestrator = get_orchestrator()

    try:
        result = await orchestrator.rl_validator.validate(
            ticker=ticker,
            recommendation=rec,
            confidence=body.confidence,
        )
        return result.model_dump(mode="json")
    except Exception as e:
        logger.error(f"Validation failed for {ticker}: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Validation failed: {sanitize_error_message(str(e))}")


@router.get(
    "/validate/{task_id}/trades",
    summary="Get RL trade log from analysis",
)
async def get_trade_log(task_id: str, limit: int = 100, offset: int = 0):
    """Get the RL paper trading trade log from a completed analysis."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")
    if not task.result.rl_validation:
        raise HTTPException(status_code=400, detail="No RL validation available")

    limit = min(max(limit, 1), 500)
    offset = max(offset, 0)

    validation = task.result.rl_validation
    all_trades = [t.model_dump(mode="json") for t in validation.trade_log]
    paginated = all_trades[offset : offset + limit]
    return {
        "ticker": validation.ticker,
        "recommendation": validation.recommendation.value,
        "validation_passed": validation.validation_passed,
        "agreement_score": validation.agreement_score,
        "rl_total_return": validation.rl_total_return,
        "rl_sharpe_ratio": validation.rl_sharpe_ratio,
        "rl_max_drawdown": validation.rl_max_drawdown,
        "num_trades": len(validation.trade_log),
        "total_trades": len(all_trades),
        "offset": offset,
        "limit": limit,
        "trade_log": paginated,
    }


@router.post(
    "/paper-trade/simulate",
    summary="Run custom paper trading simulation",
)
async def simulate_paper_trade(body: PaperTradeRequestBody):
    """
    Run a standalone paper trading simulation with custom parameters.
    This is the same as validation but exposed separately for the simulator UI.
    """
    ticker = body.ticker.upper().strip()

    try:
        rec = Recommendation(body.recommendation.upper())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid recommendation: {body.recommendation}. Use BUY, HOLD, or SELL.",
        )

    orchestrator = get_orchestrator()

    try:
        result = await orchestrator.rl_validator.validate(
            ticker=ticker,
            recommendation=rec,
            confidence=body.confidence,
        )

        # Return enriched response for the simulator
        return {
            "ticker": ticker,
            "recommendation": rec.value,
            "validation_passed": result.validation_passed,
            "agreement_score": result.agreement_score,
            "performance": {
                "total_return": result.rl_total_return,
                "sharpe_ratio": result.rl_sharpe_ratio,
                "max_drawdown": result.rl_max_drawdown,
                "avg_position": result.rl_avg_position,
            },
            "trade_log": [t.model_dump(mode="json") for t in result.trade_log],
            "num_trades": len(result.trade_log),
            "reason": result.reason,
        }
    except Exception as e:
        logger.error(f"Paper trade simulation failed: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Simulation failed: {sanitize_error_message(str(e))}")
