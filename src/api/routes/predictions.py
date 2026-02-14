"""
Predictions Routes - ML ensemble prediction endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_orchestrator, get_task_manager
from src.api.schemas import PredictionRequestBody

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/predict",
    summary="Get ML ensemble prediction",
)
async def get_prediction(body: PredictionRequestBody):
    """Run ML ensemble prediction for a ticker."""
    ticker = body.ticker.upper().strip()
    orchestrator = get_orchestrator()

    try:
        prediction = await orchestrator.ml_ensemble.predict(ticker)
        return prediction.model_dump(mode="json")
    except Exception as e:
        logger.error(f"Prediction failed for {ticker}: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Prediction failed: {sanitize_error_message(str(e))}")


@router.get(
    "/predict/{task_id}/models",
    summary="Get per-model prediction breakdown",
)
async def get_prediction_breakdown(task_id: str):
    """Get per-model prediction breakdown from a completed analysis."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")
    if not task.result.ml_prediction:
        raise HTTPException(status_code=400, detail="No ML prediction available")

    prediction = task.result.ml_prediction
    return {
        "ticker": prediction.ticker,
        "horizon_days": prediction.prediction_horizon_days,
        "ensemble": {
            "direction": prediction.ensemble_direction.value,
            "magnitude": prediction.ensemble_magnitude,
            "confidence": prediction.ensemble_confidence,
        },
        "models": [m.model_dump(mode="json") for m in prediction.model_predictions],
        "weights": prediction.model_weights,
        "prediction_std": prediction.prediction_std,
    }
