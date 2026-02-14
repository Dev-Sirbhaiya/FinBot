"""
Training & Simulation Routes — API endpoints for model training,
simulation backtests, model status, and RL weight management.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from src.core.error_sanitizer import sanitize_error_message

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/training")

TICKER_PATTERN = re.compile(r"^\$?[A-Z]{1,5}([.-][A-Z]{1,2})?$", re.IGNORECASE)

# Track background training jobs (capped to prevent memory leaks)
_training_jobs: dict[str, dict] = {}
_MAX_TRAINING_JOBS = 100


def _evict_old_jobs() -> None:
    """Remove oldest completed jobs if over capacity."""
    if len(_training_jobs) <= _MAX_TRAINING_JOBS:
        return
    completed = [
        (k, v) for k, v in _training_jobs.items()
        if v.get("status") in ("completed", "failed")
    ]
    completed.sort(key=lambda x: x[1].get("started_at", ""))
    while len(_training_jobs) > _MAX_TRAINING_JOBS and completed:
        key, _ = completed.pop(0)
        del _training_jobs[key]


def _validate_ticker(ticker: str) -> str:
    ticker = ticker.strip().upper()
    if not TICKER_PATTERN.match(ticker):
        raise HTTPException(status_code=400, detail=f"Invalid ticker: {ticker}")
    return ticker


# ─── ML Training ──────────────────────────────────────────────────


@router.post("/ml/{ticker}")
async def train_ml_models(
    ticker: str,
    background_tasks: BackgroundTasks,
    days: int = Query(default=730, ge=90, le=3650, description="Days of historical data"),
):
    """
    Trigger ML model training for a ticker.
    Runs in background; poll /training/status/{job_id} for progress.
    """
    ticker = _validate_ticker(ticker)
    import uuid

    job_id = str(uuid.uuid4())[:8]
    _evict_old_jobs()
    _training_jobs[job_id] = {
        "job_id": job_id,
        "type": "ml",
        "ticker": ticker,
        "status": "queued",
        "progress": 0,
        "error": None,
    }

    background_tasks.add_task(_run_ml_training, job_id, ticker, days)

    return {
        "job_id": job_id,
        "ticker": ticker,
        "type": "ml",
        "status": "queued",
        "message": f"ML training for {ticker} queued. Poll /training/status/{job_id} for updates.",
    }


async def _run_ml_training(job_id: str, ticker: str, days: int):
    """Background task: run ML model training."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        from src.ml.training import ModelTrainer

        trainer = ModelTrainer()
        job["progress"] = 20
        results = await trainer.train(ticker=ticker, days=days)
        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = {
            "models_trained": len(results.get("model_results", {})),
            "model_results": {
                k: {
                    "rmse": v.get("test_rmse"),
                    "mae": v.get("test_mae"),
                    "direction_accuracy": v.get("direction_accuracy"),
                }
                for k, v in results.get("model_results", {}).items()
            },
        }
        logger.info(f"ML training {job_id} for {ticker} completed")
    except Exception as e:
        job["status"] = "failed"
        job["error"] = sanitize_error_message(str(e))
        logger.error(f"ML training {job_id} failed: {e}")


# ─── RL Training ──────────────────────────────────────────────────


@router.post("/rl/{ticker}")
async def train_rl_model(
    ticker: str,
    background_tasks: BackgroundTasks,
    timesteps: int = Query(default=50000, ge=1000, le=1_000_000, description="PPO training timesteps"),
):
    """
    Trigger RL agent training for a ticker.
    Runs in background; poll /training/status/{job_id} for progress.
    """
    ticker = _validate_ticker(ticker)
    import uuid

    job_id = str(uuid.uuid4())[:8]
    _evict_old_jobs()
    _training_jobs[job_id] = {
        "job_id": job_id,
        "type": "rl",
        "ticker": ticker,
        "status": "queued",
        "progress": 0,
        "error": None,
    }

    background_tasks.add_task(_run_rl_training, job_id, ticker, timesteps)

    return {
        "job_id": job_id,
        "ticker": ticker,
        "type": "rl",
        "status": "queued",
        "message": f"RL training for {ticker} queued. Poll /training/status/{job_id} for updates.",
    }


async def _run_rl_training(job_id: str, ticker: str, timesteps: int):
    """Background task: run RL agent training."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        from scripts.train_rl_agent import main as train_rl_main

        job["progress"] = 20
        # train_rl_main is sync; run in executor to not block
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, train_rl_main, ticker, timesteps, "2y")
        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = {"status": "completed", "timesteps": timesteps}
        logger.info(f"RL training {job_id} for {ticker} completed")
    except Exception as e:
        job["status"] = "failed"
        job["error"] = sanitize_error_message(str(e))
        logger.error(f"RL training {job_id} failed: {e}")


# ─── Training Status ─────────────────────────────────────────────


@router.get("/status/{job_id}")
async def get_training_status(job_id: str):
    """Get status of a training job."""
    job = _training_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


@router.get("/jobs")
async def list_training_jobs(
    ticker: Optional[str] = None,
    limit: int = Query(default=20, ge=1, le=100),
):
    """List recent training jobs."""
    jobs = list(_training_jobs.values())
    if ticker:
        ticker = ticker.upper()
        jobs = [j for j in jobs if j.get("ticker") == ticker]
    return {"jobs": jobs[-limit:], "total": len(jobs)}


# ─── Simulation / Backtest ────────────────────────────────────────


@router.post("/simulate/{ticker}")
async def run_simulation(
    ticker: str,
    background_tasks: BackgroundTasks,
    days: int = Query(default=90, ge=30, le=365, description="Backtest period in days"),
    horizon: int = Query(default=5, ge=1, le=30, description="Prediction horizon in days"),
):
    """
    Run a walk-forward backtest simulation for a ticker.
    Returns accuracy, returns, Sharpe ratio, and full step-by-step results.
    """
    ticker = _validate_ticker(ticker)
    import uuid

    job_id = str(uuid.uuid4())[:8]
    _evict_old_jobs()
    _training_jobs[job_id] = {
        "job_id": job_id,
        "type": "simulation",
        "ticker": ticker,
        "status": "queued",
        "progress": 0,
        "error": None,
    }

    background_tasks.add_task(_run_simulation, job_id, ticker, days, horizon)

    return {
        "job_id": job_id,
        "ticker": ticker,
        "type": "simulation",
        "status": "queued",
        "message": f"Simulation for {ticker} queued. Poll /training/status/{job_id} for updates.",
    }


async def _run_simulation(job_id: str, ticker: str, days: int, horizon: int):
    """Background task: run backtest simulation."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        from src.simulation.backtester import Backtester

        backtester = Backtester()
        job["progress"] = 20
        result = await backtester.run_backtest(
            ticker=ticker, days=days, prediction_horizon=horizon
        )
        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = result.to_dict()
        logger.info(f"Simulation {job_id} for {ticker} completed")
    except Exception as e:
        job["status"] = "failed"
        job["error"] = sanitize_error_message(str(e))
        logger.error(f"Simulation {job_id} failed: {e}")


@router.get("/simulate/{ticker}/latest")
async def get_latest_simulation(ticker: str):
    """Get the most recent simulation result for a ticker."""
    ticker = _validate_ticker(ticker)
    from src.simulation.backtester import Backtester

    backtester = Backtester()
    result = backtester.get_latest_result(ticker)
    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"No simulation results for {ticker}",
        )
    return result.to_dict()


@router.get("/simulations")
async def list_simulations(
    ticker: Optional[str] = None,
):
    """List all simulation results."""
    from src.simulation.backtester import Backtester

    backtester = Backtester()
    return {"simulations": backtester.list_results(ticker)}


# ─── Model Registry ──────────────────────────────────────────────


@router.get("/models")
async def list_models():
    """List all registered ML models with their metadata."""
    try:
        from src.core.model_registry import get_model_registry

        registry = get_model_registry()
        metadata_list = registry.list_models()
        models = [m.to_dict() for m in metadata_list]
        return {"models": models, "total": len(models)}
    except Exception as e:
        logger.warning(f"Failed to list models: {e}")
        return {"models": [], "total": 0, "error": sanitize_error_message(str(e))}


@router.get("/models/{ticker}")
async def get_ticker_models(ticker: str):
    """Get all models for a specific ticker."""
    ticker = _validate_ticker(ticker)
    try:
        from src.core.model_registry import get_model_registry

        registry = get_model_registry()
        metadata_list = registry.list_models(ticker=ticker)
        models = [m.to_dict() for m in metadata_list]
        return {"ticker": ticker, "models": models, "total": len(models)}
    except Exception as e:
        return {"ticker": ticker, "models": [], "error": sanitize_error_message(str(e))}


# ─── RL Weight Learner Status ────────────────────────────────────


@router.get("/weights")
async def get_all_weights():
    """Get learned signal blending weights for all tickers."""
    from src.rl.weight_learner import get_weight_learner

    learner = get_weight_learner()
    return {"weights": learner.get_all_states()}


@router.get("/weights/{ticker}")
async def get_ticker_weights(ticker: str):
    """Get learned signal blending weights for a specific ticker."""
    ticker = _validate_ticker(ticker)
    from src.rl.weight_learner import get_weight_learner

    learner = get_weight_learner()
    state = learner.get_state(ticker)
    if state:
        return state.to_dict()
    return {
        "ticker": ticker,
        "weights": learner.get_weights(ticker),
        "message": "Using default weights (insufficient training data)",
    }


# ─── Accuracy Stats ──────────────────────────────────────────────


@router.get("/accuracy")
async def get_accuracy_stats(
    ticker: Optional[str] = None,
    last_n: int = Query(default=50, ge=5, le=500),
):
    """Get prediction accuracy statistics."""
    from src.core.prediction_tracker import get_prediction_tracker

    tracker = get_prediction_tracker()
    stats = tracker.get_accuracy_stats(ticker=ticker, last_n=last_n)
    return stats
