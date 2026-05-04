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


def _days_to_period(days: int) -> str:
    """Convert number of days to yfinance period string."""
    if days >= 1825:
        return "5y"
    elif days >= 1095:
        return "3y"
    elif days >= 730:
        return "2y"
    elif days >= 365:
        return "1y"
    elif days >= 180:
        return "6mo"
    else:
        return "3mo"


async def _run_ml_training(job_id: str, ticker: str, days: int):
    """Background task: run ML model training."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        from src.ml.training import ModelTrainer

        period = _days_to_period(days)
        trainer = ModelTrainer()
        job["progress"] = 20

        # train_all_models is synchronous — run in executor to avoid blocking
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None, trainer.train_all_models, ticker, period
        )

        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = {
            "models_trained": len(results.get("models", {})),
            "models_saved": results.get("models_saved", False),
            "num_features": results.get("num_features"),
            "num_samples": results.get("num_samples"),
            "model_results": {
                k: {
                    "cv_mse": v.get("cv_mse"),
                    "test_mse": v.get("test_mse"),
                    "error": v.get("error"),
                }
                for k, v in results.get("models", {}).items()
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


def _run_rl_training_sync(ticker: str, timesteps: int) -> dict:
    """Sync wrapper for RL training — safe to call from executor thread."""
    import sys
    from pathlib import Path

    # Ensure project root is on sys.path so 'scripts' package resolves
    project_root = str(Path(__file__).resolve().parents[3])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from scripts.train_rl_agent import main as train_rl_main
    train_rl_main(ticker, timesteps, "2y")
    return {"status": "completed", "timesteps": timesteps}


async def _run_rl_training(job_id: str, ticker: str, timesteps: int):
    """Background task: run RL agent training."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        job["progress"] = 20
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _run_rl_training_sync, ticker, timesteps)
        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = result
        logger.info(f"RL training {job_id} for {ticker} completed")
    except Exception as e:
        job["status"] = "failed"
        job["error"] = sanitize_error_message(str(e))
        logger.error(f"RL training {job_id} failed: {e}")


# ─── GRPO Training (PPO backup) ──────────────────────────────────


@router.post("/rl/{ticker}/grpo")
async def train_grpo_model(
    ticker: str,
    background_tasks: BackgroundTasks,
    timesteps: int = Query(default=50000, ge=1000, le=500_000, description="GRPO training timesteps"),
):
    """
    Train GRPO backup RL agent for a ticker.
    Runs in background; poll /training/status/{job_id} for progress.
    GRPO is simpler than PPO (no value network) and more stable on short series.
    """
    ticker = _validate_ticker(ticker)
    import uuid

    job_id = str(uuid.uuid4())[:8]
    _evict_old_jobs()
    _training_jobs[job_id] = {
        "job_id": job_id,
        "type": "grpo",
        "ticker": ticker,
        "status": "queued",
        "progress": 0,
        "error": None,
    }

    background_tasks.add_task(_run_grpo_training, job_id, ticker, timesteps)

    return {
        "job_id": job_id,
        "ticker": ticker,
        "type": "grpo",
        "status": "queued",
        "message": f"GRPO training for {ticker} queued. Poll /training/status/{job_id} for updates.",
    }


def _run_grpo_training_sync(ticker: str, timesteps: int) -> dict:
    """Sync wrapper for GRPO training — safe to call from executor thread."""
    import sys
    from pathlib import Path

    project_root = str(Path(__file__).resolve().parents[3])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from scripts.train_grpo_agent import main as train_grpo_main
    train_grpo_main(ticker, timesteps, "2y")
    return {"status": "completed", "timesteps": timesteps, "algorithm": "grpo"}


async def _run_grpo_training(job_id: str, ticker: str, timesteps: int):
    """Background task: run GRPO agent training."""
    job = _training_jobs[job_id]
    job["status"] = "running"
    job["progress"] = 10
    try:
        job["progress"] = 20
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _run_grpo_training_sync, ticker, timesteps)
        job["status"] = "completed"
        job["progress"] = 100
        job["results"] = result
        logger.info(f"GRPO training {job_id} for {ticker} completed")
    except Exception as e:
        job["status"] = "failed"
        job["error"] = sanitize_error_message(str(e))
        logger.error(f"GRPO training {job_id} failed: {e}")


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


# ─── Monte Carlo Simulation ──────────────────────────────────────


@router.post("/monte-carlo/{ticker}")
async def run_monte_carlo(
    ticker: str,
    forecast_days: int = Query(default=30, ge=5, le=252, description="Trading days to project forward"),
    num_simulations: int = Query(default=1000, ge=100, le=10000, description="Number of GBM paths"),
    history_days: int = Query(default=252, ge=60, le=1825, description="Historical days for calibration"),
):
    """
    Run a Monte Carlo (GBM) price simulation for a ticker.
    Returns percentile bands, VaR, Expected Shortfall, and sample paths.
    No ML — pure stochastic simulation calibrated from historical returns.
    """
    ticker = _validate_ticker(ticker)
    try:
        from src.simulation.monte_carlo import MonteCarloEngine

        engine = MonteCarloEngine()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: engine.run(
                ticker=ticker,
                forecast_days=forecast_days,
                num_simulations=num_simulations,
                history_days=history_days,
            ),
        )
        return result.to_dict()
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/monte-carlo/{ticker}/latest")
async def get_latest_monte_carlo(ticker: str):
    """Get the most recent Monte Carlo simulation result for a ticker."""
    ticker = _validate_ticker(ticker)
    from src.simulation.monte_carlo import MonteCarloEngine

    engine = MonteCarloEngine()
    result = engine.get_latest_result(ticker)
    if not result:
        raise HTTPException(status_code=404, detail=f"No Monte Carlo results for {ticker}")
    return result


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
