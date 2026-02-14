"""
ML Model Training Script - Train all 5 base models + persist via ModelRegistry.

This is the OFFLINE training pipeline. Models trained here are saved to the
model registry and loaded at prediction time by EnsembleMetaLearner.
Run this before making predictions or on a schedule (e.g. daily, weekly).

Usage:
    python -m scripts.train_ml_models --ticker NVDA --epochs 100
    python -m scripts.train_ml_models --ticker AAPL --period 5y --splits 7
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main(
    ticker: str,
    epochs: int = 100,
    period: str = "2y",
    splits: int = 5,
    device: str = "cpu",
):
    from config.settings import get_ml_settings
    from src.ml.training import ModelTrainer

    settings = get_ml_settings()
    model_dir = Path(settings.model_dir)

    logger.info(f"Training ML models for {ticker}")
    logger.info(f"  Period: {period} | CV splits: {splits} | Epochs: {epochs}")
    logger.info(f"  Device: {device}")
    logger.info(f"  Model dir: {model_dir}")

    start = time.time()

    trainer = ModelTrainer(device=device)

    # Override epoch settings if specified
    settings.lstm_epochs = epochs
    settings.transformer_epochs = min(epochs, 50)

    training_results = trainer.train_all_models(
        ticker=ticker,
        period=period,
        n_splits=splits,
    )

    elapsed = time.time() - start

    # Report results — registry registration is handled inside ModelTrainer
    for model_name, metrics in training_results.get("models", {}).items():
        if "error" in metrics:
            logger.warning(f"  {model_name}: FAILED - {metrics['error']}")
            continue
        cv_mse = metrics.get("cv_mse") or metrics.get("test_mse")
        if cv_mse is not None:
            logger.info(f"  {model_name}: MSE={cv_mse:.6f}")
        elif metrics.get("fitted"):
            logger.info(f"  {model_name}: fitted successfully")

    saved = training_results.get("models_saved", False)
    logger.info(f"\nTraining complete in {elapsed:.1f}s (models_saved={saved})")
    logger.info(f"Total features: {training_results['num_features']}")
    logger.info(f"Total samples: {training_results['num_samples']}")

    # Quick validation: load models and make a test prediction
    logger.info("\nValidating trained models with a test prediction...")
    try:
        from src.ml.ensemble import EnsembleMetaLearner
        ensemble = EnsembleMetaLearner(device=device)
        prediction = await ensemble.predict(ticker)

        logger.info(f"  Direction: {prediction.ensemble_direction.value}")
        logger.info(f"  Magnitude: {prediction.ensemble_magnitude:.3f}%")
        logger.info(f"  Confidence: {prediction.ensemble_confidence:.3f}")
        logger.info(f"  Std: {prediction.prediction_std:.4f}%")

        for m in prediction.model_predictions:
            logger.info(f"    {m.model_name}: {m.direction.value} {m.magnitude:.3f}% (conf: {m.confidence:.3f})")
    except Exception as e:
        logger.warning(f"  Validation prediction failed: {e}")

    return training_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MAIS ML models offline")
    parser.add_argument("--ticker", type=str, default="NVDA", help="Stock ticker")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs for LSTM/Transformer")
    parser.add_argument("--period", type=str, default="2y", help="Data period (1y, 2y, 5y)")
    parser.add_argument("--splits", type=int, default=5, help="Number of TimeSeriesSplit folds")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, cuda)")
    args = parser.parse_args()

    asyncio.run(main(args.ticker, args.epochs, args.period, args.splits, args.device))
