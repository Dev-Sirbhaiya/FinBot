"""
ML Training Pipeline - Walk-forward optimization with model checkpointing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config.settings import get_ml_settings
from src.core.market_data_cache import cached_yf_history
from .anti_overfit import OverfitDetector, WalkForwardConfig, WalkForwardSplitter
from .baselines import BaselineEvaluator
from .features import FeatureEngineer

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Walk-forward training pipeline for all ML models.
    Uses WalkForwardSplitter with embargo for proper temporal cross-validation.
    """

    def __init__(self, device: str = "cpu"):
        self.settings = get_ml_settings()
        self.device = device
        self.feature_engineer = FeatureEngineer(
            lookback_window=self.settings.lookback_window,
            prediction_horizon=self.settings.prediction_horizon,
        )
        self.model_dir = Path(self.settings.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.overfit_detector = OverfitDetector()
        self.baseline_evaluator = BaselineEvaluator()
        # Keeps references to trained model objects for registry registration
        self._trained_models: dict[str, Any] = {}

    def train_all_models(
        self,
        ticker: str,
        period: str = "2y",
        n_splits: int = 5,
    ) -> dict[str, Any]:
        """
        Train all 5 base models using walk-forward optimization.
        Returns training metrics for each model.
        """
        logger.info(f"Starting full training pipeline for {ticker}")
        start = time.time()

        # Fetch data (through cache to avoid redundant API calls)
        data = cached_yf_history(ticker, period=period)
        if data.empty or len(data) < 200:
            raise ValueError(f"Insufficient data for {ticker}: {len(data)} rows")

        features, target = self.feature_engineer.build_features(data)
        logger.info(f"Built {features.shape[1]} features, {len(features)} samples")

        # Data provenance: hash the training data so runs are traceable
        data_hash = hashlib.sha256(
            pd.util.hash_pandas_object(data).values.tobytes()
        ).hexdigest()[:16]

        # Snapshot hyperparameters for reproducibility
        training_params = {
            "ticker": ticker,
            "period": period,
            "n_splits": n_splits,
            "lookback_window": self.settings.lookback_window,
            "prediction_horizon": self.settings.prediction_horizon,
            "xgb_n_estimators": self.settings.xgb_n_estimators,
            "xgb_max_depth": self.settings.xgb_max_depth,
            "xgb_learning_rate": self.settings.xgb_learning_rate,
            "rf_n_estimators": self.settings.rf_n_estimators,
            "rf_max_depth": self.settings.rf_max_depth,
            "lstm_hidden_size": self.settings.lstm_hidden_size,
            "lstm_num_layers": self.settings.lstm_num_layers,
            "lstm_dropout": self.settings.lstm_dropout,
            "lstm_epochs": self.settings.lstm_epochs,
            "lstm_batch_size": self.settings.lstm_batch_size,
            "wf_embargo_days": 5,
            "data_hash": data_hash,
            "data_rows": len(data),
            "data_start": str(data.index[0]),
            "data_end": str(data.index[-1]),
            "feature_names": features.columns.tolist(),
        }

        # Scale features — fit scaler on TRAINING portion only (first 80%)
        # to prevent leaking val/test statistics into the normalisation.
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        y = target.values
        train_end = int(len(features) * 0.8)
        scaler.fit(features.values[:train_end])
        X_scaled = scaler.transform(features.values)

        # Ticker-specific model directory so models don't overwrite each other
        ticker_model_dir = self.model_dir / ticker.upper()
        ticker_model_dir.mkdir(parents=True, exist_ok=True)

        # Persist scaler for inference-time consistency
        import joblib as _joblib
        scaler_path = ticker_model_dir / "common_scaler.pkl"
        _joblib.dump(scaler, str(scaler_path))
        # Also save to default location for backward compat
        _joblib.dump(scaler, str(self.model_dir / "common_scaler.pkl"))
        logger.info(f"Saved StandardScaler (fit on first {train_end} rows) to {scaler_path}")

        # Walk-forward split with embargo (prevents look-ahead leakage)
        wf_splitter = WalkForwardSplitter(WalkForwardConfig(
            n_splits=n_splits,
            embargo_days=5,
            min_train_days=max(252, len(features) // 3),
        ))
        wf_splits = wf_splitter.split(len(X_scaled))
        # M3: Validate n_splits against data length
        min_fold_size = 50
        max_splits = max(2, len(features) // min_fold_size - 1)
        effective_splits = min(n_splits, max_splits)
        if effective_splits < 2:
            raise ValueError(
                f"Data too short ({len(features)} rows) for walk-forward CV "
                f"(need >= {min_fold_size * 3} rows)"
            )
        # Also create a TimeSeriesSplit for models that need it
        tscv = TimeSeriesSplit(n_splits=effective_splits)
        results = {}
        self._trained_models = {}

        # Train each model type — each returns metrics and stores model on self._trained_models
        results["xgboost"] = self._train_xgboost(X_scaled, y, wf_splits, features.columns.tolist(), ticker_model_dir)
        results["random_forest"] = self._train_random_forest(X_scaled, y, wf_splits, features.columns.tolist(), ticker_model_dir)
        results["lstm"] = self._train_lstm(features, target, scaler, tscv, ticker_model_dir)
        results["transformer"] = self._train_transformer(features, target, scaler, tscv, ticker_model_dir)
        results["prophet"] = self._train_prophet(data, features, ticker_model_dir)

        # ── Overfit checks across tree-based models ───────────────
        overfit_reports = {}
        for model_name in ("xgboost", "random_forest"):
            if "train_scores" in results.get(model_name, {}):
                report = self.overfit_detector.check(
                    model_name,
                    results[model_name]["train_scores"],
                    results[model_name]["cv_scores"],
                )
                overfit_reports[model_name] = {
                    "is_overfit": report.is_overfit,
                    "gap_ratio": report.gap_ratio,
                    "message": report.message,
                }

        elapsed = time.time() - start
        logger.info(f"Full training pipeline completed in {elapsed:.1f}s")

        # ── Baseline comparisons ──────────────────────────────────
        # Compute daily returns for momentum baselines
        close_prices = data["Close"].iloc[-len(features):]
        daily_returns = close_prices.pct_change().fillna(0).values

        baselines = self.baseline_evaluator.evaluate_all(
            y_true=y,
            returns_history=daily_returns,
        )

        # Compare best model against baselines
        best_model_mse = min(
            (r.get("cv_mse") or r.get("test_mse") or float("inf"))
            for r in results.values()
        )
        # Approximate directional accuracy from the best tree model
        best_dir_acc = 0.5  # default
        for mname in ("xgboost", "random_forest"):
            if mname in results and "cv_scores" in results[mname]:
                # Use validation MSE to estimate — lower MSE → better direction
                # Estimate directional accuracy from walk-forward folds
                cv_preds_correct = results[mname].get("cv_dir_accuracy")
                if cv_preds_correct is not None:
                    best_dir_acc = max(best_dir_acc, cv_preds_correct)
                else:
                    # Rough approximation: bounded by MSE difference
                    mse_ratio = results[mname].get("cv_mse", 0.01) / max(
                        baselines.get("always_flat", {}).get("mse", 0.01), 1e-9
                    )
                    best_dir_acc = max(best_dir_acc, min(0.65, 0.5 + (1 - mse_ratio) * 0.15))
                best_dir_acc = min(best_dir_acc, 0.95)

        baseline_comparison = self.baseline_evaluator.compare_model_vs_baselines(
            model_mse=best_model_mse,
            model_dir_accuracy=best_dir_acc,
            baselines=baselines,
        )

        # ── Baseline gate: only save models if they beat baselines ────
        deploy_decision = baseline_comparison.get("recommendation", "DEPLOY")
        if deploy_decision == "DO_NOT_DEPLOY":
            logger.warning(
                f"Models for {ticker} FAILED baseline gate: "
                f"{baseline_comparison.get('reason', 'unknown')}. "
                f"Models will NOT be saved."
            )
        else:
            # Save drift stats to ticker-specific directory
            self._save_models_to_registry(ticker, results, training_params, data_hash)

            # Save drift stats for inference-time drift detection
            try:
                from .anti_overfit import FeatureDriftDetector
                drift_det = FeatureDriftDetector()
                drift_det.fit(features)
                import json as _json
                stats_path = ticker_model_dir / "feature_drift_stats.json"
                data_out = {k: list(v) for k, v in drift_det._training_stats.items()}
                stats_path.write_text(_json.dumps(data_out))
                # Also save to default location for backward compat
                (self.model_dir / "feature_drift_stats.json").write_text(_json.dumps(data_out))
                stats_path.write_text(_json.dumps(data_out))
                logger.info("Saved feature drift stats for inference-time detection")
            except Exception as e:
                logger.warning(f"Failed to save drift stats: {e}")

        return {
            "ticker": ticker,
            "training_time_seconds": round(elapsed, 2),
            "num_features": features.shape[1],
            "num_samples": len(features),
            "training_params": training_params,
            "data_hash": data_hash,
            "models": results,
            "overfit_checks": overfit_reports,
            "baselines": baselines,
            "baseline_comparison": baseline_comparison,
            "models_saved": deploy_decision != "DO_NOT_DEPLOY",
        }

    def _save_models_to_registry(
        self,
        ticker: str,
        results: dict,
        training_params: dict,
        data_hash: str,
    ):
        """Save trained models to the model registry using correct async API."""
        import asyncio
        from src.core.model_registry import get_model_registry
        import joblib as _joblib

        registry = get_model_registry(self.model_dir)

        # Load the scaler that was saved during training
        ticker_model_dir = self.model_dir / ticker.upper()
        scaler_path = ticker_model_dir / "common_scaler.pkl"
        scaler = None
        if scaler_path.exists():
            scaler = _joblib.load(str(scaler_path))

        feature_names = training_params.get("feature_names", [])

        async def _register_all():
            for model_name, metrics in results.items():
                if "error" in metrics:
                    continue
                model_obj = self._trained_models.get(model_name)
                if model_obj is None:
                    logger.warning(
                        f"No model object for {model_name} — skipping registry"
                    )
                    continue
                try:
                    await registry.register_model(
                        model=model_obj,
                        model_name="price_predictor",
                        model_type=model_name,
                        ticker=ticker.upper(),
                        training_metrics=metrics,
                        training_samples=training_params.get("data_rows", 0),
                        scaler=scaler,
                        feature_names=feature_names,
                        training_params=training_params,
                        data_hash=data_hash,
                    )
                    logger.info(
                        f"Model {model_name} for {ticker} registered in registry "
                        f"(data_hash={data_hash[:8]})"
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to register {model_name} for {ticker}: {e}"
                    )

        # Run the async registration.
        # train_all_models is always called from a thread (run_in_executor or CLI),
        # so there is never a running event loop in this thread — asyncio.run() is safe.
        asyncio.run(_register_all())

    def _train_xgboost(
        self, X: np.ndarray, y: np.ndarray, wf_splits: list, feature_names: list,
        model_dir: Path,
    ) -> dict:
        from .models.xgboost_model import XGBoostPredictor

        logger.info("Training XGBoost...")
        train_scores = []
        val_scores = []

        for fold, (train_idx, val_idx) in enumerate(wf_splits):
            model = XGBoostPredictor(
                n_estimators=self.settings.xgb_n_estimators,
                max_depth=self.settings.xgb_max_depth,
                learning_rate=self.settings.xgb_learning_rate,
            )
            model.fit(
                X[train_idx], y[train_idx],
                X[val_idx], y[val_idx],
                feature_names=feature_names,
            )
            train_preds = model.predict(X[train_idx])
            val_preds = model.predict(X[val_idx])
            train_mse = float(np.mean((train_preds - y[train_idx]) ** 2))
            val_mse = float(np.mean((val_preds - y[val_idx]) ** 2))
            train_scores.append(train_mse)
            val_scores.append(val_mse)

        # Train final model on all data
        final_model = XGBoostPredictor(
            n_estimators=self.settings.xgb_n_estimators,
            max_depth=self.settings.xgb_max_depth,
            learning_rate=self.settings.xgb_learning_rate,
        )
        split = int(len(X) * 0.9)
        final_model.fit(X[:split], y[:split], X[split:], y[split:], feature_names=feature_names)
        final_model.save(str(model_dir / "xgboost_model.json"))
        self._trained_models["xgboost"] = final_model

        return {
            "cv_mse": round(np.mean(val_scores), 6),
            "cv_scores": [round(s, 6) for s in val_scores],
            "train_scores": [round(s, 6) for s in train_scores],
        }

    def _train_random_forest(
        self, X: np.ndarray, y: np.ndarray, wf_splits: list, feature_names: list,
        model_dir: Path,
    ) -> dict:
        from .models.random_forest_model import RandomForestPredictor

        logger.info("Training Random Forest...")
        train_scores = []
        val_scores = []

        for fold, (train_idx, val_idx) in enumerate(wf_splits):
            model = RandomForestPredictor(
                n_estimators=self.settings.rf_n_estimators,
                max_depth=self.settings.rf_max_depth,
            )
            model.fit(X[train_idx], y[train_idx], feature_names=feature_names)
            train_preds = model.predict(X[train_idx])
            val_preds = model.predict(X[val_idx])
            train_mse = float(np.mean((train_preds - y[train_idx]) ** 2))
            val_mse = float(np.mean((val_preds - y[val_idx]) ** 2))
            train_scores.append(train_mse)
            val_scores.append(val_mse)

        # Train final model on 90% of data (hold out 10% to avoid training on CV val)
        split = int(len(X) * 0.9)
        final_model = RandomForestPredictor(
            n_estimators=self.settings.rf_n_estimators,
            max_depth=self.settings.rf_max_depth,
        )
        final_model.fit(X[:split], y[:split], feature_names=feature_names)
        final_model.save(str(model_dir / "random_forest_model.pkl"))
        self._trained_models["random_forest"] = final_model

        return {
            "cv_mse": round(np.mean(val_scores), 6),
            "cv_scores": [round(s, 6) for s in val_scores],
            "train_scores": [round(s, 6) for s in train_scores],
        }

    def _train_lstm(
        self, features: pd.DataFrame, target: pd.Series,
        scaler, tscv: TimeSeriesSplit,
        model_dir: Path,
    ) -> dict:
        from .models.lstm_model import LSTMPredictor

        logger.info("Training LSTM...")
        X_scaled = scaler.transform(features.values)
        X_seq, y_seq = self.feature_engineer.create_sequences(
            pd.DataFrame(X_scaled, columns=features.columns),
            target,
        )

        if len(X_seq) < 50:
            return {"cv_mse": None, "error": "Insufficient sequence data"}

        # Temporal split with embargo to prevent data leakage
        embargo = self.settings.prediction_horizon  # 5 days gap
        split = int(len(X_seq) * 0.8)
        val_split = int(split * 0.85)

        # M2: Validate embargo doesn't leave empty slices
        if val_split + embargo >= split:
            return {"cv_mse": None, "error": f"Embargo ({embargo}) leaves no validation data (val_split={val_split}, split={split})"}
        if split + embargo >= len(X_seq):
            return {"cv_mse": None, "error": f"Embargo ({embargo}) leaves no test data (split={split}, total={len(X_seq)})"}

        model = LSTMPredictor(
            input_size=features.shape[1],
            device=self.device,
            hidden_size=self.settings.lstm_hidden_size,
            num_layers=self.settings.lstm_num_layers,
            dropout=self.settings.lstm_dropout,
        )

        try:
            model.fit(
                X_seq[:val_split], y_seq[:val_split],
                X_seq[val_split + embargo:split], y_seq[val_split + embargo:split],
                epochs=self.settings.lstm_epochs,
                batch_size=self.settings.lstm_batch_size,
            )
            preds = model.predict(X_seq[split + embargo:])
            mse = float(np.mean((preds - y_seq[split + embargo:]) ** 2))
            model.save(str(model_dir / "lstm_model.pt"))
            self._trained_models["lstm"] = model
            return {"test_mse": round(mse, 6)}
        except Exception as e:
            logger.warning(f"LSTM training failed: {e}")
            return {"error": str(e)}

    def _train_transformer(
        self, features: pd.DataFrame, target: pd.Series,
        scaler, tscv: TimeSeriesSplit,
        model_dir: Path,
    ) -> dict:
        from .models.transformer_model import TransformerPredictor

        logger.info("Training Transformer...")
        X_scaled = scaler.transform(features.values)
        X_seq, y_seq = self.feature_engineer.create_sequences(
            pd.DataFrame(X_scaled, columns=features.columns),
            target,
        )

        if len(X_seq) < 50:
            return {"cv_mse": None, "error": "Insufficient sequence data"}

        # Temporal split with embargo to prevent data leakage
        embargo = self.settings.prediction_horizon  # 5 days gap
        split = int(len(X_seq) * 0.8)
        val_split = int(split * 0.85)

        # M2: Validate embargo doesn't leave empty slices
        if val_split + embargo >= split:
            return {"cv_mse": None, "error": f"Embargo ({embargo}) leaves no validation data (val_split={val_split}, split={split})"}
        if split + embargo >= len(X_seq):
            return {"cv_mse": None, "error": f"Embargo ({embargo}) leaves no test data (split={split}, total={len(X_seq)})"}

        model = TransformerPredictor(
            input_size=features.shape[1],
            device=self.device,
            d_model=self.settings.transformer_d_model,
            nhead=self.settings.transformer_nhead,
            num_layers=self.settings.transformer_num_layers,
            dropout=self.settings.transformer_dropout,
        )

        try:
            model.fit(
                X_seq[:val_split], y_seq[:val_split],
                X_seq[val_split + embargo:split], y_seq[val_split + embargo:split],
                epochs=self.settings.transformer_epochs,
                batch_size=self.settings.transformer_batch_size,
            )
            preds = model.predict(X_seq[split + embargo:])
            mse = float(np.mean((preds - y_seq[split + embargo:]) ** 2))
            model.save(str(model_dir / "transformer_model.pt"))
            self._trained_models["transformer"] = model
            return {"test_mse": round(mse, 6)}
        except Exception as e:
            logger.warning(f"Transformer training failed: {e}")
            return {"error": str(e)}

    def _train_prophet(self, data: pd.DataFrame, features: pd.DataFrame, model_dir: Path) -> dict:
        from .models.prophet_model import ProphetPredictor

        logger.info("Training Prophet...")
        try:
            model = ProphetPredictor()
            dates = data.index[-len(features):]
            if hasattr(dates, "tz") and dates.tz is not None:
                dates = dates.tz_localize(None)
            model.fit(
                dates=dates,
                prices=data["Close"].iloc[-len(features):].values,
            )
            preds = model.predict_flat(periods=self.settings.prediction_horizon)
            model.save(str(model_dir / "prophet_model.pkl"))
            self._trained_models["prophet"] = model
            return {"fitted": True, "forecast_values": [round(float(p), 4) for p in preds]}
        except Exception as e:
            logger.warning(f"Prophet training failed: {e}")
            return {"error": str(e)}
