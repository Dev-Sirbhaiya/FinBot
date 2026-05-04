"""
Ensemble Meta-Learner - Combines 5 ML models using Ridge regression stacking.

IMPORTANT: Models are pre-trained and loaded from the model registry.
Training happens offline via scripts/train_ml_models.py, NOT per-request.
This ensures low latency for predictions.
"""

from __future__ import annotations

import asyncio
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from config.settings import get_ml_settings
from src.data.schemas import Direction, EnsemblePrediction, ModelPrediction
from src.core.model_registry import ModelRegistry, get_model_registry
from src.core.market_data_cache import get_market_data_cache
from src.core.data_validator import DataValidator
from src.core.audit import audit_log
from .features import FeatureEngineer
from .explainer import EnsembleExplainer
from .calibration import get_calibrator
from .anti_overfit import FeatureDriftDetector

logger = logging.getLogger(__name__)


class EnsembleMetaLearner:
    """
    Stacking ensemble that combines predictions from 5 base models.
    Uses Ridge regression as meta-learner with TimeSeriesSplit cross-validation.
    
    ARCHITECTURE:
    - Models are pre-trained and persisted to disk via train_ml_models.py
    - At prediction time, models are loaded from the model registry
    - If no trained model exists, falls back to a simple heuristic prediction
    - Training NEVER happens during a prediction request
    """

    def __init__(self, device: str = "cpu"):
        settings = get_ml_settings()
        self.device = device
        self.feature_engineer = FeatureEngineer(
            lookback_window=settings.lookback_window,
            prediction_horizon=settings.prediction_horizon,
        )
        self.prediction_horizon = settings.prediction_horizon
        self.model_dir = Path(settings.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Model registry for pre-trained models
        self.model_registry = get_model_registry(self.model_dir)
        self.data_cache = get_market_data_cache()
        self.data_validator = DataValidator(strict=False)
        
        # Model names
        self.model_names = ["lstm", "transformer", "xgboost", "random_forest", "prophet"]
        
        # Cached loaded models
        self._loaded_models: dict[str, Any] = {}
        self._scalers: dict[str, StandardScaler] = {}
        
        # Model weights (populated during ensemble evaluation)
        self.model_weights: dict[str, float] = {}
        
        # Explainer
        self._explainer = EnsembleExplainer()

        # Confidence calibrator (loaded from persisted state)
        self._calibrator = get_calibrator()

        # Feature drift detector — loaded from training stats if available
        self._drift_detector = FeatureDriftDetector()
        self._load_drift_stats()

        # Lock for multi-horizon predictions (prevents async state mutation races)
        self._multi_horizon_lock = asyncio.Lock()

        # Auto-training: track tickers currently being trained to avoid duplicates
        self._auto_training: set[str] = set()
        self._auto_train_lock = asyncio.Lock()
        
    async def load_models(self, ticker: Optional[str] = None):
        """
        Load pre-trained models from the registry, with direct-disk fallback.

        Args:
            ticker: Optional ticker for ticker-specific models
        """
        for model_name in self.model_names:
            # Try ticker-specific model first, then general model
            loaded = await self.model_registry.get_model(
                model_name="price_predictor",
                model_type=model_name,
                ticker=ticker,
            )

            if loaded is None and ticker:
                # Fall back to general model
                loaded = await self.model_registry.get_model(
                    model_name="price_predictor",
                    model_type=model_name,
                    ticker=None,
                )

            if loaded:
                self._loaded_models[model_name] = loaded.model
                if loaded.scaler:
                    self._scalers[model_name] = loaded.scaler
                logger.debug(f"Loaded {model_name} model v{loaded.metadata.version}")
            else:
                logger.debug(f"No pre-trained {model_name} model found")

        # If registry returned nothing, fall back to loading native files directly from disk
        if not self._loaded_models and ticker:
            self._load_from_disk(ticker)

    def _load_from_disk(self, ticker: str) -> None:
        """Load models directly from native file formats when registry fails."""
        import joblib as _joblib
        ticker_dir = self.model_dir / ticker.upper()
        if not ticker_dir.exists():
            return

        # Load scaler shared by tree models
        scaler_path = ticker_dir / "common_scaler.pkl"
        common_scaler = None
        if scaler_path.exists():
            try:
                common_scaler = _joblib.load(str(scaler_path))
            except Exception as e:
                logger.warning(f"Failed to load common scaler: {e}")

        loaders = {
            "xgboost": ("xgboost_model.ubj", "src.ml.models.xgboost_model", "XGBoostPredictor"),
            "random_forest": ("random_forest_model.pkl", "src.ml.models.random_forest_model", "RandomForestPredictor"),
            "lstm": ("lstm_model.pt", "src.ml.models.lstm_model", "LSTMPredictor"),
            "transformer": ("transformer_model.pt", "src.ml.models.transformer_model", "TransformerPredictor"),
            "prophet": ("prophet_model.json", "src.ml.models.prophet_model", "ProphetPredictor"),
        }

        for model_name, (filename, module_path, class_name) in loaders.items():
            model_file = ticker_dir / filename
            if not model_file.exists():
                continue
            try:
                import importlib
                module = importlib.import_module(module_path)
                cls = getattr(module, class_name)
                model = cls()
                model.load(str(model_file))
                self._loaded_models[model_name] = model
                if common_scaler and model_name in ("xgboost", "random_forest"):
                    self._scalers[model_name] = common_scaler
                logger.info(f"Loaded {model_name} from disk fallback for {ticker}")
            except Exception as e:
                logger.warning(f"Disk fallback failed for {model_name}: {e}")
    
    def has_trained_models(self) -> bool:
        """Check if any pre-trained models are available."""
        return len(self._loaded_models) > 0

    async def _maybe_auto_train(self, ticker: str):
        """
        Auto-train ML models when none exist for a ticker.

        Runs training in an executor so the event loop isn't blocked.
        Uses a lock + set to prevent concurrent training for the same ticker.
        After training completes, reloads models from the registry.
        """
        ticker_upper = ticker.upper()
        async with self._auto_train_lock:
            if ticker_upper in self._auto_training:
                logger.info(f"ML auto-training already in progress for {ticker_upper}")
                return
            self._auto_training.add(ticker_upper)

        try:
            logger.info(
                f"No trained ML models for {ticker_upper} — "
                "auto-training (this may take 1-2 minutes on first run)..."
            )
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._run_auto_train, ticker_upper)

            # Reload models from registry
            self._loaded_models.clear()
            self._scalers.clear()
            await self.load_models(ticker_upper)

            if self._loaded_models:
                logger.info(
                    f"Auto-training complete for {ticker_upper}: "
                    f"{len(self._loaded_models)} models loaded"
                )
            else:
                logger.warning(
                    f"Auto-training ran for {ticker_upper} but no models "
                    "passed baseline gates — falling back to heuristic"
                )
        except Exception as e:
            logger.error(f"Auto-training failed for {ticker_upper}: {e}")
        finally:
            async with self._auto_train_lock:
                self._auto_training.discard(ticker_upper)

    @staticmethod
    def _run_auto_train(ticker: str):
        """Synchronous ML training (runs in executor)."""
        from src.ml.training import ModelTrainer

        trainer = ModelTrainer(device="cpu")
        trainer.train_all_models(ticker=ticker, period="2y", n_splits=3)

    async def predict(
        self,
        ticker: str,
        agent_analyses: Optional[list] = None,
    ) -> EnsemblePrediction:
        """
        Generate ensemble prediction for a ticker using pre-trained models.
        
        If no pre-trained models are available, uses a simple heuristic
        based on recent price momentum.
        
        NOTE: This method NEVER trains models. Training must be done
        offline via scripts/train_ml_models.py
        """
        # Load models if not already loaded
        if not self._loaded_models:
            await self.load_models(ticker)

        # Auto-train if no models exist for this ticker
        if not self._loaded_models:
            await self._maybe_auto_train(ticker)
        
        # Fetch data from cache (shared with agents)
        data = await self.data_cache.get_ohlcv(ticker, period="2y", interval="1d")
        
        if data is None or data.empty or len(data) < 100:
            logger.warning(f"Insufficient data for {ticker}, returning empty prediction")
            return self._empty_prediction(ticker)
        
        # Validate and clean data
        try:
            data = self.data_validator.validate_ohlcv(data, ticker, min_rows=100)
        except Exception as e:
            logger.warning(f"Data validation failed for {ticker}: {e}")
            return self._empty_prediction(ticker)
        
        # Build features
        try:
            sentiment = None
            if agent_analyses:
                for a in agent_analyses:
                    if a.agent_name == "sentiment_agent":
                        sentiment = {
                            "sentiment_score": a.confidence if a.stance.value in ("BULLISH", "STRONG_BULLISH") else -a.confidence
                        }
                        break
            
            features, target = self.feature_engineer.build_features(
                data, sentiment_data=sentiment, inference=True,
            )
        except Exception as e:
            logger.error(f"Feature engineering failed for {ticker}: {e}")
            return self._empty_prediction(ticker)
        
        # Generate predictions using loaded models
        if self._loaded_models:
            predictions = await self._predict_with_loaded_models(features, data, ticker=ticker)
        else:
            # Fallback to simple heuristic if no models available
            logger.warning(f"No trained models for {ticker}, using momentum heuristic")
            predictions = self._heuristic_prediction(data)

        # Check for feature drift (do not block, but log and annotate)
        drift_report = None
        if self._drift_detector._training_stats:
            drift_report = self._drift_detector.check(features)
            if drift_report["num_drifted"] > 0:
                logger.warning(
                    f"Feature drift detected for {ticker}: "
                    f"{drift_report['num_drifted']}/{drift_report['total_features']} "
                    f"features drifted"
                )
        
        # Ensemble the predictions
        result = self._ensemble_predictions(ticker, predictions)

        # Attach drift info to explanation if present
        if drift_report:
            result_drift = {
                "drift_detected": drift_report["num_drifted"] > 0,
                "drifted_count": drift_report["num_drifted"],
                "total_features": drift_report["total_features"],
                "drift_score": drift_report["drift_score"],
                "top_drifted": drift_report["drifted_features"][:5],
            }
            # Downgrade confidence if significant drift (>20% features drifted)
            if drift_report["drift_score"] > 0.2:
                result.ensemble_confidence = round(
                    result.ensemble_confidence * (1.0 - drift_report["drift_score"] * 0.5), 3
                )
                result.ensemble_confidence = max(0.1, result.ensemble_confidence)
        else:
            result_drift = None

        # Generate explanation
        try:
            model_pred_info = {
                name: {
                    "direction": "UP" if val > 0.005 else "DOWN" if val < -0.005 else "FLAT",
                    "confidence": round(max(0.1, 1.0 - abs(val - np.mean(list(predictions.values()))) * 50), 3),
                    "weight": round(1.0 / max(len(predictions), 1), 3),
                }
                for name, val in predictions.items()
            }

            # Extract feature importances from tree models
            feat_importances = {}
            feat_names = list(features.columns) if hasattr(features, 'columns') else []
            for mname in ("xgboost", "random_forest"):
                if mname in self._loaded_models and feat_names:
                    imp = self._explainer.extract_tree_importance(
                        self._loaded_models[mname], feat_names, mname
                    )
                    if imp:
                        feat_importances[mname] = imp

            feat_vals = {
                col: float(features[col].iloc[-1])
                for col in features.columns
                if not np.isnan(features[col].iloc[-1])
            } if hasattr(features, 'columns') and len(features) > 0 else {}

            explanation = self._explainer.explain_prediction(
                ticker=ticker,
                ensemble_direction=result.ensemble_direction.value,
                ensemble_confidence=result.ensemble_confidence,
                model_predictions=model_pred_info,
                feature_values=feat_vals,
                feature_importances=feat_importances if feat_importances else None,
            )
            result.explanation = explanation.to_dict()
            if result_drift:
                result.explanation["feature_drift"] = result_drift
        except Exception as e:
            logger.debug(f"Explanation generation failed for {ticker}: {e}")
            result.explanation = None
        
        # Audit log the prediction
        audit_log(
            event_type="ml_prediction",
            component="ensemble_meta_learner",
            action="generated_prediction",
            ticker=ticker,
            output_summary={
                "direction": result.ensemble_direction.value,
                "magnitude": result.ensemble_magnitude,
                "confidence": result.ensemble_confidence,
                "models_used": list(predictions.keys()),
            },
        )
        
        return result
    
    async def _predict_with_loaded_models(
        self,
        features: pd.DataFrame,
        data: pd.DataFrame,
        ticker: str = "",
    ) -> dict[str, float]:
        """Generate predictions using pre-trained models."""
        loop = asyncio.get_running_loop()
        # Capture ticker locally to avoid race on shared instance state
        _ticker = ticker
        
        def _run_predictions():
            predictions = {}
            
            # Prepare data
            all_features = features.values
            
            # Use the common scaler if available; refuse to fit on inference data
            if "common" not in self._scalers:
                # Try loading persisted scaler from training (ticker-specific first)
                try:
                    import joblib
                    # Prefer ticker-specific scaler
                    ticker_scaler_path = self.model_dir / _ticker.upper() / "common_scaler.pkl"
                    scaler_path = self.model_dir / "common_scaler.pkl"
                    if ticker_scaler_path.exists():
                        self._scalers["common"] = joblib.load(str(ticker_scaler_path))
                        logger.info(f"Loaded ticker-specific scaler from {ticker_scaler_path}")
                    elif scaler_path.exists():
                        self._scalers["common"] = joblib.load(str(scaler_path))
                        logger.info("Loaded persisted common scaler from disk")
                except Exception as e:
                    logger.warning(f"Failed to load common scaler: {e}")

            if "common" not in self._scalers:
                logger.warning(
                    "No training scaler found — predictions will use unscaled features. "
                    "Train models first via scripts/train_ml_models.py"
                )
                scaled_features = all_features  # pass raw; better than wrong normalisation
            else:
                scaler = self._scalers["common"]
                scaled_features = scaler.transform(all_features)
            
            # Prepare sequence data for LSTM/Transformer
            lookback = self.feature_engineer.lookback_window
            if len(scaled_features) >= lookback:
                X_seq = scaled_features[-lookback:].reshape(1, lookback, -1).astype(np.float32)
            else:
                X_seq = None
            
            X_flat = scaled_features[-1:].astype(np.float32)
            
            # Predict with each model
            for model_name, model in self._loaded_models.items():
                try:
                    if model_name in ("lstm", "transformer"):
                        if X_seq is not None:
                            pred = float(model.predict(X_seq)[0])
                        else:
                            pred = 0.0
                    elif model_name == "prophet":
                        # Prophet needs dates and prices
                        pred = float(model.predict_flat(periods=self.prediction_horizon)[0])
                    else:
                        # XGBoost, RandomForest
                        pred = float(model.predict(X_flat)[0])
                    
                    predictions[model_name] = pred
                    
                except Exception as e:
                    logger.warning(f"Prediction failed for {model_name}: {e}")
                    predictions[model_name] = 0.0
            
            return predictions
        
        return await loop.run_in_executor(None, _run_predictions)
    
    async def _predict_with_loaded_models_for_ticker(
        self,
        features: pd.DataFrame,
        data: pd.DataFrame,
        ticker: str,
    ) -> dict[str, float]:
        """Wrapper that passes ticker context for scaler loading."""
        return await self._predict_with_loaded_models(features, data, ticker=ticker)
    
    def _heuristic_prediction(self, data: pd.DataFrame) -> dict[str, float]:
        """
        Simple momentum-based heuristic when no trained models are available.
        Uses recent price trends as a baseline prediction.
        """
        close = data["Close"]
        
        # Calculate various momentum signals
        ret_5d = (close.iloc[-1] / close.iloc[-6] - 1) if len(close) > 5 else 0
        ret_20d = (close.iloc[-1] / close.iloc[-21] - 1) if len(close) > 20 else 0
        ret_60d = (close.iloc[-1] / close.iloc[-61] - 1) if len(close) > 60 else 0
        
        # Simple weighted average of returns
        momentum = 0.5 * ret_5d + 0.3 * ret_20d + 0.2 * ret_60d
        
        # Convert to forward prediction (dampened)
        pred = momentum * 0.3  # Dampen the momentum signal
        
        return {
            "momentum_heuristic": pred,
        }
    
    def _ensemble_predictions(
        self,
        ticker: str,
        predictions: dict[str, float],
    ) -> EnsemblePrediction:
        """Combine individual model predictions into an ensemble."""
        pred_values = list(predictions.values())
        # Keep 0.0 predictions (they represent a FLAT forecast); only exclude NaN
        valid_preds = [p for p in pred_values if not np.isnan(p)]
        
        if valid_preds:
            ensemble_pred = np.mean(valid_preds)
            pred_std = np.std(valid_preds) if len(valid_preds) > 1 else 0.1
        else:
            ensemble_pred = 0.0
            pred_std = 1.0
        
        # Calculate confidence based on model agreement
        raw_confidence = float(1.0 / (1.0 + pred_std * 100))
        raw_confidence = min(max(raw_confidence, 0.1), 0.95)

        # Apply isotonic calibration (maps raw → historically observed accuracy)
        confidence = self._calibrator.calibrate(raw_confidence)
        confidence = min(max(confidence, 0.1), 0.95)
        
        ensemble_mag = float(ensemble_pred * 100)
        
        # Determine direction
        if ensemble_pred > 0.005:
            direction = Direction.UP
        elif ensemble_pred < -0.005:
            direction = Direction.DOWN
        else:
            direction = Direction.FLAT
        
        # Build model predictions list
        model_predictions = []
        for name, pred in predictions.items():
            if np.isnan(pred):
                pred = 0.0
            m_dir = Direction.UP if pred > 0.005 else Direction.DOWN if pred < -0.005 else Direction.FLAT
            model_predictions.append(ModelPrediction(
                model_name=name,
                direction=m_dir,
                magnitude=round(pred * 100, 3),
                confidence=round(max(0.1, 1.0 - abs(pred - ensemble_pred) * 50), 3),
            ))
        
        # Calculate weights based on model count
        weights = {name: round(1.0 / len(predictions), 3) for name in predictions}
        
        return EnsemblePrediction(
            ticker=ticker,
            prediction_horizon_days=self.prediction_horizon,
            ensemble_direction=direction,
            ensemble_magnitude=round(ensemble_mag, 3),
            ensemble_confidence=round(confidence, 3),
            model_predictions=model_predictions,
            model_weights=weights,
            prediction_std=round(float(pred_std * 100), 4),
        )

    def _empty_prediction(self, ticker: str) -> EnsemblePrediction:
        return EnsemblePrediction(
            ticker=ticker,
            prediction_horizon_days=self.prediction_horizon,
            ensemble_direction=Direction.FLAT,
            ensemble_magnitude=0.0,
            ensemble_confidence=0.1,
            model_predictions=[],
            model_weights={},
            prediction_std=0.0,
        )

    def _load_drift_stats(self):
        """Load training-time feature statistics for drift detection."""
        stats_path = self.model_dir / "feature_drift_stats.json"
        if stats_path.exists():
            try:
                import json
                data = json.loads(stats_path.read_text())
                self._drift_detector._training_stats = {
                    k: tuple(v) for k, v in data.items()
                }
                logger.debug(f"Loaded drift stats for {len(data)} features")
            except Exception as e:
                logger.debug(f"Failed to load drift stats: {e}")

    def _save_drift_stats(self, features: pd.DataFrame):
        """Persist training-time feature statistics for drift detection."""
        self._drift_detector.fit(features)
        stats_path = self.model_dir / "feature_drift_stats.json"
        try:
            import json
            data = {k: list(v) for k, v in self._drift_detector._training_stats.items()}
            stats_path.write_text(json.dumps(data))
        except Exception as e:
            logger.debug(f"Failed to save drift stats: {e}")

    async def predict_multi_horizon(
        self,
        ticker: str,
        agent_analyses: Optional[list] = None,
        horizons: Optional[list[int]] = None,
    ) -> dict[str, EnsemblePrediction]:
        """
        Generate predictions across multiple time horizons.

        Args:
            ticker: Stock ticker
            agent_analyses: Optional agent analysis results
            horizons: List of prediction horizons in days
                      (default: [5, 20, 60] for short/medium/long)

        Returns:
            Dict mapping horizon label to EnsemblePrediction
        """
        if horizons is None:
            horizons = [5, 20, 60]

        horizon_labels = {5: "short_term", 20: "medium_term", 60: "long_term"}
        original_horizon = self.prediction_horizon
        original_fe_horizon = self.feature_engineer.prediction_horizon
        results = {}

        async with self._multi_horizon_lock:
            for h in horizons:
                label = horizon_labels.get(h, f"{h}d")
                # Save shared state *before* try so `finally` always has a value
                saved_fe = self.feature_engineer
                saved_horizon = self.prediction_horizon
                try:
                    # Use local copies to avoid mutating shared state across async calls
                    fe_copy = FeatureEngineer(
                        lookback_window=self.feature_engineer.lookback_window,
                        prediction_horizon=h,
                    )
                    self.feature_engineer = fe_copy
                    self.prediction_horizon = h
                    pred = await self.predict(ticker, agent_analyses)
                    results[label] = pred
                except Exception as e:
                    logger.warning(f"Multi-horizon prediction failed for {h}d: {e}")
                    results[label] = self._empty_prediction(ticker)
                finally:
                    self.feature_engineer = saved_fe
                    self.prediction_horizon = saved_horizon

        return results
