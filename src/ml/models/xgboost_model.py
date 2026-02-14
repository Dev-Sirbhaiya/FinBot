"""
XGBoost gradient boosting model for price prediction.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)


class XGBoostPredictor:
    """XGBoost regression model with feature importance tracking."""

    def __init__(self, **kwargs):
        defaults = {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "early_stopping_rounds": 20,
            "n_jobs": -1,
            "random_state": 42,
        }
        defaults.update(kwargs)
        self.model = xgb.XGBRegressor(**defaults)
        self.feature_names: list[str] = []
        self.is_trained = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        feature_names: list[str] = None,
        **kwargs,
    ):
        self.feature_names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]

        eval_set = [(X_train, y_train)]
        if X_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
        )
        self.is_trained = True
        logger.info(f"XGBoost trained: {self.model.best_iteration} iterations")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self, top_n: int = 20) -> dict[str, float]:
        importance = self.model.feature_importances_
        indices = np.argsort(importance)[::-1][:top_n]
        return {
            self.feature_names[i]: round(float(importance[i]), 4)
            for i in indices
        }

    def save(self, path: str):
        """Save using XGBoost native format (safe, no pickle)."""
        p = Path(path)
        self.model.save_model(str(p.with_suffix(".ubj")))
        # Save feature names as sidecar JSON
        meta_path = p.with_suffix(".meta.json")
        meta_path.write_text(json.dumps({"feature_names": self.feature_names}))

    def load(self, path: str):
        """Load using XGBoost native format (safe, no pickle)."""
        p = Path(path)
        model_path = p.with_suffix(".ubj")
        if not model_path.exists():
            # Fallback: try the path as-is (legacy)
            model_path = p
        self.model.load_model(str(model_path))
        meta_path = p.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.feature_names = meta.get("feature_names", [])
        self.is_trained = True
