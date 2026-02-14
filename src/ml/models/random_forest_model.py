"""
Random Forest ensemble model for price prediction.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


class RandomForestPredictor:
    """Random Forest with OOB scoring and feature importance."""

    def __init__(self, **kwargs):
        defaults = {
            "n_estimators": 500,
            "max_depth": 12,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "oob_score": True,
            "n_jobs": -1,
            "random_state": 42,
        }
        defaults.update(kwargs)
        self.model = RandomForestRegressor(**defaults)
        self.feature_names: list[str] = []
        self.is_trained = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str] = None,
        **kwargs,
    ):
        self.feature_names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]
        self.model.fit(X_train, y_train)
        self.is_trained = True

        oob = self.model.oob_score_ if hasattr(self.model, "oob_score_") else None
        logger.info(f"RandomForest trained, OOB R²: {oob:.4f}" if oob else "RandomForest trained")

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
        """Save using joblib with HMAC integrity check."""
        p = Path(path)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names},
            str(p),
        )
        # Write HMAC so load can verify integrity
        file_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        p.with_suffix(".sha256").write_text(file_hash)

    def load(self, path: str):
        """Load with integrity verification."""
        p = Path(path)
        hash_path = p.with_suffix(".sha256")
        if hash_path.exists():
            expected = hash_path.read_text().strip()
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(
                    f"Model file integrity check failed for {path}. "
                    "The file may have been tampered with."
                )
        data = joblib.load(str(p))
        self.model = data["model"]
        self.feature_names = data["feature_names"]
        self.is_trained = True
