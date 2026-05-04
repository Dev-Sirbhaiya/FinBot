"""
Anti-Overfitting Framework - Guards against overfitting in the ML pipeline.

Implements:
- Walk-forward validation with embargo periods
- Ensemble diversity enforcement
- Train/val/test performance gap monitoring
- Feature stability checks
- Drift detection for deployed models
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Walk-Forward Validation with Embargo
# ─────────────────────────────────────────────────────────────────

@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward cross-validation."""

    n_splits: int = 5
    embargo_days: int = 5       # Gap between train end and val start
    min_train_days: int = 252   # Minimum training window (~1 year)
    expanding: bool = True      # True = expanding window; False = sliding


class WalkForwardSplitter:
    """
    Time-series splitter that adds an embargo period between
    training and validation sets to prevent information leakage.
    """

    def __init__(self, config: Optional[WalkForwardConfig] = None):
        self.config = config or WalkForwardConfig()

    def split(
        self, n_samples: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Generate (train_idx, val_idx) pairs with embargo.

        Returns list of (train, val) index arrays.
        """
        cfg = self.config
        usable = n_samples - cfg.embargo_days
        fold_size = max(1, (usable - cfg.min_train_days) // cfg.n_splits)

        splits = []
        for i in range(cfg.n_splits):
            if cfg.expanding:
                train_end = cfg.min_train_days + i * fold_size
            else:
                train_start = i * fold_size
                train_end = train_start + cfg.min_train_days

            val_start = train_end + cfg.embargo_days
            val_end = min(val_start + fold_size, n_samples)

            if val_start >= n_samples or val_end <= val_start:
                continue

            train_idx = np.arange(0 if cfg.expanding else train_start, train_end)
            val_idx = np.arange(val_start, val_end)
            splits.append((train_idx, val_idx))

        if not splits:
            logger.warning(
                f"Walk-forward produced 0 splits from {n_samples} samples. "
                f"Falling back to single train/test split."
            )
            split_pt = int(n_samples * 0.8)
            val_start = split_pt + cfg.embargo_days
            if val_start < n_samples:
                splits.append(
                    (np.arange(split_pt), np.arange(val_start, n_samples))
                )

        return splits


# ─────────────────────────────────────────────────────────────────
# Overfit Detector
# ─────────────────────────────────────────────────────────────────

@dataclass
class OverfitReport:
    """Report from overfit detection analysis."""

    model_name: str
    train_metric: float          # e.g. train MSE
    val_metric: float            # e.g. val MSE
    gap_ratio: float             # val / train — >2.0 is suspicious
    is_overfit: bool
    cv_std: float = 0.0          # Standard dev across folds
    message: str = ""


class OverfitDetector:
    """
    Detects overfitting by comparing train and validation performance.
    """

    def __init__(
        self,
        gap_threshold: float = 10.0,
        cv_std_threshold: float = 0.5,
    ):
        self.gap_threshold = gap_threshold
        self.cv_std_threshold = cv_std_threshold

    def check(
        self,
        model_name: str,
        train_scores: list[float],
        val_scores: list[float],
    ) -> OverfitReport:
        """
        Compare train and validation scores across folds.

        Args:
            model_name: Name of the model being checked
            train_scores: List of training MSE (or other loss) per fold
            val_scores: List of validation MSE per fold

        Returns:
            OverfitReport with assessment
        """
        if not train_scores or not val_scores:
            return OverfitReport(
                model_name=model_name,
                train_metric=0, val_metric=0,
                gap_ratio=0, is_overfit=False,
                message="Insufficient data for overfit check",
            )

        avg_train = float(np.mean(train_scores))
        avg_val = float(np.mean(val_scores))
        cv_std = float(np.std(val_scores))

        gap = avg_val / max(avg_train, 1e-10)

        reasons = []
        is_overfit = False

        if gap > self.gap_threshold:
            is_overfit = True
            reasons.append(
                f"Val/train gap ratio = {gap:.2f} (threshold: {self.gap_threshold})"
            )

        if cv_std > self.cv_std_threshold * avg_val:
            is_overfit = True
            reasons.append(
                f"High CV variance: std={cv_std:.4f} vs mean={avg_val:.4f}"
            )

        msg = "; ".join(reasons) if reasons else "No overfitting detected"

        report = OverfitReport(
            model_name=model_name,
            train_metric=round(avg_train, 6),
            val_metric=round(avg_val, 6),
            gap_ratio=round(gap, 3),
            is_overfit=is_overfit,
            cv_std=round(cv_std, 6),
            message=msg,
        )

        if is_overfit:
            logger.warning(f"Overfit detected for {model_name}: {msg}")

        return report


# ─────────────────────────────────────────────────────────────────
# Ensemble Diversity Checker
# ─────────────────────────────────────────────────────────────────

class EnsembleDiversityChecker:
    """
    Checks that ensemble members are sufficiently diverse.

    If all models agree too much, the ensemble adds no value.
    If models are very diverse, the ensemble is likely to generalise better.
    """

    def __init__(self, min_diversity: float = 0.15):
        self.min_diversity = min_diversity

    def check_diversity(
        self,
        predictions: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """
        Measure pairwise diversity among model predictions.

        Uses mean absolute difference between normalised predictions.

        Args:
            predictions: Dict of model_name → prediction array

        Returns:
            Dict with diversity score, pairwise matrix, and flag
        """
        names = list(predictions.keys())
        if len(names) < 2:
            return {
                "diversity_score": 0.0,
                "is_diverse_enough": False,
                "message": "Need at least 2 models",
            }

        # Normalise predictions to [0, 1]
        normed = {}
        for name, preds in predictions.items():
            p = np.array(preds, dtype=float)
            prange = p.max() - p.min()
            if prange > 0:
                normed[name] = (p - p.min()) / prange
            else:
                normed[name] = np.zeros_like(p)

        # Pairwise mean absolute difference
        diffs = []
        pairwise = {}
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                mad = float(np.mean(np.abs(normed[n1] - normed[n2])))
                diffs.append(mad)
                pairwise[f"{n1}_vs_{n2}"] = round(mad, 4)

        diversity = float(np.mean(diffs)) if diffs else 0.0
        is_diverse = diversity >= self.min_diversity

        if not is_diverse:
            logger.warning(
                f"Low ensemble diversity: {diversity:.4f} "
                f"(threshold: {self.min_diversity})"
            )

        return {
            "diversity_score": round(diversity, 4),
            "is_diverse_enough": is_diverse,
            "pairwise_differences": pairwise,
            "message": (
                "Ensemble is diverse" if is_diverse
                else f"Diversity {diversity:.4f} below threshold {self.min_diversity}"
            ),
        }


# ─────────────────────────────────────────────────────────────────
# Feature Drift Detector
# ─────────────────────────────────────────────────────────────────

class FeatureDriftDetector:
    """
    Detects distribution drift in features between training and inference.

    Uses a simple statistical test (mean & std comparison) rather
    than full KS-test to keep it lightweight.
    """

    def __init__(self, drift_threshold: float = 2.0):
        self.drift_threshold = drift_threshold
        self._training_stats: dict[str, tuple[float, float]] = {}

    def fit(self, features: pd.DataFrame):
        """Store training feature statistics."""
        for col in features.columns:
            self._training_stats[col] = (
                float(features[col].mean()),
                float(features[col].std()),
            )

    def check(self, features: pd.DataFrame) -> dict[str, Any]:
        """
        Compare inference feature distributions against training.

        Returns dict with list of drifted features and overall assessment.
        """
        if not self._training_stats:
            return {"drifted_features": [], "score": 0.0, "message": "No training stats"}

        drifted = []
        z_scores = {}

        for col in features.columns:
            if col not in self._training_stats:
                continue

            train_mean, train_std = self._training_stats[col]
            curr_mean = float(features[col].mean())

            if train_std > 1e-8:
                z = abs(curr_mean - train_mean) / train_std
            else:
                z = 0.0

            z_scores[col] = round(z, 3)
            if z > self.drift_threshold:
                drifted.append(col)

        drift_score = len(drifted) / max(len(z_scores), 1)

        return {
            "drifted_features": drifted,
            "num_drifted": len(drifted),
            "total_features": len(z_scores),
            "drift_score": round(drift_score, 4),
            "top_z_scores": dict(
                sorted(z_scores.items(), key=lambda x: x[1], reverse=True)[:10]
            ),
            "message": (
                f"{len(drifted)} features drifted" if drifted
                else "No significant drift detected"
            ),
        }
