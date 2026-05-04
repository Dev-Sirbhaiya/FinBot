"""
Feature Importance — Statistical drivers of investment returns.

Uses correlation analysis and mutual information to rank features
by their predictive power for forward returns.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ReturnDriverAnalyzer:
    """
    Identifies which technical/fundamental features drive returns.

    Uses:
    - Pearson correlation (linear relationships)
    - Spearman correlation (rank-based, handles non-linear monotone)
    - Rolling correlation to track relationship stability
    """

    def __init__(self, prediction_horizon: int = 5):
        self.prediction_horizon = prediction_horizon

    def analyze(
        self,
        features: pd.DataFrame,
        close_prices: pd.Series,
        top_n: int = 20,
    ) -> dict[str, Any]:
        """
        Rank features by correlation with forward returns.

        Args:
            features: Feature matrix (rows = dates, cols = feature names).
            close_prices: Closing price series (same index as features).
            top_n: Number of top drivers to return.

        Returns:
            Dict with ranked drivers, correlation values, and chart data.
        """
        # Forward return (target)
        fwd_return = close_prices.shift(-self.prediction_horizon) / close_prices - 1
        fwd_return = fwd_return.dropna()

        # Align
        common_idx = features.index.intersection(fwd_return.index)
        X = features.loc[common_idx]
        y = fwd_return.loc[common_idx]

        if len(X) < 30:
            return {"error": f"Insufficient data: {len(X)} samples"}

        pearson_corrs = {}
        spearman_corrs = {}

        for col in X.columns:
            series = X[col].dropna()
            aligned = series.align(y, join="inner")
            if len(aligned[0]) < 20:
                continue
            try:
                pearson_corrs[col] = float(aligned[0].corr(aligned[1]))
                spearman_corrs[col] = float(aligned[0].corr(aligned[1], method="spearman"))
            except Exception:
                pass

        # Rank by absolute Pearson correlation
        ranked = sorted(
            pearson_corrs.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:top_n]

        drivers = []
        for feat, corr in ranked:
            drivers.append({
                "feature": feat,
                "pearson_correlation": round(corr, 4),
                "spearman_correlation": round(spearman_corrs.get(feat, 0.0), 4),
                "abs_correlation": round(abs(corr), 4),
                "direction": "positive" if corr > 0 else "negative",
            })

        return {
            "prediction_horizon_days": self.prediction_horizon,
            "n_samples": len(X),
            "n_features_analyzed": len(pearson_corrs),
            "top_drivers": drivers,
            "chart_data": {
                "labels": [d["feature"] for d in drivers],
                "pearson": [d["pearson_correlation"] for d in drivers],
                "spearman": [d["spearman_correlation"] for d in drivers],
            },
        }

    def rolling_driver_stability(
        self,
        features: pd.DataFrame,
        close_prices: pd.Series,
        feature_name: str,
        window: int = 120,
    ) -> list[dict[str, Any]]:
        """Check if a feature's predictive power is stable over time."""
        fwd_return = close_prices.shift(-self.prediction_horizon) / close_prices - 1
        common_idx = features.index.intersection(fwd_return.dropna().index)
        feat_series = features.loc[common_idx, feature_name] if feature_name in features.columns else pd.Series()
        y = fwd_return.loc[common_idx]

        if len(feat_series) < window:
            return []

        results = []
        for i in range(window, len(feat_series)):
            window_feat = feat_series.iloc[i - window:i]
            window_y = y.iloc[i - window:i]
            try:
                corr = float(window_feat.corr(window_y))
                results.append({
                    "date": str(feat_series.index[i].date()),
                    "correlation": round(corr, 4),
                })
            except Exception:
                pass

        return results
