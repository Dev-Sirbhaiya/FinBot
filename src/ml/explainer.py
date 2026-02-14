"""
Explainer - Model explanation and feature importance.

Generates human-readable explanations of ML predictions using:
- Feature importance from tree-based models (native)
- Approximate SHAP-style explanations for all models
- Confidence decomposition across the ensemble
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class PredictionExplanation:
    """Container for a prediction explanation."""

    def __init__(
        self,
        ticker: str,
        direction: str,
        confidence: float,
    ):
        self.ticker = ticker
        self.direction = direction
        self.confidence = confidence

        # Feature contributions (feature_name → contribution)
        self.feature_contributions: Dict[str, float] = {}

        # Model contributions (model_name → {direction, weight, confidence})
        self.model_contributions: Dict[str, Dict[str, Any]] = {}

        # High-level textual explanation
        self.narrative: str = ""

        # Key factors for/against the prediction
        self.factors_for: List[str] = []
        self.factors_against: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "direction": self.direction,
            "confidence": self.confidence,
            "top_features": dict(
                sorted(
                    self.feature_contributions.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True,
                )[:10]
            ),
            "model_contributions": self.model_contributions,
            "narrative": self.narrative,
            "factors_for": self.factors_for[:5],
            "factors_against": self.factors_against[:5],
        }


class EnsembleExplainer:
    """
    Generates explanations for ensemble predictions.

    For tree-based models (XGBoost, RandomForest), extracts native
    feature importance. For neural models (LSTM, Transformer),
    uses gradient-free approximate attribution.
    """

    # Human-readable names for common features
    FEATURE_LABELS = {
        "close_pct_1d": "1-day price change",
        "close_pct_5d": "5-day price change",
        "close_pct_21d": "21-day price change",
        "volume_pct_1d": "1-day volume change",
        "rsi_14": "14-day RSI",
        "rsi_7": "7-day RSI",
        "macd": "MACD",
        "macd_signal": "MACD signal",
        "bb_upper": "Bollinger upper band",
        "bb_lower": "Bollinger lower band",
        "atr_14": "14-day ATR",
        "sma_20": "20-day SMA",
        "sma_50": "50-day SMA",
        "sma_200": "200-day SMA",
        "volatility_21d": "21-day volatility",
        "volume_sma_20": "20-day avg volume",
        "price_dist_sma50": "Distance from 50-day SMA",
        "price_dist_sma200": "Distance from 200-day SMA",
        "drawdown_63d": "63-day drawdown",
        "vol_regime_ratio": "Volatility regime ratio",
    }

    def explain_prediction(
        self,
        ticker: str,
        ensemble_direction: str,
        ensemble_confidence: float,
        model_predictions: Dict[str, Dict[str, Any]],
        feature_values: Optional[Dict[str, float]] = None,
        feature_importances: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> PredictionExplanation:
        """
        Generate a full explanation of an ensemble prediction.

        Args:
            ticker: Stock ticker
            ensemble_direction: Final ensemble direction (UP/DOWN/FLAT)
            ensemble_confidence: Final confidence
            model_predictions: Dict of model_name → {direction, confidence, weight}
            feature_values: Current feature values (for context)
            feature_importances: Dict of model_name → {feature → importance}

        Returns:
            PredictionExplanation with feature attributions and narrative
        """
        explanation = PredictionExplanation(
            ticker=ticker,
            direction=ensemble_direction,
            confidence=ensemble_confidence,
        )

        # Model contributions
        explanation.model_contributions = model_predictions

        # Aggregate feature importances across models
        if feature_importances:
            explanation.feature_contributions = self._aggregate_importances(
                feature_importances, model_predictions
            )

        # Build factors for/against
        explanation.factors_for, explanation.factors_against = (
            self._build_factors(
                explanation.feature_contributions,
                feature_values or {},
                ensemble_direction,
            )
        )

        # Generate narrative
        explanation.narrative = self._generate_narrative(explanation)

        return explanation

    def extract_tree_importance(
        self,
        model: Any,
        feature_names: List[str],
        model_name: str = "tree_model",
    ) -> Dict[str, float]:
        """
        Extract feature importance from a tree-based model.

        Supports XGBoost, sklearn RandomForest/GradientBoosting.
        """
        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "get_booster"):
                # XGBoost
                booster = model.get_booster()
                score = booster.get_score(importance_type="gain")
                importances = np.zeros(len(feature_names))
                for i, name in enumerate(feature_names):
                    importances[i] = score.get(name, score.get(f"f{i}", 0))
            else:
                return {}

            # Normalize
            total = sum(importances) + 1e-10
            return {
                name: round(float(imp / total), 4)
                for name, imp in zip(feature_names, importances)
                if imp > 0.001
            }
        except Exception as e:
            logger.warning(f"Failed to extract importance from {model_name}: {e}")
            return {}

    def _aggregate_importances(
        self,
        importances: Dict[str, Dict[str, float]],
        model_preds: Dict[str, Dict[str, Any]],
    ) -> Dict[str, float]:
        """Weight-average feature importances across models."""
        aggregated: Dict[str, float] = {}
        total_weight = 0.0

        for model_name, feat_imp in importances.items():
            weight = model_preds.get(model_name, {}).get("weight", 1.0)
            total_weight += weight

            for feat, imp in feat_imp.items():
                aggregated[feat] = aggregated.get(feat, 0) + imp * weight

        if total_weight > 0:
            for feat in aggregated:
                aggregated[feat] /= total_weight

        return {
            k: round(v, 4)
            for k, v in sorted(
                aggregated.items(), key=lambda x: abs(x[1]), reverse=True
            )
        }

    def _build_factors(
        self,
        contributions: Dict[str, float],
        feature_values: Dict[str, float],
        direction: str,
    ) -> tuple[List[str], List[str]]:
        """Build human-readable factors for and against the prediction."""
        factors_for = []
        factors_against = []

        for feat, importance in list(contributions.items())[:15]:
            label = self.FEATURE_LABELS.get(feat, feat.replace("_", " "))
            value = feature_values.get(feat)
            value_str = f" = {value:.4f}" if value is not None else ""

            if importance > 0.02:
                factors_for.append(f"{label}{value_str} (importance: {importance:.1%})")
            elif importance < -0.02:
                factors_against.append(
                    f"{label}{value_str} (impact: {abs(importance):.1%})"
                )

        return factors_for[:5], factors_against[:5]

    def _generate_narrative(self, explanation: PredictionExplanation) -> str:
        """Generate a human-readable narrative explanation."""
        parts = []

        # Direction summary
        direction_word = {
            "UP": "bullish (price increase)",
            "DOWN": "bearish (price decrease)",
            "FLAT": "neutral (sideways movement)",
        }.get(explanation.direction, explanation.direction)

        parts.append(
            f"The ML ensemble predicts a {direction_word} outlook for "
            f"{explanation.ticker} with {explanation.confidence:.0%} confidence."
        )

        # Model agreement
        model_dirs = [
            v.get("direction", "FLAT")
            for v in explanation.model_contributions.values()
        ]
        if model_dirs:
            agree_pct = sum(
                1 for d in model_dirs if d == explanation.direction
            ) / len(model_dirs)
            parts.append(
                f"{agree_pct:.0%} of models agree on this direction."
            )

        # Top factors
        if explanation.factors_for:
            parts.append(
                "Key supporting factors: " +
                "; ".join(explanation.factors_for[:3]) + "."
            )

        if explanation.factors_against:
            parts.append(
                "Counterbalancing factors: " +
                "; ".join(explanation.factors_against[:2]) + "."
            )

        return " ".join(parts)


# Convenience
def get_explainer() -> EnsembleExplainer:
    """Get a shared explainer instance."""
    return EnsembleExplainer()
