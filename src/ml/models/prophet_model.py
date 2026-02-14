"""
Facebook Prophet model with custom regressors for price prediction.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ProphetPredictor:
    """Prophet time series model with financial regressors."""

    def __init__(self, **kwargs):
        self.model = None
        self.kwargs = {
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10.0,
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": False,
        }
        self.kwargs.update(kwargs)
        self.regressors: list[str] = []
        self.is_trained = False

    def fit(
        self,
        dates: pd.DatetimeIndex,
        prices: np.ndarray,
        regressors: Optional[dict[str, np.ndarray]] = None,
        **kwargs,
    ):
        from prophet import Prophet

        self.model = Prophet(**self.kwargs)

        # Prepare dataframe
        df = pd.DataFrame({
            "ds": dates,
            "y": prices,
        })

        # Add custom regressors
        if regressors:
            for name, values in regressors.items():
                if len(values) == len(df):
                    self.model.add_regressor(name)
                    df[name] = values
                    self.regressors.append(name)

        # Suppress prophet logs
        import logging as _logging
        _logging.getLogger("prophet").setLevel(_logging.WARNING)
        _logging.getLogger("cmdstanpy").setLevel(_logging.WARNING)

        self.model.fit(df)
        self.is_trained = True
        logger.info(f"Prophet trained with {len(self.regressors)} regressors")

    def predict(
        self,
        periods: int = 5,
        freq: str = "B",  # Business days
        future_regressors: Optional[dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained")

        future = self.model.make_future_dataframe(periods=periods, freq=freq)

        # Add regressor values for future periods
        if future_regressors:
            for name, values in future_regressors.items():
                if name in self.regressors:
                    # Pad with last known value if needed
                    full_values = np.concatenate([
                        np.full(len(future) - len(values), values[0] if len(values) > 0 else 0),
                        values[-len(future):]
                    ])[-len(future):]
                    future[name] = full_values

        forecast = self.model.predict(future)
        # Return last `periods` predictions as returns.
        predicted_prices = forecast["yhat"].tail(periods).values
        # Use the last *historical* fitted value as the baseline so that
        # the return is comparable with other models (they all compute
        # return relative to the actual last known close).
        hist_len = len(forecast) - periods
        last_actual = forecast["yhat"].iloc[hist_len - 1] if hist_len > 0 else predicted_prices[0]
        returns = (predicted_prices / last_actual) - 1

        return returns

    def predict_flat(self, X: np.ndarray = None, periods: int = 5) -> np.ndarray:
        """Flat interface compatible with ensemble.

        Returns a single scalar: the total return at the END of the
        forecast horizon (not the average of cumulative returns) so that
        the output is semantically compatible with other models.
        """
        try:
            preds = self.predict(periods=periods)
            # Use the last element: total return over the full horizon
            return np.array([preds[-1]])
        except Exception as e:
            logger.warning(f"Prophet prediction failed: {e}")
            return np.array([0.0])

    def save(self, path: str):
        """Save using Prophet's native JSON serialization (no pickle)."""
        from prophet.serialize import model_to_json
        p = Path(path)
        model_json = model_to_json(self.model)
        p.with_suffix(".json").write_text(json.dumps({
            "model": model_json,
            "regressors": self.regressors,
        }))

    def load(self, path: str):
        """Load using Prophet's native JSON deserialization (no pickle)."""
        from prophet.serialize import model_from_json
        p = Path(path)
        json_path = p.with_suffix(".json")
        if not json_path.exists():
            json_path = p  # try path as-is
        data = json.loads(json_path.read_text())
        self.model = model_from_json(data["model"])
        self.regressors = data.get("regressors", [])
        self.is_trained = True
