"""Tests for src.ml.ensemble — EnsembleMetaLearner prediction (no training)."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from src.data.schemas import Direction


def _make_price_data(rows: int = 200) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(rows) * 0.5)
    return pd.DataFrame(
        {
            "Open": close - np.random.rand(rows) * 0.3,
            "High": close + np.random.rand(rows) * 0.5,
            "Low": close - np.random.rand(rows) * 0.5,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 50_000_000, size=rows),
        },
        index=pd.bdate_range("2022-01-01", periods=rows),
    )


class TestEnsembleMetaLearner:
    @pytest.mark.asyncio
    async def test_empty_prediction_on_no_data(self):
        """When no OHLCV data is available, should return empty prediction."""
        from src.ml.ensemble import EnsembleMetaLearner

        with patch.object(
            EnsembleMetaLearner, "load_models", new_callable=AsyncMock
        ):
            ensemble = EnsembleMetaLearner(device="cpu")
            ensemble._loaded_models = {}

            # Mock cache to return None
            ensemble.data_cache = MagicMock()
            ensemble.data_cache.get_ohlcv = AsyncMock(return_value=None)

            result = await ensemble.predict("INVALID")

            assert result.ensemble_direction == Direction.FLAT
            assert result.ensemble_confidence == 0.1
            assert result.model_predictions == []

    @pytest.mark.asyncio
    async def test_heuristic_fallback_when_no_models(self):
        """When no trained models exist, should use momentum heuristic."""
        from src.ml.ensemble import EnsembleMetaLearner

        data = _make_price_data(200)

        with patch.object(
            EnsembleMetaLearner, "load_models", new_callable=AsyncMock
        ):
            ensemble = EnsembleMetaLearner(device="cpu")
            ensemble._loaded_models = {}

            ensemble.data_cache = MagicMock()
            ensemble.data_cache.get_ohlcv = AsyncMock(return_value=data)

            result = await ensemble.predict("TEST")

            assert result.ticker == "TEST"
            assert result.ensemble_confidence > 0
            assert len(result.model_predictions) >= 1
            assert result.model_predictions[0].model_name == "momentum_heuristic"

    def test_heuristic_prediction_returns_dict(self):
        """Heuristic prediction should return a dict with a prediction value."""
        from src.ml.ensemble import EnsembleMetaLearner

        ensemble = EnsembleMetaLearner(device="cpu")
        data = _make_price_data(200)
        predictions = ensemble._heuristic_prediction(data)

        assert "momentum_heuristic" in predictions
        assert isinstance(predictions["momentum_heuristic"], float)

    def test_ensemble_predictions_handles_all_zeros(self):
        """All-zero predictions should produce FLAT direction."""
        from src.ml.ensemble import EnsembleMetaLearner

        ensemble = EnsembleMetaLearner(device="cpu")
        result = ensemble._ensemble_predictions("TEST", {"m1": 0.0, "m2": 0.0})

        assert result.ensemble_direction == Direction.FLAT

    def test_ensemble_predictions_handles_nan(self):
        """NaN predictions should not crash."""
        from src.ml.ensemble import EnsembleMetaLearner

        ensemble = EnsembleMetaLearner(device="cpu")
        result = ensemble._ensemble_predictions("TEST", {"m1": float("nan"), "m2": 0.01})

        assert result.ensemble_direction in (Direction.UP, Direction.DOWN, Direction.FLAT)
        assert not np.isnan(result.ensemble_confidence)

    def test_never_trains_during_predict(self):
        """Ensure predict() path contains no training calls."""
        from src.ml.ensemble import EnsembleMetaLearner
        import inspect

        source = inspect.getsource(EnsembleMetaLearner.predict)
        # Should not contain .fit() or .train() calls
        assert ".fit(" not in source
        assert ".train(" not in source
