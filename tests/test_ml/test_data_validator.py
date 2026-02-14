"""Tests for src.core.data_validator — OHLCV data validation."""

import numpy as np
import pandas as pd
import pytest
from src.core.data_validator import DataValidator


@pytest.fixture
def validator_strict():
    return DataValidator(strict=True)


@pytest.fixture
def validator_lenient():
    return DataValidator(strict=False)


def _make_ohlcv(rows: int = 100) -> pd.DataFrame:
    """Helper to create valid OHLCV data."""
    dates = pd.bdate_range("2023-01-01", periods=rows)
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(rows) * 0.5)
    return pd.DataFrame(
        {
            "Open": close - np.random.rand(rows) * 0.5,
            "High": close + np.random.rand(rows) * 1.0,
            "Low": close - np.random.rand(rows) * 1.0,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 50_000_000, size=rows),
        },
        index=dates,
    )


class TestDataValidator:
    def test_valid_ohlcv_passes(self, validator_strict):
        df = _make_ohlcv()
        result = validator_strict.validate_ohlcv(df, "TEST")
        assert len(result) == len(df)

    def test_insufficient_rows_raises(self, validator_strict):
        df = _make_ohlcv(rows=5)
        with pytest.raises(Exception):
            validator_strict.validate_ohlcv(df, "TEST", min_rows=50)

    def test_nan_values_repaired_in_lenient_mode(self, validator_lenient):
        df = _make_ohlcv()
        df.loc[df.index[10], "Close"] = np.nan
        df.loc[df.index[20], "Volume"] = np.nan
        result = validator_lenient.validate_ohlcv(df, "TEST")
        assert not result["Close"].isna().any()
        assert not result["Volume"].isna().any()

    def test_nan_values_raise_in_strict_mode(self, validator_strict):
        df = _make_ohlcv()
        df.loc[df.index[10], "Close"] = np.nan
        with pytest.raises(Exception):
            validator_strict.validate_ohlcv(df, "TEST")

    def test_negative_prices_raise(self, validator_strict):
        df = _make_ohlcv()
        df.loc[df.index[5], "Close"] = -10.0
        with pytest.raises(Exception):
            validator_strict.validate_ohlcv(df, "TEST")

    def test_empty_dataframe_raises(self, validator_strict):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        with pytest.raises(Exception):
            validator_strict.validate_ohlcv(df, "TEST")
