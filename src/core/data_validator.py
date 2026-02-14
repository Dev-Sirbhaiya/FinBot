"""
Data Validator - Validates external data from APIs like yfinance.
Prevents NaN/inf values and other invalid data from propagating.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


class DataValidator:
    """
    Validates and sanitizes market data from external sources.
    """
    
    # Reasonable bounds for financial data
    PRICE_MIN = 0.0001  # Minimum valid price
    PRICE_MAX = 1_000_000  # Maximum valid price
    VOLUME_MIN = 0
    VOLUME_MAX = 100_000_000_000  # 100 billion max volume
    RETURN_MAX = 2.0  # 200% max daily return (allow for splits/errors)
    
    def __init__(self, strict: bool = False):
        """
        Args:
            strict: If True, raise errors on invalid data. 
                    If False, attempt to repair/filter invalid data.
        """
        self.strict = strict
    
    def validate_ohlcv(
        self,
        df: pd.DataFrame,
        ticker: str,
        min_rows: int = 10,
    ) -> pd.DataFrame:
        """
        Validate OHLCV DataFrame from market data sources.
        
        Args:
            df: DataFrame with Open, High, Low, Close, Volume columns
            ticker: Ticker symbol for logging
            min_rows: Minimum required rows
        
        Returns:
            Validated and cleaned DataFrame
        
        Raises:
            DataValidationError: If validation fails and strict=True
        """
        issues = []
        
        # Check required columns
        required = ["Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")
        
        # Check minimum rows
        if len(df) < min_rows:
            raise DataValidationError(
                f"Insufficient data for {ticker}: got {len(df)} rows, need {min_rows}"
            )
        
        # Create a copy to avoid modifying original
        df = df.copy()
        
        # Check for NaN values
        nan_counts = df[required].isna().sum()
        for col, count in nan_counts.items():
            if count > 0:
                issues.append(f"{col} has {count} NaN values ({count/len(df)*100:.1f}%)")
        
        # Check for inf values
        for col in ["Open", "High", "Low", "Close"]:
            inf_count = np.isinf(df[col]).sum()
            if inf_count > 0:
                issues.append(f"{col} has {inf_count} infinite values")
        
        # Validate price ranges
        for col in ["Open", "High", "Low", "Close"]:
            below_min = (df[col] < self.PRICE_MIN).sum()
            above_max = (df[col] > self.PRICE_MAX).sum()
            if below_min > 0:
                issues.append(f"{col} has {below_min} values below minimum")
            if above_max > 0:
                issues.append(f"{col} has {above_max} values above maximum")
        
        # Validate OHLC relationships
        invalid_hl = (df["High"] < df["Low"]).sum()
        if invalid_hl > 0:
            issues.append(f"{invalid_hl} rows have High < Low")
        
        invalid_oh = (df["Open"] > df["High"]).sum()
        if invalid_oh > 0:
            issues.append(f"{invalid_oh} rows have Open > High")
        
        invalid_ol = (df["Open"] < df["Low"]).sum()
        if invalid_ol > 0:
            issues.append(f"{invalid_ol} rows have Open < Low")
        
        invalid_ch = (df["Close"] > df["High"]).sum()
        if invalid_ch > 0:
            issues.append(f"{invalid_ch} rows have Close > High")
        
        invalid_cl = (df["Close"] < df["Low"]).sum()
        if invalid_cl > 0:
            issues.append(f"{invalid_cl} rows have Close < Low")
        
        # Validate volume
        neg_volume = (df["Volume"] < self.VOLUME_MIN).sum()
        if neg_volume > 0:
            issues.append(f"{neg_volume} rows have negative volume")
        
        # Check for extreme returns (potential data errors)
        if len(df) > 1:
            returns = df["Close"].pct_change().abs()
            extreme_returns = (returns > self.RETURN_MAX).sum()
            if extreme_returns > 0:
                issues.append(f"{extreme_returns} rows have extreme returns (>{self.RETURN_MAX*100}%)")
        
        # Log issues
        if issues:
            logger.warning(f"Data validation issues for {ticker}: {'; '.join(issues)}")
            
            if self.strict:
                raise DataValidationError(
                    f"Validation failed for {ticker}: {'; '.join(issues)}"
                )
            else:
                # Attempt to repair data
                df = self._repair_ohlcv(df, ticker)
        
        return df
    
    def _repair_ohlcv(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Attempt to repair invalid OHLCV data."""
        original_len = len(df)
        
        # Replace inf with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill only (no bfill to avoid phantom stability at series start)
        df = df.ffill()
        
        # Fix OHLC relationships
        # Ensure High >= max(Open, Close) and Low <= min(Open, Close)
        df["High"] = df[["High", "Open", "Close"]].max(axis=1)
        df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
        
        # Ensure High >= Low
        mask = df["High"] < df["Low"]
        if mask.any():
            df.loc[mask, ["High", "Low"]] = df.loc[mask, ["Low", "High"]].values
        
        # Clip prices to valid range
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = df[col].clip(self.PRICE_MIN, self.PRICE_MAX)
        
        # Clip volume
        df["Volume"] = df["Volume"].clip(self.VOLUME_MIN, self.VOLUME_MAX)
        
        # Drop any remaining NaN rows
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        
        if len(df) < original_len:
            logger.info(f"Repaired {ticker} data: dropped {original_len - len(df)} invalid rows")
        
        return df
    
    def validate_numeric(
        self,
        value: Any,
        name: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        default: Optional[float] = None,
    ) -> float:
        """
        Validate a single numeric value.
        
        Args:
            value: Value to validate
            name: Name for logging
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            default: Default value if invalid
        
        Returns:
            Validated numeric value
        """
        # Handle None/NaN
        if value is None or (isinstance(value, float) and np.isnan(value)):
            if default is not None:
                logger.debug(f"{name} is None/NaN, using default {default}")
                return default
            raise DataValidationError(f"{name} is None/NaN and no default provided")
        
        # Convert to float
        try:
            value = float(value)
        except (TypeError, ValueError) as e:
            if default is not None:
                logger.warning(f"{name} is not numeric ({value}), using default {default}")
                return default
            raise DataValidationError(f"{name} is not numeric: {value}")
        
        # Check for inf
        if np.isinf(value):
            if default is not None:
                logger.warning(f"{name} is infinite, using default {default}")
                return default
            raise DataValidationError(f"{name} is infinite")
        
        # Check bounds
        if min_val is not None and value < min_val:
            if self.strict:
                raise DataValidationError(f"{name} ({value}) is below minimum ({min_val})")
            logger.warning(f"{name} ({value}) is below minimum ({min_val}), clipping")
            value = min_val
        
        if max_val is not None and value > max_val:
            if self.strict:
                raise DataValidationError(f"{name} ({value}) is above maximum ({max_val})")
            logger.warning(f"{name} ({value}) is above maximum ({max_val}), clipping")
            value = max_val
        
        return value
    
    def validate_date_range(
        self,
        df: pd.DataFrame,
        expected_start: Optional[datetime] = None,
        expected_end: Optional[datetime] = None,
        max_gap_days: int = 5,
    ) -> bool:
        """
        Validate that a DataFrame has expected date coverage.
        
        Args:
            df: DataFrame with DatetimeIndex
            expected_start: Expected start date
            expected_end: Expected end date (default: now)
            max_gap_days: Maximum allowed gap between dates
        
        Returns:
            True if valid, raises if strict mode
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise DataValidationError("DataFrame must have DatetimeIndex")
        
        issues = []
        
        if expected_end is None:
            expected_end = datetime.now(timezone.utc)
        
        # Check date range
        actual_start = df.index.min()
        actual_end = df.index.max()
        
        if expected_start and actual_start.tz_localize(None) > expected_start.replace(tzinfo=None):
            issues.append(f"Data starts at {actual_start}, expected {expected_start}")
        
        # Check for large gaps
        if len(df) > 1:
            gaps = df.index.to_series().diff()
            max_gap = gaps.max()
            if max_gap and max_gap.days > max_gap_days:
                issues.append(f"Gap of {max_gap.days} days exceeds max of {max_gap_days}")
        
        if issues:
            logger.warning(f"Date range validation issues: {'; '.join(issues)}")
            if self.strict:
                raise DataValidationError(f"Date range validation failed: {'; '.join(issues)}")
            return False
        
        return True


# Convenience function
def validate_market_data(
    df: pd.DataFrame,
    ticker: str,
    strict: bool = False,
    min_rows: int = 10,
) -> pd.DataFrame:
    """Validate and clean market data DataFrame."""
    validator = DataValidator(strict=strict)
    return validator.validate_ohlcv(df, ticker, min_rows=min_rows)
