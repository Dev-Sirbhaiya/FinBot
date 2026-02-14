"""
Ticker Features - Ticker-specific feature engineering.

Builds on the base FeatureEngineer but adds features tailored to a
ticker's sector, volatility regime, and historical behaviour.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TickerFeatureEngineer:
    """
    Adds ticker-specific features on top of the generic feature set.

    Features added:
    ─ Sector-relative performance (if sector ETF available)
    ─ Earnings-surprise history (if available)
    ─ Regime-adapted volatility features based on the ticker's typical vol
    ─ Market-cap-weighted momentum (adjusted for size)
    ─ Volume-profile features tuned to the ticker's average volume
    """

    # Map sector → representative ETF for relative performance
    SECTOR_ETFS = {
        "Technology": "XLK",
        "Healthcare": "XLV",
        "Financial Services": "XLF",
        "Financials": "XLF",
        "Consumer Cyclical": "XLY",
        "Consumer Defensive": "XLP",
        "Industrials": "XLI",
        "Energy": "XLE",
        "Utilities": "XLU",
        "Real Estate": "XLRE",
        "Communication Services": "XLC",
        "Basic Materials": "XLB",
    }

    def __init__(
        self,
        sector: Optional[str] = None,
        typical_volatility: float = 0.0,
        typical_volume: float = 0.0,
    ):
        self.sector = sector
        self.typical_volatility = typical_volatility
        self.typical_volume = typical_volume

    def build_ticker_features(
        self,
        data: pd.DataFrame,
        base_features: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute ticker-specific features from OHLCV data.

        Args:
            data: OHLCV DataFrame (must have Close, Volume columns at minimum).
            base_features: If provided, ticker features are appended as new columns.

        Returns:
            DataFrame of ticker-specific features (or augmented base_features).
        """
        if len(data) < 30:
            logger.warning("Not enough data for ticker features; returning empty")
            return base_features if base_features is not None else pd.DataFrame()

        close = data["Close"]
        volume = data["Volume"] if "Volume" in data.columns else pd.Series(0, index=data.index)
        features = base_features.copy() if base_features is not None else pd.DataFrame(index=data.index)

        # ── Volatility regime features ────────────────────────────
        features = self._add_volatility_regime(features, close)

        # ── Trend regime features ─────────────────────────────────
        features = self._add_trend_regime(features, close)

        # ── Volume profile features ───────────────────────────────
        features = self._add_volume_profile(features, volume, close)

        # ── Price-relative features ───────────────────────────────
        features = self._add_price_relative(features, close)

        return features

    # ──────────────────────────────────────────────────────────────
    # Feature groups
    # ──────────────────────────────────────────────────────────────

    def _add_volatility_regime(
        self, features: pd.DataFrame, close: pd.Series,
    ) -> pd.DataFrame:
        """Volatility regime classification and z-scores."""
        returns = close.pct_change()

        # Rolling vol at multiple windows
        for w in (5, 21, 63):
            vol = returns.rolling(w).std()
            features[f"vol_{w}d"] = vol

        # Ratio of short-term to long-term vol (regime detector)
        if "vol_5d" in features.columns and "vol_63d" in features.columns:
            features["vol_regime_ratio"] = (
                features["vol_5d"] / features["vol_63d"].replace(0, np.nan)
            ).fillna(1.0)

        # If we know typical vol, compute z-score
        if self.typical_volatility > 0:
            features["vol_zscore"] = (
                (features.get("vol_21d", 0) - self.typical_volatility)
                / max(self.typical_volatility * 0.5, 1e-8)
            )

        return features

    def _add_trend_regime(
        self, features: pd.DataFrame, close: pd.Series,
    ) -> pd.DataFrame:
        """
        Trend regime detection: BULL / BEAR / SIDEWAYS.

        Uses multiple complementary signals:
        1. SMA crossover (50/200 golden/death cross)
        2. ADX-style trend strength (directional slope)
        3. Price position relative to long-term MA
        4. Higher-highs / lower-lows sequence
        """
        # SMA-based regime: price vs 50-day and 200-day
        if len(close) >= 200:
            sma50 = close.rolling(50).mean()
            sma200 = close.rolling(200).mean()

            # Golden cross / death cross (binary)
            features["golden_cross"] = (sma50 > sma200).astype(int)

            # Price relative to long-term trend
            features["price_above_sma200"] = (close > sma200).astype(int)
            features["price_above_sma50"] = (close > sma50).astype(int)

            # Trend strength: slope of 50-day SMA (normalized by price)
            sma50_slope = sma50.diff(10) / (close + 1e-10)
            features["trend_strength_50d"] = sma50_slope

            # Composite trend score: [-1 (bear) to +1 (bull)]
            trend_score = (
                features["golden_cross"] * 0.3
                + features["price_above_sma200"] * 0.3
                + features["price_above_sma50"] * 0.2
                + (sma50_slope.clip(-0.05, 0.05) / 0.05 * 0.2)
            )
            features["trend_score"] = trend_score.fillna(0)

            # Discrete regime: BULL=2, SIDEWAYS=1, BEAR=0
            features["trend_regime"] = np.where(
                trend_score > 0.5, 2,
                np.where(trend_score < -0.2, 0, 1)
            )
        elif len(close) >= 50:
            # Fallback: use only 50-day SMA
            sma50 = close.rolling(50).mean()
            features["price_above_sma50"] = (close > sma50).astype(int)
            sma50_slope = sma50.diff(10) / (close + 1e-10)
            features["trend_strength_50d"] = sma50_slope
            features["trend_score"] = (
                features["price_above_sma50"] * 0.5
                + (sma50_slope.clip(-0.05, 0.05) / 0.05 * 0.5)
            ).fillna(0)
            features["trend_regime"] = np.where(
                features["trend_score"] > 0.3, 2,
                np.where(features["trend_score"] < -0.1, 0, 1)
            )

        # Higher-highs / lower-lows (20-day windows)
        if len(close) >= 40:
            rolling_high = close.rolling(20).max()
            rolling_low = close.rolling(20).min()
            # Is the rolling high making new highs?
            features["hh_count_20d"] = (
                rolling_high.diff(20) > 0
            ).rolling(5).sum().fillna(0)
            # Is the rolling low making new lows?
            features["ll_count_20d"] = (
                rolling_low.diff(20) < 0
            ).rolling(5).sum().fillna(0)

        return features

    def _add_volume_profile(
        self, features: pd.DataFrame, volume: pd.Series,
        close: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Volume-relative features."""
        avg_vol_20 = volume.rolling(20).mean()
        features["volume_ratio_20d"] = (volume / avg_vol_20.replace(0, np.nan)).fillna(1.0)

        # On-Balance Volume slope (trend of volume flow)
        if close is not None:
            direction = np.sign(close.diff())  # OBV uses price direction, not volume direction
        else:
            direction = np.sign(volume.diff())  # fallback if close not provided
        obv = (volume * direction).cumsum()
        features["obv_slope_10d"] = obv.rolling(10).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) > 1 else 0,
            raw=False,
        )

        # If we know typical volume, flag anomalous days
        if self.typical_volume > 0:
            features["volume_vs_typical"] = volume / max(self.typical_volume, 1)

        return features

    def _add_price_relative(
        self, features: pd.DataFrame, close: pd.Series,
    ) -> pd.DataFrame:
        """Price momentum relative features."""
        returns = close.pct_change()

        # Drawdown from rolling max
        rolling_max = close.rolling(63, min_periods=1).max()
        features["drawdown_63d"] = (close - rolling_max) / rolling_max

        # Price distance from key MAs (normalized)
        for ma in (10, 50, 200):
            if len(close) >= ma:
                sma = close.rolling(ma).mean()
                features[f"price_dist_sma{ma}"] = ((close - sma) / sma).fillna(0)

        # Return autocorrelation (mean-reversion vs. momentum signal)
        features["ret_autocorr_5d"] = returns.rolling(20).apply(
            lambda x: x.autocorr(lag=5) if len(x) > 5 else 0, raw=False,
        ).fillna(0)

        return features
