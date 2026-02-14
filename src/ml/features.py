"""
Feature engineering for ML models.
Generates 100+ features from price, technical, fundamental, and sentiment data.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Generates features for ML prediction models."""

    def __init__(self, lookback_window: int = 60, prediction_horizon: int = 5):
        self.lookback_window = lookback_window
        self.prediction_horizon = prediction_horizon

    def build_features(
        self,
        price_data: pd.DataFrame,
        sentiment_data: Optional[dict] = None,
        fundamental_data: Optional[dict] = None,
        inference: bool = False,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Build feature matrix and target variable from raw data.
        Returns (features_df, target_series) aligned and cleaned.

        Point-in-time discipline:
        - All features use only information available at each row's timestamp.
        - Rolling / lagged features are inherently causal (only use past data).
        - Sentiment/fundamental snapshots are applied ONLY to the most recent
          row to prevent look-ahead bias during training.
        - During training (inference=False): the target (forward return) rows
          at the tail are dropped because the actual future price is unknown.
        - During inference (inference=True): all rows are kept so that the
          model sees the most recent data.  The target series is returned
          empty — callers should not use it.
        """
        df = price_data.copy()
        min_rows = self.lookback_window + 10 if inference else self.lookback_window + self.prediction_horizon + 10
        if df.empty or len(df) < min_rows:
            raise ValueError(f"Need at least {min_rows} bars, got {len(df)}")

        features = pd.DataFrame(index=df.index)

        # Price features
        features = self._add_price_features(features, df)

        # Technical indicators
        features = self._add_technical_features(features, df)

        # Volatility features
        features = self._add_volatility_features(features, df)

        # Volume features
        features = self._add_volume_features(features, df)

        # Calendar features
        features = self._add_calendar_features(features, df)

        # Replace infinities and fill NaN in features first (long rolling
        # windows like 252-day produce NaN for early rows — filling with 0
        # keeps those rows available for training instead of dropping them).
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().fillna(0)

        # Sentiment features (if available) — added AFTER cleaning so
        # the values aren't overwritten by ffill/fillna.
        if sentiment_data:
            features = self._add_sentiment_features(features, sentiment_data)

        if inference:
            # Inference: keep ALL rows including the most recent ones.
            # Sentiment was placed on the true last row (not truncated).
            # Return an empty target; callers should not use it.
            target = pd.Series(dtype=float, index=features.index)
            logger.info(f"Built {len(features.columns)} features, {len(features)} samples (inference mode)")
            return features, target

        # Training: compute target and drop rows where it's NaN (tail)
        target = df["Close"].shift(-self.prediction_horizon) / df["Close"] - 1

        valid_idx = features.index.intersection(target.dropna().index)
        features = features.loc[valid_idx]
        target = target.loc[valid_idx]

        if len(features) < 10:
            raise ValueError(
                f"Only {len(features)} valid samples after feature engineering, "
                f"need at least 10"
            )

        logger.info(f"Built {len(features.columns)} features, {len(features)} samples")
        return features, target

    def _add_price_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        close = df["Close"]
        high = df["High"]
        low = df["Low"]

        # Returns at multiple horizons
        for period in [1, 2, 3, 5, 10, 20, 60]:
            features[f"return_{period}d"] = close.pct_change(period)

        # Log returns
        features["log_return_1d"] = np.log(close / close.shift(1))

        # Price ratios
        features["high_low_ratio"] = high / low
        features["close_open_ratio"] = close / df["Open"]

        # Distance from high/low
        features["dist_from_20d_high"] = close / close.rolling(20).max() - 1
        features["dist_from_20d_low"] = close / close.rolling(20).min() - 1
        features["dist_from_52w_high"] = close / close.rolling(252).max() - 1
        features["dist_from_52w_low"] = close / close.rolling(252).min() - 1

        # Price vs moving averages
        for ma in [5, 10, 20, 50, 100, 200]:
            sma = close.rolling(ma).mean()
            features[f"price_sma{ma}_ratio"] = close / sma - 1

        # Moving average slopes
        sma20 = close.rolling(20).mean()
        sma50 = close.rolling(50).mean()
        features["sma20_slope"] = sma20.pct_change(5)
        features["sma50_slope"] = sma50.pct_change(5)

        # MA crossover signals
        features["sma20_50_cross"] = (sma20 > sma50).astype(int)

        # Gaps
        features["gap_pct"] = df["Open"] / close.shift(1) - 1

        return features

    def _add_technical_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        # RSI at multiple windows
        for window in [7, 14, 21]:
            rsi = ta.momentum.RSIIndicator(close, window=window).rsi()
            features[f"rsi_{window}"] = rsi

        # MACD
        macd_ind = ta.trend.MACD(close)
        features["macd"] = macd_ind.macd()
        features["macd_signal"] = macd_ind.macd_signal()
        features["macd_hist"] = macd_ind.macd_diff()

        # Stochastic
        stoch = ta.momentum.StochasticOscillator(high, low, close)
        features["stoch_k"] = stoch.stoch()
        features["stoch_d"] = stoch.stoch_signal()

        # ADX
        adx_ind = ta.trend.ADXIndicator(high, low, close)
        features["adx"] = adx_ind.adx()
        features["adx_pos"] = adx_ind.adx_pos()
        features["adx_neg"] = adx_ind.adx_neg()

        # Bollinger Bands
        bb = ta.volatility.BollingerBands(close)
        features["bb_pct"] = bb.bollinger_pband()
        features["bb_width"] = bb.bollinger_wband()

        # CCI
        features["cci"] = ta.trend.CCIIndicator(high, low, close).cci()

        # Williams %R
        features["williams_r"] = ta.momentum.WilliamsRIndicator(high, low, close).williams_r()

        # MFI
        features["mfi"] = ta.volume.MFIIndicator(high, low, close, volume).money_flow_index()

        # ROC
        features["roc_12"] = ta.momentum.ROCIndicator(close, window=12).roc()

        # ATR
        features["atr_14"] = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
        features["atr_pct"] = features["atr_14"] / close

        # OBV
        obv = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        features["obv_slope"] = obv.pct_change(5)

        # Ichimoku
        try:
            ich = ta.trend.IchimokuIndicator(high, low)
            features["ichimoku_a"] = ich.ichimoku_a()
            features["ichimoku_b"] = ich.ichimoku_b()
        except Exception as e:
            logger.warning(f"Ichimoku indicator failed: {e}, using zeros")
            features["ichimoku_a"] = 0.0
            features["ichimoku_b"] = 0.0

        return features

    def _add_volatility_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        returns = df["Close"].pct_change()

        for window in [5, 10, 20, 60]:
            features[f"volatility_{window}d"] = returns.rolling(window).std()
            features[f"volatility_{window}d_ann"] = features[f"volatility_{window}d"] * np.sqrt(252)

        # Volatility of volatility
        features["vol_of_vol"] = features["volatility_20d"].rolling(20).std()

        # Skewness and kurtosis
        features["skewness_20d"] = returns.rolling(20).skew()
        features["kurtosis_20d"] = returns.rolling(20).kurt()

        # Parkinson volatility (using high-low)
        hl_ratio = np.log(df["High"] / df["Low"])
        features["parkinson_vol"] = hl_ratio.rolling(20).apply(
            lambda x: np.sqrt(x.pow(2).sum() / (4 * len(x) * np.log(2)))
        )

        return features

    def _add_volume_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        volume = df["Volume"]

        for window in [5, 10, 20]:
            features[f"volume_sma{window}_ratio"] = volume / volume.rolling(window).mean()

        features["volume_change"] = volume.pct_change()
        features["volume_std_20d"] = volume.rolling(20).std() / volume.rolling(20).mean()

        # Volume-price trend — use differenced VPT (stationary) not raw cumsum
        vpt_raw = (df["Close"].pct_change() * volume).cumsum()
        features["vpt"] = vpt_raw.diff()  # first difference to make stationary
        features["vpt_slope"] = vpt_raw.pct_change(5)

        return features

    def _add_calendar_features(self, features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        idx = df.index
        if hasattr(idx, "dayofweek"):
            features["day_of_week"] = idx.dayofweek
            features["month"] = idx.month
            features["is_month_start"] = idx.is_month_start.astype(int)
            features["is_month_end"] = idx.is_month_end.astype(int)
            features["is_quarter_end"] = idx.is_quarter_end.astype(int)
        return features

    def _add_sentiment_features(self, features: pd.DataFrame, sentiment: dict) -> pd.DataFrame:
        # Point-in-time: sentiment is a snapshot taken NOW, so it can only
        # be attributed to the most recent row.  For historical rows,
        # we leave as 0 to avoid leaking present-time information into past
        # training data.  This method is now called AFTER ffill/fillna so
        # the assigned values are not overwritten.
        features["sentiment_score"] = 0.0
        features["sentiment_bullish"] = 0.0
        features["sentiment_bearish"] = 0.0

        if len(features) > 0:
            features.iloc[-1, features.columns.get_loc("sentiment_score")] = (
                sentiment.get("sentiment_score", 0.0)
            )
            features.iloc[-1, features.columns.get_loc("sentiment_bullish")] = (
                sentiment.get("bullish_ratio", 0.5)
            )
            features.iloc[-1, features.columns.get_loc("sentiment_bearish")] = (
                sentiment.get("bearish_ratio", 0.5)
            )

        return features

    def create_sequences(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create sliding window sequences for LSTM/Transformer models."""
        X, y = [], []
        feat_values = features.values
        tgt_values = target.values

        for i in range(self.lookback_window, len(feat_values)):
            X.append(feat_values[i - self.lookback_window:i])
            y.append(tgt_values[i])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
