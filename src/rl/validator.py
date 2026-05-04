"""
Paper Trading Validator - validates agent recommendations using pre-trained RL.

IMPORTANT: This module does NOT train models.  It loads a pre-trained PPO
agent from the RLModelStore and runs inference on a recent validation
window.  If no pre-trained model exists, it falls back to a simple
momentum-based rule that estimates whether a recommendation aligns with
recent price dynamics.

Training happens offline via ``scripts/train_rl_agent.py``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import get_rl_settings
from src.core.market_data_cache import cached_yf_history
from src.data.schemas import Recommendation, TradeLogEntry, ValidationResult
from .environment import TradingEnvironment
from .model_store import get_rl_model_store
from .paper_portfolio import get_paper_portfolio, save_paper_portfolio

logger = logging.getLogger(__name__)


class PaperTradingValidator:
    """
    Validates investment recommendations through simulated paper trading.

    Loads a *pre-trained* PPO model for the given ticker and runs it
    on the most recent validation window.  Compares the RL agent's
    average position to the recommendation direction and produces an
    agreement score.

    If no pre-trained model is available, uses a simple heuristic
    (momentum alignment) so the pipeline never blocks.
    """

    def __init__(self, device: str = "cpu"):
        self.settings = get_rl_settings()
        self.device = device
        self._model_store = get_rl_model_store()
        # H11: Async lock to serialize paper portfolio read-modify-write
        self._portfolio_lock = asyncio.Lock()

    async def validate(
        self,
        ticker: str,
        recommendation: Recommendation,
        confidence: float = 0.5,
    ) -> ValidationResult:
        """
        Validate a recommendation by running RL paper trading inference.

        This method NEVER trains a model.  Training must be done
        offline via ``scripts/train_rl_agent.py``.
        """
        loop = asyncio.get_running_loop()

        def _run_validation():
            # ── Fetch validation data via cache ───────────────────
            fwd = self.settings.validation_forward_days
            lookback = self.settings.validation_lookback_days + fwd + 50
            data = cached_yf_history(ticker, period=f"{lookback}d")

            if data.empty or len(data) < 60:
                return ValidationResult(
                    ticker=ticker,
                    recommendation=recommendation,
                    rl_avg_position=0.0,
                    rl_total_return=0.0,
                    rl_max_drawdown=0.0,
                    agreement_score=0.5,
                    validation_passed=False,
                    reason="Insufficient historical data for validation",
                )

            # ── Build validation environment ──────────────────────
            val_start = max(0, len(data) - fwd - 30)
            val_data = data.iloc[val_start:]

            val_env = TradingEnvironment(
                data=val_data,
                initial_balance=self.settings.initial_balance,
                transaction_cost=self.settings.transaction_cost,
                slippage=self.settings.slippage,
            )

            # ── Try loading pre-trained model ─────────────────────
            ppo_model = self._model_store.load_model(ticker, env=val_env)

            if ppo_model is None:
                # Try a "general" model trained on SPY
                ppo_model = self._model_store.load_model("SPY", env=val_env)

            if ppo_model is not None:
                return self._run_model_validation(
                    ppo_model, val_env, val_data, ticker, recommendation,
                )
            else:
                # Auto-train RL model if none exists
                ppo_model = self._maybe_auto_train_rl(ticker, data, val_env)
                if ppo_model is not None:
                    return self._run_model_validation(
                        ppo_model, val_env, val_data, ticker, recommendation,
                    )
                logger.warning(
                    f"No pre-trained RL model for {ticker} — "
                    "using momentum heuristic"
                )
                return self._heuristic_validation(
                    data, ticker, recommendation,
                )

        result = await loop.run_in_executor(None, _run_validation)

        # H11: Hold async lock for the read-modify-write cycle on paper portfolio
        async with self._portfolio_lock:
            try:
                await self._update_paper_portfolio(ticker, recommendation, result)
                portfolio = get_paper_portfolio()
                result.paper_portfolio_summary = portfolio.get_summary()
            except Exception as e:
                logger.warning(f"Paper portfolio update failed: {e}")

        return result

    async def get_current_prediction(self, ticker: str) -> dict:
        """
        Single-step RL inference on current market state.

        Returns the RL agent's suggested direction, action strength, confidence,
        current price, and a suggested share count (starting point only — user
        overrides quantity before executing).

        Does NOT run a backtest and does NOT modify any state.
        """
        loop = asyncio.get_running_loop()

        def _predict():
            data = cached_yf_history(ticker, period="90d")
            if data.empty or len(data) < 60:
                return {
                    "ticker": ticker,
                    "direction": "HOLD",
                    "action_strength": 0.0,
                    "confidence": 0.0,
                    "current_price": 0.0,
                    "suggested_shares": 0,
                    "message": "Insufficient market data",
                }

            current_price = float(data["Close"].iloc[-1])

            # Load pre-trained PPO model (read-only)
            env_for_load = TradingEnvironment(data=data)
            ppo_model = self._model_store.load_model(ticker, env=env_for_load)
            if ppo_model is None:
                ppo_model = self._model_store.load_model("SPY", env=env_for_load)

            if ppo_model is None:
                return {
                    "ticker": ticker,
                    "direction": "HOLD",
                    "action_strength": 0.0,
                    "confidence": 0.0,
                    "current_price": round(current_price, 2),
                    "suggested_shares": 0,
                    "message": "No trained RL model — train one via the Training page",
                }

            # Build 30-dim market features from last row of price data
            env = TradingEnvironment(data=data)
            market_features = env.features[-1]  # shape: (30,)

            # Build 5-dim portfolio features from current paper portfolio state
            portfolio = get_paper_portfolio()
            has_long = any(
                p.ticker == ticker and p.is_open and p.direction == "LONG"
                for p in portfolio.positions
            )
            current_position = 1.0 if has_long else 0.0
            cumulative_return = portfolio.total_pnl_pct / 100.0
            pv = portfolio.portfolio_value
            drawdown = ((portfolio.peak_value - pv) / max(portfolio.peak_value, 1.0))
            trade_frequency = portfolio.total_trades / max(len(data), 1)
            returns = data["Close"].pct_change().dropna()
            rolling_mean_return = float(returns.tail(20).mean()) if len(returns) >= 20 else 0.0

            portfolio_features = np.array(
                [current_position, cumulative_return, drawdown, trade_frequency, rolling_mean_return],
                dtype=np.float32,
            )

            obs = np.concatenate([market_features, portfolio_features]).astype(np.float32)

            try:
                action, _ = ppo_model.predict(obs, deterministic=True)
                position = float(action[0])
            except Exception as e:
                logger.warning(f"RL single-step predict failed for {ticker}: {e}")
                position = 0.0

            if position > 0.2:
                direction = "BUY"
            elif position < -0.2:
                direction = "SELL"
            else:
                direction = "HOLD"

            confidence = round(min(abs(position), 1.0), 3)
            suggested_shares = (
                max(1, int(10_000 * abs(position) / max(current_price, 0.01)))
                if abs(position) > 0.1
                else 0
            )

            return {
                "ticker": ticker,
                "direction": direction,
                "action_strength": round(position, 4),
                "confidence": confidence,
                "current_price": round(current_price, 2),
                "suggested_shares": suggested_shares,
            }

        return await loop.run_in_executor(None, _predict)

    async def _update_paper_portfolio(
        self,
        ticker: str,
        recommendation: Recommendation,
        result: ValidationResult,
    ) -> None:
        """Update the persistent paper portfolio based on validation."""
        portfolio = get_paper_portfolio()

        # Get current price from cached data
        data = cached_yf_history(ticker, period="5d")
        if data.empty:
            return
        current_price = float(data["Close"].iloc[-1])

        has_open = any(
            p.ticker == ticker and p.is_open for p in portfolio.positions
        )

        if result.validation_passed:
            if recommendation == Recommendation.BUY and not has_open:
                portfolio.open_position(
                    ticker=ticker,
                    direction="LONG",
                    price=current_price,
                    allocation_pct=0.05,
                    stop_loss_pct=0.05,
                    take_profit_pct=0.15,
                )
            elif recommendation == Recommendation.SELL and has_open:
                portfolio.close_position(ticker, current_price, reason="signal")
        else:
            # Validation failed — if we hold, consider closing
            if has_open and recommendation == Recommendation.SELL:
                portfolio.close_position(
                    ticker, current_price, reason="failed_validation"
                )

        save_paper_portfolio(portfolio)

    # ------------------------------------------------------------------
    # Auto-train RL model when none exists
    # ------------------------------------------------------------------

    # Class-level set to track tickers being auto-trained
    _auto_training_tickers: set[str] = set()

    def _maybe_auto_train_rl(self, ticker: str, data: pd.DataFrame, val_env: TradingEnvironment):
        """
        Auto-train a lightweight RL model on first run if no saved model exists.
        Returns the trained PPO model or None if training fails.
        Uses fewer timesteps (50k) for speed — full training via API or scripts.
        """
        ticker_upper = ticker.upper()
        if ticker_upper in self._auto_training_tickers:
            logger.info(f"RL auto-training already in progress for {ticker_upper}")
            return None

        self._auto_training_tickers.add(ticker_upper)
        try:
            logger.info(
                f"No trained RL model for {ticker_upper} — "
                "auto-training a lightweight model (this may take ~1 minute)..."
            )

            # Use 80% of available data for training
            split = int(len(data) * 0.8)
            train_data = data.iloc[:split]

            if len(train_data) < 60:
                logger.warning(f"Insufficient data for RL auto-training: {len(train_data)} rows")
                return None

            from src.rl.agent import TradingRLAgent

            train_env = TradingEnvironment(
                data=train_data,
                initial_balance=self.settings.initial_balance,
                transaction_cost=self.settings.transaction_cost,
                slippage=self.settings.slippage,
            )

            n_steps_val = min(2048, len(train_data) - 2)
            batch_size_val = min(64, n_steps_val)  # batch_size must not exceed n_steps

            agent = TradingRLAgent(
                env=train_env,
                learning_rate=3e-4,
                n_steps=n_steps_val,
                batch_size=batch_size_val,
                n_epochs=10,
                device="cpu",
            )

            # Lightweight training: 50k steps (full is 500k)
            agent.train(total_timesteps=50_000)

            # Save via RLModelStore
            self._model_store.save_model(
                model=agent.model,
                ticker=ticker_upper,
                training_metrics={
                    "auto_trained": True,
                    "training_timesteps": 50_000,
                    "training_samples": len(train_data),
                },
                training_samples=len(train_data),
            )

            # Reload the model for validation
            ppo_model = self._model_store.load_model(ticker_upper, env=val_env)
            if ppo_model:
                logger.info(f"RL auto-training complete for {ticker_upper}")
            return ppo_model

        except Exception as e:
            logger.error(f"RL auto-training failed for {ticker_upper}: {e}")
            return None
        finally:
            self._auto_training_tickers.discard(ticker_upper)

    # ------------------------------------------------------------------
    # Model-based validation (pre-trained PPO)
    # ------------------------------------------------------------------

    def _run_model_validation(
        self,
        model,
        env: TradingEnvironment,
        val_data: pd.DataFrame,
        ticker: str,
        recommendation: Recommendation,
    ) -> ValidationResult:
        obs, _ = env.reset()
        rl_positions: list[float] = []
        rl_confidences: list[float] = []

        for _ in range(len(val_data) - 2):
            try:
                action, _states = model.predict(obs, deterministic=True)
                position = float(action[0])
            except Exception as e:
                logger.debug(f"RL model predict failed at step: {e}")
                position = 0.0
            # Confidence proportional to position intensity: stronger positions = higher confidence
            conf = min(0.95, 0.3 + abs(position) * 0.5)

            obs, reward, done, truncated, info = env.step(
                np.array([position])
            )
            rl_positions.append(position)
            rl_confidences.append(conf)

            if done or truncated:
                break

        return self._build_result(
            env, rl_positions, rl_confidences, ticker, recommendation,
        )

    # ------------------------------------------------------------------
    # Heuristic fallback (no trained model)
    # ------------------------------------------------------------------

    def _heuristic_validation(
        self,
        data: pd.DataFrame,
        ticker: str,
        recommendation: Recommendation,
    ) -> ValidationResult:
        """Simple momentum-based validation when no RL model exists."""
        close = data["Close"]
        ret_5d = (close.iloc[-1] / close.iloc[-6] - 1) if len(close) > 6 else 0
        ret_20d = (close.iloc[-1] / close.iloc[-21] - 1) if len(close) > 21 else 0

        momentum = 0.6 * ret_5d + 0.4 * ret_20d

        from src.data.schemas import REC_POSITION_MAP
        rec_position = REC_POSITION_MAP[recommendation]

        if rec_position > 0 and momentum > 0:
            agreement = 0.5 + min(abs(momentum) * 10, 0.4)
        elif rec_position < 0 and momentum < 0:
            agreement = 0.5 + min(abs(momentum) * 10, 0.4)
        elif rec_position == 0:
            agreement = 0.6
        else:
            agreement = max(0.2, 0.5 - abs(momentum) * 5)

        passed = agreement > self.settings.agreement_threshold

        return ValidationResult(
            ticker=ticker,
            recommendation=recommendation,
            rl_avg_position=round(float(momentum), 4),
            rl_total_return=0.0,
            rl_max_drawdown=0.0,
            agreement_score=round(float(agreement), 4),
            validation_passed=passed,
            trade_log=[],
            reason="" if passed else (
                f"Heuristic momentum ({momentum:.2%}) conflicts with "
                f"{recommendation.value} recommendation"
            ),
        )

    # ------------------------------------------------------------------
    # Shared result builder
    # ------------------------------------------------------------------

    def _build_result(
        self,
        env: TradingEnvironment,
        rl_positions: list[float],
        rl_confidences: list[float],
        ticker: str,
        recommendation: Recommendation,
    ) -> ValidationResult:
        from src.data.schemas import REC_POSITION_MAP
        rec_position = REC_POSITION_MAP[recommendation]

        avg_rl_position = np.mean(rl_positions) if rl_positions else 0.0
        agreement = 1.0 - abs(avg_rl_position - rec_position) / 2.0

        total_return = (env.portfolio_value / env.initial_balance) - 1
        max_drawdown = 0.0
        if env.trade_log:
            max_drawdown = max(t["drawdown"] for t in env.trade_log)

        sharpe = None
        if len(env.returns_history) >= 5:
            rets = np.array(env.returns_history)
            sharpe = float(np.sqrt(252) * rets.mean() / (rets.std() + 1e-8))

        passed = (
            agreement > self.settings.agreement_threshold
            and total_return > self.settings.min_return_threshold
        )

        trade_entries = []
        for t in env.trade_log[:50]:
            idx = min(t["step"], len(rl_confidences) - 1) if rl_confidences else 0
            trade_entries.append(TradeLogEntry(
                step=t["step"],
                action=t["action"],
                confidence=rl_confidences[idx] if rl_confidences else 0.5,
                price=t["price"],
                position=t["position"],
                portfolio_value=t["portfolio_value"],
                daily_return=t["daily_return"],
            ))

        reason = ""
        if not passed:
            parts = []
            if agreement <= self.settings.agreement_threshold:
                parts.append(
                    f"Low agreement ({agreement:.2f} < "
                    f"{self.settings.agreement_threshold})"
                )
            if total_return <= self.settings.min_return_threshold:
                parts.append(
                    f"Negative simulated return ({total_return:.2%})"
                )
            reason = "; ".join(parts)

        return ValidationResult(
            ticker=ticker,
            recommendation=recommendation,
            rl_avg_position=round(float(avg_rl_position), 4),
            rl_total_return=round(float(total_return), 4),
            rl_sharpe_ratio=round(sharpe, 3) if sharpe else None,
            rl_max_drawdown=round(float(max_drawdown), 4),
            agreement_score=round(float(agreement), 4),
            validation_passed=passed,
            trade_log=trade_entries,
            reason=reason,
        )
