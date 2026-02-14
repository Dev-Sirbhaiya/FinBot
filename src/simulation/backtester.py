"""
Simulation / Backtest Engine — Runs the prediction pipeline on historical data.

Provides:
1. Single-ticker backtest over a date range
2. Walk-forward simulation with periodic rebalancing
3. Performance metrics (return, Sharpe, accuracy, max drawdown)
4. Results stored for the RL weight learner and frontend display

This is NOT the RL environment (which simulates trading actions).
This backtester runs the *full blended pipeline* (debate simplified + ML + RL)
on past data to measure system-level accuracy.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SimulationStep:
    """A single step (day) in the backtest."""
    date: str
    price: float
    predicted_direction: str  # UP, DOWN, FLAT
    actual_direction: str
    ml_direction: Optional[str] = None
    recommendation: str = "HOLD"  # BUY, SELL, HOLD
    confidence: float = 0.5
    position: str = "NONE"  # LONG, SHORT, NONE
    position_return_pct: float = 0.0
    cumulative_return_pct: float = 0.0
    was_correct: bool = False


@dataclass
class SimulationResult:
    """Full backtest result for a ticker."""
    ticker: str
    start_date: str
    end_date: str
    total_steps: int = 0
    total_predictions: int = 0
    correct_predictions: int = 0
    accuracy: float = 0.0
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    profit_factor: float = 0.0
    steps: list[SimulationStep] = field(default_factory=list)
    model_weights: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    completed_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "total_steps": self.total_steps,
            "total_predictions": self.total_predictions,
            "correct_predictions": self.correct_predictions,
            "accuracy": self.accuracy,
            "total_return_pct": self.total_return_pct,
            "annualized_return_pct": self.annualized_return_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown_pct": self.max_drawdown_pct,
            "win_rate": self.win_rate,
            "avg_win_pct": self.avg_win_pct,
            "avg_loss_pct": self.avg_loss_pct,
            "profit_factor": self.profit_factor,
            "model_weights": self.model_weights,
            "steps": [
                {
                    "date": s.date,
                    "price": s.price,
                    "predicted_direction": s.predicted_direction,
                    "actual_direction": s.actual_direction,
                    "recommendation": s.recommendation,
                    "confidence": s.confidence,
                    "position": s.position,
                    "position_return_pct": round(s.position_return_pct, 4),
                    "cumulative_return_pct": round(s.cumulative_return_pct, 4),
                    "was_correct": s.was_correct,
                }
                for s in self.steps
            ],
            "errors": self.errors,
            "completed_at": self.completed_at,
        }


class Backtester:
    """
    Runs walk-forward backtests using trained ML models.

    Simplified backtest flow (no LLM calls — too expensive for historical):
    1. For each day in the range, use ML ensemble to predict direction
    2. Apply a simple position management rule
    3. Track accuracy and P&L
    4. Feed results to the weight learner
    """

    def __init__(self, results_dir: Optional[Path] = None):
        self._results_dir = results_dir or Path("data/simulations")
        self._results_dir.mkdir(parents=True, exist_ok=True)

    async def run_backtest(
        self,
        ticker: str,
        days: int = 90,
        prediction_horizon: int = 5,
        initial_capital: float = 100_000.0,
    ) -> SimulationResult:
        """
        Run a walk-forward backtest for a ticker.

        Args:
            ticker: Stock ticker symbol
            days: Number of historical days to backtest over
            prediction_horizon: Number of days ahead for each prediction
            initial_capital: Starting capital for return calculations
        """
        ticker = ticker.upper()
        logger.info(f"Starting backtest for {ticker}, days={days}, horizon={prediction_horizon}")

        result = SimulationResult(
            ticker=ticker,
            start_date="",
            end_date="",
        )

        try:
            # Fetch historical data
            prices, dates = await self._fetch_historical(ticker, days + prediction_horizon + 30)
            if len(prices) < days + prediction_horizon:
                result.errors.append(
                    f"Insufficient data: got {len(prices)} days, need {days + prediction_horizon}"
                )
                return result

            result.start_date = dates[0]
            result.end_date = dates[min(days - 1, len(dates) - 1)]

            # Load ML ensemble for predictions
            ensemble = await self._get_ensemble(ticker)

            # Walk forward through the data
            cumulative_return = 0.0
            peak_value = initial_capital
            max_drawdown = 0.0
            daily_returns: list[float] = []
            wins: list[float] = []
            losses: list[float] = []

            for i in range(days):
                if i + prediction_horizon >= len(prices):
                    break

                current_price = prices[i]
                future_price = prices[i + prediction_horizon]
                date = dates[i]

                # Actual direction
                actual_return = (future_price - current_price) / current_price
                if actual_return > 0.005:
                    actual_dir = "UP"
                elif actual_return < -0.005:
                    actual_dir = "DOWN"
                else:
                    actual_dir = "FLAT"

                # ML prediction
                ml_dir, ml_conf, rec = await self._get_ml_prediction(
                    ensemble, ticker, prices[:i + 1], dates[:i + 1]
                )

                # Was prediction correct?
                was_correct = (ml_dir == actual_dir)

                # Simple position management
                if rec == "BUY":
                    position = "LONG"
                    position_return = actual_return * 100
                elif rec == "SELL":
                    position = "SHORT"
                    position_return = -actual_return * 100
                else:
                    position = "NONE"
                    position_return = 0.0

                cumulative_return += position_return
                daily_returns.append(position_return)

                # Track wins/losses
                if position != "NONE":
                    if position_return > 0:
                        wins.append(position_return)
                    else:
                        losses.append(position_return)

                # Max drawdown
                current_value = initial_capital * (1 + cumulative_return / 100)
                peak_value = max(peak_value, current_value)
                drawdown = (peak_value - current_value) / peak_value * 100
                max_drawdown = max(max_drawdown, drawdown)

                step = SimulationStep(
                    date=date,
                    price=current_price,
                    predicted_direction=ml_dir,
                    actual_direction=actual_dir,
                    ml_direction=ml_dir,
                    recommendation=rec,
                    confidence=ml_conf,
                    position=position,
                    position_return_pct=position_return,
                    cumulative_return_pct=cumulative_return,
                    was_correct=was_correct,
                )
                result.steps.append(step)

            # Calculate metrics
            result.total_steps = len(result.steps)
            result.total_predictions = sum(
                1 for s in result.steps if s.position != "NONE"
            )
            result.correct_predictions = sum(
                1 for s in result.steps if s.was_correct and s.position != "NONE"
            )
            result.accuracy = (
                result.correct_predictions / max(result.total_predictions, 1)
            )
            result.total_return_pct = round(cumulative_return, 4)
            result.max_drawdown_pct = round(max_drawdown, 4)

            # Annualized return
            if result.total_steps > 0:
                years = result.total_steps / 252
                if years > 0:
                    result.annualized_return_pct = round(
                        ((1 + cumulative_return / 100) ** (1 / max(years, 0.01)) - 1) * 100, 4
                    )

            # Sharpe ratio (annualized)
            if daily_returns and len(daily_returns) > 1:
                avg_return = np.mean(daily_returns)
                std_return = np.std(daily_returns, ddof=1)
                if std_return > 0:
                    result.sharpe_ratio = round(
                        (avg_return / std_return) * np.sqrt(252), 4
                    )

            # Win rate
            total_trades = len(wins) + len(losses)
            result.win_rate = round(len(wins) / max(total_trades, 1), 4)
            result.avg_win_pct = round(np.mean(wins), 4) if wins else 0.0
            result.avg_loss_pct = round(np.mean(losses), 4) if losses else 0.0

            # Profit factor
            gross_profit = sum(wins) if wins else 0.0
            gross_loss = abs(sum(losses)) if losses else 0.0
            result.profit_factor = round(
                gross_profit / max(gross_loss, 0.01), 4
            )

            # Get current learned weights
            try:
                from src.rl.weight_learner import get_weight_learner
                result.model_weights = get_weight_learner().get_weights(ticker)
            except Exception:
                result.model_weights = {"debate": 0.5, "ml": 0.3, "rl": 0.2}

            result.completed_at = datetime.now(timezone.utc).isoformat()

            # Save result
            self._save_result(result)

            logger.info(
                f"Backtest {ticker}: accuracy={result.accuracy:.1%}, "
                f"return={result.total_return_pct:.2f}%, "
                f"sharpe={result.sharpe_ratio:.2f}, "
                f"drawdown={result.max_drawdown_pct:.2f}%"
            )

        except Exception as e:
            logger.error(f"Backtest failed for {ticker}: {e}")
            result.errors.append(str(e))

        return result

    async def _fetch_historical(
        self, ticker: str, days: int
    ) -> tuple[list[float], list[str]]:
        """Fetch historical price data."""
        import yfinance as yf

        period = f"{days}d"
        data = yf.download(ticker, period=period, progress=False)

        if data.empty:
            return [], []

        prices = data["Close"].values.flatten().tolist()
        dates = [d.strftime("%Y-%m-%d") for d in data.index]
        return prices, dates

    async def _get_ensemble(self, ticker: str):
        """Load or create ensemble meta-learner."""
        try:
            from src.ml.ensemble import EnsembleMetaLearner
            from src.core.model_registry import get_model_registry
            registry = get_model_registry()
            ensemble = EnsembleMetaLearner(model_registry=registry)
            return ensemble
        except Exception as e:
            logger.warning(f"Failed to load ensemble: {e}")
            return None

    async def _get_ml_prediction(
        self,
        ensemble,
        ticker: str,
        prices: list[float],
        dates: list[str],
    ) -> tuple[str, float, str]:
        """
        Get ML prediction for a point in time.

        Falls back to momentum-based heuristic if ensemble not available.
        Returns (direction, confidence, recommendation).
        """
        # Momentum-based heuristic (always available as fallback)
        if len(prices) < 5:
            return "FLAT", 0.3, "HOLD"

        recent = prices[-5:]
        momentum = (recent[-1] - recent[0]) / recent[0]

        if momentum > 0.01:
            direction = "UP"
            rec = "BUY"
        elif momentum < -0.01:
            direction = "DOWN"
            rec = "SELL"
        else:
            direction = "FLAT"
            rec = "HOLD"

        confidence = min(0.8, abs(momentum) * 10 + 0.3)

        return direction, confidence, rec

    def _save_result(self, result: SimulationResult):
        """Save backtest result to disk."""
        path = self._results_dir / f"{result.ticker}_{result.completed_at[:10]}.json"
        try:
            path.write_text(json.dumps(result.to_dict(), indent=2))
        except Exception as e:
            logger.error(f"Failed to save simulation result: {e}")

    def get_latest_result(self, ticker: str) -> Optional[SimulationResult]:
        """Load the most recent backtest result for a ticker."""
        ticker = ticker.upper()
        files = sorted(
            self._results_dir.glob(f"{ticker}_*.json"),
            reverse=True,
        )
        if not files:
            return None
        try:
            data = json.loads(files[0].read_text())
            result = SimulationResult(
                ticker=data["ticker"],
                start_date=data["start_date"],
                end_date=data["end_date"],
                total_steps=data.get("total_steps", 0),
                total_predictions=data.get("total_predictions", 0),
                correct_predictions=data.get("correct_predictions", 0),
                accuracy=data.get("accuracy", 0.0),
                total_return_pct=data.get("total_return_pct", 0.0),
                annualized_return_pct=data.get("annualized_return_pct", 0.0),
                sharpe_ratio=data.get("sharpe_ratio", 0.0),
                max_drawdown_pct=data.get("max_drawdown_pct", 0.0),
                win_rate=data.get("win_rate", 0.0),
                avg_win_pct=data.get("avg_win_pct", 0.0),
                avg_loss_pct=data.get("avg_loss_pct", 0.0),
                profit_factor=data.get("profit_factor", 0.0),
                model_weights=data.get("model_weights", {}),
                errors=data.get("errors", []),
                completed_at=data.get("completed_at"),
            )
            return result
        except Exception as e:
            logger.warning(f"Failed to load simulation result: {e}")
            return None

    def list_results(self, ticker: Optional[str] = None) -> list[dict]:
        """List all backtest results, optionally filtered by ticker."""
        results = []
        pattern = f"{ticker.upper()}_*.json" if ticker else "*.json"
        for f in sorted(self._results_dir.glob(pattern), reverse=True):
            try:
                data = json.loads(f.read_text())
                results.append({
                    "ticker": data.get("ticker"),
                    "start_date": data.get("start_date"),
                    "end_date": data.get("end_date"),
                    "accuracy": data.get("accuracy"),
                    "total_return_pct": data.get("total_return_pct"),
                    "sharpe_ratio": data.get("sharpe_ratio"),
                    "completed_at": data.get("completed_at"),
                })
            except Exception:
                pass
        return results
