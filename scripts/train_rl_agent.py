"""
RL Agent Training Script - Train the PPO paper trading agent OFFLINE.

Trains a ticker-specific PPO agent on historical data and persists it
via the RLModelStore.  The PaperTradingValidator loads this model at
inference time — it never trains during a request.

Usage:
    python -m scripts.train_rl_agent --ticker AAPL --timesteps 500000
    python -m scripts.train_rl_agent --ticker SPY --timesteps 1000000 --period 5y
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main(
    ticker: str,
    timesteps: int = 500000,
    period: str = "2y",
):
    from src.core.market_data_cache import cached_yf_history
    from src.rl.agent import TradingRLAgent
    from src.rl.environment import TradingEnvironment
    from src.rl.model_store import get_rl_model_store

    logger.info(f"Training RL agent on {ticker} for {timesteps} timesteps")

    # ── Fetch historical data (through cache) ─────────────────────
    data = cached_yf_history(ticker, period=period)
    if data.empty or len(data) < 100:
        logger.error(f"Insufficient data for {ticker}: {len(data)} rows")
        return

    logger.info(f"Loaded {len(data)} days of data for {ticker}")

    # ── Split: 80 % train, 20 % evaluation ───────────────────────
    split = int(len(data) * 0.8)
    train_data = data.iloc[:split]
    eval_data = data.iloc[split - 30:]  # overlap for features

    # ── Create environment and agent ──────────────────────────────
    train_env = TradingEnvironment(
        data=train_data,
        initial_balance=100_000.0,
        transaction_cost=0.001,
    )

    agent = TradingRLAgent(
        env=train_env,
        learning_rate=3e-4,
        n_steps=min(2048, len(train_data) - 2),
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        clip_range=0.2,
        ent_coef=0.01,
        device="cpu",
    )

    # ── Train ─────────────────────────────────────────────────────
    start = time.time()
    agent.train(total_timesteps=timesteps)
    elapsed = time.time() - start
    logger.info(f"Training complete in {elapsed:.1f}s")

    # ── Evaluate on held-out period ───────────────────────────────
    eval_env = TradingEnvironment(
        data=eval_data,
        initial_balance=100_000.0,
        transaction_cost=0.001,
    )
    obs, _ = eval_env.reset()
    positions = []

    for _ in range(len(eval_data) - 2):
        action, conf = agent.get_action(obs)
        obs, reward, done, truncated, info = eval_env.step(np.array([action]))
        positions.append(action)
        if done or truncated:
            break

    total_return = (eval_env.portfolio_value / eval_env.initial_balance) - 1
    max_dd = max((t["drawdown"] for t in eval_env.trade_log), default=0.0)
    sharpe = 0.0
    if len(eval_env.returns_history) >= 5:
        rets = np.array(eval_env.returns_history)
        sharpe = float(np.sqrt(252) * rets.mean() / (rets.std() + 1e-8))

    logger.info(
        f"Evaluation: Return={total_return:.2%}  Sharpe={sharpe:.2f}  "
        f"MaxDD={max_dd:.2%}  AvgPos={np.mean(positions):.3f}"
    )

    # ── Save via RLModelStore ─────────────────────────────────────
    store = get_rl_model_store()
    path = store.save_model(
        model=agent.model,
        ticker=ticker,
        training_metrics={
            "total_return": round(total_return, 4),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown": round(max_dd, 4),
            "avg_position": round(float(np.mean(positions)), 4),
            "training_timesteps": timesteps,
            "training_time_s": round(elapsed, 1),
        },
        training_samples=len(train_data),
    )
    logger.info(f"Model saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MAIS RL agent (offline)")
    parser.add_argument("--ticker", type=str, default="SPY", help="Stock ticker")
    parser.add_argument("--timesteps", type=int, default=500000, help="Training timesteps")
    parser.add_argument("--period", type=str, default="2y", help="Historical data period")
    args = parser.parse_args()

    main(args.ticker, args.timesteps, args.period)
