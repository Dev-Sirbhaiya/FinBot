"""
PPO-based trading agent using Stable-Baselines3.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .environment import TradingEnvironment

logger = logging.getLogger(__name__)


class TradingCallback(BaseCallback):
    """Custom callback for logging training metrics."""

    def __init__(self, check_freq: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            infos = self.locals.get("infos", [])
            if infos:
                returns = [i.get("total_return", 0) for i in infos if "total_return" in i]
                if returns:
                    mean_return = np.mean(returns)
                    logger.info(
                        f"Step {self.n_calls}: Mean return={mean_return:.4f}"
                    )
        return True


class TradingRLAgent:
    """PPO-based trading agent for paper trading validation."""

    def __init__(
        self,
        env: TradingEnvironment,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        device: str = "cpu",
    ):
        self.env = env

        policy_kwargs = dict(
            net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
            activation_fn=nn.GELU,
            ortho_init=True,
        )

        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            policy_kwargs=policy_kwargs,
            device=device,
            verbose=0,
        )
        self.is_trained = False

    def train(self, total_timesteps: int = 500000):
        callback = TradingCallback(check_freq=50000)
        logger.info(f"Training PPO agent for {total_timesteps} timesteps...")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )
        self.is_trained = True
        logger.info("PPO training complete")

    def get_action(self, state: np.ndarray) -> tuple[float, float]:
        """Get action and confidence for a state."""
        action, _ = self.model.predict(state, deterministic=True)
        position = float(action[0])

        # Estimate confidence from action distribution
        with torch.no_grad():
            dist = self.model.policy.get_distribution(
                self.model.policy.obs_to_tensor(state.reshape(1, -1))[0]
            )
            std = dist.distribution.stddev.mean().item()
            confidence = 1.0 / (1.0 + std)

        return position, confidence

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        self.model = PPO.load(path, env=self.env)
        self.is_trained = True
