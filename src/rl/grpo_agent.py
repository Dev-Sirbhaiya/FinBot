"""
GRPO Trading Agent — Group Relative Policy Optimization.

Backup RL agent for when PPO fails. GRPO eliminates the value network by
computing advantages relative to the group mean reward across G parallel
rollouts. This makes it simpler and more stable on short time series.

Algorithm (per update step):
1. Sample G full episodes from the environment (same start state, different stochasticity).
2. Compute total return R_i for each episode i in the group.
3. Relative advantage: A_i = (R_i - mean(R)) / (std(R) + eps)
4. Optimize policy with clipped surrogate loss (identical to PPO's L_clip)
   plus an entropy bonus to encourage exploration.

Reference: DeepSeekMath (Shao et al., 2024) — adapted for continuous-action trading.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─── Policy Network ───────────────────────────────────────────────


class GaussianPolicy(nn.Module):
    """MLP policy outputting a Gaussian distribution over [-1, 1] actions."""

    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        self.mean_head = nn.Linear(hidden // 2, 1)
        self.log_std = nn.Parameter(torch.zeros(1))

        # Orthogonal init for stable early training
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean, std) for the action distribution."""
        features = self.net(obs)
        mean = torch.tanh(self.mean_head(features))
        std = torch.exp(self.log_std.clamp(-4, 2)).expand_as(mean)
        return mean, std

    def get_log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mean, std = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        # Clamp action to avoid log(0) at boundaries
        action_c = action.clamp(-0.9999, 0.9999)
        log_prob = dist.log_prob(action_c).sum(dim=-1)
        # Tanh correction (squashing)
        log_prob -= torch.log(1 - action_c.pow(2) + 1e-6).sum(dim=-1)
        return log_prob

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw).sum(dim=-1)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        return action, log_prob

    def entropy(self, obs: torch.Tensor) -> torch.Tensor:
        _, std = self.forward(obs)
        return torch.distributions.Normal(torch.zeros_like(std), std).entropy().sum(dim=-1)


# ─── GRPO Agent ───────────────────────────────────────────────────


class TradingGRPOAgent:
    """
    GRPO-based trading agent — backup for PPO.

    Args:
        env: TradingEnvironment instance (used for rollouts).
        group_size: Number of parallel episodes per update (G).
        learning_rate: Adam optimizer LR.
        clip_range: PPO-style clip parameter.
        ent_coef: Entropy bonus coefficient.
        n_epochs: Number of gradient epochs per update.
        batch_size: Mini-batch size for gradient steps.
        device: "cpu" or "cuda".
    """

    def __init__(
        self,
        env,
        group_size: int = 8,
        learning_rate: float = 3e-4,
        clip_range: float = 0.2,
        ent_coef: float = 0.02,
        n_epochs: int = 4,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.env = env
        self.group_size = group_size
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        obs_dim = env.observation_space.shape[0]
        self.policy = GaussianPolicy(obs_dim).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=learning_rate, weight_decay=1e-4
        )
        self.is_trained = False

    # ── Rollout ──────────────────────────────────────────────────

    def _collect_episode(self) -> tuple[list, list, float]:
        """
        Run one full episode and return (observations, actions, total_return).
        """
        obs_list, act_list = [], []
        obs, _ = self.env.reset()
        done = False

        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action, _ = self.policy.sample(obs_t)
            action_np = action.cpu().numpy().flatten()
            obs_list.append(obs.copy())
            act_list.append(action_np.copy())
            obs, _, done, truncated, info = self.env.step(action_np)
            if truncated:
                break

        total_return = info.get("total_return", 0.0)
        return obs_list, act_list, total_return

    def _collect_group(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Collect G episodes and compute group-relative advantages.

        Returns:
            all_obs:  (N_total, obs_dim)
            all_acts: (N_total, 1)
            all_advs: (N_total,)  — broadcasted episode advantage
        """
        group_obs, group_acts, group_rets = [], [], []

        for _ in range(self.group_size):
            obs, acts, ret = self._collect_episode()
            group_obs.append(np.array(obs, dtype=np.float32))
            group_acts.append(np.array(acts, dtype=np.float32))
            group_rets.append(ret)

        returns = np.array(group_rets, dtype=np.float32)
        mean_ret = returns.mean()
        std_ret = returns.std() + 1e-8
        advantages = (returns - mean_ret) / std_ret

        all_obs, all_acts, all_advs = [], [], []
        for i in range(self.group_size):
            n = len(group_obs[i])
            all_obs.append(group_obs[i])
            all_acts.append(group_acts[i])
            all_advs.append(np.full(n, advantages[i], dtype=np.float32))

        return (
            np.concatenate(all_obs, axis=0),
            np.concatenate(all_acts, axis=0),
            np.concatenate(all_advs, axis=0),
        )

    # ── Update ───────────────────────────────────────────────────

    def _update(
        self,
        obs: np.ndarray,
        acts: np.ndarray,
        advs: np.ndarray,
    ) -> float:
        """Run n_epochs of PPO-style clipped updates. Returns mean loss."""
        obs_t = torch.FloatTensor(obs).to(self.device)
        acts_t = torch.FloatTensor(acts).to(self.device)
        advs_t = torch.FloatTensor(advs).to(self.device)

        # Compute old log probs (reference policy)
        with torch.no_grad():
            old_log_probs = self.policy.get_log_prob(obs_t, acts_t)

        total_loss = 0.0
        n = len(obs)
        indices = np.arange(n)

        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                idx = indices[start:start + self.batch_size]
                mb_obs = obs_t[idx]
                mb_acts = acts_t[idx]
                mb_advs = advs_t[idx]
                mb_old_lp = old_log_probs[idx]

                new_log_probs = self.policy.get_log_prob(mb_obs, mb_acts)
                ratio = torch.exp(new_log_probs - mb_old_lp)

                # PPO clip
                pg_loss1 = -mb_advs * ratio
                pg_loss2 = -mb_advs * ratio.clamp(
                    1 - self.clip_range, 1 + self.clip_range
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                entropy_loss = -self.policy.entropy(mb_obs).mean()
                loss = pg_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                total_loss += loss.item()

        return total_loss

    # ── Train ────────────────────────────────────────────────────

    def train(self, total_timesteps: int = 200_000) -> None:
        """
        Train the GRPO agent.

        Args:
            total_timesteps: Approximate total environment steps to train for.
        """
        logger.info(f"Training GRPO agent for ~{total_timesteps} timesteps...")
        steps_done = 0
        episode_len = len(self.env.data) - 1

        while steps_done < total_timesteps:
            obs, acts, advs = self._collect_group()
            self._update(obs, acts, advs)
            steps_done += len(obs)

            if steps_done % max(episode_len * self.group_size * 5, 10_000) < len(obs):
                logger.info(f"GRPO: {steps_done}/{total_timesteps} steps done")

        self.is_trained = True
        logger.info("GRPO training complete")

    # ── Inference ────────────────────────────────────────────────

    def get_action(self, state: np.ndarray) -> tuple[float, float]:
        """Get deterministic action and confidence."""
        obs_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mean, std = self.policy(obs_t)
        position = float(mean.squeeze().cpu())
        confidence = 1.0 / (1.0 + float(std.mean().cpu()))
        return position, confidence

    # ── Persist ──────────────────────────────────────────────────

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)
        logger.info(f"GRPO policy saved to {path}")

    def load(self, path: str) -> None:
        self.policy.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.is_trained = True
        logger.info(f"GRPO policy loaded from {path}")
