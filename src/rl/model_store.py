"""
RL Model Store - Persistence layer for pre-trained RL agents.

Uses Stable-Baselines3 native save/load format (.zip) alongside
the ModelRegistry for metadata tracking.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from stable_baselines3 import PPO

from config.settings import get_ml_settings, get_rl_settings
from src.core.model_registry import ModelRegistry, get_model_registry

logger = logging.getLogger(__name__)


class RLModelStore:
    """
    Manages persistence and retrieval of pre-trained RL (PPO) models.

    Stable-Baselines3 uses its own .zip format rather than pickle,
    so we store the model file alongside (not inside) the registry.
    The registry tracks metadata, versioning, and the path to the
    .zip file.
    """

    _instance: Optional["RLModelStore"] = None

    def __init__(self, model_dir: Optional[Path] = None):
        settings = get_ml_settings()
        self.model_dir = model_dir or Path(settings.model_dir)
        self.rl_dir = self.model_dir / "rl"
        self.rl_dir.mkdir(parents=True, exist_ok=True)
        self._registry = get_model_registry(self.model_dir)

    @classmethod
    def get_instance(cls, model_dir: Optional[Path] = None) -> "RLModelStore":
        if cls._instance is None:
            cls._instance = cls(model_dir)
        return cls._instance

    @classmethod
    def reset(cls):
        cls._instance = None

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_model(
        self,
        model: PPO,
        ticker: str,
        *,
        training_metrics: Optional[dict] = None,
        training_samples: int = 0,
    ) -> Path:
        """
        Save a trained PPO model to disk.

        Args:
            model: Trained PPO instance.
            ticker: Ticker the model was trained on.
            training_metrics: Optional dict of evaluation metrics.
            training_samples: Number of training samples / timesteps.

        Returns:
            Path where the model was saved.
        """
        ticker_dir = self.rl_dir / ticker.upper()
        ticker_dir.mkdir(parents=True, exist_ok=True)

        version = str(int(time.time()))
        model_path = ticker_dir / f"ppo_v{version}"

        # SB3 native save (creates a .zip file)
        model.save(str(model_path))
        zip_path = Path(str(model_path) + ".zip")

        logger.info(f"Saved RL model for {ticker} at {zip_path}")

        # Write a small sidecar JSON so we can discover the latest version
        manifest = {
            "ticker": ticker.upper(),
            "version": version,
            "path": str(zip_path),
            "training_metrics": training_metrics or {},
            "training_samples": training_samples,
            "saved_at": time.time(),
        }
        manifest_path = ticker_dir / "latest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        return zip_path

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_model(
        self,
        ticker: str,
        env=None,
    ) -> Optional[PPO]:
        """
        Load the latest pre-trained PPO model for *ticker*.

        Args:
            ticker: Stock ticker symbol.
            env: Optional Gymnasium environment to attach. If ``None`` the
                 model can still run ``predict()`` but cannot be trained
                 further or call ``env.reset()``.

        Returns:
            Loaded PPO model, or ``None`` if no model exists.
        """
        ticker_dir = self.rl_dir / ticker.upper()
        manifest_path = ticker_dir / "latest.json"

        if not manifest_path.exists():
            logger.debug(f"No RL model manifest for {ticker}")
            return None

        with open(manifest_path) as f:
            manifest = json.load(f)

        model_path = manifest.get("path", "")
        if not Path(model_path).exists():
            logger.warning(f"RL model file missing: {model_path}")
            return None

        try:
            # SB3 load - strip the .zip extension if present
            load_path = model_path.replace(".zip", "")
            model = PPO.load(load_path, env=env, device="cpu")
            logger.info(
                f"Loaded RL model for {ticker} "
                f"(v{manifest.get('version', '?')})"
            )
            return model
        except Exception as e:
            logger.error(f"Failed to load RL model for {ticker}: {e}")
            return None

    def has_model(self, ticker: str) -> bool:
        manifest_path = self.rl_dir / ticker.upper() / "latest.json"
        return manifest_path.exists()

    def get_manifest(self, ticker: str) -> Optional[dict]:
        manifest_path = self.rl_dir / ticker.upper() / "latest.json"
        if not manifest_path.exists():
            return None
        with open(manifest_path) as f:
            return json.load(f)


def get_rl_model_store(model_dir: Optional[Path] = None) -> RLModelStore:
    """Convenience accessor."""
    return RLModelStore.get_instance(model_dir)
