"""
Dynamic Agent Weights - Configurable and learnable agent weights.
Weights can be updated based on historical performance.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AgentWeightConfig(BaseModel):
    """Configuration for a single agent's weight."""
    
    agent_name: str
    base_weight: float = Field(default=1.0, ge=0.0, le=2.0)
    
    # Performance-based adjustments
    accuracy_score: float = Field(default=0.5, ge=0.0, le=1.0)
    total_predictions: int = 0
    correct_predictions: int = 0
    
    # Decay factor for old predictions
    recency_weight: float = Field(default=0.9, ge=0.0, le=1.0)
    
    # Last update time
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    @property
    def effective_weight(self) -> float:
        """
        Calculate effective weight combining base weight and accuracy.
        
        Formula: base_weight * (0.5 + 0.5 * accuracy_score)
        This ensures weights are in range [0.5 * base, 1.0 * base]
        """
        accuracy_modifier = 0.5 + 0.5 * self.accuracy_score
        return self.base_weight * accuracy_modifier
    
    def update_accuracy(self, was_correct: bool, return_pct: float = 0.0):
        """
        Update accuracy score with exponential moving average.
        
        Incorporates risk-adjusted scoring:
        - Correct predictions with positive returns get bonus
        - Correct predictions with large losses still penalised
        """
        result = 1.0 if was_correct else 0.0
        
        # Risk adjustment: weight correctness by magnitude of outcome
        if was_correct and return_pct > 0:
            # Bonus for profitable correct predictions (up to 1.0)
            result = min(1.0, 0.8 + abs(return_pct) * 0.04)
        elif not was_correct and abs(return_pct) > 5.0:
            # Extra penalty for large incorrect predictions
            result = 0.0
        
        # Use EMA with recency_weight as decay factor
        self.accuracy_score = (
            self.recency_weight * self.accuracy_score +
            (1 - self.recency_weight) * result
        )
        
        self.total_predictions += 1
        if was_correct:
            self.correct_predictions += 1
        
        self.last_updated = datetime.now(timezone.utc)


class AgentWeightManager:
    """
    Manages dynamic weights for all agents.
    
    Weights are:
    - Configurable via config file
    - Updatable based on prediction accuracy
    - Persisted to disk
    """
    
    _instance: Optional["AgentWeightManager"] = None
    _instance_lock = threading.Lock()
    
    # Default weights if no config exists
    DEFAULT_WEIGHTS = {
        "trend_agent": {"base_weight": 1.0, "accuracy_score": 0.5},
        "sentiment_agent": {"base_weight": 0.8, "accuracy_score": 0.5},
        "risk_agent": {"base_weight": 1.1, "accuracy_score": 0.5},
        "fundamentals_agent": {"base_weight": 1.0, "accuracy_score": 0.5},
        "technical_agent": {"base_weight": 0.9, "accuracy_score": 0.5},
    }
    
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or Path("config/agent_weights.json")
        self._weights: dict[str, AgentWeightConfig] = {}
        self._file_lock = threading.Lock()
        self._load_weights()
    
    @classmethod
    def get_instance(cls, config_path: Optional[Path] = None) -> "AgentWeightManager":
        """Singleton access (thread-safe)."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = AgentWeightManager(config_path)
            return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset the singleton (for testing)."""
        with cls._instance_lock:
            cls._instance = None
    
    def _load_weights(self):
        """Load weights from config file or use defaults."""
        with self._file_lock:
            if self.config_path.exists():
                try:
                    with open(self.config_path) as f:
                        data = json.load(f)
                
                    for agent_name, config in data.items():
                        self._weights[agent_name] = AgentWeightConfig(
                            agent_name=agent_name,
                            **config
                        )
                
                    logger.info(f"Loaded agent weights from {self.config_path}")
                    return
                
                except Exception as e:
                    logger.warning(f"Failed to load agent weights: {e}, using defaults")
        
            # H23: Use defaults (still inside _file_lock so readers can't see
            # a half-populated dict)
            for agent_name, config in self.DEFAULT_WEIGHTS.items():
                self._weights[agent_name] = AgentWeightConfig(
                    agent_name=agent_name,
                    **config
            )
        
        # Save defaults to disk
        self._save_weights()
    
    def _save_weights(self):
        """Persist weights to config file (thread-safe)."""
        with self._file_lock:
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                
                data = {}
                for agent_name, config in self._weights.items():
                    data[agent_name] = {
                        "base_weight": config.base_weight,
                        "accuracy_score": config.accuracy_score,
                        "total_predictions": config.total_predictions,
                        "correct_predictions": config.correct_predictions,
                        "recency_weight": config.recency_weight,
                        "last_updated": config.last_updated.isoformat(),
                    }
                
                with open(self.config_path, "w") as f:
                    json.dump(data, f, indent=2)
                
            except Exception as e:
                logger.error(f"Failed to save agent weights: {e}")
    
    def get_weight(self, agent_name: str) -> float:
        """
        Get the effective weight for an agent.
        
        Returns the base weight if agent not found.
        """
        config = self._weights.get(agent_name)
        if config:
            return config.effective_weight
        return 1.0  # Default weight
    
    def get_base_weight(self, agent_name: str) -> float:
        """Get the base weight for an agent."""
        config = self._weights.get(agent_name)
        return config.base_weight if config else 1.0
    
    def get_all_weights(self) -> dict[str, float]:
        """Get effective weights for all agents."""
        return {
            name: config.effective_weight
            for name, config in self._weights.items()
        }
    
    def get_all_base_weights(self) -> dict[str, float]:
        """Get base weights for all agents (for config consistency)."""
        return {
            name: config.base_weight
            for name, config in self._weights.items()
        }
    
    def update_base_weight(self, agent_name: str, new_weight: float):
        """
        Manually update an agent's base weight.
        
        Args:
            agent_name: Name of the agent
            new_weight: New base weight (0.0 to 2.0)
        """
        new_weight = max(0.0, min(2.0, new_weight))
        
        if agent_name not in self._weights:
            self._weights[agent_name] = AgentWeightConfig(
                agent_name=agent_name,
                base_weight=new_weight,
            )
        else:
            self._weights[agent_name].base_weight = new_weight
            self._weights[agent_name].last_updated = datetime.now(timezone.utc)
        
        self._save_weights()
        logger.info(f"Updated base weight for {agent_name}: {new_weight}")
    
    def record_prediction_outcome(
        self,
        agent_name: str,
        was_correct: bool,
        ticker: Optional[str] = None,
        return_pct: float = 0.0,
    ):
        """
        Record whether an agent's prediction was correct.
        
        This updates the agent's accuracy score which affects its effective weight.
        Risk-adjusted: return_pct is used to weight the accuracy update.
        
        Args:
            agent_name: Name of the agent
            was_correct: Whether the prediction was correct
            ticker: Optional ticker for logging
            return_pct: Actual return percentage for risk-adjustment
        """
        if agent_name not in self._weights:
            self._weights[agent_name] = AgentWeightConfig(agent_name=agent_name)
        
        old_accuracy = self._weights[agent_name].accuracy_score
        self._weights[agent_name].update_accuracy(was_correct, return_pct=return_pct)
        new_accuracy = self._weights[agent_name].accuracy_score
        
        self._save_weights()
        
        logger.debug(
            f"Updated {agent_name} accuracy: {old_accuracy:.3f} -> {new_accuracy:.3f} "
            f"(prediction was {'correct' if was_correct else 'incorrect'})"
        )
    
    def get_agent_stats(self, agent_name: str) -> Optional[dict]:
        """Get detailed stats for an agent."""
        config = self._weights.get(agent_name)
        if not config:
            return None
        
        return {
            "agent_name": agent_name,
            "base_weight": config.base_weight,
            "accuracy_score": config.accuracy_score,
            "effective_weight": config.effective_weight,
            "total_predictions": config.total_predictions,
            "correct_predictions": config.correct_predictions,
            "accuracy_rate": (
                config.correct_predictions / config.total_predictions
                if config.total_predictions > 0 else 0.0
            ),
            "last_updated": config.last_updated.isoformat(),
        }
    
    def get_all_stats(self) -> list[dict]:
        """Get stats for all agents."""
        return [
            self.get_agent_stats(name)
            for name in self._weights
        ]
    
    def reset_accuracy(self, agent_name: Optional[str] = None):
        """
        Reset accuracy scores (useful for testing or new training cycles).
        
        Args:
            agent_name: If provided, reset only this agent. Otherwise reset all.
        """
        if agent_name:
            if agent_name in self._weights:
                self._weights[agent_name].accuracy_score = 0.5
                self._weights[agent_name].total_predictions = 0
                self._weights[agent_name].correct_predictions = 0
        else:
            for config in self._weights.values():
                config.accuracy_score = 0.5
                config.total_predictions = 0
                config.correct_predictions = 0
        
        self._save_weights()
        logger.info(f"Reset accuracy scores for: {agent_name or 'all agents'}")


def get_agent_weight(agent_name: str) -> float:
    """Convenience function to get an agent's effective weight."""
    return AgentWeightManager.get_instance().get_weight(agent_name)


def get_agent_weights() -> dict[str, float]:
    """Convenience function to get all agent weights."""
    return AgentWeightManager.get_instance().get_all_weights()
