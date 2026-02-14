"""Tests for src.core.agent_weights — configurable + learnable agent weight system."""

import json
import pytest
from pathlib import Path
from src.core.agent_weights import AgentWeightConfig, AgentWeightManager


@pytest.fixture
def weight_manager(tmp_path):
    """Create a weight manager with a temp persistence file."""
    manager = AgentWeightManager.__new__(AgentWeightManager)
    manager._weights = {}
    manager._persistence_path = tmp_path / "weights.json"
    manager._lock = __import__("threading").Lock()

    # Install default weights
    from src.core.agent_weights import DEFAULT_WEIGHTS
    for name, cfg in DEFAULT_WEIGHTS.items():
        manager._weights[name] = AgentWeightConfig(
            base_weight=cfg["base_weight"],
            accuracy_score=cfg["accuracy_score"],
        )
    return manager


class TestAgentWeightConfig:
    def test_effective_weight(self):
        cfg = AgentWeightConfig(base_weight=1.0, accuracy_score=0.8)
        ew = cfg.effective_weight
        # effective_weight = base_weight * (0.5 + 0.5 * accuracy_score)
        assert abs(ew - 1.0 * (0.5 + 0.5 * 0.8)) < 1e-6

    def test_effective_weight_zero_accuracy(self):
        cfg = AgentWeightConfig(base_weight=1.0, accuracy_score=0.0)
        assert abs(cfg.effective_weight - 0.5) < 1e-6

    def test_effective_weight_perfect_accuracy(self):
        cfg = AgentWeightConfig(base_weight=1.0, accuracy_score=1.0)
        assert abs(cfg.effective_weight - 1.0) < 1e-6


class TestAgentWeightManager:
    def test_get_weight_returns_effective(self, weight_manager):
        w = weight_manager.get_weight("technical_agent")
        assert w > 0

    def test_get_weight_unknown_agent_returns_default(self, weight_manager):
        w = weight_manager.get_weight("nonexistent_agent")
        assert w == 1.0

    def test_get_all_weights_returns_dict(self, weight_manager):
        all_w = weight_manager.get_all_weights()
        assert isinstance(all_w, dict)
        assert "technical_agent" in all_w

    def test_update_accuracy(self, weight_manager):
        old_accuracy = weight_manager._weights["risk_agent"].accuracy_score
        weight_manager.update_accuracy("risk_agent", was_correct=True)
        new_accuracy = weight_manager._weights["risk_agent"].accuracy_score
        assert new_accuracy >= old_accuracy

    def test_persistence_round_trip(self, weight_manager):
        weight_manager.update_accuracy("trend_agent", was_correct=True)
        weight_manager._save()

        assert weight_manager._persistence_path.exists()

        data = json.loads(weight_manager._persistence_path.read_text())
        assert "trend_agent" in data
