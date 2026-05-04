"""
MAIS Configuration - Pydantic Settings with environment variable loading.
All settings are loaded from .env file or environment variables.
Thread-safe singleton pattern for async contexts.
"""

from __future__ import annotations

import os
import threading
from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent

# Global lock for thread-safe singleton initialization
_settings_lock = threading.Lock()


class LLMProvider(str, Enum):
    CLAUDE = "claude"
    GEMINI = "gemini"
    OLLAMA = "ollama"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # Claude (primary)
    anthropic_api_key: Optional[str] = None
    claude_model: str = "claude-sonnet-4-20250514"
    claude_vision_model: str = "claude-sonnet-4-20250514"
    claude_max_tokens: int = 4096
    claude_temperature: float = 0.3

    # Gemini (fallback 1)
    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.0-flash"
    gemini_vision_model: str = "gemini-2.0-flash"
    gemini_max_tokens: int = 4096
    gemini_temperature: float = 0.3

    # Ollama (fallback 2)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_vision_model: str = "llava:13b"
    ollama_timeout: int = 120

    # Fallback chain order
    fallback_chain: list[LLMProvider] = [
        LLMProvider.CLAUDE,
        LLMProvider.GEMINI,
        LLMProvider.OLLAMA,
    ]

    @property
    def available_providers(self) -> list[LLMProvider]:
        available = []
        if self.anthropic_api_key:
            available.append(LLMProvider.CLAUDE)
        if self.google_api_key:
            available.append(LLMProvider.GEMINI)
        available.append(LLMProvider.OLLAMA)  # Always available (local)
        return available


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+asyncpg://user:pass@localhost:5432/mais_dev",
        description="Database URL. MUST be set via DATABASE_URL env var in production.",
    )
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"

    # Connection pool
    db_pool_size: int = 20
    db_max_overflow: int = 10
    db_pool_timeout: int = 30

    @model_validator(mode="after")
    def validate_production_credentials(self):
        """Block startup if using default credentials in production."""
        env = os.getenv("MAIS_ENV", "development")
        if env == "production":
            if "change_me" in self.database_url or "mais_secret" in self.database_url:
                raise ValueError(
                    "SECURITY: Default database credentials detected in production! "
                    "Set DATABASE_URL environment variable with secure credentials."
                )
        return self


class DataSourceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # News APIs
    newsapi_key: Optional[str] = None
    finnhub_api_key: Optional[str] = None

    # Social APIs
    reddit_client_id: Optional[str] = None
    reddit_client_secret: Optional[str] = None
    reddit_user_agent: str = "MAIS/1.0"

    # Market Data APIs
    alpha_vantage_api_key: Optional[str] = None
    polygon_api_key: Optional[str] = None
    twelve_data_api_key: Optional[str] = None
    iex_cloud_api_key: Optional[str] = None
    tiingo_api_key: Optional[str] = None
    fmp_api_key: Optional[str] = None

    # Macro/Economic
    fred_api_key: Optional[str] = None

    # Alternative
    quandl_api_key: Optional[str] = None


class MLSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    model_dir: str = str(BASE_DIR / "models")
    device: str = "cpu"
    lookback_window: int = 60
    prediction_horizon: int = 5

    # LSTM
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 3
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 0.001
    lstm_epochs: int = 100
    lstm_batch_size: int = 32

    # Transformer
    transformer_d_model: int = 256
    transformer_nhead: int = 8
    transformer_num_layers: int = 6
    transformer_dropout: float = 0.1
    transformer_learning_rate: float = 0.0001
    transformer_epochs: int = 100
    transformer_batch_size: int = 32

    # XGBoost
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 8
    xgb_learning_rate: float = 0.05

    # Random Forest
    rf_n_estimators: int = 500
    rf_max_depth: int = 12


class RLSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    initial_balance: float = 100000.0
    transaction_cost: float = 0.001
    slippage: float = 0.0005
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    total_timesteps: int = 500000
    validation_lookback_days: int = 60
    validation_forward_days: int = 20
    agreement_threshold: float = 0.6
    min_return_threshold: float = -0.05


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    log_level: LogLevel = LogLevel.INFO
    cors_origins: list[str] = ["http://localhost:3000"]
    max_concurrent_analyses: int = 5
    analysis_timeout_seconds: int = 300


def load_yaml_config(filename: str) -> dict:
    filepath = CONFIG_DIR / filename
    if filepath.exists():
        with open(filepath) as f:
            return yaml.safe_load(f) or {}
    return {}


def load_data_sources_config() -> dict:
    return load_yaml_config("data_sources.yaml")


def load_agents_config() -> dict:
    return load_yaml_config("agents.yaml")


def load_ml_config() -> dict:
    return load_yaml_config("ml_models.yaml")


def load_rl_config() -> dict:
    return load_yaml_config("rl_config.yaml")


# Singleton settings instances
_llm_settings: Optional[LLMSettings] = None
_db_settings: Optional[DatabaseSettings] = None
_datasource_settings: Optional[DataSourceSettings] = None
_ml_settings: Optional[MLSettings] = None
_rl_settings: Optional[RLSettings] = None
_app_settings: Optional[AppSettings] = None


def get_llm_settings() -> LLMSettings:
    global _llm_settings
    if _llm_settings is None:
        with _settings_lock:
            if _llm_settings is None:
                _llm_settings = LLMSettings()
    return _llm_settings


def get_db_settings() -> DatabaseSettings:
    global _db_settings
    if _db_settings is None:
        with _settings_lock:
            if _db_settings is None:
                _db_settings = DatabaseSettings()
    return _db_settings


def get_datasource_settings() -> DataSourceSettings:
    global _datasource_settings
    if _datasource_settings is None:
        with _settings_lock:
            if _datasource_settings is None:
                _datasource_settings = DataSourceSettings()
    return _datasource_settings


def get_ml_settings() -> MLSettings:
    global _ml_settings
    if _ml_settings is None:
        with _settings_lock:
            if _ml_settings is None:
                _ml_settings = MLSettings()
    return _ml_settings


def get_rl_settings() -> RLSettings:
    global _rl_settings
    if _rl_settings is None:
        with _settings_lock:
            if _rl_settings is None:
                _rl_settings = RLSettings()
    return _rl_settings


def get_app_settings() -> AppSettings:
    global _app_settings
    if _app_settings is None:
        with _settings_lock:
            if _app_settings is None:
                _app_settings = AppSettings()
    return _app_settings


def reset_settings():
    """Reset all settings (for testing)."""
    global _llm_settings, _db_settings, _datasource_settings
    global _ml_settings, _rl_settings, _app_settings
    with _settings_lock:
        _llm_settings = None
        _db_settings = None
        _datasource_settings = None
        _ml_settings = None
        _rl_settings = None
        _app_settings = None
