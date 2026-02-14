"""
Model Registry - Manages ML model versioning, persistence, and lifecycle.
Ensures models are pre-trained and loaded for inference, not trained per-request.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Type

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ModelMetadata(BaseModel):
    """Metadata for a registered model."""
    
    model_id: str
    model_name: str
    model_type: str  # lstm, transformer, xgboost, random_forest, prophet
    version: str
    ticker: Optional[str] = None  # None for general models
    
    # Training info
    trained_at: datetime
    training_data_start: Optional[datetime] = None
    training_data_end: Optional[datetime] = None
    training_samples: int = 0
    
    # Hyperparameters used during training (for reproducibility)
    training_params: dict[str, Any] = {}
    
    # Data provenance: hash of training data for reproducibility
    data_hash: Optional[str] = None
    
    # Performance metrics
    validation_metrics: dict[str, float] = {}
    
    # Model checksum for integrity
    checksum: str = ""
    
    # Status
    is_active: bool = True
    
    def to_dict(self) -> dict:
        return self.model_dump(mode="json")


@dataclass
class LoadedModel:
    """Container for a loaded model with its metadata."""
    model: Any
    metadata: ModelMetadata
    scaler: Optional[Any] = None
    feature_names: list[str] = field(default_factory=list)


class ModelRegistry:
    """
    Manages ML models with versioning and persistence.
    
    Key features:
    - Pre-trained models loaded at startup, not per-request
    - Version tracking for each model
    - Integrity verification via checksums
    - Ticker-specific and general models
    - Thread-safe model access
    """
    
    _instance: Optional["ModelRegistry"] = None
    _lock = threading.Lock()
    
    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = model_dir or Path("models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self._models: Dict[str, LoadedModel] = {}
        self._metadata_cache: Dict[str, ModelMetadata] = {}
        self._model_lock = asyncio.Lock()
        
        # Load metadata on init
        self._load_metadata_cache()
    
    @classmethod
    def get_instance(cls, model_dir: Optional[Path] = None) -> "ModelRegistry":
        """Singleton access with thread safety."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = ModelRegistry(model_dir)
            return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset the singleton (for testing)."""
        with cls._lock:
            cls._instance = None
    
    def _load_metadata_cache(self):
        """Load all model metadata from disk."""
        metadata_dir = self.model_dir / "metadata"
        if not metadata_dir.exists():
            return
        
        for meta_file in metadata_dir.glob("*.json"):
            try:
                with open(meta_file) as f:
                    data = json.load(f)
                metadata = ModelMetadata(**data)
                self._metadata_cache[metadata.model_id] = metadata
            except Exception as e:
                logger.warning(f"Failed to load metadata {meta_file}: {e}")
    
    def _generate_model_id(
        self,
        model_name: str,
        model_type: str,
        ticker: Optional[str] = None,
    ) -> str:
        """Generate a unique model ID."""
        components = [model_name, model_type]
        if ticker:
            components.append(ticker)
        base = "_".join(components)
        return base
    
    def _compute_checksum(self, model_bytes: bytes) -> str:
        """Compute SHA256 checksum of model bytes."""
        return hashlib.sha256(model_bytes).hexdigest()[:16]
    
    async def register_model(
        self,
        model: Any,
        model_name: str,
        model_type: str,
        ticker: Optional[str] = None,
        version: Optional[str] = None,
        training_metrics: Optional[dict] = None,
        training_data_start: Optional[datetime] = None,
        training_data_end: Optional[datetime] = None,
        training_samples: int = 0,
        scaler: Optional[Any] = None,
        feature_names: Optional[list[str]] = None,
        training_params: Optional[dict] = None,
        data_hash: Optional[str] = None,
    ) -> ModelMetadata:
        """
        Register and persist a trained model.
        
        Args:
            model: The trained model object
            model_name: Name of the model (e.g., "price_predictor")
            model_type: Type of model (lstm, xgboost, etc.)
            ticker: Optional ticker for ticker-specific models
            version: Optional version string (auto-generated if None)
            training_metrics: Validation/test metrics
            scaler: Optional fitted scaler for the model
            feature_names: List of feature names used
            training_params: Hyperparameters used during training
            data_hash: Hash of training data for provenance
        
        Returns:
            ModelMetadata for the registered model
        """
        async with self._model_lock:
            model_id = self._generate_model_id(model_name, model_type, ticker)
            
            # Generate version if not provided
            if version is None:
                version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            
            # Serialize model
            model_bytes = pickle.dumps({
                "model": model,
                "scaler": scaler,
                "feature_names": feature_names or [],
            })
            checksum = self._compute_checksum(model_bytes)
            
            # Create metadata
            metadata = ModelMetadata(
                model_id=model_id,
                model_name=model_name,
                model_type=model_type,
                version=version,
                ticker=ticker,
                trained_at=datetime.now(timezone.utc),
                training_data_start=training_data_start,
                training_data_end=training_data_end,
                training_samples=training_samples,
                training_params=training_params or {},
                data_hash=data_hash,
                validation_metrics=training_metrics or {},
                checksum=checksum,
                is_active=True,
            )
            
            # Save model (use already-serialized bytes for checksum consistency)
            model_path = self._get_model_path(model_id, version)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            model_path.write_bytes(model_bytes)
            
            # Save metadata
            self._save_metadata(metadata)
            
            # Cache in memory
            self._models[model_id] = LoadedModel(
                model=model,
                metadata=metadata,
                scaler=scaler,
                feature_names=feature_names or [],
            )
            self._metadata_cache[model_id] = metadata
            
            logger.info(f"Registered model: {model_id} v{version} (checksum: {checksum})")
            return metadata
    
    def _get_model_path(self, model_id: str, version: str) -> Path:
        """Get the file path for a model."""
        return self.model_dir / model_id / f"v{version}.pkl"
    
    def _save_metadata(self, metadata: ModelMetadata):
        """Save metadata to disk."""
        metadata_dir = self.model_dir / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        
        filepath = metadata_dir / f"{metadata.model_id}.json"
        with open(filepath, "w") as f:
            json.dump(metadata.to_dict(), f, indent=2, default=str)
    
    async def get_model(
        self,
        model_name: str,
        model_type: str,
        ticker: Optional[str] = None,
    ) -> Optional[LoadedModel]:
        """
        Get a loaded model from the registry.
        
        Args:
            model_name: Name of the model
            model_type: Type of model
            ticker: Optional ticker for ticker-specific models
        
        Returns:
            LoadedModel if found and loaded, None otherwise
        """
        model_id = self._generate_model_id(model_name, model_type, ticker)
        
        # Check memory cache first
        if model_id in self._models:
            return self._models[model_id]
        
        # Try to load from disk
        return await self._load_model(model_id)
    
    async def _load_model(self, model_id: str) -> Optional[LoadedModel]:
        """Load a model from disk with integrity verification."""
        metadata = self._metadata_cache.get(model_id)
        if not metadata:
            return None
        
        model_path = self._get_model_path(model_id, metadata.version)
        if not model_path.exists():
            logger.warning(f"Model file not found: {model_path}")
            return None
        
        try:
            # Read raw bytes and verify checksum BEFORE deserialisation
            raw_bytes = model_path.read_bytes()
            file_checksum = self._compute_checksum(raw_bytes)
            
            if metadata.checksum and file_checksum != metadata.checksum:
                logger.error(
                    f"Checksum mismatch for {model_id}: "
                    f"expected {metadata.checksum}, got {file_checksum}. "
                    f"Refusing to load — possible tampering."
                )
                return None
            
            # Only deserialise after checksum passes
            data = pickle.loads(raw_bytes)
            
            loaded = LoadedModel(
                model=data["model"],
                metadata=metadata,
                scaler=data.get("scaler"),
                feature_names=data.get("feature_names", []),
            )
            
            # Cache in memory
            async with self._model_lock:
                self._models[model_id] = loaded
            
            logger.info(f"Loaded model: {model_id} v{metadata.version}")
            return loaded
            
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {e}")
            return None
    
    def has_model(
        self,
        model_name: str,
        model_type: str,
        ticker: Optional[str] = None,
    ) -> bool:
        """Check if a model is registered."""
        model_id = self._generate_model_id(model_name, model_type, ticker)
        return model_id in self._metadata_cache
    
    def list_models(
        self,
        model_type: Optional[str] = None,
        ticker: Optional[str] = None,
        active_only: bool = True,
    ) -> list[ModelMetadata]:
        """List registered models with optional filtering."""
        models = list(self._metadata_cache.values())
        
        if model_type:
            models = [m for m in models if m.model_type == model_type]
        
        if ticker:
            models = [m for m in models if m.ticker == ticker]
        
        if active_only:
            models = [m for m in models if m.is_active]
        
        return models
    
    async def deactivate_model(self, model_id: str):
        """Mark a model as inactive."""
        if model_id in self._metadata_cache:
            self._metadata_cache[model_id].is_active = False
            self._save_metadata(self._metadata_cache[model_id])
            
            # Remove from memory cache
            async with self._model_lock:
                self._models.pop(model_id, None)
    
    async def preload_models(
        self,
        model_types: Optional[list[str]] = None,
    ):
        """
        Preload models into memory at startup.
        
        Args:
            model_types: Optional list of model types to preload
        """
        for metadata in self._metadata_cache.values():
            if not metadata.is_active:
                continue
            
            if model_types and metadata.model_type not in model_types:
                continue
            
            await self._load_model(metadata.model_id)
        
        logger.info(f"Preloaded {len(self._models)} models")


# Convenience function
def get_model_registry(model_dir: Optional[Path] = None) -> ModelRegistry:
    """Get the global model registry instance."""
    return ModelRegistry.get_instance(model_dir)
