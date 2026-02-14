"""
Config Routes - Data source management and system configuration.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException

from config.settings import (
    CONFIG_DIR,
    get_datasource_settings,
    load_data_sources_config,
)
from src.api.schemas import DataSourceInfo, DataSourceListResponse, DataSourceToggleBody

logger = logging.getLogger(__name__)

router = APIRouter()

# Lock for serializing YAML config read-modify-write operations
_config_write_lock = asyncio.Lock()


def _get_source_list() -> list[DataSourceInfo]:
    """Build list of data sources from config + env keys."""
    config = load_data_sources_config()
    ds_settings = get_datasource_settings()

    sources = []

    # Map env key names to settings attributes
    key_mapping = {
        "newsapi": "newsapi_key",
        "finnhub": "finnhub_api_key",
        "reddit": "reddit_client_id",
        "alpha_vantage": "alpha_vantage_api_key",
        "polygon": "polygon_api_key",
        "twelve_data": "twelve_data_api_key",
        "iex_cloud": "iex_cloud_api_key",
        "tiingo": "tiingo_api_key",
        "fmp": "fmp_api_key",
        "fred": "fred_api_key",
        "quandl": "quandl_api_key",
    }

    for category, category_sources in config.items():
        if not isinstance(category_sources, dict):
            continue
        for source_name, source_config in category_sources.items():
            if not isinstance(source_config, dict):
                continue

            requires_key = source_config.get("requires_key", False)
            env_key_name = source_config.get("env_key", "")

            # Check if API key is configured
            has_key = True
            if requires_key:
                # Try to match env key to settings
                setting_attr = key_mapping.get(source_name)
                if setting_attr:
                    has_key = getattr(ds_settings, setting_attr, None) is not None
                else:
                    has_key = False

            sources.append(DataSourceInfo(
                name=source_name,
                category=category,
                enabled=source_config.get("enabled", False),
                requires_key=requires_key,
                has_key=has_key,
                priority=source_config.get("priority", 99),
                rate_limit=str(source_config.get("rate_limit", "")),
            ))

    return sources


@router.get(
    "/config/data-sources",
    response_model=DataSourceListResponse,
    summary="List all data sources with status",
)
async def list_data_sources():
    """List all configured data sources with their enabled/disabled status."""
    sources = _get_source_list()
    return DataSourceListResponse(sources=sources)


@router.put(
    "/config/data-sources/{source_name}",
    summary="Enable or disable a data source",
)
async def toggle_data_source(source_name: str, body: DataSourceToggleBody):
    """Enable or disable a specific data source in the YAML config."""
    config_path = CONFIG_DIR / "data_sources.yaml"
    if not config_path.exists():
        raise HTTPException(status_code=500, detail="Data sources config not found")

    config = load_data_sources_config()

    # Find and update the source
    found = False
    for category, category_sources in config.items():
        if not isinstance(category_sources, dict):
            continue
        if source_name in category_sources:
            category_sources[source_name]["enabled"] = body.enabled
            found = True
            break

    if not found:
        raise HTTPException(status_code=404, detail=f"Data source '{source_name}' not found")

    # Write back (under lock to prevent concurrent read-modify-write races)
    try:
        async with _config_write_lock:
            # Re-read inside lock to pick up any concurrent changes
            fresh_config = load_data_sources_config()
            found_inner = False
            for cat, cat_sources in fresh_config.items():
                if not isinstance(cat_sources, dict):
                    continue
                if source_name in cat_sources:
                    cat_sources[source_name]["enabled"] = body.enabled
                    found_inner = True
                    break
            if not found_inner:
                raise HTTPException(status_code=404, detail=f"Data source '{source_name}' not found")
            with open(config_path, "w") as f:
                yaml.safe_dump(fresh_config, f, default_flow_style=False, sort_keys=False)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update config: {e}")

    return {"source": source_name, "enabled": body.enabled, "message": "Updated successfully"}


@router.get(
    "/config/llm-status",
    summary="Get LLM provider status",
)
async def llm_status():
    """Check which LLM providers are configured and healthy."""
    from src.llm.fallback_chain import FallbackLLM

    llm = FallbackLLM()
    try:
        health = await llm.health_check()
    except Exception:
        health = {}
    finally:
        # H15: Always close to release connection pools (e.g. Ollama httpx client)
        await llm.close()

    return {
        "providers": llm.provider_names,
        "health": health,
        "fallback_chain": llm.provider_names,
    }
