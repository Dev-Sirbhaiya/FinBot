"""
Response Archive - Persistent disk cache for raw API responses.

Stores raw responses from external APIs (news, prices, filings, LLM calls)
in a content-addressed archive so that past analyses can be reproduced
exactly.  Unlike the Redis TTL cache (which serves performance), this
archive never expires — it provides a permanent audit trail.

Design:
- Content-addressed: key = sha256(provider + query + params)
- Stored as gzipped JSON in data/response_archive/
- Indexed by a lightweight SQLite-free manifest (JSONL)
- Thread-safe for concurrent writes
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ResponseArchive:
    """
    Content-addressed persistent store for raw API responses.

    Every external API call can be archived here so that results
    are reproducible.  The archive is append-only and never expires.
    """

    _instance: Optional["ResponseArchive"] = None
    _instance_lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._dir = data_dir or Path("data/response_archive")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self._dir / "manifest.jsonl"
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls, data_dir: Optional[Path] = None) -> "ResponseArchive":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = ResponseArchive(data_dir)
            return cls._instance

    def store(
        self,
        provider: str,
        query: str,
        response: Any,
        params: Optional[Dict[str, Any]] = None,
        ticker: Optional[str] = None,
    ) -> str:
        """
        Archive a raw API response.

        Args:
            provider: Source identifier (e.g., "yfinance", "newsapi", "claude")
            query: The query/endpoint that was called
            response: The raw response data (must be JSON-serializable)
            params: Optional request parameters
            ticker: Optional associated ticker

        Returns:
            The content hash key that can be used to retrieve the response
        """
        # Build the content key
        key_material = json.dumps(
            {"provider": provider, "query": query, "params": params or {}},
            sort_keys=True,
        )
        content_hash = hashlib.sha256(key_material.encode()).hexdigest()[:20]

        # Build the archive entry
        entry = {
            "content_hash": content_hash,
            "provider": provider,
            "query": query,
            "params": params or {},
            "ticker": ticker,
            "archived_at": datetime.now(timezone.utc).isoformat(),
        }

        # Store the response as gzipped JSON
        response_path = self._dir / f"{content_hash}.json.gz"

        with self._lock:
            try:
                # Only write if not already archived (content-addressed)
                if not response_path.exists():
                    serialized = json.dumps(response, default=str).encode("utf-8")
                    with gzip.open(response_path, "wb") as f:
                        f.write(serialized)

                    # Append to manifest
                    with open(self._manifest_path, "a") as f:
                        f.write(json.dumps(entry) + "\n")

                    logger.debug(
                        f"Archived {provider}:{query} → {content_hash}"
                    )
                else:
                    logger.debug(f"Already archived: {content_hash}")

            except Exception as e:
                logger.warning(f"Failed to archive response: {e}")

        return content_hash

    def retrieve(self, content_hash: str) -> Optional[Any]:
        """
        Retrieve an archived response by its content hash.

        Returns None if not found.
        """
        response_path = self._dir / f"{content_hash}.json.gz"
        if not response_path.exists():
            return None

        try:
            with gzip.open(response_path, "rb") as f:
                data = json.loads(f.read().decode("utf-8"))
            return data
        except Exception as e:
            logger.warning(f"Failed to retrieve {content_hash}: {e}")
            return None

    def lookup(
        self,
        provider: str,
        query: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """
        Look up an archived response by provider + query + params.

        Computes the content hash and retrieves if it exists.
        """
        key_material = json.dumps(
            {"provider": provider, "query": query, "params": params or {}},
            sort_keys=True,
        )
        content_hash = hashlib.sha256(key_material.encode()).hexdigest()[:20]
        return self.retrieve(content_hash)

    def get_manifest_entries(
        self,
        provider: Optional[str] = None,
        ticker: Optional[str] = None,
        last_n: int = 100,
    ) -> list[Dict[str, Any]]:
        """List manifest entries, optionally filtered."""
        if not self._manifest_path.exists():
            return []

        entries = []
        try:
            for line in reversed(self._manifest_path.read_text().splitlines()):
                if not line.strip():
                    continue
                entry = json.loads(line)
                if provider and entry.get("provider") != provider:
                    continue
                if ticker and entry.get("ticker") != ticker:
                    continue
                entries.append(entry)
                if len(entries) >= last_n:
                    break
        except Exception as e:
            logger.warning(f"Failed to read manifest: {e}")

        return entries

    def archive_size_mb(self) -> float:
        """Get total archive size in MB."""
        total = sum(f.stat().st_size for f in self._dir.glob("*.json.gz"))
        return round(total / (1024 * 1024), 2)


# ── Convenience ──────────────────────────────────────────────────

def get_response_archive() -> ResponseArchive:
    """Get the global response archive."""
    return ResponseArchive.get_instance()
