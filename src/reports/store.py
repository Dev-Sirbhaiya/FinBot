"""
Report Store — Immutable persistence for decision reports.

Reports are stored as JSON files, indexed by report_id.
Once finalized (checksum set), they are never modified.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.reports.snapshot import DecisionReport

logger = logging.getLogger(__name__)


class ReportStore:
    """
    Immutable, file-based report storage.

    Layout:
      data/reports/
        index.json                        ← lightweight index
        {report_id}.json                  ← full report
    """

    _instance: Optional["ReportStore"] = None
    _lock = threading.Lock()

    def __init__(self, base_dir: Optional[Path] = None):
        self._dir = base_dir or Path("data/reports")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.json"
        self._index: list[dict] = self._load_index()
        self._write_lock = threading.Lock()  # protects index mutations & file writes

    @classmethod
    def get_instance(cls) -> "ReportStore":
        with cls._lock:
            if cls._instance is None:
                cls._instance = ReportStore()
            return cls._instance

    # ── Write ─────────────────────────────────────────────────────

    def save(self, report: DecisionReport) -> str:
        """Persist an immutable report. Returns report_id."""
        if not report.checksum:
            report.finalize()

        with self._write_lock:
            path = self._dir / f"{report.report_id}.json"
            if path.exists():
                logger.warning(f"Report {report.report_id} already exists — immutable, skipping overwrite.")
                return report.report_id

            # Write full report
            path.write_text(
                report.model_dump_json(indent=2),
                encoding="utf-8",
            )

            # Update index
            entry = {
                "report_id": report.report_id,
                "ticker": report.ticker,
                "action": report.action,
                "confidence": report.confidence,
                "mode": report.mode,
                "generated_at": report.generated_at,
                "task_id": report.task_id,
                "checksum": report.checksum,
            }
            self._index.insert(0, entry)
            self._save_index()

        logger.info(f"Report saved: {report.report_id} ({report.ticker} {report.action})")
        return report.report_id

    # ── Read ──────────────────────────────────────────────────────

    def get(self, report_id: str) -> Optional[DecisionReport]:
        """Load a report by ID."""
        path = self._dir / f"{report_id}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return DecisionReport(**data)
        except Exception as e:
            logger.error(f"Failed to load report {report_id}: {e}")
            return None

    def list_reports(
        self,
        ticker: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict]:
        """List report index entries (lightweight)."""
        entries = self._index
        if ticker:
            entries = [e for e in entries if e.get("ticker", "").upper() == ticker.upper()]
        return entries[:limit]

    def verify(self, report_id: str) -> Optional[bool]:
        """Verify report integrity. Returns None if not found."""
        report = self.get(report_id)
        if not report:
            return None
        return report.verify_integrity()

    # ── Index Management ──────────────────────────────────────────

    def _load_index(self) -> list[dict]:
        if self._index_path.exists():
            try:
                return json.loads(self._index_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def _save_index(self):
        try:
            self._index_path.write_text(
                json.dumps(self._index, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            logger.error(f"Failed to save report index: {e}")
