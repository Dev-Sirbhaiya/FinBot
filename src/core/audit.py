"""
Audit Logger - Immutable audit trail for financial recommendations.
Critical for compliance and debugging.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AuditEntry(BaseModel):
    """Immutable audit log entry."""
    
    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str  # recommendation, model_prediction, agent_analysis, etc.
    task_id: Optional[str] = None
    ticker: Optional[str] = None
    
    # Actor info
    component: str  # agent name, model name, or service name
    version: Optional[str] = None
    
    # Event details
    action: str  # e.g., "generated_recommendation", "trained_model", "made_prediction"
    input_summary: Optional[dict[str, Any]] = None
    output_summary: Optional[dict[str, Any]] = None
    
    # Integrity
    checksum: Optional[str] = None
    parent_audit_id: Optional[str] = None  # For chaining related events
    
    # Metadata
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    def compute_checksum(self) -> str:
        """Compute SHA256 checksum of the entry for integrity verification."""
        data = self.model_dump(exclude={"checksum"})
        data_str = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(data_str.encode()).hexdigest()
    
    def finalize(self) -> "AuditEntry":
        """Finalize the entry with a checksum."""
        self.checksum = self.compute_checksum()
        return self


class AuditLogger:
    """
    Thread-safe audit logger that writes to both file and database.
    Designed for compliance with financial regulations.
    """
    
    _instance: Optional["AuditLogger"] = None
    _instance_lock = threading.Lock()
    _MAX_IN_MEMORY = 10_000  # cap in-memory entries to prevent unbounded growth
    
    def __init__(self, audit_dir: Optional[Path] = None):
        self.audit_dir = audit_dir or Path("logs/audit")
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self._entries: deque[AuditEntry] = deque(maxlen=self._MAX_IN_MEMORY)
        self._lock = threading.Lock()
    
    @classmethod
    def get_instance(cls) -> "AuditLogger":
        """Singleton access (thread-safe)."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = AuditLogger()
            return cls._instance
    
    def log(
        self,
        event_type: str,
        component: str,
        action: str,
        task_id: Optional[str] = None,
        ticker: Optional[str] = None,
        version: Optional[str] = None,
        input_summary: Optional[dict] = None,
        output_summary: Optional[dict] = None,
        parent_audit_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> AuditEntry:
        """Log an auditable event."""
        entry = AuditEntry(
            event_type=event_type,
            task_id=task_id,
            ticker=ticker,
            component=component,
            version=version,
            action=action,
            input_summary=input_summary,
            output_summary=output_summary,
            parent_audit_id=parent_audit_id,
            metadata=metadata or {},
        ).finalize()
        
        with self._lock:
            self._entries.append(entry)
            self._write_to_file(entry)
        
        logger.debug(f"Audit: {event_type}/{action} by {component}")
        return entry
    
    def _write_to_file(self, entry: AuditEntry):
        """Append entry to daily audit log file."""
        date_str = entry.timestamp.strftime("%Y-%m-%d")
        filepath = self.audit_dir / f"audit_{date_str}.jsonl"
        
        try:
            with open(filepath, "a") as f:
                f.write(entry.model_dump_json() + "\n")
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")
    
    def get_entries(
        self,
        task_id: Optional[str] = None,
        ticker: Optional[str] = None,
        event_type: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> list[AuditEntry]:
        """Query audit entries (from memory cache)."""
        with self._lock:
            entries = list(self._entries)
        
        if task_id:
            entries = [e for e in entries if e.task_id == task_id]
        if ticker:
            entries = [e for e in entries if e.ticker == ticker]
        if event_type:
            entries = [e for e in entries if e.event_type == event_type]
        if since:
            entries = [e for e in entries if e.timestamp >= since]
        
        return entries
    
    def verify_integrity(self, entry: AuditEntry) -> bool:
        """Verify the integrity of an audit entry."""
        stored_checksum = entry.checksum
        computed_checksum = entry.compute_checksum()
        return stored_checksum == computed_checksum


# Global convenience function
def audit_log(
    event_type: str,
    component: str,
    action: str,
    **kwargs,
) -> AuditEntry:
    """Convenience function for audit logging."""
    return AuditLogger.get_instance().log(
        event_type=event_type,
        component=component,
        action=action,
        **kwargs,
    )
