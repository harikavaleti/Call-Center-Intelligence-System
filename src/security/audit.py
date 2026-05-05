"""
Audit Logger — Append-only timestamped record of every pipeline event.

Every pipeline event (started, completed, failed, flagged) is written to
the audit_log database table. Records are NEVER deleted or modified.

WHY APPEND-ONLY?
In regulated industries (healthcare, banking, legal), audit trails must be
tamper-proof. If records could be deleted, a bad actor could erase evidence
of compliance violations. Append-only ensures a complete, immutable history.

Events logged:
- pipeline_started: When a new call analysis begins
- pipeline_completed: When analysis finishes successfully
- pipeline_failed: When the pipeline encounters an error
- injection_detected: When prompt injection is found
- pii_redacted: When PII is removed from transcript
- flagged_for_review: When a critical compliance flag triggers supervisor review
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


class AuditLogger:
    """
    Append-only audit logger that writes to the database.
    
    Usage:
        audit = AuditLogger(db_engine)
        audit.log(call_id="abc-123", action="pipeline_started", user="app")
        audit.log(call_id="abc-123", action="pipeline_completed", 
                  details={"processing_time": 45.2})
    """
    
    def __init__(self, db_engine: Any = None):
        """
        Initialize with a SQLAlchemy engine.
        
        If db_engine is None, logs are written to Python logging only
        (useful for testing without a database).
        """
        self.db_engine = db_engine
    
    def log(
        self,
        call_id: str,
        action: str,
        user: str = "app",
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Write an audit log entry.
        
        Args:
            call_id: Unique call identifier
            action: Event type (e.g., "pipeline_started", "pipeline_completed")
            user: Who triggered the event (default: "app" for automated pipeline)
            details: Optional dict with additional context (serialized as JSON)
        """
        timestamp = datetime.now(timezone.utc)
        details_json = json.dumps(details) if details else None
        
        # Always log to Python logger
        logger.info(
            f"AUDIT | {timestamp.isoformat()} | {call_id} | {action} | {user}"
            + (f" | {details_json}" if details_json else "")
        )
        
        # Write to database if engine is available
        if self.db_engine is not None:
            try:
                self._write_to_db(call_id, action, user, timestamp, details_json)
            except Exception as e:
                logger.error(f"Failed to write audit log to database: {e}")
    
    def _write_to_db(
        self,
        call_id: str,
        action: str,
        user: str,
        timestamp: datetime,
        details_json: str | None,
    ) -> None:
        """Write audit entry to the database."""
        from src.database.connection import get_session
        from src.database.models import AuditLogEntry
        
        session = get_session(self.db_engine)
        try:
            entry = AuditLogEntry(
                call_id=call_id,
                action=action,
                user=user,
                timestamp=timestamp,
                details=details_json,
            )
            session.add(entry)
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
