"""
SQLAlchemy ORM Models — Three tables for persistence.

WHY THREE SEPARATE TABLES?
Each table serves a different access pattern:
- CallRecord: Primary analysis results, queried by call_id
- TranscriptionCache: SHA-256 hash → JSON, queried on every upload for cache hits
- AuditLogEntry: Append-only event log, queried in descending timestamp order

Separating them allows each table to have its own indexes optimized
for its query pattern, and schema changes to one don't affect others.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, Integer, String, Text, DateTime, Index
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class CallRecord(Base):
    """
    Stores the complete analysis result for each processed call.
    
    One row per call. Contains the transcript, summary JSON, QA scores JSON,
    and the full report JSON. Persists across restarts.
    """
    __tablename__ = "call_records"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String(36), unique=True, nullable=False, index=True)
    status = Column(String(50), nullable=False, default="completed")
    audio_filename = Column(String(255), nullable=True)
    input_source = Column(String(20), nullable=True, default="upload")  # "upload" or "microphone"
    transcript_text = Column(Text, nullable=True)
    summary_json = Column(Text, nullable=True)
    qa_scores_json = Column(Text, nullable=True)
    report_json = Column(Text, nullable=True)
    processed_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    trace_id = Column(String(255), nullable=True)
    
    def __repr__(self) -> str:
        return f"<CallRecord(call_id={self.call_id}, status={self.status})>"


class AuditLogEntry(Base):
    """
    Append-only audit log for every pipeline event.
    
    Records are NEVER deleted or modified. This ensures a tamper-proof
    audit trail for regulatory compliance. Every event (started, completed,
    failed, flagged) is permanently recorded.
    """
    __tablename__ = "audit_log"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String(36), nullable=True, index=True)
    action = Column(String(100), nullable=False)
    user = Column(String(100), nullable=False, default="app")
    timestamp = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    details = Column(Text, nullable=True)
    
    def __repr__(self) -> str:
        return f"<AuditLogEntry(call_id={self.call_id}, action={self.action})>"


class TranscriptionCache(Base):
    """
    SHA-256 audio hash → cached transcription result.
    
    WHY THIS TABLE?
    At 5,000 calls/day, supervisors re-upload the same call for review.
    Without caching, every re-upload triggers a fresh Whisper inference
    (1-10 minutes of CPU time). With caching, identical audio bytes
    return the stored transcription in milliseconds.
    
    The hash is computed from the raw audio bytes using SHA-256.
    The transcription_json stores the full TranscriptionResult serialized.
    """
    __tablename__ = "transcription_cache"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    audio_hash = Column(String(64), unique=True, nullable=False, index=True)
    transcription_json = Column(Text, nullable=False)
    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    
    def __repr__(self) -> str:
        return f"<TranscriptionCache(hash={self.audio_hash[:12]}...)>"
