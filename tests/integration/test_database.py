"""
Integration tests for database persistence layer.

Tests that all three tables work correctly: CallRecord, AuditLogEntry,
and TranscriptionCache. Uses a temporary SQLite database per test.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.database.models import Base, CallRecord, AuditLogEntry, TranscriptionCache
from src.database.connection import get_engine, init_db, get_session, session_scope


@pytest.fixture
def db_engine(tmp_path):
    """Create a fresh temporary database for each test."""
    db_path = str(tmp_path / "test_integration.db")
    engine = get_engine(db_path)
    init_db(engine)
    return engine


# =============================================================================
# CallRecord Tests
# =============================================================================

class TestCallRecordPersistence:
    def test_insert_and_retrieve(self, db_engine):
        with session_scope(db_engine) as session:
            record = CallRecord(
                call_id="int-001",
                status="completed",
                audio_filename="test.wav",
                transcript_text="Hello world",
            )
            session.add(record)
        
        with session_scope(db_engine) as session:
            result = session.query(CallRecord).filter_by(call_id="int-001").first()
            assert result is not None
            assert result.status == "completed"
            assert result.transcript_text == "Hello world"

    def test_unique_call_id_constraint(self, db_engine):
        with session_scope(db_engine) as session:
            session.add(CallRecord(call_id="dup-001", status="completed"))
        
        with pytest.raises(Exception):
            with session_scope(db_engine) as session:
                session.add(CallRecord(call_id="dup-001", status="failed"))

    def test_json_fields_stored(self, db_engine):
        summary = json.dumps({"call_purpose": "Cancel subscription"})
        qa = json.dumps({"overall_score": 3.5})
        
        with session_scope(db_engine) as session:
            session.add(CallRecord(
                call_id="json-001",
                status="completed",
                summary_json=summary,
                qa_scores_json=qa,
            ))
        
        with session_scope(db_engine) as session:
            result = session.query(CallRecord).filter_by(call_id="json-001").first()
            assert json.loads(result.summary_json)["call_purpose"] == "Cancel subscription"
            assert json.loads(result.qa_scores_json)["overall_score"] == 3.5

    def test_processed_at_auto_set(self, db_engine):
        with session_scope(db_engine) as session:
            session.add(CallRecord(call_id="time-001", status="completed"))
        
        with session_scope(db_engine) as session:
            result = session.query(CallRecord).filter_by(call_id="time-001").first()
            assert result.processed_at is not None

    def test_multiple_records(self, db_engine):
        with session_scope(db_engine) as session:
            for i in range(5):
                session.add(CallRecord(call_id=f"multi-{i:03d}", status="completed"))
        
        with session_scope(db_engine) as session:
            count = session.query(CallRecord).count()
            assert count == 5


# =============================================================================
# AuditLogEntry Tests
# =============================================================================

class TestAuditLogPersistence:
    def test_insert_and_retrieve(self, db_engine):
        with session_scope(db_engine) as session:
            entry = AuditLogEntry(
                call_id="audit-001",
                action="pipeline_started",
                user="app",
                details='{"stage": "intake"}',
            )
            session.add(entry)
        
        with session_scope(db_engine) as session:
            result = session.query(AuditLogEntry).filter_by(call_id="audit-001").first()
            assert result is not None
            assert result.action == "pipeline_started"

    def test_append_only_multiple_entries(self, db_engine):
        with session_scope(db_engine) as session:
            for action in ["started", "transcribed", "completed"]:
                session.add(AuditLogEntry(
                    call_id="audit-002",
                    action=action,
                    user="app",
                ))
        
        with session_scope(db_engine) as session:
            entries = session.query(AuditLogEntry).filter_by(call_id="audit-002").all()
            assert len(entries) == 3
            actions = [e.action for e in entries]
            assert "started" in actions
            assert "completed" in actions

    def test_timestamp_auto_set(self, db_engine):
        with session_scope(db_engine) as session:
            session.add(AuditLogEntry(call_id="ts-001", action="test", user="app"))
        
        with session_scope(db_engine) as session:
            result = session.query(AuditLogEntry).first()
            assert result.timestamp is not None

    def test_details_json_stored(self, db_engine):
        details = json.dumps({"error": "Timeout", "retry_count": 3})
        with session_scope(db_engine) as session:
            session.add(AuditLogEntry(
                call_id="det-001",
                action="failed",
                user="app",
                details=details,
            ))
        
        with session_scope(db_engine) as session:
            result = session.query(AuditLogEntry).first()
            parsed = json.loads(result.details)
            assert parsed["retry_count"] == 3


# =============================================================================
# TranscriptionCache Tests
# =============================================================================

class TestTranscriptionCachePersistence:
    def test_insert_and_retrieve_by_hash(self, db_engine):
        fake_hash = "a" * 64
        with session_scope(db_engine) as session:
            session.add(TranscriptionCache(
                audio_hash=fake_hash,
                transcription_json='{"full_text": "Hello"}',
            ))
        
        with session_scope(db_engine) as session:
            result = session.query(TranscriptionCache).filter_by(audio_hash=fake_hash).first()
            assert result is not None
            assert "Hello" in result.transcription_json

    def test_unique_hash_constraint(self, db_engine):
        fake_hash = "b" * 64
        with session_scope(db_engine) as session:
            session.add(TranscriptionCache(
                audio_hash=fake_hash,
                transcription_json='{"text": "first"}',
            ))
        
        with pytest.raises(Exception):
            with session_scope(db_engine) as session:
                session.add(TranscriptionCache(
                    audio_hash=fake_hash,
                    transcription_json='{"text": "duplicate"}',
                ))

    def test_cache_miss_returns_none(self, db_engine):
        with session_scope(db_engine) as session:
            result = session.query(TranscriptionCache).filter_by(audio_hash="nonexistent").first()
            assert result is None


# =============================================================================
# Connection Management Tests
# =============================================================================

class TestConnectionManagement:
    def test_init_db_idempotent(self, db_engine):
        """Calling init_db multiple times should not raise."""
        init_db(db_engine)
        init_db(db_engine)

    def test_session_scope_commits_on_success(self, db_engine):
        with session_scope(db_engine) as session:
            session.add(CallRecord(call_id="commit-001", status="completed"))
        
        # Verify in a new session
        with session_scope(db_engine) as session:
            assert session.query(CallRecord).filter_by(call_id="commit-001").first() is not None

    def test_session_scope_rollback_on_error(self, db_engine):
        try:
            with session_scope(db_engine) as session:
                session.add(CallRecord(call_id="rollback-001", status="completed"))
                raise ValueError("Simulated error")
        except ValueError:
            pass
        
        with session_scope(db_engine) as session:
            assert session.query(CallRecord).filter_by(call_id="rollback-001").first() is None
