"""
Unit tests for the Report Agent (src/agents/report.py).

Tests PDF generation, JSON serialization, report compilation,
and database persistence.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.agents.report import (
    compile_report,
    generate_report_json,
    generate_report_pdf,
    persist_report,
)
from src.graph.state import (
    IntakeResult,
    TranscriptionResult,
    TranscriptionSegment,
    SummaryResult,
    QAScoreResult,
    QADimensionScore,
    ComplianceFlag,
    CallReport,
    AudioProperties,
    PIIScanResult,
    ResolutionStatus,
)
from src.database.models import Base, CallRecord
from src.database.connection import get_engine, init_db, session_scope


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_intake():
    return IntakeResult(
        call_id="report-test-001",
        validation_passed=True,
        audio_properties=AudioProperties(duration_seconds=120.0, sample_rate=16000, channels=1),
        pii_scan=PIIScanResult(),
        temp_file_path="/tmp/test.wav",
        detected_format="wav",
    )


@pytest.fixture
def sample_transcript():
    return TranscriptionResult(
        call_id="report-test-001",
        segments=[
            TranscriptionSegment(text="Hello, how can I help?", start=0.0, end=2.0, speaker="Agent", confidence=0.95),
            TranscriptionSegment(text="I need to cancel.", start=2.5, end=4.0, speaker="Customer", confidence=0.9),
        ],
        full_text="Hello, how can I help? I need to cancel.",
    )


@pytest.fixture
def sample_summary():
    return SummaryResult(
        call_id="report-test-001",
        call_purpose="Customer wants to cancel subscription",
        key_discussion_points=["Cancellation request", "Retention offer"],
        action_items=[],
        resolution_status=ResolutionStatus.RESOLVED,
        sentiment_trajectory="Frustrated → Satisfied",
        entities=[],
    )


@pytest.fixture
def sample_qa():
    return QAScoreResult(
        call_id="report-test-001",
        overall_score=3.5,
        dimensions=[
            QADimensionScore(dimension="professionalism", score=4, justification="Good greeting"),
            QADimensionScore(dimension="empathy", score=3, justification="Adequate"),
            QADimensionScore(dimension="problem_resolution", score=4, justification="Resolved"),
            QADimensionScore(dimension="compliance", score=3, justification="Standard"),
            QADimensionScore(dimension="communication_clarity", score=3, justification="Clear"),
        ],
        compliance_flags=[],
    )


@pytest.fixture
def sample_qa_with_flags():
    return QAScoreResult(
        call_id="report-test-001",
        overall_score=2.5,
        dimensions=[
            QADimensionScore(dimension="professionalism", score=3, justification="OK"),
            QADimensionScore(dimension="empathy", score=2, justification="Lacking"),
            QADimensionScore(dimension="problem_resolution", score=3, justification="OK"),
            QADimensionScore(dimension="compliance", score=1, justification="Violation"),
            QADimensionScore(dimension="communication_clarity", score=3, justification="OK"),
        ],
        compliance_flags=[
            ComplianceFlag(
                description="Agent did not verify identity",
                severity="high",
                timestamp_ref="01:15-01:30",
            ),
        ],
    )


@pytest.fixture
def db_engine(tmp_path):
    """Create a temporary database for testing."""
    db_path = str(tmp_path / "test_report.db")
    engine = get_engine(db_path)
    init_db(engine)
    return engine


# =============================================================================
# compile_report Tests
# =============================================================================

class TestCompileReport:
    def test_assembles_all_fields(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report(
            call_id="report-test-001",
            intake=sample_intake,
            transcription=sample_transcript,
            summary=sample_summary,
            qa_scores=sample_qa,
        )
        assert report.call_id == "report-test-001"
        assert report.status == "completed"
        assert report.intake is not None
        assert report.transcription is not None
        assert report.summary is not None
        assert report.qa_scores is not None

    def test_call_id_propagated(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report(
            call_id="unique-id-123",
            intake=sample_intake,
            transcription=sample_transcript,
            summary=sample_summary,
            qa_scores=sample_qa,
        )
        assert report.call_id == "unique-id-123"

    def test_handles_none_summary(self, sample_intake, sample_transcript):
        report = compile_report(
            call_id="test",
            intake=sample_intake,
            transcription=sample_transcript,
            summary=None,
            qa_scores=None,
        )
        assert report.summary is None
        assert report.qa_scores is None

    def test_custom_status(self, sample_intake, sample_transcript):
        report = compile_report(
            call_id="test",
            intake=sample_intake,
            transcription=sample_transcript,
            summary=None,
            qa_scores=None,
            status="flagged_for_review",
        )
        assert report.status == "flagged_for_review"

    def test_processed_at_set(self, sample_intake, sample_transcript):
        report = compile_report(
            call_id="test",
            intake=sample_intake,
            transcription=sample_transcript,
            summary=None,
            qa_scores=None,
        )
        assert report.processed_at is not None


# =============================================================================
# PDF Generation Tests
# =============================================================================

class TestGenerateReportPDF:
    def test_returns_pdf_bytes(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report("test", sample_intake, sample_transcript, sample_summary, sample_qa)
        pdf_bytes = generate_report_pdf(report)
        assert isinstance(pdf_bytes, bytes)
        assert len(pdf_bytes) > 0

    def test_pdf_starts_with_magic_bytes(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report("test", sample_intake, sample_transcript, sample_summary, sample_qa)
        pdf_bytes = generate_report_pdf(report)
        assert pdf_bytes[:5] == b"%PDF-"

    def test_pdf_without_summary(self, sample_intake, sample_transcript):
        report = compile_report("test", sample_intake, sample_transcript, None, None)
        pdf_bytes = generate_report_pdf(report)
        assert pdf_bytes[:5] == b"%PDF-"

    def test_pdf_with_compliance_flags(self, sample_intake, sample_transcript, sample_summary, sample_qa_with_flags):
        report = compile_report("test", sample_intake, sample_transcript, sample_summary, sample_qa_with_flags)
        pdf_bytes = generate_report_pdf(report)
        assert pdf_bytes[:5] == b"%PDF-"
        assert len(pdf_bytes) > 100


# =============================================================================
# JSON Generation Tests
# =============================================================================

class TestGenerateReportJSON:
    def test_returns_valid_json(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report("test", sample_intake, sample_transcript, sample_summary, sample_qa)
        json_str = generate_report_json(report)
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_contains_call_id(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report("json-test", sample_intake, sample_transcript, sample_summary, sample_qa)
        json_str = generate_report_json(report)
        assert '"call_id"' in json_str
        assert "json-test" in json_str

    def test_contains_summary(self, sample_intake, sample_transcript, sample_summary, sample_qa):
        report = compile_report("test", sample_intake, sample_transcript, sample_summary, sample_qa)
        json_str = generate_report_json(report)
        assert '"summary"' in json_str
        assert "cancel" in json_str.lower()

    def test_json_without_summary(self, sample_intake, sample_transcript):
        report = compile_report("test", sample_intake, sample_transcript, None, None)
        json_str = generate_report_json(report)
        parsed = json.loads(json_str)
        assert parsed["summary"] is None


# =============================================================================
# Database Persistence Tests
# =============================================================================

class TestPersistReport:
    def test_persists_to_database(self, sample_intake, sample_transcript, sample_summary, sample_qa, db_engine):
        report = compile_report("persist-001", sample_intake, sample_transcript, sample_summary, sample_qa)
        persist_report(report, db_engine)
        
        with session_scope(db_engine) as session:
            record = session.query(CallRecord).filter_by(call_id="persist-001").first()
            assert record is not None
            assert record.status == "completed"

    def test_persisted_fields(self, sample_intake, sample_transcript, sample_summary, sample_qa, db_engine):
        report = compile_report("persist-002", sample_intake, sample_transcript, sample_summary, sample_qa)
        persist_report(report, db_engine)
        
        with session_scope(db_engine) as session:
            record = session.query(CallRecord).filter_by(call_id="persist-002").first()
            assert record.transcript_text is not None
            assert record.summary_json is not None
            assert record.qa_scores_json is not None
            assert record.report_json is not None

    def test_persisted_report_json_valid(self, sample_intake, sample_transcript, sample_summary, sample_qa, db_engine):
        report = compile_report("persist-003", sample_intake, sample_transcript, sample_summary, sample_qa)
        persist_report(report, db_engine)
        
        with session_scope(db_engine) as session:
            record = session.query(CallRecord).filter_by(call_id="persist-003").first()
            parsed = json.loads(record.report_json)
            assert parsed["call_id"] == "persist-003"
