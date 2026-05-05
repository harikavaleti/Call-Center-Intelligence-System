"""
Unit tests for Pydantic data models defined in src/graph/state.py.

These tests verify that the 14 Pydantic models enforce their constraints:
- TranscriptionSegment.confidence must be 0.0-1.0
- QADimensionScore.score must be 1-5
- QAScoreResult.overall_score must be 1.0-5.0
- ResolutionStatus enum has exactly 3 values
- Models serialize to JSON correctly

WHY TEST MODELS?
Pydantic validation is the guardrail between pipeline stages. If a model
accepts invalid data, that bad data propagates through the entire pipeline.
These tests prove the guardrails work.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.graph.state import (
    ActionItem,
    AudioInput,
    AudioProperties,
    CallReport,
    ComplianceFlag,
    Entity,
    IntakeResult,
    PIIScanResult,
    PipelineState,
    QADimensionScore,
    QAScoreResult,
    ResolutionStatus,
    SummaryResult,
    TranscriptionResult,
    TranscriptionSegment,
)


# =============================================================================
# TranscriptionSegment Validation Tests
# =============================================================================

class TestTranscriptionSegment:
    """Test confidence score constraints on TranscriptionSegment."""

    def test_valid_segment(self):
        """A segment with valid confidence (0.0-1.0) should be created."""
        seg = TranscriptionSegment(
            text="Hello, how can I help?",
            start=0.0,
            end=3.5,
            speaker="Agent",
            confidence=0.85,
        )
        assert seg.confidence == 0.85
        assert seg.speaker == "Agent"

    def test_confidence_at_zero(self):
        """Confidence of exactly 0.0 should be valid (boundary)."""
        seg = TranscriptionSegment(text="test", start=0.0, end=1.0, confidence=0.0)
        assert seg.confidence == 0.0

    def test_confidence_at_one(self):
        """Confidence of exactly 1.0 should be valid (boundary)."""
        seg = TranscriptionSegment(text="test", start=0.0, end=1.0, confidence=1.0)
        assert seg.confidence == 1.0

    def test_confidence_above_one_raises_error(self):
        """Confidence > 1.0 should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            TranscriptionSegment(text="test", start=0.0, end=1.0, confidence=1.5)
        assert "less than or equal to 1" in str(exc_info.value).lower()

    def test_confidence_below_zero_raises_error(self):
        """Confidence < 0.0 should raise ValidationError."""
        with pytest.raises(ValidationError):
            TranscriptionSegment(text="test", start=0.0, end=1.0, confidence=-0.1)

    def test_default_speaker_is_unknown(self):
        """Default speaker should be 'Unknown'."""
        seg = TranscriptionSegment(text="test", start=0.0, end=1.0)
        assert seg.speaker == "Unknown"

    def test_default_confidence_is_zero(self):
        """Default confidence should be 0.0."""
        seg = TranscriptionSegment(text="test", start=0.0, end=1.0)
        assert seg.confidence == 0.0


# =============================================================================
# QADimensionScore Validation Tests
# =============================================================================

class TestQADimensionScore:
    """Test score constraints on QADimensionScore."""

    def test_valid_score(self):
        """A score of 1-5 should be valid."""
        score = QADimensionScore(
            dimension="Professionalism",
            score=4,
            justification="Good greeting at 00:05",
        )
        assert score.score == 4

    def test_score_at_minimum(self):
        """Score of exactly 1 should be valid (boundary)."""
        score = QADimensionScore(dimension="Test", score=1, justification="Poor")
        assert score.score == 1

    def test_score_at_maximum(self):
        """Score of exactly 5 should be valid (boundary)."""
        score = QADimensionScore(dimension="Test", score=5, justification="Excellent")
        assert score.score == 5

    def test_score_zero_raises_error(self):
        """Score of 0 should raise ValidationError (minimum is 1)."""
        with pytest.raises(ValidationError):
            QADimensionScore(dimension="Test", score=0, justification="Invalid")

    def test_score_six_raises_error(self):
        """Score of 6 should raise ValidationError (maximum is 5)."""
        with pytest.raises(ValidationError):
            QADimensionScore(dimension="Test", score=6, justification="Invalid")

    def test_score_negative_raises_error(self):
        """Negative score should raise ValidationError."""
        with pytest.raises(ValidationError):
            QADimensionScore(dimension="Test", score=-1, justification="Invalid")


# =============================================================================
# QAScoreResult Validation Tests
# =============================================================================

class TestQAScoreResult:
    """Test overall_score constraints on QAScoreResult."""

    def _make_dimensions(self, score: int = 3) -> list[QADimensionScore]:
        """Helper to create 5 dimension scores."""
        dims = ["Professionalism", "Empathy", "Problem Resolution", "Compliance", "Communication Clarity"]
        return [
            QADimensionScore(dimension=d, score=score, justification=f"Score {score}")
            for d in dims
        ]

    def test_valid_overall_score(self):
        """Overall score of 3.5 should be valid."""
        result = QAScoreResult(
            dimensions=self._make_dimensions(3),
            overall_score=3.0,
        )
        assert result.overall_score == 3.0

    def test_overall_score_at_minimum(self):
        """Overall score of exactly 1.0 should be valid."""
        result = QAScoreResult(
            dimensions=self._make_dimensions(1),
            overall_score=1.0,
        )
        assert result.overall_score == 1.0

    def test_overall_score_at_maximum(self):
        """Overall score of exactly 5.0 should be valid."""
        result = QAScoreResult(
            dimensions=self._make_dimensions(5),
            overall_score=5.0,
        )
        assert result.overall_score == 5.0

    def test_overall_score_below_one_raises_error(self):
        """Overall score < 1.0 should raise ValidationError."""
        with pytest.raises(ValidationError):
            QAScoreResult(
                dimensions=self._make_dimensions(1),
                overall_score=0.5,
            )

    def test_overall_score_above_five_raises_error(self):
        """Overall score > 5.0 should raise ValidationError."""
        with pytest.raises(ValidationError):
            QAScoreResult(
                dimensions=self._make_dimensions(5),
                overall_score=5.5,
            )


# =============================================================================
# ResolutionStatus Enum Tests
# =============================================================================

class TestResolutionStatus:
    """Test the ResolutionStatus enum."""

    def test_resolved_value(self):
        assert ResolutionStatus.RESOLVED == "resolved"

    def test_unresolved_value(self):
        assert ResolutionStatus.UNRESOLVED == "unresolved"

    def test_escalated_value(self):
        assert ResolutionStatus.ESCALATED == "escalated"

    def test_enum_has_three_values(self):
        assert len(ResolutionStatus) == 3

    def test_enum_is_string(self):
        """StrEnum values should be usable as strings."""
        assert isinstance(ResolutionStatus.RESOLVED, str)


# =============================================================================
# Model Serialization Tests
# =============================================================================

class TestModelSerialization:
    """Test that models serialize to JSON correctly."""

    def test_audio_properties_defaults(self):
        """AudioProperties should have sensible defaults."""
        props = AudioProperties()
        assert props.duration_seconds == 0.0
        assert props.sample_rate == 0
        assert props.channels == 0
        assert props.format == "unknown"

    def test_pii_scan_defaults(self):
        """PIIScanResult should default to no PII detected."""
        scan = PIIScanResult()
        assert scan.pii_detected is False
        assert scan.pii_fields == []
        assert scan.pii_types == []

    def test_compliance_flag_creation(self):
        """ComplianceFlag should store all fields."""
        flag = ComplianceFlag(
            description="No identity verification",
            severity="high",
            timestamp_ref="02:15-02:45",
        )
        assert flag.severity == "high"
        assert "02:15" in flag.timestamp_ref

    def test_action_item_defaults(self):
        """ActionItem should default owner to 'Agent'."""
        item = ActionItem(description="Process refund")
        assert item.owner == "Agent"
        assert item.deadline is None

    def test_entity_creation(self):
        """Entity should store name, type, and context."""
        entity = Entity(name="Acme Corp", type="company", context="Customer's employer")
        assert entity.name == "Acme Corp"

    def test_call_report_json_serialization(self):
        """CallReport should serialize to JSON."""
        report = CallReport(call_id="test-123")
        json_str = report.model_dump_json()
        assert '"call_id"' in json_str
        assert "test-123" in json_str

    def test_intake_result_json_serialization(self):
        """IntakeResult should serialize to JSON."""
        result = IntakeResult(
            call_id="test-456",
            validation_passed=True,
        )
        json_str = result.model_dump_json()
        assert '"validation_passed"' in json_str
        assert "true" in json_str.lower()

    def test_summary_result_requires_key_points(self):
        """SummaryResult requires at least 1 key_discussion_point."""
        with pytest.raises(ValidationError):
            SummaryResult(
                call_purpose="Test",
                key_discussion_points=[],  # Empty — should fail min_length=1
                resolution_status=ResolutionStatus.RESOLVED,
            )

    def test_summary_result_valid(self):
        """SummaryResult with valid data should be created."""
        result = SummaryResult(
            call_purpose="Customer called about billing",
            key_discussion_points=["Discussed charge", "Verified identity"],
            resolution_status=ResolutionStatus.RESOLVED,
        )
        assert result.call_purpose == "Customer called about billing"
        assert len(result.key_discussion_points) == 2
