"""
Unit tests for the QA Scoring Agent (src/agents/qa_scoring.py).

All tests use MOCKED LLM — no real API keys needed.

CRITICAL TEST: test_deterministic_score_overrides_llm
The LLM returns overall_score=3.0 but all 5 dimensions are 5/5.
The deterministic formula should compute 5.0 and OVERRIDE the LLM's value.
This is the most important test in the entire project — it proves
the system produces auditable, reproducible scores.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.agents.qa_scoring import (
    DIMENSION_WEIGHTS,
    QAScoringError,
    compute_weighted_score,
    run_qa_scoring,
)
from src.graph.state import (
    TranscriptionResult,
    TranscriptionSegment,
    SummaryResult,
    QAScoreResult,
    QADimensionScore,
    ComplianceFlag,
    ResolutionStatus,
)


# =============================================================================
# Helpers
# =============================================================================

def _make_transcript(call_id: str = "test-qa-001") -> TranscriptionResult:
    """Create a sample transcript."""
    return TranscriptionResult(
        call_id=call_id,
        segments=[
            TranscriptionSegment(
                text="Thank you for calling, how can I help?",
                start=0.0, end=3.0, speaker="Agent", confidence=0.95,
            ),
            TranscriptionSegment(
                text="I need to cancel my subscription.",
                start=3.5, end=6.0, speaker="Customer", confidence=0.9,
            ),
        ],
        full_text="Thank you for calling, how can I help? I need to cancel my subscription.",
    )


def _make_summary(call_id: str = "test-qa-001") -> SummaryResult:
    """Create a sample summary."""
    return SummaryResult(
        call_id=call_id,
        call_purpose="Customer wants to cancel subscription.",
        key_discussion_points=["Subscription cancellation request"],
        action_items=[],
        resolution_status=ResolutionStatus.RESOLVED,
        sentiment_trajectory="Frustrated → Neutral",
        entities=[],
    )


def _make_qa_result(
    overall_score: float = 3.0,
    prof: int = 3,
    empathy: int = 3,
    resolution: int = 3,
    compliance: int = 3,
    clarity: int = 3,
    flags: list | None = None,
) -> QAScoreResult:
    """Create a QAScoreResult with specified scores."""
    return QAScoreResult(
        call_id="",
        overall_score=overall_score,
        dimensions=[
            QADimensionScore(
                dimension="professionalism", score=prof, justification="Professional greeting at 00:00."
            ),
            QADimensionScore(
                dimension="empathy", score=empathy, justification="Acknowledged customer's concern."
            ),
            QADimensionScore(
                dimension="problem_resolution", score=resolution, justification="Addressed the cancellation request."
            ),
            QADimensionScore(
                dimension="compliance", score=compliance, justification="Followed standard procedures."
            ),
            QADimensionScore(
                dimension="communication_clarity", score=clarity, justification="Clear and concise communication."
            ),
        ],
        compliance_flags=flags or [],
    )


# =============================================================================
# Dimension Weights Tests
# =============================================================================

class TestDimensionWeights:
    """Test that dimension weights are correctly configured."""

    def test_weights_sum_to_one(self):
        """All weights must sum to exactly 1.0."""
        total = sum(DIMENSION_WEIGHTS.values())
        assert abs(total - 1.0) < 0.001, f"Weights sum to {total}, expected 1.0"

    def test_five_dimensions(self):
        """Must have exactly 5 dimensions."""
        assert len(DIMENSION_WEIGHTS) == 5

    def test_problem_resolution_is_heaviest(self):
        """Problem Resolution should have the highest weight (30%)."""
        assert DIMENSION_WEIGHTS["problem_resolution"] == 0.30
        assert DIMENSION_WEIGHTS["problem_resolution"] == max(DIMENSION_WEIGHTS.values())

    def test_expected_weights(self):
        """Verify all expected weights."""
        assert DIMENSION_WEIGHTS["professionalism"] == 0.15
        assert DIMENSION_WEIGHTS["empathy"] == 0.20
        assert DIMENSION_WEIGHTS["problem_resolution"] == 0.30
        assert DIMENSION_WEIGHTS["compliance"] == 0.20
        assert DIMENSION_WEIGHTS["communication_clarity"] == 0.15


# =============================================================================
# Deterministic Score Computation Tests
# =============================================================================

class TestComputeWeightedScore:
    """Test the deterministic weighted score formula."""

    def test_all_fives_equals_five(self):
        """All dimensions at 5 should produce overall 5.0."""
        dims = {
            "professionalism": QADimensionScore(dimension="professionalism", score=5, justification="Perfect"),
            "empathy": QADimensionScore(dimension="empathy", score=5, justification="Perfect"),
            "problem_resolution": QADimensionScore(dimension="problem_resolution", score=5, justification="Perfect"),
            "compliance": QADimensionScore(dimension="compliance", score=5, justification="Perfect"),
            "communication_clarity": QADimensionScore(dimension="communication_clarity", score=5, justification="Perfect"),
        }
        assert compute_weighted_score(dims) == 5.0

    def test_all_ones_equals_one(self):
        """All dimensions at 1 should produce overall 1.0."""
        dims = {
            "professionalism": QADimensionScore(dimension="professionalism", score=1, justification="Terrible"),
            "empathy": QADimensionScore(dimension="empathy", score=1, justification="Terrible"),
            "problem_resolution": QADimensionScore(dimension="problem_resolution", score=1, justification="Terrible"),
            "compliance": QADimensionScore(dimension="compliance", score=1, justification="Terrible"),
            "communication_clarity": QADimensionScore(dimension="communication_clarity", score=1, justification="Terrible"),
        }
        assert compute_weighted_score(dims) == 1.0

    def test_all_threes_equals_three(self):
        """All dimensions at 3 should produce overall 3.0."""
        dims = {
            "professionalism": QADimensionScore(dimension="professionalism", score=3, justification="OK"),
            "empathy": QADimensionScore(dimension="empathy", score=3, justification="OK"),
            "problem_resolution": QADimensionScore(dimension="problem_resolution", score=3, justification="OK"),
            "compliance": QADimensionScore(dimension="compliance", score=3, justification="OK"),
            "communication_clarity": QADimensionScore(dimension="communication_clarity", score=3, justification="OK"),
        }
        assert compute_weighted_score(dims) == 3.0

    def test_weighted_calculation(self):
        """Verify the weighted formula with mixed scores."""
        dims = {
            "professionalism": QADimensionScore(dimension="professionalism", score=4, justification="Good"),      # 4 * 0.15 = 0.60
            "empathy": QADimensionScore(dimension="empathy", score=5, justification="Excellent"),          # 5 * 0.20 = 1.00
            "problem_resolution": QADimensionScore(dimension="problem_resolution", score=3, justification="OK"),      # 3 * 0.30 = 0.90
            "compliance": QADimensionScore(dimension="compliance", score=2, justification="Issues"),          # 2 * 0.20 = 0.40
            "communication_clarity": QADimensionScore(dimension="communication_clarity", score=4, justification="Good"), # 4 * 0.15 = 0.60
        }
        # Expected: 0.60 + 1.00 + 0.90 + 0.40 + 0.60 = 3.50
        assert compute_weighted_score(dims) == 3.5

    def test_result_is_rounded(self):
        """Score should be rounded to 2 decimal places."""
        dims = {
            "professionalism": QADimensionScore(dimension="professionalism", score=3, justification="OK"),
            "empathy": QADimensionScore(dimension="empathy", score=4, justification="Good"),
            "problem_resolution": QADimensionScore(dimension="problem_resolution", score=3, justification="OK"),
            "compliance": QADimensionScore(dimension="compliance", score=4, justification="Good"),
            "communication_clarity": QADimensionScore(dimension="communication_clarity", score=3, justification="OK"),
        }
        result = compute_weighted_score(dims)
        assert result == round(result, 2)

    def test_empty_dimensions(self):
        """Empty dimensions should return 1.0 (clamped minimum)."""
        # compute_weighted_score uses max(1.0, ...) so empty input returns 1.0
        assert compute_weighted_score({}) == 1.0


# =============================================================================
# CRITICAL TEST: Deterministic Override
# =============================================================================

class TestDeterministicOverride:
    """
    THE MOST IMPORTANT TESTS IN THE PROJECT.
    
    These prove that the LLM's overall_score is ALWAYS discarded
    and replaced with our deterministic weighted formula.
    """

    @patch("src.agents.qa_scoring.get_llm")
    def test_deterministic_score_overrides_llm(self, mock_get_llm):
        """
        CRITICAL: LLM returns overall_score=3.0 but all dimensions are 5/5.
        Our formula should compute 5.0 and OVERRIDE the LLM's value.
        """
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        
        # LLM returns wrong overall_score (3.0) but perfect dimension scores (all 5)
        llm_result = _make_qa_result(overall_score=3.0, prof=5, empathy=5, resolution=5, compliance=5, clarity=5)
        mock_structured.invoke.return_value = llm_result
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        result = run_qa_scoring(transcript, summary)
        
        # The deterministic score should be 5.0, NOT the LLM's 3.0
        assert result.overall_score == 5.0

    @patch("src.agents.qa_scoring.get_llm")
    def test_deterministic_score_overrides_inflated_llm(self, mock_get_llm):
        """LLM returns overall_score=5.0 but all dimensions are 1/5. Should be 1.0."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        
        llm_result = _make_qa_result(overall_score=5.0, prof=1, empathy=1, resolution=1, compliance=1, clarity=1)
        mock_structured.invoke.return_value = llm_result
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        result = run_qa_scoring(transcript, summary)
        
        assert result.overall_score == 1.0


# =============================================================================
# Mocked LLM QA Scoring Tests
# =============================================================================

class TestRunQAScoring:
    """Test run_qa_scoring with mocked LLM."""

    @patch("src.agents.qa_scoring.get_llm")
    def test_successful_scoring(self, mock_get_llm):
        """Mocked LLM should return a valid QAScoreResult."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_qa_result()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        result = run_qa_scoring(transcript, summary)
        
        assert isinstance(result, QAScoreResult)
        assert len(result.dimensions) == 5

    @patch("src.agents.qa_scoring.get_llm")
    def test_call_id_propagated(self, mock_get_llm):
        """Result call_id should match transcript call_id."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_qa_result()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript(call_id="qa-unique-id")
        summary = _make_summary(call_id="qa-unique-id")
        result = run_qa_scoring(transcript, summary)
        
        assert result.call_id == "qa-unique-id"

    @patch("src.agents.qa_scoring.get_llm")
    def test_compliance_flags_preserved(self, mock_get_llm):
        """Compliance flags from LLM should be preserved in result."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        
        flags = [
            ComplianceFlag(
                description="Agent did not verify customer identity",
                severity="high",
                timestamp_ref="02:15-02:45",
            )
        ]
        mock_structured.invoke.return_value = _make_qa_result(flags=flags)
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        result = run_qa_scoring(transcript, summary)
        
        assert len(result.compliance_flags) == 1
        assert result.compliance_flags[0].severity == "high"

    @patch("src.agents.qa_scoring.get_llm")
    @patch("src.agents.qa_scoring.time.sleep")
    def test_retry_on_failure(self, mock_sleep, mock_get_llm):
        """Should retry with backoff on transient failures."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = [
            Exception("Timeout"),
            _make_qa_result(),
        ]
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        result = run_qa_scoring(transcript, summary, max_retries=3)
        
        assert isinstance(result, QAScoreResult)
        assert mock_structured.invoke.call_count == 2

    @patch("src.agents.qa_scoring.get_llm")
    @patch("src.agents.qa_scoring.time.sleep")
    def test_raises_after_max_retries(self, mock_sleep, mock_get_llm):
        """Should raise QAScoringError after all retries exhausted."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = Exception("Persistent failure")
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        
        with pytest.raises(QAScoringError) as exc_info:
            run_qa_scoring(transcript, summary, max_retries=3)
        
        assert "3 attempts" in str(exc_info.value)

    @patch("src.agents.qa_scoring.get_llm")
    def test_structured_output_used(self, mock_get_llm):
        """LLM should be called with with_structured_output(QAScoreResult)."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_qa_result()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        run_qa_scoring(transcript, summary)
        
        mock_llm.with_structured_output.assert_called_once_with(QAScoreResult)

    @patch("src.agents.qa_scoring.get_llm")
    def test_summary_context_included(self, mock_get_llm):
        """Summary context should be included in the LLM message."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_qa_result()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        summary = _make_summary()
        run_qa_scoring(transcript, summary)
        
        # Check that the invoke was called with messages containing summary context
        call_args = mock_structured.invoke.call_args[0][0]
        user_msg = call_args[1].content  # Second message is HumanMessage
        assert "Call Purpose" in user_msg
        assert "Resolution Status" in user_msg
