"""
Unit tests for the Summarization Agent (src/agents/summarization.py).

All tests use MOCKED LLM — no real API keys or network calls needed.
Tests verify:
- Structured output is returned correctly
- call_id is propagated from transcript
- Exponential backoff retry works
- SummarizationError raised after max retries
- Transcript formatting for LLM
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.agents.summarization import (
    SummarizationError,
    _format_transcript_for_llm,
    run_summarization,
)
from src.graph.state import (
    TranscriptionResult,
    TranscriptionSegment,
    SummaryResult,
    ResolutionStatus,
)


# =============================================================================
# Helpers
# =============================================================================

def _make_transcript(call_id: str = "test-call-001") -> TranscriptionResult:
    """Create a sample transcript for testing."""
    return TranscriptionResult(
        call_id=call_id,
        segments=[
            TranscriptionSegment(
                text="Thank you for calling Acme Corp, how can I help?",
                start=0.0, end=3.0, speaker="Agent", confidence=0.95,
            ),
            TranscriptionSegment(
                text="I need help with my subscription renewal.",
                start=3.5, end=6.0, speaker="Customer", confidence=0.9,
            ),
            TranscriptionSegment(
                text="Let me check that for you. Your subscription renews on the 15th.",
                start=6.5, end=10.0, speaker="Agent", confidence=0.92,
            ),
        ],
        full_text=(
            "Thank you for calling Acme Corp, how can I help? "
            "I need help with my subscription renewal. "
            "Let me check that for you. Your subscription renews on the 15th."
        ),
    )


def _make_mock_summary(call_id: str = "") -> SummaryResult:
    """Create a mock SummaryResult that the LLM would return."""
    return SummaryResult(
        call_id=call_id,
        call_purpose="Customer called to inquire about subscription renewal.",
        key_discussion_points=[
            "Customer asked about subscription renewal date",
            "Agent confirmed renewal on the 15th",
            "No issues identified with the account",
        ],
        action_items=[],
        resolution_status=ResolutionStatus.RESOLVED,
        sentiment_trajectory="Neutral → Satisfied",
        entities=[],
    )


# =============================================================================
# Transcript Formatting Tests
# =============================================================================

class TestFormatTranscript:
    """Test transcript formatting for LLM input."""

    def test_format_with_segments(self):
        """Segments should be formatted as [MM:SS-MM:SS] Speaker: text."""
        transcript = _make_transcript()
        result = _format_transcript_for_llm(transcript)
        assert "[00:00-00:03]" in result
        assert "Agent:" in result
        assert "Customer:" in result

    def test_format_with_minutes(self):
        """Timestamps over 60 seconds should show minutes."""
        transcript = TranscriptionResult(
            call_id="test",
            segments=[
                TranscriptionSegment(
                    text="Hello", start=90.0, end=95.0,
                    speaker="Agent", confidence=0.9,
                ),
            ],
            full_text="Hello",
        )
        result = _format_transcript_for_llm(transcript)
        assert "[01:30-01:35]" in result

    def test_format_empty_segments_uses_full_text(self):
        """If no segments, fall back to full_text."""
        transcript = TranscriptionResult(
            call_id="test",
            segments=[],
            full_text="Just the full text here.",
        )
        result = _format_transcript_for_llm(transcript)
        assert result == "Just the full text here."


# =============================================================================
# Mocked LLM Summarization Tests
# =============================================================================

class TestRunSummarization:
    """Test run_summarization with mocked LLM."""

    @patch("src.agents.summarization.get_llm")
    def test_successful_summarization(self, mock_get_llm):
        """Mocked LLM should return a valid SummaryResult."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_mock_summary()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        result = run_summarization(transcript)
        
        assert isinstance(result, SummaryResult)
        assert result.call_purpose == "Customer called to inquire about subscription renewal."
        assert result.resolution_status == ResolutionStatus.RESOLVED

    @patch("src.agents.summarization.get_llm")
    def test_call_id_propagated(self, mock_get_llm):
        """Result call_id should match transcript call_id."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_mock_summary()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript(call_id="unique-id-abc")
        result = run_summarization(transcript)
        
        assert result.call_id == "unique-id-abc"

    @patch("src.agents.summarization.get_llm")
    def test_structured_output_used(self, mock_get_llm):
        """LLM should be called with with_structured_output(SummaryResult)."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _make_mock_summary()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        run_summarization(transcript)
        
        mock_llm.with_structured_output.assert_called_once_with(SummaryResult)
        mock_structured.invoke.assert_called_once()

    @patch("src.agents.summarization.get_llm")
    @patch("src.agents.summarization.time.sleep")
    def test_retry_on_failure(self, mock_sleep, mock_get_llm):
        """Should retry with backoff on transient failures."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        # Fail twice, succeed on third attempt
        mock_structured.invoke.side_effect = [
            Exception("API timeout"),
            Exception("Rate limited"),
            _make_mock_summary(),
        ]
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        result = run_summarization(transcript, max_retries=3)
        
        assert isinstance(result, SummaryResult)
        assert mock_structured.invoke.call_count == 3
        assert mock_sleep.call_count == 2  # Sleep between retries

    @patch("src.agents.summarization.get_llm")
    @patch("src.agents.summarization.time.sleep")
    def test_raises_after_max_retries(self, mock_sleep, mock_get_llm):
        """Should raise SummarizationError after all retries exhausted."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = Exception("Persistent failure")
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        
        with pytest.raises(SummarizationError) as exc_info:
            run_summarization(transcript, max_retries=3)
        
        assert "3 attempts" in str(exc_info.value)
        assert mock_structured.invoke.call_count == 3

    @patch("src.agents.summarization.get_llm")
    @patch("src.agents.summarization.time.sleep")
    def test_exponential_backoff_timing(self, mock_sleep, mock_get_llm):
        """Backoff should be 1s, 2s (min(2^attempt, 10))."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.side_effect = Exception("Fail")
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm
        
        transcript = _make_transcript()
        
        with pytest.raises(SummarizationError):
            run_summarization(transcript, max_retries=3)
        
        # Check backoff times: 2^0=1, 2^1=2
        assert mock_sleep.call_args_list[0][0][0] == 1  # First retry: 1s
        assert mock_sleep.call_args_list[1][0][0] == 2  # Second retry: 2s
