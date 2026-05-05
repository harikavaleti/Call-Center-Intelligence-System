"""
Unit tests for Display Formatters (src/utils/formatters.py).

Tests verify:
- secs_to_mmss() converts correctly for various inputs
- format_summary() produces markdown with all expected sections
- format_qa() produces markdown with scores, justifications, and flags
"""

from __future__ import annotations

import pytest

from src.utils.formatters import secs_to_mmss, format_summary, format_qa


# =============================================================================
# secs_to_mmss Tests
# =============================================================================

class TestSecsToMmss:
    """Test seconds-to-MM:SS conversion."""

    def test_zero_seconds(self):
        assert secs_to_mmss(0.0) == "00:00"

    def test_thirty_seconds(self):
        assert secs_to_mmss(30.0) == "00:30"

    def test_one_minute(self):
        assert secs_to_mmss(60.0) == "01:00"

    def test_ninety_seconds(self):
        assert secs_to_mmss(90.0) == "01:30"

    def test_five_minutes(self):
        assert secs_to_mmss(300.0) == "05:00"

    def test_over_one_hour(self):
        assert secs_to_mmss(3661.0) == "61:01"

    def test_fractional_seconds(self):
        """Fractional seconds should be truncated."""
        assert secs_to_mmss(90.7) == "01:30"

    def test_negative_seconds(self):
        """Negative values should be treated as 0."""
        assert secs_to_mmss(-5.0) == "00:00"


# =============================================================================
# format_summary Tests
# =============================================================================

class TestFormatSummary:
    """Test summary markdown formatting."""

    def _make_summary_dict(self) -> dict:
        return {
            "call_purpose": "Customer called about billing issue.",
            "key_discussion_points": [
                "Discussed overcharge on last bill",
                "Agent offered credit",
                "Customer accepted resolution",
            ],
            "action_items": [
                {"description": "Apply $20 credit", "owner": "Agent", "deadline": "Today"},
                {"description": "Review next bill", "owner": "Customer", "deadline": None},
            ],
            "resolution_status": "resolved",
            "sentiment_trajectory": "Frustrated → Satisfied",
            "entities": [
                {"name": "Acme Corp", "entity_type": "company"},
                {"name": "John Smith", "entity_type": "person"},
            ],
        }

    def test_contains_call_purpose(self):
        result = format_summary(self._make_summary_dict())
        assert "Customer called about billing issue" in result

    def test_contains_discussion_points(self):
        result = format_summary(self._make_summary_dict())
        assert "Discussed overcharge" in result
        assert "Agent offered credit" in result

    def test_contains_action_items(self):
        result = format_summary(self._make_summary_dict())
        assert "Apply $20 credit" in result
        assert "Agent" in result

    def test_contains_resolution_status(self):
        result = format_summary(self._make_summary_dict())
        assert "Resolved" in result

    def test_contains_sentiment(self):
        result = format_summary(self._make_summary_dict())
        assert "Frustrated → Satisfied" in result

    def test_contains_entities(self):
        result = format_summary(self._make_summary_dict())
        assert "Acme Corp" in result
        assert "John Smith" in result

    def test_empty_action_items(self):
        d = self._make_summary_dict()
        d["action_items"] = []
        result = format_summary(d)
        assert "No action items identified" in result

    def test_non_dict_returns_warning(self):
        result = format_summary(42)
        assert "No summary data" in result

    def test_action_item_with_deadline(self):
        result = format_summary(self._make_summary_dict())
        assert "by Today" in result


# =============================================================================
# format_qa Tests
# =============================================================================

class TestFormatQA:
    """Test QA scorecard markdown formatting."""

    def _make_qa_dict(self) -> dict:
        return {
            "overall_score": 3.5,
            "dimensions": {
                "professionalism": {"score": 4, "justification": "Good greeting at 00:00."},
                "empathy": {"score": 3, "justification": "Adequate empathy shown."},
                "problem_resolution": {"score": 4, "justification": "Resolved the issue."},
                "compliance": {"score": 3, "justification": "Standard procedures followed."},
                "communication_clarity": {"score": 3, "justification": "Clear communication."},
            },
            "compliance_flags": [],
        }

    def test_contains_overall_score(self):
        result = format_qa(self._make_qa_dict())
        assert "3.50" in result

    def test_contains_dimension_scores(self):
        result = format_qa(self._make_qa_dict())
        assert "Professionalism" in result
        assert "Empathy" in result
        assert "Problem Resolution" in result
        assert "Compliance" in result
        assert "Communication Clarity" in result

    def test_contains_justifications(self):
        result = format_qa(self._make_qa_dict())
        assert "Good greeting at 00:00" in result

    def test_contains_weights(self):
        result = format_qa(self._make_qa_dict())
        assert "30%" in result  # Problem Resolution weight
        assert "20%" in result  # Empathy or Compliance weight
        assert "15%" in result  # Professionalism or Clarity weight

    def test_no_compliance_flags(self):
        result = format_qa(self._make_qa_dict())
        assert "No compliance issues detected" in result

    def test_with_compliance_flags(self):
        d = self._make_qa_dict()
        d["compliance_flags"] = [
            {
                "description": "Agent did not verify identity",
                "severity": "high",
                "timestamp_reference": "02:15",
            },
            {
                "description": "Missing disclosure",
                "severity": "medium",
                "timestamp_reference": "05:30",
            },
        ]
        result = format_qa(d)
        assert "Agent did not verify identity" in result
        assert "HIGH" in result
        assert "MEDIUM" in result
        assert "02:15" in result

    def test_critical_flag_icon(self):
        d = self._make_qa_dict()
        d["compliance_flags"] = [
            {"description": "Data breach", "severity": "critical", "timestamp_reference": "01:00"},
        ]
        result = format_qa(d)
        assert "🔴" in result
        assert "CRITICAL" in result

    def test_non_dict_returns_warning(self):
        result = format_qa("not a dict")
        assert "No QA scoring data" in result

    def test_star_rating(self):
        """Overall score should show star emojis."""
        result = format_qa(self._make_qa_dict())
        assert "⭐" in result
