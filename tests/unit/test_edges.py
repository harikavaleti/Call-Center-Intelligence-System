"""
Unit tests for conditional routing edges (src/graph/edges.py).

These test the branching logic that determines which node runs next.
"""

from __future__ import annotations

import pytest

from src.graph.edges import route_after_intake, route_after_injection_check, route_after_qa
from src.graph.state import (
    IntakeResult,
    AudioProperties,
    PIIScanResult,
    QAScoreResult,
    QADimensionScore,
    ComplianceFlag,
)


# =============================================================================
# Helpers
# =============================================================================

def _make_intake(passed: bool, error: str | None = None) -> IntakeResult:
    return IntakeResult(
        call_id="edge-test",
        validation_passed=passed,
        validation_error=error,
        audio_properties=AudioProperties(),
        pii_scan=PIIScanResult(),
    )


def _make_qa(
    flags: list[ComplianceFlag] | None = None,
    compliance_score: int = 3,
) -> QAScoreResult:
    dims = [
        QADimensionScore(dimension="professionalism", score=3, justification="OK"),
        QADimensionScore(dimension="empathy", score=3, justification="OK"),
        QADimensionScore(dimension="problem_resolution", score=3, justification="OK"),
        QADimensionScore(dimension="compliance", score=compliance_score, justification="OK"),
        QADimensionScore(dimension="communication_clarity", score=3, justification="OK"),
    ]
    # Recompute overall based on actual dimension scores
    overall = (3 * 0.15) + (3 * 0.20) + (3 * 0.30) + (compliance_score * 0.20) + (3 * 0.15)
    return QAScoreResult(
        call_id="edge-test",
        overall_score=round(overall, 2),
        dimensions=dims,
        compliance_flags=flags or [],
    )


# =============================================================================
# route_after_intake Tests
# =============================================================================

class TestRouteAfterIntake:
    def test_valid_intake_routes_to_transcribe(self):
        state = {"intake": _make_intake(passed=True)}
        assert route_after_intake(state) == "transcribe"

    def test_failed_intake_routes_to_error(self):
        state = {"intake": _make_intake(passed=False, error="Bad format")}
        assert route_after_intake(state) == "error"

    def test_missing_intake_routes_to_error(self):
        state = {}
        assert route_after_intake(state) == "error"

    def test_none_intake_routes_to_error(self):
        state = {"intake": None}
        assert route_after_intake(state) == "error"


# =============================================================================
# route_after_injection_check Tests
# =============================================================================

class TestRouteAfterInjectionCheck:
    def test_clean_routes_to_pii_redact(self):
        state = {"status": "processing"}
        assert route_after_injection_check(state) == "pii_redact"

    def test_injection_detected_routes_to_error(self):
        state = {"error": "Injection detected", "status": "flagged_for_review"}
        assert route_after_injection_check(state) == "error"

    def test_error_set_routes_to_error(self):
        state = {"error": "Something went wrong"}
        assert route_after_injection_check(state) == "error"

    def test_no_status_routes_to_pii_redact(self):
        state = {}
        assert route_after_injection_check(state) == "pii_redact"


# =============================================================================
# route_after_qa Tests
# =============================================================================

class TestRouteAfterQA:
    def test_no_flags_routes_to_report(self):
        state = {"qa_scores": _make_qa(flags=[])}
        assert route_after_qa(state) == "report"

    def test_low_flag_routes_to_report(self):
        flags = [ComplianceFlag(description="Minor issue", severity="low", timestamp_ref="01:00")]
        state = {"qa_scores": _make_qa(flags=flags)}
        assert route_after_qa(state) == "report"

    def test_medium_flag_routes_to_report(self):
        flags = [ComplianceFlag(description="Missed step", severity="medium", timestamp_ref="02:00")]
        state = {"qa_scores": _make_qa(flags=flags)}
        assert route_after_qa(state) == "report"

    def test_high_flag_routes_to_report(self):
        flags = [ComplianceFlag(description="Significant issue", severity="high", timestamp_ref="03:00")]
        state = {"qa_scores": _make_qa(flags=flags)}
        assert route_after_qa(state) == "report"

    def test_critical_flag_routes_to_supervisor(self):
        flags = [ComplianceFlag(description="Serious breach", severity="critical", timestamp_ref="04:00")]
        state = {"qa_scores": _make_qa(flags=flags)}
        assert route_after_qa(state) == "supervisor_review"

    def test_mixed_flags_critical_wins(self):
        flags = [
            ComplianceFlag(description="Minor", severity="low", timestamp_ref="01:00"),
            ComplianceFlag(description="Serious", severity="critical", timestamp_ref="02:00"),
        ]
        state = {"qa_scores": _make_qa(flags=flags)}
        assert route_after_qa(state) == "supervisor_review"

    def test_error_in_state_routes_to_error(self):
        state = {"error": "QA failed", "qa_scores": _make_qa()}
        assert route_after_qa(state) == "error"

    def test_no_qa_routes_to_report(self):
        state = {}
        assert route_after_qa(state) == "report"

    # =========================================================================
    # Deterministic Compliance Score Escalation Tests
    # =========================================================================

    def test_compliance_score_1_routes_to_supervisor_even_without_critical_flag(self):
        """
        CRITICAL TEST: Compliance score of 1 MUST trigger supervisor review
        even when the LLM didn't generate a critical-severity flag.
        This is the deterministic safety net — mirrors the overall_score override philosophy.
        """
        # No flags at all, but compliance score is 1
        state = {"qa_scores": _make_qa(flags=[], compliance_score=1)}
        assert route_after_qa(state) == "supervisor_review"

    def test_compliance_score_1_with_high_flag_routes_to_supervisor(self):
        """Compliance=1 with only 'high' flags (not 'critical') still escalates."""
        flags = [ComplianceFlag(
            description="No identity verification performed",
            severity="high",
            timestamp_ref="00:00-00:59",
        )]
        state = {"qa_scores": _make_qa(flags=flags, compliance_score=1)}
        assert route_after_qa(state) == "supervisor_review"

    def test_compliance_score_2_without_critical_flag_routes_to_report(self):
        """Compliance=2 without critical flags goes to normal report (not auto-escalated)."""
        flags = [ComplianceFlag(
            description="Missed disclosure step",
            severity="medium",
            timestamp_ref="01:30",
        )]
        state = {"qa_scores": _make_qa(flags=flags, compliance_score=2)}
        assert route_after_qa(state) == "report"

    def test_compliance_score_3_routes_to_report(self):
        """Compliance=3 (baseline) routes to normal report."""
        state = {"qa_scores": _make_qa(flags=[], compliance_score=3)}
        assert route_after_qa(state) == "report"

    def test_compliance_score_1_with_critical_flag_routes_to_supervisor(self):
        """Both triggers present: critical flag AND compliance=1. Still supervisor."""
        flags = [ComplianceFlag(
            description="Disclosed account info without verification",
            severity="critical",
            timestamp_ref="00:09-00:51",
        )]
        state = {"qa_scores": _make_qa(flags=flags, compliance_score=1)}
        assert route_after_qa(state) == "supervisor_review"

    def test_error_takes_priority_over_compliance_score_1(self):
        """Error in state should route to error even if compliance=1."""
        state = {
            "error": "Something failed",
            "qa_scores": _make_qa(flags=[], compliance_score=1),
        }
        assert route_after_qa(state) == "error"
