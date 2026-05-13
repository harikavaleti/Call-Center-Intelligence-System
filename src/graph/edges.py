"""
Conditional Routing Edges — Decide which node to visit next.

Three routing functions inspect PipelineState and return a string
indicating the next node. LangGraph uses these with add_conditional_edges().

WHY CONDITIONAL EDGES?
A plain sequential pipeline can't branch. But we need:
- Failed intake → error (don't waste time transcribing bad audio)
- Injection detected → error (don't let malicious text reach the LLM)
- Critical compliance flag → supervisor review (not standard report)
"""

from __future__ import annotations

from src.graph.state import PipelineState


def route_after_intake(state: PipelineState) -> str:
    """
    After intake: route to transcription or error.
    
    If intake validation passed → "transcribe"
    If intake validation failed → "error"
    """
    intake = state.get("intake")
    if intake and intake.validation_passed:
        return "transcribe"
    return "error"


def route_after_injection_check(state: PipelineState) -> str:
    """
    After injection check: continue or block.
    
    If injection detected → "error" (block before any LLM call)
    If clean → "pii_redact" (continue pipeline)
    """
    if state.get("error"):
        return "error"
    status = state.get("status", "")
    if status == "flagged_for_review":
        return "error"
    return "pii_redact"


def route_after_qa(state: PipelineState) -> str:
    """
    After QA scoring: route to report or supervisor review.
    
    Escalation triggers (ANY of these → "supervisor_review"):
    1. Any compliance flag has severity == "critical" (LLM-generated)
    2. Compliance dimension score == 1 (deterministic safety net)
    
    WHY THE DETERMINISTIC CHECK?
    LLMs are non-deterministic. Even when scoring Compliance as 1/5
    (meaning "Major violations — skips identity verification, shares data
    unsafely"), the LLM may not always produce a flag with severity="critical".
    The score-based check ensures critical compliance failures ALWAYS
    escalate to supervisor review, regardless of LLM flag generation.
    This follows the same philosophy as the deterministic overall_score
    override — never trust the LLM for critical routing decisions.
    
    If QA or summary failed → "error"
    Otherwise → "report"
    """
    if state.get("error"):
        return "error"
    
    qa = state.get("qa_scores")
    if qa:
        # Check 1: LLM-generated critical compliance flags
        if hasattr(qa, "compliance_flags"):
            for flag in qa.compliance_flags:
                if flag.severity == "critical":
                    return "supervisor_review"
        
        # Check 2: Deterministic escalation — Compliance score of 1
        # A score of 1 means "Major violations" per the rubric.
        # This is a safety net: even if the LLM forgot to generate a
        # critical flag, a Compliance score of 1 ALWAYS triggers review.
        if hasattr(qa, "dimensions"):
            for dim in qa.dimensions:
                if dim.dimension.lower() in ("compliance",) and dim.score == 1:
                    return "supervisor_review"
    
    return "report"
