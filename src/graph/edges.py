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
    
    If any compliance flag has severity == "critical" → "supervisor_review"
    If QA or summary failed → "error"
    Otherwise → "report"
    """
    if state.get("error"):
        return "error"
    
    qa = state.get("qa_scores")
    if qa and hasattr(qa, "compliance_flags"):
        for flag in qa.compliance_flags:
            if flag.severity == "critical":
                return "supervisor_review"
    
    return "report"
