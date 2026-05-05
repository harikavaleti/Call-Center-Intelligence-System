"""
LangGraph Workflow — Seven-stage pipeline orchestrated as a StateGraph.

Nodes:
1. intake_step       → Validates audio format, size, duration
2. transcribe_step   → faster-whisper with diarization + SHA-256 cache
3. injection_check   → 24-pattern prompt injection scan
4. pii_redact_step   → Removes SSN, CC, email, phone before LLM
5. summarize_and_qa  → LLM summarization + QA scoring (sequential)
6. report_step       → Compile report, generate PDF/JSON, persist to DB
7. error_step        → Terminal node for failures
+  supervisor_step   → Terminal node for critical compliance flags

WHY COMPILE ONCE AT STARTUP?
compile_workflow() builds and validates the entire graph. Doing this once
at startup ensures the workflow is ready before the first request and
all requests share the same validated, configured graph object.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import StateGraph, END

from sqlalchemy.engine import Engine

from src.graph.state import PipelineState
from src.graph.edges import route_after_intake, route_after_injection_check, route_after_qa
from src.agents.intake import run_intake
from src.agents.transcription import run_transcription
from src.agents.summarization import run_summarization, SummarizationError
from src.agents.qa_scoring import run_qa_scoring, QAScoringError
from src.agents.report import compile_report, persist_report
from src.security.injection_detector import detect_injection
from src.security.pii_redactor import redact_pii, redact_transcript

logger = logging.getLogger(__name__)


# =============================================================================
# Node Functions — Each receives full state, returns partial update
# =============================================================================

def intake_step(state: PipelineState) -> dict:
    """Stage 1: Validate audio file."""
    try:
        audio_input = state["audio_input"]
        result = run_intake(audio_input)
        
        update: dict[str, Any] = {"intake": result}
        if not result.validation_passed:
            update["error"] = result.validation_error or "Validation failed"
            update["status"] = "failed"
        
        return update
    except Exception as e:
        logger.error(f"Intake failed: {e}")
        return {"error": str(e), "status": "failed"}


def transcribe_step(state: PipelineState) -> dict:
    """Stage 2: Transcribe audio with faster-whisper."""
    try:
        intake = state["intake"]
        result = run_transcription(intake)
        return {"transcription": result}
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return {"error": str(e), "status": "failed"}


def injection_check_step(state: PipelineState) -> dict:
    """Stage 3: Scan transcript for prompt injection patterns."""
    try:
        transcription = state["transcription"]
        result = detect_injection(transcription.full_text)
        
        if result.injection_detected:
            patterns = ", ".join(result.matched_patterns)
            logger.warning(f"Injection detected: {patterns}")
            return {
                "error": f"Prompt injection detected: {patterns}",
                "status": "flagged_for_review",
            }
        return {}
    except Exception as e:
        logger.error(f"Injection check failed: {e}")
        return {"error": str(e), "status": "failed"}


def pii_redact_step(state: PipelineState) -> dict:
    """Stage 4: Redact PII from transcript before LLM calls."""
    try:
        transcription = state["transcription"]
        redacted = redact_transcript(transcription)
        return {"transcription": redacted}
    except Exception as e:
        logger.error(f"PII redaction failed: {e}")
        return {"error": str(e), "status": "failed"}


def summarize_and_qa_step(state: PipelineState) -> dict:
    """Stage 5+6: Run summarization then QA scoring sequentially."""
    transcription = state["transcription"]
    update: dict[str, Any] = {}
    
    # Stage 5: Summarization
    try:
        summary = run_summarization(transcription)
        update["summary"] = summary
    except SummarizationError as e:
        logger.error(f"Summarization failed: {e}")
        update["error"] = f"Summarization failed: {e}"
        update["status"] = "failed"
        return update
    except Exception as e:
        logger.error(f"Summarization failed unexpectedly: {e}")
        update["error"] = str(e)
        update["status"] = "failed"
        return update
    
    # Stage 6: QA Scoring (receives summary as context)
    try:
        qa = run_qa_scoring(transcription, summary)
        update["qa_scores"] = qa
    except QAScoringError as e:
        logger.error(f"QA scoring failed: {e}")
        update["error"] = f"QA scoring failed: {e}"
        update["status"] = "failed"
        return update
    except Exception as e:
        logger.error(f"QA scoring failed unexpectedly: {e}")
        update["error"] = str(e)
        update["status"] = "failed"
        return update
    
    return update


def report_step(state: PipelineState, engine: Engine | None = None) -> dict:
    """Stage 7: Compile report, persist to database."""
    try:
        intake = state["intake"]
        transcription = state["transcription"]
        summary = state.get("summary")
        qa_scores = state.get("qa_scores")
        
        report = compile_report(
            call_id=intake.call_id,
            intake=intake,
            transcription=transcription,
            summary=summary,
            qa_scores=qa_scores,
            status="completed",
        )
        
        if engine:
            persist_report(report, engine)
        
        return {"report": report, "status": "completed"}
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        return {"error": str(e), "status": "failed"}


def supervisor_review_step(state: PipelineState, engine: Engine | None = None) -> dict:
    """Terminal node for critical compliance flags."""
    try:
        intake = state["intake"]
        transcription = state["transcription"]
        summary = state.get("summary")
        qa_scores = state.get("qa_scores")
        
        report = compile_report(
            call_id=intake.call_id,
            intake=intake,
            transcription=transcription,
            summary=summary,
            qa_scores=qa_scores,
            status="flagged_for_review",
        )
        
        if engine:
            persist_report(report, engine)
        
        return {"report": report, "status": "flagged_for_review"}
    except Exception as e:
        logger.error(f"Supervisor review step failed: {e}")
        return {"error": str(e), "status": "failed"}


def error_step(state: PipelineState) -> dict:
    """Terminal node for pipeline failures."""
    # Three-level fallback chain for error message
    error = state.get("error")
    if not error:
        intake = state.get("intake")
        if intake and intake.validation_error:
            error = intake.validation_error
        else:
            error = "Unknown pipeline error"
    
    logger.error(f"Pipeline error: {error}")
    return {"error": error, "status": "failed"}


# =============================================================================
# Workflow Compilation
# =============================================================================

def compile_workflow(engine: Engine | None = None) -> Any:
    """
    Build and compile the LangGraph StateGraph.
    
    The compiled workflow is invoked with:
        result = workflow.invoke({"audio_input": audio_input})
    
    Args:
        engine: SQLAlchemy engine for database persistence.
                If None, reports are not persisted.
    
    Returns:
        Compiled LangGraph workflow (callable).
    """
    graph = StateGraph(PipelineState)
    
    # Add nodes
    graph.add_node("intake_step", intake_step)
    graph.add_node("transcribe_step", transcribe_step)
    graph.add_node("injection_check_step", injection_check_step)
    graph.add_node("pii_redact_step", pii_redact_step)
    graph.add_node("summarize_and_qa_step", summarize_and_qa_step)
    graph.add_node("report_step", lambda state: report_step(state, engine))
    graph.add_node("supervisor_review_step", lambda state: supervisor_review_step(state, engine))
    graph.add_node("error_step", error_step)
    
    # Set entry point
    graph.set_entry_point("intake_step")
    
    # Conditional edges
    graph.add_conditional_edges(
        "intake_step",
        route_after_intake,
        {"transcribe": "transcribe_step", "error": "error_step"},
    )
    
    graph.add_edge("transcribe_step", "injection_check_step")
    
    graph.add_conditional_edges(
        "injection_check_step",
        route_after_injection_check,
        {"pii_redact": "pii_redact_step", "error": "error_step"},
    )
    
    graph.add_edge("pii_redact_step", "summarize_and_qa_step")
    
    graph.add_conditional_edges(
        "summarize_and_qa_step",
        route_after_qa,
        {
            "report": "report_step",
            "supervisor_review": "supervisor_review_step",
            "error": "error_step",
        },
    )
    
    # Terminal edges → END
    graph.add_edge("report_step", END)
    graph.add_edge("supervisor_review_step", END)
    graph.add_edge("error_step", END)
    
    workflow = graph.compile()
    logger.info("LangGraph workflow compiled successfully")
    return workflow
