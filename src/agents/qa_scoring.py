"""
QA Scoring Agent — Pipeline Stage 6: Five-Dimension Quality Assessment.

Scores the call center agent on 5 weighted dimensions:
- Professionalism (15%): Language quality, greeting, composure
- Empathy (20%): Active listening, acknowledging feelings, rapport
- Problem Resolution (30%): Root cause ID, solution quality, confirmation
- Compliance (20%): Required disclosures, identity verification, data safety
- Communication Clarity (15%): Clear explanations, minimal jargon

CRITICAL DESIGN DECISION: DETERMINISTIC SCORE OVERRIDE
The LLM scores each dimension 1-5 and provides justifications.
But the overall_score is ALWAYS recomputed by our weighted formula:
    overall = sum(dim.score * weight for each dimension)
The LLM's own overall_score is DISCARDED.

WHY?
LLMs are non-deterministic. Even with temperature=0, identical inputs can
produce different overall scores. By computing it ourselves, we get a
deterministic, auditable number that is always mathematically correct.
This is essential for regulatory compliance and fair agent evaluations.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from src.graph.state import (
    TranscriptionResult,
    SummaryResult,
    QAScoreResult,
    QADimensionScore,
    ComplianceFlag,
)
from src.utils.llm_factory import get_llm

logger = logging.getLogger(__name__)


class QAScoringError(Exception):
    """Raised when QA scoring fails after all retries."""
    pass


# =============================================================================
# Dimension Weights — MUST sum to 1.0
# =============================================================================

DIMENSION_WEIGHTS: dict[str, float] = {
    "professionalism": 0.15,
    "empathy": 0.20,
    "problem_resolution": 0.30,
    "compliance": 0.20,
    "communication_clarity": 0.15,
}


# =============================================================================
# QA Scoring System Prompt
# =============================================================================

QA_SCORING_SYSTEM_PROMPT = """You are an expert call center quality assurance evaluator. Score the agent's performance on 5 dimensions.

## SCORING PHILOSOPHY
- Score 3 is the BASELINE for competent, professional handling. Do NOT inflate scores.
- Score 4 requires demonstrably above-average performance with specific evidence.
- Score 5 is exceptional — reserved for truly outstanding moments.
- Score 2 indicates notable deficiencies.
- Score 1 indicates serious failures or violations.
- Short calls handled efficiently are NOT deficient — brevity is a strength.

## DIMENSION RUBRICS

### Professionalism (1-5)
1: Rude, unprofessional language, no greeting
2: Minimal courtesy, rushed, interrupts customer
3: Professional greeting, appropriate language, composed
4: Warm, patient, maintains composure under pressure
5: Exceptional professionalism, perfect tone throughout

### Empathy (1-5)
1: Dismissive, ignores customer feelings entirely
2: Acknowledges issue but not feelings
3: Shows understanding, uses empathetic phrases
4: Active listening, personalized responses, builds rapport
5: Exceptional emotional intelligence, transforms negative experience

### Problem Resolution (1-5)
1: Does not address the issue, customer left confused
2: Partially addresses issue, no clear resolution
3: Identifies root cause, provides adequate solution
4: Thorough resolution with proactive follow-up steps
5: Exceeds expectations, prevents future issues, customer delighted

### Compliance (1-5)
1: Major violations — skips identity verification, shares data unsafely
2: Misses required disclosures or verification steps
3: Follows standard procedures correctly
4: Thorough compliance with clear documentation
5: Exemplary adherence, proactively ensures data safety

### Communication Clarity (1-5)
1: Confusing, excessive jargon, customer cannot understand
2: Somewhat unclear, uses some jargon without explanation
3: Clear explanations, confirms understanding
4: Excellent clarity, structured delivery, checks comprehension
5: Perfect communication, adapts language to customer level

## JUSTIFICATION GUIDELINES
- Cite specific transcript timestamps (MM:SS) in justifications.
- Write like a real QA coach giving actionable feedback.
- Be specific: "At 02:15, agent failed to verify identity" not "agent was non-compliant."

## COMPLIANCE FLAGS
- Only flag GENUINE procedural violations, not style preferences.
- Each flag needs: description, severity (low/medium/high/critical), and timestamp reference.
- Severity guide:
  - low: Minor procedural deviation
  - medium: Missed step that should be addressed in coaching
  - high: Significant violation requiring immediate attention
  - critical: Serious breach requiring supervisor review (triggers escalation)

## CRITICAL ESCALATION RULES
- If you score Compliance as 1, you MUST include at least one compliance flag with severity "critical".
- Skipping identity verification before disclosing account information is ALWAYS a critical violation.
- Changing account details (address, payment method, email) without identity verification is ALWAYS a critical violation.
- Disclosing financial information (balance, payment history, interest rates) without verifying the caller is ALWAYS a critical violation.
- These are non-negotiable — a Compliance score of 1 without a critical flag is an INVALID response.

## IMPORTANT
- You MUST provide an overall_score field, but it will be OVERRIDDEN by the deterministic formula.
- Focus your effort on accurate per-dimension scores and detailed justifications."""


def _format_transcript_for_llm(transcript: TranscriptionResult) -> str:
    """Format transcript with timestamps for QA context."""
    lines = []
    for seg in transcript.segments:
        start_mm = int(seg.start // 60)
        start_ss = int(seg.start % 60)
        end_mm = int(seg.end // 60)
        end_ss = int(seg.end % 60)
        timestamp = f"[{start_mm:02d}:{start_ss:02d}-{end_mm:02d}:{end_ss:02d}]"
        lines.append(f"{timestamp} {seg.speaker}: {seg.text}")
    return "\n".join(lines) if lines else transcript.full_text


def _format_summary_context(summary: SummaryResult) -> str:
    """Format summary as context for QA scoring."""
    parts = [
        f"Call Purpose: {summary.call_purpose}",
        f"Resolution Status: {summary.resolution_status}",
        f"Sentiment Trajectory: {summary.sentiment_trajectory}",
    ]
    if summary.key_discussion_points:
        parts.append(f"Key Points: {', '.join(summary.key_discussion_points[:5])}")
    return "\n".join(parts)


def compute_weighted_score(dimensions: list[QADimensionScore] | dict[str, QADimensionScore]) -> float:
    """
    Compute the deterministic weighted overall score.
    
    Formula: sum(dimension_score * weight for each dimension)
    
    This ALWAYS overrides the LLM's own overall_score.
    The result is rounded to 2 decimal places.
    
    Accepts either a list of QADimensionScore (from Pydantic model)
    or a dict keyed by dimension name (for convenience).
    """
    # Convert list to dict keyed by normalized dimension name
    if isinstance(dimensions, list):
        dim_dict = {}
        for d in dimensions:
            # Normalize: "Problem Resolution" → "problem_resolution"
            key = d.dimension.lower().replace(" ", "_")
            dim_dict[key] = d
    else:
        dim_dict = dimensions
    
    total = 0.0
    for dim_name, weight in DIMENSION_WEIGHTS.items():
        if dim_name in dim_dict:
            total += dim_dict[dim_name].score * weight
    
    # If no dimensions matched (shouldn't happen), fall back to average
    if total == 0.0 and dimensions:
        if isinstance(dimensions, list) and len(dimensions) > 0:
            total = sum(d.score for d in dimensions) / len(dimensions)
    
    return round(max(1.0, min(5.0, total)), 2)


def run_qa_scoring(
    transcript: TranscriptionResult,
    summary: SummaryResult,
    max_retries: int = 3,
    provider: str | None = None,
) -> QAScoreResult:
    """
    Score agent performance using an LLM with deterministic override.
    
    Steps:
    1. Format transcript + summary as context
    2. Send to LLM with structured output constraint (QAScoreResult)
    3. OVERRIDE the LLM's overall_score with our weighted formula
    4. Retry with exponential backoff on failure
    
    Args:
        transcript: Redacted TranscriptionResult
        summary: SummaryResult from Stage 5 (provides context)
        max_retries: Number of retry attempts
        provider: LLM provider override
    
    Returns:
        QAScoreResult with deterministic overall_score
    
    Raises:
        QAScoringError: After all retries exhausted
    """
    formatted_transcript = _format_transcript_for_llm(transcript)
    summary_context = _format_summary_context(summary)
    
    user_message = (
        f"## Call Summary Context\n{summary_context}\n\n"
        f"## Full Transcript\n{formatted_transcript}"
    )
    
    messages = [
        SystemMessage(content=QA_SCORING_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    
    llm = get_llm(provider=provider)
    structured_llm = llm.with_structured_output(QAScoreResult)
    
    last_error: Exception | None = None
    
    for attempt in range(max_retries):
        try:
            logger.info(f"QA scoring attempt {attempt + 1}/{max_retries}")
            result: QAScoreResult = structured_llm.invoke(messages)
            
            # CRITICAL: Override LLM's overall_score with deterministic computation
            llm_score = result.overall_score
            deterministic_score = compute_weighted_score(result.dimensions)
            result.overall_score = deterministic_score
            result.call_id = transcript.call_id
            
            logger.info(
                f"QA scoring complete for {transcript.call_id}: "
                f"LLM_score={llm_score}, deterministic_score={deterministic_score}, "
                f"compliance_flags={len(result.compliance_flags)}"
            )
            
            return result
            
        except Exception as e:
            last_error = e
            wait_time = min(2 ** attempt, 10)
            logger.warning(
                f"QA scoring attempt {attempt + 1} failed: {e}. "
                f"Retrying in {wait_time}s..."
            )
            if attempt < max_retries - 1:
                time.sleep(wait_time)
    
    raise QAScoringError(
        f"QA scoring failed after {max_retries} attempts. "
        f"Last error: {last_error}"
    )
