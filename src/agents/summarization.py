"""
Summarization Agent — Pipeline Stage 5: LLM-Powered Call Summary.

Extracts structured insights from the redacted transcript:
- call_purpose: Why the customer called
- key_discussion_points: 3-7 main topics discussed
- action_items: Tasks with owner and optional deadline
- resolution_status: resolved / unresolved / escalated
- sentiment_trajectory: e.g., "Frustrated → Satisfied"
- entities: Named things mentioned (people, companies, products)

WHY STRUCTURED OUTPUT?
Using llm.with_structured_output(SummaryResult) constrains the LLM to
produce a response matching our Pydantic schema. This guarantees we get
typed, validated data — not free-form text we'd have to parse ourselves.

WHY EXPONENTIAL BACKOFF?
LLM APIs have transient failures: network timeouts, rate limits (429),
temporary outages. Without retry, a single API hiccup fails the entire
call analysis. Exponential backoff (1s, 2s, 4s) gives the API time to
recover without hammering it with immediate retries.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from src.graph.state import TranscriptionResult, SummaryResult
from src.utils.llm_factory import get_llm

logger = logging.getLogger(__name__)


class SummarizationError(Exception):
    """Raised when summarization fails after all retries."""
    pass


# =============================================================================
# System Prompt
# =============================================================================

SUMMARIZATION_SYSTEM_PROMPT = """You are an expert call center analyst. Your job is to analyze call transcripts and extract structured insights.

RULES:
1. Base ALL analysis on the actual transcript content. Never fabricate information.
2. Extract 3-7 key discussion points that capture the main topics.
3. Identify action items with clear owners (Agent or Customer).
4. Determine resolution status: "resolved" if the issue was fixed, "unresolved" if not, "escalated" if transferred.
5. Track sentiment trajectory showing how the customer's mood changed (e.g., "Frustrated → Satisfied").
6. Extract named entities: people, companies, products, account numbers mentioned.
7. Keep the call_purpose to 1-2 sentences maximum.
8. If the transcript is short or unclear, still provide your best analysis based on available content.

OUTPUT FORMAT:
Return a structured JSON matching the SummaryResult schema exactly."""


def _format_transcript_for_llm(transcript: TranscriptionResult) -> str:
    """
    Format transcript segments as [MM:SS-MM:SS] Speaker: text.
    
    This format gives the LLM timestamp context so it can reference
    specific moments in its analysis.
    """
    lines = []
    for seg in transcript.segments:
        start_mm = int(seg.start // 60)
        start_ss = int(seg.start % 60)
        end_mm = int(seg.end // 60)
        end_ss = int(seg.end % 60)
        timestamp = f"[{start_mm:02d}:{start_ss:02d}-{end_mm:02d}:{end_ss:02d}]"
        lines.append(f"{timestamp} {seg.speaker}: {seg.text}")
    
    return "\n".join(lines) if lines else transcript.full_text


def run_summarization(
    transcript: TranscriptionResult,
    max_retries: int = 3,
    provider: str | None = None,
) -> SummaryResult:
    """
    Summarize a call transcript using an LLM with structured output.
    
    Steps:
    1. Format transcript with timestamps and speaker labels
    2. Send to LLM with structured output constraint (SummaryResult)
    3. Retry with exponential backoff on failure
    4. Set call_id on the result before returning
    
    Args:
        transcript: Redacted TranscriptionResult from Stage 4
        max_retries: Number of retry attempts (default 3)
        provider: LLM provider override (default: from env)
    
    Returns:
        SummaryResult with structured call analysis
    
    Raises:
        SummarizationError: After all retries exhausted
    """
    formatted = _format_transcript_for_llm(transcript)
    
    messages = [
        SystemMessage(content=SUMMARIZATION_SYSTEM_PROMPT),
        HumanMessage(content=f"Analyze this call transcript:\n\n{formatted}"),
    ]
    
    llm = get_llm(provider=provider)
    structured_llm = llm.with_structured_output(SummaryResult)
    
    last_error: Exception | None = None
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Summarization attempt {attempt + 1}/{max_retries}")
            result: SummaryResult = structured_llm.invoke(messages)
            
            # Ensure call_id matches the transcript
            result.call_id = transcript.call_id
            
            logger.info(
                f"Summarization complete for {transcript.call_id}: "
                f"purpose='{result.call_purpose[:50]}...', "
                f"resolution={result.resolution_status}"
            )
            return result
            
        except Exception as e:
            last_error = e
            wait_time = min(2 ** attempt, 10)
            logger.warning(
                f"Summarization attempt {attempt + 1} failed: {e}. "
                f"Retrying in {wait_time}s..."
            )
            if attempt < max_retries - 1:
                time.sleep(wait_time)
    
    raise SummarizationError(
        f"Summarization failed after {max_retries} attempts. "
        f"Last error: {last_error}"
    )
