"""
PII Redactor — Removes sensitive data BEFORE any LLM call.

Detects and replaces 4 types of PII with labeled placeholders:
- SSN: 123-45-6789 → [REDACTED_SSN]
- Credit Card: 4111 1111 1111 1111 → [REDACTED_CREDIT_CARD]
- Email: user@domain.com → [REDACTED_EMAIL]
- Phone: (555) 123-4567 → [REDACTED_PHONE]

WHY RIGHT-TO-LEFT REPLACEMENT?
Regex match positions are computed from the ORIGINAL text. If you replace
left-to-right, the first replacement changes the string length, making all
subsequent match positions wrong. By sorting matches by start position
DESCENDING and replacing right-to-left, each replacement only affects
characters AFTER the current position — earlier positions stay correct.

WHY BEFORE LLM?
Call center recordings contain SSNs, credit cards, emails, and phone numbers
that customers read aloud. Sending this to an external LLM API violates
GDPR, CCPA, and most data handling policies. Redacting BEFORE the LLM call
ensures the AI never sees raw PII.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field

from src.graph.state import TranscriptionResult, TranscriptionSegment

logger = logging.getLogger(__name__)


@dataclass
class PIIMatch:
    """A single PII match with position and type info."""
    start: int
    end: int
    pii_type: str
    original_text: str
    replacement: str


@dataclass
class RedactionResult:
    """Result of PII redaction on a piece of text."""
    redacted_text: str
    pii_found: bool = False
    pii_count: int = 0
    pii_types_found: list[str] = field(default_factory=list)


# =============================================================================
# PII Patterns
# =============================================================================
# Each tuple: (compiled_regex, pii_type_name, replacement_placeholder)

PII_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # SSN: 123-45-6789 or 123 45 6789
    (
        re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b"),
        "SSN",
        "[REDACTED_SSN]",
    ),
    # Credit Card: 16 digits with optional spaces/dashes
    # Covers: 4111111111111111, 4111-1111-1111-1111, 4111 1111 1111 1111
    (
        re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
        "CREDIT_CARD",
        "[REDACTED_CREDIT_CARD]",
    ),
    # Email: user@domain.com
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "EMAIL",
        "[REDACTED_EMAIL]",
    ),
    # Phone: multiple formats
    # (555) 123-4567, 555-123-4567, 555.123.4567, +1-555-123-4567, 5551234567
    (
        re.compile(
            r"(?:\+?1[-.\s]?)?"           # Optional country code
            r"(?:\(?\d{3}\)?[-.\s]?)"      # Area code
            r"\d{3}[-.\s]?\d{4}\b"         # Number
        ),
        "PHONE",
        "[REDACTED_PHONE]",
    ),
]


def redact_pii(text: str) -> RedactionResult:
    """
    Detect and replace all PII in text with labeled placeholders.
    
    Algorithm:
    1. Collect ALL matches from ALL patterns on the ORIGINAL text
    2. Deduplicate overlapping matches (keep the one starting earlier)
    3. Sort by start position DESCENDING (right-to-left)
    4. Apply replacements right-to-left to preserve positions
    
    Args:
        text: Raw text potentially containing PII
        
    Returns:
        RedactionResult with redacted text and PII statistics
    """
    if not text:
        return RedactionResult(redacted_text=text, pii_found=False)
    
    # Step 1: Collect all matches
    all_matches: list[PIIMatch] = []
    
    for pattern, pii_type, replacement in PII_PATTERNS:
        for match in pattern.finditer(text):
            all_matches.append(PIIMatch(
                start=match.start(),
                end=match.end(),
                pii_type=pii_type,
                original_text=match.group(0),
                replacement=replacement,
            ))
    
    if not all_matches:
        return RedactionResult(redacted_text=text, pii_found=False)
    
    # Step 2: Deduplicate overlapping matches
    # Sort by start position, then by length (longer match wins)
    all_matches.sort(key=lambda m: (m.start, -(m.end - m.start)))
    
    deduped: list[PIIMatch] = []
    for match in all_matches:
        # Check if this match overlaps with any already-kept match
        overlaps = False
        for kept in deduped:
            if match.start < kept.end and match.end > kept.start:
                overlaps = True
                break
        if not overlaps:
            deduped.append(match)
    
    # Step 3: Sort by start position DESCENDING (right-to-left)
    deduped.sort(key=lambda m: m.start, reverse=True)
    
    # Step 4: Apply replacements right-to-left
    redacted = text
    for match in deduped:
        redacted = redacted[:match.start] + match.replacement + redacted[match.end:]
    
    # Collect unique PII types found
    pii_types = list(set(m.pii_type for m in deduped))
    
    logger.info(f"Redacted {len(deduped)} PII instances: {pii_types}")
    
    return RedactionResult(
        redacted_text=redacted,
        pii_found=True,
        pii_count=len(deduped),
        pii_types_found=pii_types,
    )


def redact_transcript(transcript: TranscriptionResult) -> TranscriptionResult:
    """
    Redact PII from both full_text and every individual segment.
    
    This ensures the LLM NEVER sees raw PII regardless of whether
    it processes the full text or individual segments.
    
    Args:
        transcript: TranscriptionResult with potentially PII-containing text
        
    Returns:
        New TranscriptionResult with all PII redacted
    """
    # Redact full text
    full_result = redact_pii(transcript.full_text)
    
    # Redact each segment individually
    redacted_segments: list[TranscriptionSegment] = []
    for seg in transcript.segments:
        seg_result = redact_pii(seg.text)
        redacted_segments.append(TranscriptionSegment(
            text=seg_result.redacted_text,
            start=seg.start,
            end=seg.end,
            speaker=seg.speaker,
            confidence=seg.confidence,
        ))
    
    return TranscriptionResult(
        call_id=transcript.call_id,
        segments=redacted_segments,
        full_text=full_result.redacted_text,
        language=transcript.language,
        avg_confidence=transcript.avg_confidence,
        is_flagged=transcript.is_flagged,
        flag_reason=transcript.flag_reason,
    )
