"""
Intake Agent — Pipeline Stage 1: Audio Validation & Metadata Scanning.

The intake agent is the GATEKEEPER of the pipeline. It runs before any
Whisper inference or LLM call. Its job is to:

1. Generate a unique call ID (UUID) for tracking
2. Validate the audio file (format, size, duration)
3. Extract audio properties (duration, sample rate, channels)
4. Scan metadata fields (caller_id, department) for PII
5. Write valid audio to a temp file for downstream processing

WHY IS THIS IMPORTANT?
- A broken audio file would crash Whisper 3 stages later
- PII in metadata would be stored unredacted in the database
- Without a unique call_id, we can't track or audit anything
- Without a temp file, Whisper has no file path to read from

If validation fails, the pipeline routes to the error node immediately.
No Whisper, no LLM, no wasted compute.
"""

from __future__ import annotations

import logging
import re
import tempfile
import uuid

from src.graph.state import (
    AudioInput,
    AudioProperties,
    IntakeResult,
    PIIScanResult,
)
from src.utils.audio import (
    AudioValidationError,
    detect_audio_format,
    extract_audio_properties,
    validate_audio_file,
)

logger = logging.getLogger(__name__)


# =============================================================================
# PII Patterns for Metadata Scanning
# =============================================================================
# These patterns detect PII in metadata fields (caller_id, department).
# This is DIFFERENT from the full PII redactor in src/security/pii_redactor.py
# which handles transcript text. Here we just flag that PII exists in metadata.

_METADATA_PII_PATTERNS: list[tuple[re.Pattern, str]] = [
    # SSN: 123-45-6789 or 123 45 6789
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "SSN"),
    # Credit card: 16 digits with optional spaces/dashes
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "CREDIT_CARD"),
    # Email: user@domain.com
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "EMAIL"),
    # Phone: various formats (555-123-4567, (555) 123-4567, 555.123.4567, etc.)
    (re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b"), "PHONE"),
]

# Empty defaults for failed results (avoids repeating these everywhere)
_EMPTY_AUDIO_PROPS = AudioProperties()
_EMPTY_PII = PIIScanResult()


# =============================================================================
# Main Intake Function
# =============================================================================

def run_intake(audio_input: AudioInput) -> IntakeResult:
    """
    Run the intake validation stage on uploaded audio.
    
    This is the FIRST function called in the pipeline. It validates
    the audio, extracts properties, scans metadata for PII, and
    writes the audio to a temp file.
    
    Args:
        audio_input: AudioInput with raw bytes, filename, and optional metadata
        
    Returns:
        IntakeResult with validation outcome, properties, PII scan, and temp file path
    """
    # Step 1: Generate unique call ID
    # UUID4 = random UUID, guaranteed unique across all calls
    call_id = str(uuid.uuid4())
    logger.info(f"Intake started for call_id={call_id}, file={audio_input.filename}")

    # Step 2: Validate the audio file
    # This checks: empty? supported format? WAV duration? file size?
    validation = validate_audio_file(audio_input.audio_data, audio_input.filename)

    if not validation.is_valid:
        logger.warning(f"Intake validation failed for {call_id}: {validation.error}")
        return _make_failed_result(
            call_id=call_id,
            error=validation.error,
        )

    # Step 3: Detect format and extract properties
    detected_format = detect_audio_format(audio_input.audio_data)

    try:
        props = extract_audio_properties(audio_input.audio_data, detected_format)
        audio_properties = AudioProperties(
            duration_seconds=props.duration_seconds,
            sample_rate=props.sample_rate,
            channels=props.channels,
            format=props.format,
        )
    except AudioValidationError as e:
        logger.warning(f"Property extraction failed for {call_id}: {e}")
        # Audio passed format check but properties couldn't be extracted
        # This can happen with corrupt files that have valid magic bytes
        audio_properties = AudioProperties(format=detected_format)

    # Step 4: Scan metadata for PII
    pii_scan = _scan_metadata_for_pii(audio_input)

    if pii_scan.pii_detected:
        logger.warning(
            f"PII detected in metadata for {call_id}: "
            f"fields={pii_scan.pii_fields}, types={pii_scan.pii_types}"
        )

    # Step 5: Write audio to temp file
    # Whisper needs a file path, not raw bytes. We write to a temp file
    # with the correct extension so Whisper/ffmpeg can identify the format.
    try:
        suffix = f".{detected_format}" if detected_format != "unknown" else ".wav"
        temp_file = tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,  # Don't delete when closed — Whisper needs to read it later
            prefix="call_intake_",
        )
        temp_file.write(audio_input.audio_data)
        temp_file.close()
        temp_path = temp_file.name
        logger.info(f"Audio written to temp file: {temp_path}")
    except Exception as e:
        logger.error(f"Failed to write temp file for {call_id}: {e}")
        return _make_failed_result(
            call_id=call_id,
            error=f"Failed to write temporary audio file: {e}",
        )

    # Step 6: Return successful result
    logger.info(
        f"Intake complete for {call_id}: format={detected_format}, "
        f"duration={audio_properties.duration_seconds}s, "
        f"sample_rate={audio_properties.sample_rate}Hz"
    )

    return IntakeResult(
        call_id=call_id,
        validation_passed=True,
        audio_properties=audio_properties,
        pii_scan=pii_scan,
        temp_file_path=temp_path,
        detected_format=detected_format,
    )


# =============================================================================
# Private Helper Functions
# =============================================================================

def _make_failed_result(call_id: str, error: str) -> IntakeResult:
    """
    Create a failed IntakeResult with the given error message.
    
    This helper keeps the failure construction clean and consistent.
    All failed results have:
    - validation_passed = False
    - validation_error = the error message
    - Empty audio properties and PII scan
    - No temp file path
    """
    return IntakeResult(
        call_id=call_id,
        validation_passed=False,
        validation_error=error,
        audio_properties=_EMPTY_AUDIO_PROPS,
        pii_scan=_EMPTY_PII,
        temp_file_path=None,
        detected_format="unknown",
    )


def _scan_metadata_for_pii(audio_input: AudioInput) -> PIIScanResult:
    """
    Scan caller_id and department metadata fields for PII patterns.
    
    WHY?
    A call center agent might type "SSN: 123-45-6789" into the caller ID field.
    Without scanning, that SSN would be stored in the database unredacted.
    
    This function checks both fields against regex patterns for:
    - Social Security Numbers (SSN)
    - Credit card numbers
    - Email addresses
    - Phone numbers
    
    Returns:
        PIIScanResult with pii_detected=True if any PII found
    """
    pii_fields: list[str] = []
    pii_types: list[str] = []

    # Check each metadata field
    fields_to_scan = {
        "caller_id": audio_input.caller_id,
        "department": audio_input.department,
    }

    for field_name, field_value in fields_to_scan.items():
        if not field_value:
            continue

        for pattern, pii_type in _METADATA_PII_PATTERNS:
            if pattern.search(field_value):
                if field_name not in pii_fields:
                    pii_fields.append(field_name)
                if pii_type not in pii_types:
                    pii_types.append(pii_type)

    return PIIScanResult(
        pii_detected=len(pii_fields) > 0,
        pii_fields=pii_fields,
        pii_types=pii_types,
    )
