"""
Data models and pipeline state for the Call Center Intelligence System.

This file defines the 14 Pydantic models that form the CONTRACTS between
every pipeline stage. Each model specifies exactly what data flows in and out.

WHY PYDANTIC MODELS?
1. Type safety: Each field has a declared type. Wrong types are caught immediately.
2. Validation: Constraints like ge=0.0, le=1.0 prevent invalid data from propagating.
3. Structured LLM output: The LLM MUST return data matching these schemas.
4. Serialization: model_dump_json() gives us clean JSON for reports and database storage.

The PipelineState TypedDict is the shared container that flows through every
LangGraph node. Each node reads what it needs and returns a partial update.

Model Flow Through Pipeline:
    AudioInput → IntakeResult → TranscriptionResult → SummaryResult → QAScoreResult → CallReport
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, Field


# =============================================================================
# Model 1: AudioInput — Raw audio data entering the pipeline
# =============================================================================

class AudioInput(BaseModel):
    """
    Wraps raw audio bytes with metadata for pipeline processing.
    
    This is the ENTRY POINT of the pipeline. The user uploads audio,
    and Gradio converts it to bytes + filename. Optional metadata
    (caller_id, department) can be provided for context.
    
    Fields:
        audio_data: Raw bytes of the audio file
        filename: Original filename (used for error messages and format hints)
        caller_id: Optional caller identifier (scanned for PII by intake)
        department: Optional department name (scanned for PII by intake)
        timestamp: When the call was recorded/uploaded
    """
    audio_data: bytes
    filename: str
    caller_id: str | None = None
    department: str | None = None
    timestamp: datetime | None = None

    model_config = {"arbitrary_types_allowed": True}


# =============================================================================
# Model 2: AudioProperties — Extracted audio file metadata
# =============================================================================

class AudioProperties(BaseModel):
    """
    Technical properties extracted from the audio file.
    
    Used by the intake agent to log what kind of audio was received
    and by downstream stages to understand the recording quality.
    """
    duration_seconds: float = Field(default=0.0, description="Audio length in seconds")
    sample_rate: int = Field(default=0, description="Sample rate in Hz (e.g., 16000, 44100)")
    channels: int = Field(default=0, description="Number of audio channels (1=mono, 2=stereo)")
    format: str = Field(default="unknown", description="Detected audio format")


# =============================================================================
# Model 3: PIIScanResult — PII detection in metadata fields
# =============================================================================

class PIIScanResult(BaseModel):
    """
    Result of scanning metadata fields (caller_id, department) for PII.
    
    WHY SCAN METADATA?
    A call center agent might type a customer's SSN into the "caller ID" field.
    That metadata would be stored in the database unredacted. Scanning catches
    this before storage.
    """
    pii_detected: bool = Field(default=False, description="Whether PII was found in metadata")
    pii_fields: list[str] = Field(default_factory=list, description="List of field names containing PII")
    pii_types: list[str] = Field(default_factory=list, description="Types of PII found (e.g., 'SSN', 'email')")


# =============================================================================
# Model 4: IntakeResult — Complete validation outcome from Stage 1
# =============================================================================

class IntakeResult(BaseModel):
    """
    Complete result from the intake validation stage.
    
    This is the output of Stage 1. It tells downstream stages:
    - Did the audio pass validation? (validation_passed)
    - What are the audio properties? (audio_properties)
    - Was PII found in metadata? (pii_scan)
    - Where is the temp file? (temp_file_path)
    - What's the unique call ID? (call_id)
    
    If validation_passed is False, the pipeline routes to the error node.
    """
    call_id: str = Field(description="Unique identifier for this call analysis")
    validation_passed: bool = Field(description="Whether the audio passed all validation checks")
    validation_error: str | None = Field(default=None, description="Error message if validation failed")
    audio_properties: AudioProperties = Field(default_factory=AudioProperties)
    pii_scan: PIIScanResult = Field(default_factory=PIIScanResult)
    temp_file_path: str | None = Field(default=None, description="Path to validated audio temp file")
    detected_format: str = Field(default="unknown", description="Audio format detected by magic bytes")


# =============================================================================
# Model 5: TranscriptionSegment — One piece of transcribed speech
# =============================================================================

class TranscriptionSegment(BaseModel):
    """
    A single segment of transcribed speech with speaker label and timing.
    
    Each segment represents one continuous utterance by one speaker.
    The confidence score is computed from Whisper's avg_logprob and
    no_speech_prob — NOT from the LLM.
    
    Constraints:
        confidence: Must be between 0.0 and 1.0 (validated by Pydantic)
    """
    text: str = Field(description="Transcribed text content")
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")
    speaker: str = Field(default="Unknown", description="Speaker label: 'Agent' or 'Customer'")
    confidence: float = Field(
        default=0.0,
        ge=0.0,  # >= 0.0
        le=1.0,  # <= 1.0
        description="Confidence score (0.0-1.0) computed from Whisper logprobs"
    )


# =============================================================================
# Model 6: TranscriptionResult — Complete transcription output from Stage 2
# =============================================================================

class TranscriptionResult(BaseModel):
    """
    Complete transcription result from the faster-whisper stage.
    
    Contains all segments with speaker labels, the full concatenated text,
    and quality metrics. If too many segments are low-confidence, the
    is_flagged field is set to True.
    """
    call_id: str = Field(description="Call ID propagated from intake")
    segments: list[TranscriptionSegment] = Field(default_factory=list)
    full_text: str = Field(default="", description="Full transcript text concatenated from segments")
    language: str = Field(default="en", description="Detected language")
    avg_confidence: float = Field(default=0.0, description="Average confidence across all segments")
    is_flagged: bool = Field(default=False, description="True if too many low-confidence segments")
    flag_reason: str | None = Field(default=None, description="Reason for flagging")


# =============================================================================
# Model 7: ResolutionStatus — How the call was resolved
# =============================================================================

class ResolutionStatus(StrEnum):
    """
    Enum for call resolution outcomes.
    
    StrEnum means each value is also a string, so it serializes cleanly
    to JSON without needing custom serializers.
    """
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    ESCALATED = "escalated"


# =============================================================================
# Model 8: ActionItem — Something that needs to happen after the call
# =============================================================================

class ActionItem(BaseModel):
    """
    An action item identified from the call.
    
    Examples:
    - "Process refund of $49.99" (owner: Agent, deadline: 3-5 business days)
    - "Send confirmation email" (owner: Agent, deadline: today)
    - "Call back with update" (owner: Agent, deadline: 48 hours)
    """
    description: str = Field(description="What needs to be done")
    owner: str = Field(default="Agent", description="Who is responsible")
    deadline: str | None = Field(default=None, description="When it should be done")


# =============================================================================
# Model 9: Entity — A named thing mentioned in the call
# =============================================================================

class Entity(BaseModel):
    """
    A named entity extracted from the call transcript.
    
    Examples:
    - name="Acme Corp", type="company", context="Customer's employer"
    - name="Premium Plan", type="product", context="Plan being discussed"
    """
    name: str = Field(description="Entity name")
    type: str = Field(description="Entity type (person, company, product, etc.)")
    context: str = Field(default="", description="How the entity relates to the call")


# =============================================================================
# Model 10: SummaryResult — LLM-extracted call summary from Stage 5
# =============================================================================

class SummaryResult(BaseModel):
    """
    Structured summary extracted by the LLM from the redacted transcript.
    
    The LLM MUST return data matching this schema (via structured output).
    If any field is missing or wrong type, Pydantic raises ValidationError.
    
    This result is passed to the QA scoring agent as additional context,
    which is why summarization runs BEFORE QA scoring (not in parallel).
    """
    call_id: str = Field(default="", description="Call ID propagated from transcription")
    call_purpose: str = Field(description="One-sentence description of why the customer called")
    key_discussion_points: list[str] = Field(
        description="3-7 bullet points of what was discussed",
        min_length=1,
        max_length=10,
    )
    action_items: list[ActionItem] = Field(
        default_factory=list,
        description="Action items with owner and optional deadline"
    )
    resolution_status: ResolutionStatus = Field(
        description="How the call was resolved: resolved, unresolved, or escalated"
    )
    sentiment_trajectory: str = Field(
        default="Neutral",
        description="How customer sentiment changed (e.g., 'Frustrated → Satisfied')"
    )
    entities: list[Entity] = Field(
        default_factory=list,
        description="Named entities mentioned in the call"
    )


# =============================================================================
# Model 11: QADimensionScore — Score for one quality dimension
# =============================================================================

class QADimensionScore(BaseModel):
    """
    Score for one of the five QA dimensions.
    
    The LLM scores each dimension 1-5 with a justification that references
    specific transcript timestamps. The overall score is computed
    DETERMINISTICALLY by our code — never by the LLM.
    
    Constraints:
        score: Must be between 1 and 5 (validated by Pydantic)
    """
    dimension: str = Field(description="Dimension name (e.g., 'Professionalism')")
    score: int = Field(
        ge=1,  # >= 1
        le=5,  # <= 5
        description="Score from 1 (poor) to 5 (excellent)"
    )
    justification: str = Field(
        description="Why this score was given, referencing specific transcript timestamps"
    )


# =============================================================================
# Model 12: ComplianceFlag — A regulatory/procedural violation
# =============================================================================

class ComplianceFlag(BaseModel):
    """
    A compliance violation identified in the call.
    
    Severity levels:
    - low: Minor style issue (e.g., didn't use customer's name)
    - medium: Procedural gap (e.g., didn't confirm refund amount)
    - high: Significant violation (e.g., skipped identity verification)
    - critical: Severe violation requiring supervisor review
    
    If severity is "critical", the pipeline routes to supervisor_review
    instead of the standard report node.
    """
    description: str = Field(description="What the violation is")
    severity: str = Field(
        description="Severity level: low, medium, high, or critical"
    )
    timestamp_ref: str = Field(
        default="",
        description="Transcript timestamp reference (e.g., '02:15-02:45')"
    )


# =============================================================================
# Model 13: QAScoreResult — Complete QA scoring output from Stage 6
# =============================================================================

class QAScoreResult(BaseModel):
    """
    Complete QA scoring result with all five dimensions and compliance flags.
    
    CRITICAL: The overall_score is ALWAYS recomputed by our code using:
        overall = sum(dim.score * weight for each dimension)
    
    The LLM's own overall_score is DISCARDED. This ensures deterministic,
    auditable scoring that can be explained to regulators.
    
    Constraints:
        overall_score: Must be between 1.0 and 5.0
    """
    call_id: str = Field(default="", description="Call ID propagated from summary")
    dimensions: list[QADimensionScore] = Field(
        description="Scores for all 5 QA dimensions"
    )
    overall_score: float = Field(
        ge=1.0,  # >= 1.0
        le=5.0,  # <= 5.0
        description="Weighted overall score (computed deterministically, NOT by LLM)"
    )
    compliance_flags: list[ComplianceFlag] = Field(
        default_factory=list,
        description="List of compliance violations found"
    )


# =============================================================================
# Model 14: CallReport — Final assembled report
# =============================================================================

class CallReport(BaseModel):
    """
    The final assembled report combining all upstream stage results.
    
    This is what gets:
    - Persisted to the SQLite database
    - Serialized to JSON for download
    - Used to generate the PDF report
    """
    call_id: str = Field(description="Unique call identifier")
    status: str = Field(default="completed", description="Pipeline outcome: completed, failed, flagged_for_review")
    audio_filename: str = Field(default="", description="Original audio filename")
    intake: IntakeResult | None = Field(default=None)
    transcription: TranscriptionResult | None = Field(default=None)
    summary: SummaryResult | None = Field(default=None)
    qa_scores: QAScoreResult | None = Field(default=None)
    processed_at: datetime = Field(default_factory=datetime.utcnow)
    processing_time_seconds: float = Field(default=0.0)
    error: str | None = Field(default=None, description="Error message if pipeline failed")


# =============================================================================
# PipelineState — LangGraph shared state container
# =============================================================================

class PipelineState(TypedDict, total=False):
    """
    The shared state that flows through every LangGraph node.
    
    total=False means ALL keys are optional. This is necessary because:
    - At the start, only audio_input exists
    - After intake, intake is added
    - After transcription, transcription is added
    - etc.
    
    Each node receives the full state and returns a PARTIAL dict
    with only the fields it modifies. LangGraph merges the update
    into the state before passing it to the next node.
    
    Example:
        # Intake node returns:
        {"intake": IntakeResult(...), "status": "intake_complete"}
        
        # LangGraph merges it into the state, so the next node sees:
        {"audio_input": ..., "intake": ..., "status": "intake_complete"}
    """
    audio_input: AudioInput
    intake: IntakeResult
    transcription: TranscriptionResult
    summary: SummaryResult
    qa_scores: QAScoreResult
    report: CallReport
    error: str
    status: str
    input_source: str  # "upload" or "microphone"
