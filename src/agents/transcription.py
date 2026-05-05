"""
Transcription Agent — Pipeline Stage 2: Speech-to-Text with Speaker Diarization.

Converts audio to text using faster-whisper with these key features:
1. Singleton model loading (load ONCE at startup, reuse for all requests)
2. GPU auto-detection (CUDA → CPU int8 fallback)
3. Optimized settings (beam_size=1, VAD filter, no previous text conditioning)
4. Heuristic speaker diarization (Agent/Customer labels)
5. Whisper artifact cleaning (BLANK_AUDIO, repeated phrases, etc.)
6. Per-segment confidence scoring
7. SHA-256 transcription caching (identical audio returns instantly)

WHY SINGLETON?
Loading the Whisper model takes 5-30 seconds. If we loaded it per request,
every call analysis would start with a 30-second delay. Loading once at
startup and reusing the module-level reference eliminates this.

WHY SHA-256 CACHE?
At 5,000 calls/day, supervisors re-upload the same call for review.
Computing SHA-256 of audio bytes and checking the cache table means
identical audio returns in milliseconds instead of minutes.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

from src.graph.state import (
    TranscriptionResult,
    TranscriptionSegment,
    IntakeResult,
)

logger = logging.getLogger(__name__)

# =============================================================================
# Module-level Whisper model singleton
# =============================================================================
# These globals hold the loaded model. _get_whisper_model() sets them once.
# All subsequent calls reuse the same model object.
_model: Any = None
_model_size: str | None = None


def _detect_device() -> tuple[str, str]:
    """
    Auto-detect the best available compute device.
    
    Priority:
    1. CUDA GPU → ("cuda", "float16") — fastest, requires NVIDIA GPU
    2. CPU → ("cpu", "int8") — works everywhere, 2-4x slower
    
    Note: MPS (Apple Silicon) falls back to CPU because CTranslate2
    (faster-whisper's backend) does not support MPS.
    """
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("CUDA GPU detected — using float16 compute")
            return ("cuda", "float16")
    except ImportError:
        pass
    
    logger.info("Using CPU with int8 quantization")
    return ("cpu", "int8")


def _get_whisper_model(model_size: str = "tiny") -> Any:
    """
    Load the Whisper model as a singleton.
    
    First call: downloads and loads the model (5-30 seconds).
    Subsequent calls: returns the already-loaded model instantly.
    
    Args:
        model_size: "tiny", "base", "small", "medium", or "large-v3"
    """
    global _model, _model_size
    
    if _model is not None and _model_size == model_size:
        return _model
    
    from faster_whisper import WhisperModel
    
    device, compute_type = _detect_device()
    logger.info(f"Loading Whisper model '{model_size}' on {device} ({compute_type})...")
    
    _model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _model_size = model_size
    
    logger.info(f"Whisper model '{model_size}' loaded successfully")
    return _model


# =============================================================================
# Transcript Cleaning
# =============================================================================

# Patterns to remove from Whisper output
_BLANK_AUDIO_RE = re.compile(r"\[BLANK_AUDIO\]", re.IGNORECASE)
_REPEATED_DOTS_RE = re.compile(r"\.{4,}")  # 4+ dots
_YOUTUBE_FOOTER_RE = re.compile(
    r"(thanks for watching|subscribe|like and share|hit the bell)",
    re.IGNORECASE,
)
_NON_SPEECH_RE = re.compile(
    r"\[(music|applause|laughter|silence|noise|inaudible)\]",
    re.IGNORECASE,
)
_REPEATED_PHRASE_RE = re.compile(r"\b(\w+(?:\s+\w+)?)\s+(?:\1\s*){2,}", re.IGNORECASE)


def _clean_transcript_text(text: str) -> str:
    """
    Remove common Whisper artifacts from transcribed text.
    
    Whisper sometimes generates:
    - [BLANK_AUDIO] tags for silent segments
    - Repeated dots (........)
    - YouTube-style footers ("thanks for watching")
    - Non-speech labels ([music], [applause])
    - Repeated phrases ("thank you thank you thank you")
    """
    if not text:
        return text
    
    text = _BLANK_AUDIO_RE.sub("", text)
    text = _REPEATED_DOTS_RE.sub("...", text)
    text = _YOUTUBE_FOOTER_RE.sub("", text)
    text = _NON_SPEECH_RE.sub("", text)
    
    # Collapse repeated phrases: "thank you thank you thank you" → "thank you"
    text = _REPEATED_PHRASE_RE.sub(r"\1", text)
    
    # Clean up extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


# =============================================================================
# Speaker Diarization
# =============================================================================

# Patterns that indicate an Agent is speaking
_AGENT_PATTERNS = [
    re.compile(r"thank you for calling", re.IGNORECASE),
    re.compile(r"how (?:can|may) I help", re.IGNORECASE),
    re.compile(r"my name is", re.IGNORECASE),
    re.compile(r"let me (?:check|look|pull up|verify)", re.IGNORECASE),
    re.compile(r"I(?:'d| would) be happy to", re.IGNORECASE),
    re.compile(r"is there anything else", re.IGNORECASE),
    re.compile(r"I can (?:help|assist)", re.IGNORECASE),
    re.compile(r"for (?:security|verification) purposes", re.IGNORECASE),
]

# Patterns that indicate a Customer is speaking
_CUSTOMER_PATTERNS = [
    re.compile(r"I(?:'m| am) calling (?:about|because|to)", re.IGNORECASE),
    re.compile(r"I (?:need|want|have a|got a)", re.IGNORECASE),
    re.compile(r"my (?:account|order|bill|subscription)", re.IGNORECASE),
    re.compile(r"I was (?:charged|billed|told)", re.IGNORECASE),
    re.compile(r"can you (?:help|tell|explain)", re.IGNORECASE),
    re.compile(r"I don't understand", re.IGNORECASE),
]


class SpeakerDiarizer:
    """
    Heuristic speaker diarization — assigns Agent/Customer labels.
    
    Uses three signals in priority order:
    1. Content patterns: phrases typical of agents vs customers
    2. Gap-based switching: pause > 1.2s suggests speaker change
    3. Conversational cues: question → answer = speaker switch
    
    The first segment defaults to "Agent" (call center convention)
    unless it matches a customer pattern.
    """
    
    GAP_THRESHOLD = 1.2  # seconds — gap suggesting speaker change
    
    def assign_speakers(self, segments: list[TranscriptionSegment]) -> list[TranscriptionSegment]:
        """Assign Agent/Customer labels to all segments."""
        if not segments:
            return segments
        
        current_speaker = "Agent"
        
        for i, seg in enumerate(segments):
            # Priority 1: Content pattern matching
            if self._matches_agent(seg.text):
                current_speaker = "Agent"
            elif self._matches_customer(seg.text):
                current_speaker = "Customer"
            elif i > 0:
                # Priority 2: Gap-based switching
                gap = seg.start - segments[i - 1].end
                if gap > self.GAP_THRESHOLD:
                    current_speaker = "Customer" if current_speaker == "Agent" else "Agent"
                # Priority 3: Question → answer switching
                elif segments[i - 1].text.rstrip().endswith("?"):
                    current_speaker = "Customer" if current_speaker == "Agent" else "Agent"
                # Priority 4: Short affirmation after long segment
                elif (
                    len(seg.text.split()) <= 3
                    and len(segments[i - 1].text.split()) > 10
                ):
                    current_speaker = "Customer" if current_speaker == "Agent" else "Agent"
            
            seg.speaker = current_speaker
        
        return segments
    
    def _matches_agent(self, text: str) -> bool:
        return any(p.search(text) for p in _AGENT_PATTERNS)
    
    def _matches_customer(self, text: str) -> bool:
        return any(p.search(text) for p in _CUSTOMER_PATTERNS)


# =============================================================================
# SHA-256 Audio Hashing
# =============================================================================

def _compute_audio_hash(file_path: str) -> str:
    """
    Compute SHA-256 hash of an audio file.
    
    Reads in 8KB chunks to handle large files without loading
    the entire file into memory.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


# =============================================================================
# Confidence Scoring
# =============================================================================

def _compute_confidence(avg_logprob: float, no_speech_prob: float) -> float:
    """
    Compute per-segment confidence from Whisper's raw metrics.
    
    Formula:
        logprob_conf = clamp(1 + avg_logprob, 0, 1)
        speech_conf = 1 - no_speech_prob
        confidence = logprob_conf * 0.7 + speech_conf * 0.3
    
    Why this formula?
    - avg_logprob ranges from -inf to 0 (0 = perfect confidence)
    - no_speech_prob ranges from 0 to 1 (1 = definitely not speech)
    - We weight logprob higher (70%) because it's more reliable
    """
    logprob_conf = max(0.0, min(1.0, 1.0 + avg_logprob))
    speech_conf = 1.0 - no_speech_prob
    return round(logprob_conf * 0.7 + speech_conf * 0.3, 4)


# =============================================================================
# Main Transcription Function
# =============================================================================

def run_transcription(
    intake_result: IntakeResult,
    model_size: str = "tiny",
    confidence_threshold: float = 0.6,
    low_confidence_halt_ratio: float = 0.5,
    db_engine: Any = None,
) -> TranscriptionResult:
    """
    Transcribe audio using faster-whisper with speaker diarization.
    
    Steps:
    1. Compute SHA-256 hash of audio file
    2. Check cache — return instantly if found
    3. Load Whisper model (singleton)
    4. Transcribe with optimized settings
    5. Clean artifacts from each segment
    6. Compute per-segment confidence
    7. Assign speaker labels (Agent/Customer)
    8. Flag if too many low-confidence segments
    9. Save to cache
    10. Return TranscriptionResult
    """
    call_id = intake_result.call_id
    audio_path = intake_result.temp_file_path
    
    if not audio_path:
        return TranscriptionResult(
            call_id=call_id,
            full_text="",
            is_flagged=True,
            flag_reason="No audio file path provided",
        )
    
    # Step 1: Compute audio hash
    audio_hash = _compute_audio_hash(audio_path)
    logger.info(f"Audio hash for {call_id}: {audio_hash[:16]}...")
    
    # Step 2: Check cache
    if db_engine is not None:
        cached = _check_cache(db_engine, audio_hash)
        if cached is not None:
            logger.info(f"Cache hit for {call_id} — returning cached transcription")
            cached.call_id = call_id  # Update call_id for this run
            return cached
    
    # Step 3: Load model (singleton)
    model = _get_whisper_model(model_size)
    
    # Step 4: Transcribe with optimized settings
    logger.info(f"Transcribing {call_id} with model={model_size}...")
    raw_segments, info = model.transcribe(
        audio_path,
        beam_size=1,              # Greedy decoding — 2x faster
        language="en",
        vad_filter=True,          # Skip silent regions
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True,
        condition_on_previous_text=False,  # Prevent hallucination loops
    )
    
    # Step 5-6: Process segments
    segments: list[TranscriptionSegment] = []
    for seg in raw_segments:
        cleaned_text = _clean_transcript_text(seg.text)
        if not cleaned_text:
            continue
        
        confidence = _compute_confidence(seg.avg_logprob, seg.no_speech_prob)
        
        segments.append(TranscriptionSegment(
            text=cleaned_text,
            start=round(seg.start, 2),
            end=round(seg.end, 2),
            confidence=confidence,
        ))
    
    # Step 7: Speaker diarization
    diarizer = SpeakerDiarizer()
    segments = diarizer.assign_speakers(segments)
    
    # Build full text
    full_text = " ".join(seg.text for seg in segments)
    
    # Compute average confidence
    avg_conf = (
        sum(s.confidence for s in segments) / len(segments)
        if segments else 0.0
    )
    
    # Step 8: Flag if too many low-confidence segments
    if segments:
        low_conf_count = sum(1 for s in segments if s.confidence < confidence_threshold)
        low_conf_ratio = low_conf_count / len(segments)
        is_flagged = low_conf_ratio > low_confidence_halt_ratio
        flag_reason = (
            f"{low_conf_ratio:.0%} of segments below confidence threshold ({confidence_threshold})"
            if is_flagged else None
        )
    else:
        is_flagged = True
        flag_reason = "No segments transcribed"
    
    result = TranscriptionResult(
        call_id=call_id,
        segments=segments,
        full_text=full_text,
        language=info.language if hasattr(info, "language") else "en",
        avg_confidence=round(avg_conf, 4),
        is_flagged=is_flagged,
        flag_reason=flag_reason,
    )
    
    # Step 9: Save to cache
    if db_engine is not None:
        _save_cache(db_engine, audio_hash, result)
    
    logger.info(
        f"Transcription complete for {call_id}: "
        f"{len(segments)} segments, avg_conf={avg_conf:.3f}, flagged={is_flagged}"
    )
    
    return result


# =============================================================================
# Cache Functions (will use database from Phase 6)
# =============================================================================

def _check_cache(db_engine: Any, audio_hash: str) -> TranscriptionResult | None:
    """Check if a transcription exists in cache for this audio hash."""
    try:
        from src.database.connection import get_session
        from src.database.models import TranscriptionCache
        
        session = get_session(db_engine)
        try:
            row = session.query(TranscriptionCache).filter_by(audio_hash=audio_hash).first()
            if row:
                return TranscriptionResult.model_validate_json(row.transcription_json)
            return None
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Cache check failed: {e}")
        return None


def _save_cache(db_engine: Any, audio_hash: str, result: TranscriptionResult) -> None:
    """Save a transcription result to the cache."""
    try:
        from src.database.connection import get_session
        from src.database.models import TranscriptionCache
        
        session = get_session(db_engine)
        try:
            entry = TranscriptionCache(
                audio_hash=audio_hash,
                transcription_json=result.model_dump_json(),
            )
            session.add(entry)
            session.commit()
            logger.info(f"Cached transcription for hash {audio_hash[:16]}...")
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    except Exception as e:
        logger.warning(f"Cache save failed: {e}")
