"""
Audio format detection, validation, and property extraction utilities.

This module is the foundation of the intake pipeline. It provides three
critical functions:

1. detect_audio_format() - Identifies audio format by MAGIC BYTES (not file extension)
2. validate_audio_file() - Rejects invalid/dangerous files before any processing
3. extract_audio_properties() - Extracts duration, sample rate, channels

WHY MAGIC BYTES?
File extensions can be spoofed. A malicious user could rename a .exe to .wav.
Magic bytes are the first few bytes of a file that identify its TRUE format:
  - WAV:  bytes 0-3 = "RIFF", bytes 8-11 = "WAVE"
  - MP3:  bytes 0-2 = "ID3" (tagged) or bytes 0-1 = 0xFF 0xFB/0xE0 (raw sync)
  - FLAC: bytes 0-3 = "fLaC"
  - M4A:  bytes 4-7 = "ftyp" (ISO base media format)

Usage:
    from src.utils.audio import detect_audio_format, validate_audio_file
    
    fmt = detect_audio_format(audio_bytes)  # "wav", "mp3", "flac", "m4a", "unknown"
    result = validate_audio_file(audio_bytes, "call.wav")  # ValidationResult
"""

from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass

from mutagen.flac import FLAC
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4


# =============================================================================
# Constants
# =============================================================================

# Maximum file size: 50 MB (50 * 1024 * 1024 bytes)
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 52,428,800 bytes

# Maximum audio duration: 60 minutes (3600 seconds)
MAX_DURATION_SECONDS: int = 3600

# Supported audio formats (detected by magic bytes, NOT file extension)
SUPPORTED_FORMATS: set[str] = {"wav", "mp3", "flac", "m4a"}


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ValidationResult:
    """
    Result of audio file validation.
    
    Attributes:
        is_valid: True if the file passed all validation checks
        error: Human-readable error message if validation failed, empty string if valid
    """
    is_valid: bool
    error: str = ""


@dataclass
class AudioProperties:
    """
    Extracted audio file properties.
    
    Attributes:
        duration_seconds: Length of the audio in seconds
        sample_rate: Audio sample rate in Hz (e.g., 16000, 44100)
        channels: Number of audio channels (1=mono, 2=stereo)
        format: Detected audio format string
    """
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str


# =============================================================================
# Custom Exceptions
# =============================================================================

class AudioValidationError(Exception):
    """Raised when audio file cannot be read or is corrupt."""
    pass


# =============================================================================
# Format Detection (Magic Bytes)
# =============================================================================

def detect_audio_format(data: bytes) -> str:
    """
    Detect audio format by inspecting the first 12 bytes (magic bytes).
    
    This is MORE RELIABLE than checking file extensions because:
    - A .wav file might actually contain MP3 data
    - A malicious file could be renamed to .mp3
    - File extensions are just labels; magic bytes are the truth
    
    Magic byte signatures:
    - WAV:  "RIFF" at offset 0 AND "WAVE" at offset 8
    - MP3:  "ID3" at offset 0 (tagged MP3) OR 0xFF sync byte with valid frame header
    - FLAC: "fLaC" at offset 0
    - M4A:  "ftyp" at offset 4 (ISO Base Media File Format container)
    
    Args:
        data: Raw file bytes (at least first 12 bytes needed)
        
    Returns:
        Format string: "wav", "mp3", "flac", "m4a", or "unknown"
    """
    if not data or len(data) < 4:
        return "unknown"

    # --- WAV: RIFF....WAVE ---
    # Bytes 0-3: "RIFF" (Resource Interchange File Format)
    # Bytes 8-11: "WAVE" (identifies this RIFF as a WAV audio file)
    if len(data) >= 12:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return "wav"

    # --- FLAC: fLaC ---
    # Bytes 0-3: "fLaC" (Free Lossless Audio Codec magic number)
    if data[:4] == b"fLaC":
        return "flac"

    # --- MP3: ID3 tag or sync bits ---
    # Tagged MP3: bytes 0-2 = "ID3" (ID3v2 metadata header)
    if data[:3] == b"ID3":
        return "mp3"

    # Raw MP3 frame sync: first byte = 0xFF, second byte has sync bits set
    # The sync pattern is 11 set bits: 0xFF followed by 0xE0 or higher
    if len(data) >= 2:
        if data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
            return "mp3"

    # --- M4A/MP4: ....ftyp ---
    # Bytes 4-7: "ftyp" (ISO Base Media File Format)
    # This covers M4A, MP4, AAC in MP4 container
    if len(data) >= 8:
        if data[4:8] == b"ftyp":
            return "m4a"

    return "unknown"


# =============================================================================
# Audio Validation
# =============================================================================

def validate_audio_file(data: bytes, filename: str) -> ValidationResult:
    """
    Validate an audio file before any processing begins.
    
    Validation checks (in order):
    1. Not empty (0 bytes)
    2. Supported format (by magic bytes, not extension)
    3. WAV duration check from RIFF header (before size check)
    4. File size under 50 MB
    5. Duration under 60 minutes (for non-WAV, checked during property extraction)
    
    WHY THIS ORDER?
    - WAV duration is checked BEFORE file size so the user gets
      "duration exceeds 60 minutes" instead of misleading "file too large"
    - Format is checked by magic bytes so a renamed .exe is caught
    
    Args:
        data: Raw audio file bytes
        filename: Original filename (used only for error messages)
        
    Returns:
        ValidationResult with is_valid=True or is_valid=False with error message
    """
    # Check 1: Empty file
    if not data or len(data) == 0:
        return ValidationResult(
            is_valid=False,
            error="Empty file. Please upload a valid audio file."
        )

    # Check 2: Detect format by magic bytes
    detected_format = detect_audio_format(data)
    if detected_format not in SUPPORTED_FORMATS:
        return ValidationResult(
            is_valid=False,
            error=(
                f"Unsupported audio format detected. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS)).upper()}. "
                f"File '{filename}' does not match any supported format signature."
            )
        )

    # Check 3: For WAV files, check duration from RIFF header BEFORE size check
    # This way, a 100MB 90-minute WAV gets "duration exceeds 60 minutes"
    # instead of "file exceeds maximum size" — more helpful error message
    if detected_format == "wav":
        try:
            wav_duration = _get_wav_duration_from_header(data)
            if wav_duration is not None and wav_duration > MAX_DURATION_SECONDS:
                return ValidationResult(
                    is_valid=False,
                    error=(
                        f"Audio duration ({wav_duration:.0f}s) exceeds maximum "
                        f"allowed duration of {MAX_DURATION_SECONDS} seconds (60 minutes)."
                    )
                )
        except Exception:
            # If we can't read the header, continue — size check will catch issues
            pass

    # Check 4: File size
    if len(data) > MAX_FILE_SIZE_BYTES:
        size_mb = len(data) / (1024 * 1024)
        max_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            error=(
                f"File size ({size_mb:.1f} MB) exceeds maximum "
                f"allowed size of {max_mb:.0f} MB."
            )
        )

    # All checks passed
    return ValidationResult(is_valid=True)


# =============================================================================
# Audio Property Extraction
# =============================================================================

def extract_audio_properties(data: bytes, audio_format: str) -> AudioProperties:
    """
    Extract duration, sample rate, and channel count from audio data.
    
    Uses different libraries depending on format:
    - WAV: Python's built-in `wave` module (reads RIFF headers directly)
    - MP3: mutagen.mp3.MP3 (parses MPEG frame headers)
    - FLAC: mutagen.flac.FLAC (reads FLAC metadata blocks)
    - M4A: mutagen.mp4.MP4 (reads MP4 container atoms)
    
    Args:
        data: Raw audio file bytes
        audio_format: Format string from detect_audio_format()
        
    Returns:
        AudioProperties with duration, sample_rate, channels, format
        
    Raises:
        AudioValidationError: If the file is corrupt or unreadable
    """
    try:
        if audio_format == "wav":
            return _extract_wav_properties(data)
        elif audio_format == "mp3":
            return _extract_mutagen_properties(data, MP3, "mp3")
        elif audio_format == "flac":
            return _extract_mutagen_properties(data, FLAC, "flac")
        elif audio_format == "m4a":
            return _extract_mutagen_properties(data, MP4, "m4a")
        else:
            raise AudioValidationError(f"Cannot extract properties for format: {audio_format}")
    except AudioValidationError:
        raise
    except Exception as e:
        raise AudioValidationError(
            f"Failed to extract audio properties: {e}. "
            f"The file may be corrupt or not a valid {audio_format} file."
        )


# =============================================================================
# Private Helper Functions
# =============================================================================

def _get_wav_duration_from_header(data: bytes) -> float | None:
    """
    Extract WAV duration directly from the RIFF header without loading the full file.
    
    WAV RIFF header structure:
    - Bytes 0-3:   "RIFF"
    - Bytes 4-7:   File size (little-endian uint32)
    - Bytes 8-11:  "WAVE"
    - Then chunks: "fmt " chunk contains sample rate, channels, bits per sample
                   "data" chunk contains the actual audio samples
    
    Duration = data_size / (sample_rate * channels * bits_per_sample / 8)
    
    Returns None if the header cannot be parsed.
    """
    try:
        buf = io.BytesIO(data)
        with wave.open(buf, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / rate
    except Exception:
        pass
    return None


def _extract_wav_properties(data: bytes) -> AudioProperties:
    """
    Extract properties from WAV audio using Python's built-in wave module.
    
    The wave module reads the RIFF/WAVE header to get:
    - Frame count (total audio samples)
    - Frame rate (samples per second = sample rate)
    - Number of channels (1=mono, 2=stereo)
    - Duration = frames / framerate
    """
    try:
        buf = io.BytesIO(data)
        with wave.open(buf, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            channels = wf.getnchannels()
            duration = frames / rate if rate > 0 else 0.0
            return AudioProperties(
                duration_seconds=round(duration, 2),
                sample_rate=rate,
                channels=channels,
                format="wav",
            )
    except Exception as e:
        raise AudioValidationError(f"Failed to read WAV file: {e}")


def _extract_mutagen_properties(
    data: bytes,
    mutagen_class: type,
    fmt: str,
) -> AudioProperties:
    """
    Extract properties from MP3/FLAC/M4A using the mutagen library.
    
    Mutagen reads format-specific metadata:
    - MP3: MPEG frame headers → bitrate, sample rate, duration
    - FLAC: STREAMINFO block → sample rate, channels, total samples
    - M4A: MP4 container atoms → duration, sample rate from 'mp4a' atom
    
    Args:
        data: Raw audio bytes
        mutagen_class: The mutagen class to use (MP3, FLAC, or MP4)
        fmt: Format string for the result
    """
    try:
        buf = io.BytesIO(data)
        audio = mutagen_class(buf)

        duration = audio.info.length if audio.info else 0.0
        sample_rate = getattr(audio.info, "sample_rate", 0)
        channels = getattr(audio.info, "channels", 0)

        # MP3 may not expose sample_rate directly in all mutagen versions
        if sample_rate == 0 and hasattr(audio.info, "sample_rate"):
            sample_rate = audio.info.sample_rate

        return AudioProperties(
            duration_seconds=round(duration, 2),
            sample_rate=sample_rate,
            channels=channels,
            format=fmt,
        )
    except Exception as e:
        raise AudioValidationError(f"Failed to read {fmt.upper()} file: {e}")
