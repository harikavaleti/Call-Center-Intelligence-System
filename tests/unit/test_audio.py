"""
Unit tests for audio format detection, validation, and property extraction.

These tests verify the foundation of the entire pipeline:
- Magic-byte format detection catches the TRUE format, not the file extension
- Validation rejects empty, oversized, too-long, and unsupported files
- Property extraction returns correct duration, sample rate, and channels

All tests run WITHOUT any API keys, Whisper model, or external services.
They use the make_wav_bytes fixture from conftest.py to generate test audio.
"""

from __future__ import annotations

import pytest

from src.utils.audio import (
    AudioProperties,
    AudioValidationError,
    ValidationResult,
    detect_audio_format,
    extract_audio_properties,
    validate_audio_file,
    MAX_FILE_SIZE_BYTES,
    MAX_DURATION_SECONDS,
    SUPPORTED_FORMATS,
)


# =============================================================================
# Format Detection Tests (Magic Bytes)
# =============================================================================

class TestDetectAudioFormat:
    """Test magic-byte format detection for all supported and unsupported formats."""

    def test_detect_wav_format(self, make_wav_bytes):
        """WAV files start with RIFF....WAVE — detect correctly."""
        wav_data = make_wav_bytes(duration=1.0)
        assert detect_audio_format(wav_data) == "wav"

    def test_detect_wav_from_raw_bytes(self):
        """WAV detection works with just the magic bytes (no full file needed)."""
        # RIFF + 4 bytes size + WAVE
        wav_header = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE"
        assert detect_audio_format(wav_header) == "wav"

    def test_detect_mp3_id3_tag(self):
        """MP3 files with ID3v2 tags start with 'ID3'."""
        mp3_data = b"ID3" + b"\x00" * 100
        assert detect_audio_format(mp3_data) == "mp3"

    def test_detect_mp3_sync_bits(self):
        """Raw MP3 frames start with 0xFF followed by sync bits (0xFB, 0xE0, etc.)."""
        # 0xFF 0xFB = valid MP3 frame sync (MPEG1, Layer 3)
        mp3_data = b"\xff\xfb\x90\x00" + b"\x00" * 100
        assert detect_audio_format(mp3_data) == "mp3"

    def test_detect_mp3_sync_bits_variant(self):
        """Another valid MP3 sync pattern: 0xFF 0xE0."""
        mp3_data = b"\xff\xe0" + b"\x00" * 100
        assert detect_audio_format(mp3_data) == "mp3"

    def test_detect_flac_format(self):
        """FLAC files start with 'fLaC' magic bytes."""
        flac_data = b"fLaC" + b"\x00" * 100
        assert detect_audio_format(flac_data) == "flac"

    def test_detect_m4a_format(self):
        """M4A/MP4 files have 'ftyp' at bytes 4-7."""
        # First 4 bytes = box size, then 'ftyp'
        m4a_data = b"\x00\x00\x00\x20" + b"ftyp" + b"M4A " + b"\x00" * 100
        assert detect_audio_format(m4a_data) == "m4a"

    def test_detect_unknown_format(self):
        """Random bytes should return 'unknown'."""
        random_data = b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b"
        assert detect_audio_format(random_data) == "unknown"

    def test_detect_empty_data(self):
        """Empty bytes should return 'unknown'."""
        assert detect_audio_format(b"") == "unknown"

    def test_detect_too_short_data(self):
        """Data shorter than 4 bytes should return 'unknown'."""
        assert detect_audio_format(b"\x00\x01") == "unknown"

    def test_detect_ogg_returns_unknown(self):
        """OGG format (starts with 'OggS') is NOT supported — should return 'unknown'."""
        ogg_data = b"OggS" + b"\x00" * 100
        assert detect_audio_format(ogg_data) == "unknown"

    def test_detect_text_file_returns_unknown(self):
        """A text file renamed to .wav should be detected as 'unknown'."""
        text_data = b"Hello, this is not audio data at all!"
        assert detect_audio_format(text_data) == "unknown"

    def test_detect_pdf_returns_unknown(self):
        """A PDF file should be detected as 'unknown'."""
        pdf_data = b"%PDF-1.4" + b"\x00" * 100
        assert detect_audio_format(pdf_data) == "unknown"


# =============================================================================
# Validation Tests
# =============================================================================

class TestValidateAudioFile:
    """Test audio file validation (empty, size, format, duration checks)."""

    def test_valid_wav_file(self, make_wav_bytes):
        """A normal 5-second WAV file should pass validation."""
        wav_data = make_wav_bytes(duration=5.0)
        result = validate_audio_file(wav_data, "call.wav")
        assert result.is_valid is True
        assert result.error == ""

    def test_valid_short_wav(self, make_wav_bytes):
        """Even a 1-second WAV should pass validation."""
        wav_data = make_wav_bytes(duration=1.0)
        result = validate_audio_file(wav_data, "short.wav")
        assert result.is_valid is True

    def test_reject_empty_file(self):
        """Empty files must be rejected with a clear error message."""
        result = validate_audio_file(b"", "empty.wav")
        assert result.is_valid is False
        assert "Empty file" in result.error

    def test_reject_none_data(self):
        """None data should be treated as empty."""
        result = validate_audio_file(None, "none.wav")
        assert result.is_valid is False
        assert "Empty file" in result.error

    def test_reject_unsupported_format(self):
        """Files with unsupported magic bytes should be rejected."""
        ogg_data = b"OggS" + b"\x00" * 100
        result = validate_audio_file(ogg_data, "audio.ogg")
        assert result.is_valid is False
        assert "Unsupported" in result.error

    def test_reject_text_file_renamed_to_wav(self):
        """A text file renamed to .wav should be caught by magic-byte detection."""
        text_data = b"This is just a text file, not audio!"
        result = validate_audio_file(text_data, "fake.wav")
        assert result.is_valid is False
        assert "Unsupported" in result.error

    def test_reject_oversized_file(self, make_wav_bytes):
        """Files larger than 50 MB should be rejected."""
        # Create data just over the limit
        oversized_data = b"\x00" * (MAX_FILE_SIZE_BYTES + 1)
        # Give it WAV magic bytes so it passes format check
        wav_header = make_wav_bytes(duration=1.0)
        # We need to make a file that's actually over 50MB with valid WAV header
        # Simpler: just use raw bytes with RIFF header
        big_data = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"\x00" * (MAX_FILE_SIZE_BYTES + 1)
        result = validate_audio_file(big_data, "huge.wav")
        assert result.is_valid is False
        assert "exceeds maximum" in result.error.lower()

    def test_reject_wav_over_60_minutes(self, make_wav_bytes):
        """WAV files longer than 60 minutes should be rejected with 'duration' error."""
        # Create a WAV that's 3601 seconds (just over 60 minutes)
        long_wav = make_wav_bytes(duration=3601.0, sample_rate=8000)
        result = validate_audio_file(long_wav, "long_call.wav")
        assert result.is_valid is False
        assert "duration" in result.error.lower()

    def test_supported_formats_constant(self):
        """Verify the SUPPORTED_FORMATS set contains exactly the 4 required formats."""
        assert SUPPORTED_FORMATS == {"wav", "mp3", "flac", "m4a"}

    def test_max_file_size_is_50mb(self):
        """Verify MAX_FILE_SIZE_BYTES is exactly 50 MB."""
        assert MAX_FILE_SIZE_BYTES == 50 * 1024 * 1024

    def test_max_duration_is_3600(self):
        """Verify MAX_DURATION_SECONDS is exactly 3600 (60 minutes)."""
        assert MAX_DURATION_SECONDS == 3600


# =============================================================================
# Property Extraction Tests
# =============================================================================

class TestExtractAudioProperties:
    """Test audio property extraction (duration, sample rate, channels)."""

    def test_wav_properties_5_seconds(self, make_wav_bytes):
        """Extract properties from a 5-second 16kHz mono WAV."""
        wav_data = make_wav_bytes(duration=5.0, sample_rate=16000, channels=1)
        props = extract_audio_properties(wav_data, "wav")
        
        assert isinstance(props, AudioProperties)
        assert 4.9 <= props.duration_seconds <= 5.1  # Allow small rounding
        assert props.sample_rate == 16000
        assert props.channels == 1
        assert props.format == "wav"

    def test_wav_properties_stereo(self, make_wav_bytes):
        """Extract properties from a stereo WAV file."""
        wav_data = make_wav_bytes(duration=3.0, sample_rate=44100, channels=2)
        props = extract_audio_properties(wav_data, "wav")
        
        assert 2.9 <= props.duration_seconds <= 3.1
        assert props.sample_rate == 44100
        assert props.channels == 2

    def test_wav_properties_different_sample_rates(self, make_wav_bytes):
        """Verify correct sample rate extraction for different rates."""
        for rate in [8000, 16000, 22050, 44100, 48000]:
            wav_data = make_wav_bytes(duration=1.0, sample_rate=rate)
            props = extract_audio_properties(wav_data, "wav")
            assert props.sample_rate == rate, f"Expected {rate}, got {props.sample_rate}"

    def test_wav_properties_10_seconds(self, make_wav_bytes):
        """Verify duration extraction for a 10-second file."""
        wav_data = make_wav_bytes(duration=10.0, sample_rate=16000)
        props = extract_audio_properties(wav_data, "wav")
        assert 9.9 <= props.duration_seconds <= 10.1

    def test_extract_corrupt_wav_raises_error(self):
        """Corrupt WAV data should raise AudioValidationError."""
        corrupt_data = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"\xff" * 50
        with pytest.raises(AudioValidationError):
            extract_audio_properties(corrupt_data, "wav")

    def test_extract_unsupported_format_raises_error(self):
        """Requesting properties for an unsupported format should raise error."""
        with pytest.raises(AudioValidationError):
            extract_audio_properties(b"\x00" * 100, "ogg")


# =============================================================================
# Edge Case Tests
# =============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_exactly_50mb_file_passes(self, make_wav_bytes):
        """A file that is exactly 50 MB should pass (boundary test)."""
        # Create WAV header + data that's exactly at the limit
        wav_data = make_wav_bytes(duration=1.0)
        # Pad to exactly MAX_FILE_SIZE_BYTES
        padded = wav_data + b"\x00" * (MAX_FILE_SIZE_BYTES - len(wav_data))
        # This should still pass since it's not OVER the limit
        # But the padding makes it not a valid WAV anymore for property extraction
        # For validation, it just needs valid magic bytes and be <= 50MB
        result = validate_audio_file(padded, "exact50mb.wav")
        assert result.is_valid is True

    def test_validation_result_dataclass(self):
        """ValidationResult should have correct default values."""
        result = ValidationResult(is_valid=True)
        assert result.is_valid is True
        assert result.error == ""

    def test_audio_properties_dataclass(self):
        """AudioProperties should store all fields correctly."""
        props = AudioProperties(
            duration_seconds=5.0,
            sample_rate=16000,
            channels=1,
            format="wav",
        )
        assert props.duration_seconds == 5.0
        assert props.sample_rate == 16000
        assert props.channels == 1
        assert props.format == "wav"
