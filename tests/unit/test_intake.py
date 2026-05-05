"""
Unit tests for the Intake Agent (src/agents/intake.py).

These tests verify that the intake agent correctly:
- Validates audio files (accepts valid, rejects invalid)
- Generates unique call IDs for each call
- Scans metadata fields for PII (SSN, email, phone, credit card)
- Creates temp files for valid audio
- Returns proper error messages for failures

All tests run WITHOUT any API keys, Whisper model, or external services.
"""

from __future__ import annotations

import os

import pytest

from src.agents.intake import run_intake, _scan_metadata_for_pii
from src.graph.state import AudioInput


# =============================================================================
# Valid Audio Tests
# =============================================================================

class TestIntakeValidAudio:
    """Test intake with valid audio files."""

    def test_valid_wav_passes_validation(self, make_wav_bytes):
        """A valid 5-second WAV should pass intake validation."""
        wav_data = make_wav_bytes(duration=5.0)
        audio_input = AudioInput(audio_data=wav_data, filename="call.wav")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is True
        assert result.validation_error is None
        assert result.call_id  # Should have a non-empty call ID
        assert result.detected_format == "wav"

    def test_valid_wav_creates_temp_file(self, make_wav_bytes):
        """Intake should write valid audio to a temp file."""
        wav_data = make_wav_bytes(duration=3.0)
        audio_input = AudioInput(audio_data=wav_data, filename="test.wav")
        
        result = run_intake(audio_input)
        
        assert result.temp_file_path is not None
        assert os.path.exists(result.temp_file_path)
        assert result.temp_file_path.endswith(".wav")
        
        # Cleanup
        os.unlink(result.temp_file_path)

    def test_valid_wav_extracts_properties(self, make_wav_bytes):
        """Intake should extract correct audio properties."""
        wav_data = make_wav_bytes(duration=5.0, sample_rate=16000, channels=1)
        audio_input = AudioInput(audio_data=wav_data, filename="call.wav")
        
        result = run_intake(audio_input)
        
        assert result.audio_properties.format == "wav"
        assert result.audio_properties.sample_rate == 16000
        assert result.audio_properties.channels == 1
        assert 4.9 <= result.audio_properties.duration_seconds <= 5.1
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_valid_wav_stereo(self, make_wav_bytes):
        """Stereo WAV should pass and report 2 channels."""
        wav_data = make_wav_bytes(duration=2.0, sample_rate=44100, channels=2)
        audio_input = AudioInput(audio_data=wav_data, filename="stereo.wav")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is True
        assert result.audio_properties.channels == 2
        assert result.audio_properties.sample_rate == 44100
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)


# =============================================================================
# Invalid Audio Tests
# =============================================================================

class TestIntakeInvalidAudio:
    """Test intake with invalid audio files."""

    def test_empty_file_rejected(self):
        """Empty audio data should fail validation."""
        audio_input = AudioInput(audio_data=b"", filename="empty.wav")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is False
        assert "Empty file" in result.validation_error
        assert result.temp_file_path is None

    def test_unsupported_format_rejected(self):
        """OGG format should be rejected."""
        ogg_data = b"OggS" + b"\x00" * 100
        audio_input = AudioInput(audio_data=ogg_data, filename="audio.ogg")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is False
        assert "Unsupported" in result.validation_error

    def test_text_file_rejected(self):
        """A text file should be rejected regardless of extension."""
        text_data = b"This is not audio data at all!"
        audio_input = AudioInput(audio_data=text_data, filename="fake.wav")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is False
        assert "Unsupported" in result.validation_error

    def test_wav_over_60_minutes_rejected(self, make_wav_bytes):
        """WAV longer than 60 minutes should be rejected with 'duration' error."""
        long_wav = make_wav_bytes(duration=3601.0, sample_rate=8000)
        audio_input = AudioInput(audio_data=long_wav, filename="long_call.wav")
        
        result = run_intake(audio_input)
        
        assert result.validation_passed is False
        assert "duration" in result.validation_error.lower()

    def test_failed_result_has_unknown_format(self):
        """Failed results should have detected_format='unknown'."""
        audio_input = AudioInput(audio_data=b"", filename="empty.wav")
        
        result = run_intake(audio_input)
        
        assert result.detected_format == "unknown"


# =============================================================================
# Unique Call ID Tests
# =============================================================================

class TestIntakeCallId:
    """Test that each intake generates a unique call ID."""

    def test_unique_call_ids(self, make_wav_bytes):
        """Two consecutive intakes should generate different call IDs."""
        wav_data = make_wav_bytes(duration=1.0)
        
        result1 = run_intake(AudioInput(audio_data=wav_data, filename="call1.wav"))
        result2 = run_intake(AudioInput(audio_data=wav_data, filename="call2.wav"))
        
        assert result1.call_id != result2.call_id
        
        # Cleanup
        for r in [result1, result2]:
            if r.temp_file_path and os.path.exists(r.temp_file_path):
                os.unlink(r.temp_file_path)

    def test_call_id_is_uuid_format(self, make_wav_bytes):
        """Call ID should be a valid UUID string."""
        wav_data = make_wav_bytes(duration=1.0)
        result = run_intake(AudioInput(audio_data=wav_data, filename="call.wav"))
        
        # UUID format: 8-4-4-4-12 hex characters
        parts = result.call_id.split("-")
        assert len(parts) == 5
        assert len(parts[0]) == 8
        assert len(parts[1]) == 4
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_failed_intake_still_has_call_id(self):
        """Even failed intakes should have a call ID for tracking."""
        result = run_intake(AudioInput(audio_data=b"", filename="empty.wav"))
        
        assert result.call_id  # Non-empty
        assert len(result.call_id) > 0


# =============================================================================
# PII Metadata Scanning Tests
# =============================================================================

class TestIntakePIIScanning:
    """Test PII detection in metadata fields."""

    def test_ssn_in_caller_id_detected(self, make_wav_bytes):
        """SSN in caller_id should be flagged."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            caller_id="SSN: 123-45-6789",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is True
        assert "caller_id" in result.pii_scan.pii_fields
        assert "SSN" in result.pii_scan.pii_types
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_email_in_caller_id_detected(self, make_wav_bytes):
        """Email in caller_id should be flagged."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            caller_id="john.doe@example.com",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is True
        assert "EMAIL" in result.pii_scan.pii_types
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_phone_in_department_detected(self, make_wav_bytes):
        """Phone number in department field should be flagged."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            department="Sales 555-123-4567",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is True
        assert "department" in result.pii_scan.pii_fields
        assert "PHONE" in result.pii_scan.pii_types
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_credit_card_in_caller_id_detected(self, make_wav_bytes):
        """Credit card number in caller_id should be flagged."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            caller_id="Card: 4111 1111 1111 1111",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is True
        assert "CREDIT_CARD" in result.pii_scan.pii_types
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_no_pii_in_clean_metadata(self, make_wav_bytes):
        """Clean metadata should not flag PII."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            caller_id="CUST-12345",
            department="Customer Support",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is False
        assert result.pii_scan.pii_fields == []
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_no_metadata_no_pii(self, make_wav_bytes):
        """No metadata fields should result in no PII detected."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(audio_data=wav_data, filename="call.wav")
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is False
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)

    def test_pii_in_both_fields(self, make_wav_bytes):
        """PII in both caller_id and department should flag both."""
        wav_data = make_wav_bytes(duration=1.0)
        audio_input = AudioInput(
            audio_data=wav_data,
            filename="call.wav",
            caller_id="SSN: 123-45-6789",
            department="Contact: jane@co.com",
        )
        
        result = run_intake(audio_input)
        
        assert result.pii_scan.pii_detected is True
        assert "caller_id" in result.pii_scan.pii_fields
        assert "department" in result.pii_scan.pii_fields
        assert len(result.pii_scan.pii_fields) == 2
        
        # Cleanup
        if result.temp_file_path:
            os.unlink(result.temp_file_path)


# =============================================================================
# Direct PII Scanner Tests
# =============================================================================

class TestScanMetadataForPII:
    """Test the _scan_metadata_for_pii function directly."""

    def test_scan_empty_metadata(self):
        """No metadata should return no PII."""
        audio_input = AudioInput(audio_data=b"test", filename="test.wav")
        result = _scan_metadata_for_pii(audio_input)
        assert result.pii_detected is False

    def test_scan_ssn_format(self):
        """SSN format 123-45-6789 should be detected."""
        audio_input = AudioInput(
            audio_data=b"test",
            filename="test.wav",
            caller_id="My SSN is 456-78-9012",
        )
        result = _scan_metadata_for_pii(audio_input)
        assert result.pii_detected is True
        assert "SSN" in result.pii_types
