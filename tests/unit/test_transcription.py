"""
Unit tests for the Transcription Agent (src/agents/transcription.py).

All tests use MOCKED Whisper — no real model loading, no audio processing.
This lets us test the transcription logic (cleaning, diarization, confidence,
caching) without needing faster-whisper installed or any audio files.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.agents.transcription import (
    SpeakerDiarizer,
    _clean_transcript_text,
    _compute_audio_hash,
    _compute_confidence,
    run_transcription,
)
from src.graph.state import IntakeResult, TranscriptionSegment


# =============================================================================
# Transcript Cleaning Tests
# =============================================================================

class TestCleanTranscriptText:
    """Test Whisper artifact removal."""

    def test_remove_blank_audio_tag(self):
        assert _clean_transcript_text("[BLANK_AUDIO] Hello") == "Hello"

    def test_remove_blank_audio_case_insensitive(self):
        assert _clean_transcript_text("[blank_audio] test") == "test"

    def test_collapse_repeated_dots(self):
        result = _clean_transcript_text("Wait...... let me check")
        assert "......" not in result
        assert "..." in result

    def test_remove_youtube_footer(self):
        result = _clean_transcript_text("Great call. Thanks for watching!")
        assert "thanks for watching" not in result.lower()

    def test_remove_non_speech_labels(self):
        assert "[music]" not in _clean_transcript_text("Hello [music] world")
        assert "[applause]" not in _clean_transcript_text("[applause] Thank you")
        assert "[laughter]" not in _clean_transcript_text("Ha [laughter]")

    def test_collapse_repeated_phrases(self):
        result = _clean_transcript_text("thank you thank you thank you very much")
        # Should collapse the repeated "thank you" instances
        assert result.count("thank you") <= 2

    def test_clean_whitespace(self):
        result = _clean_transcript_text("  Hello   world  ")
        assert result == "Hello world"

    def test_empty_string_unchanged(self):
        assert _clean_transcript_text("") == ""

    def test_normal_text_unchanged(self):
        text = "Hello, how can I help you today?"
        assert _clean_transcript_text(text) == text


# =============================================================================
# Confidence Scoring Tests
# =============================================================================

class TestComputeConfidence:
    """Test per-segment confidence computation."""

    def test_perfect_confidence(self):
        """avg_logprob=0, no_speech_prob=0 → confidence near 1.0."""
        conf = _compute_confidence(avg_logprob=0.0, no_speech_prob=0.0)
        assert conf == 1.0

    def test_low_confidence(self):
        """Very negative logprob + high no_speech → low confidence."""
        conf = _compute_confidence(avg_logprob=-2.0, no_speech_prob=0.9)
        assert conf < 0.2

    def test_medium_confidence(self):
        """Moderate values → medium confidence."""
        conf = _compute_confidence(avg_logprob=-0.5, no_speech_prob=0.2)
        assert 0.3 < conf < 0.8

    def test_confidence_clamped_to_zero(self):
        """Very negative logprob should clamp logprob_conf to 0."""
        conf = _compute_confidence(avg_logprob=-5.0, no_speech_prob=0.0)
        assert conf >= 0.0

    def test_confidence_clamped_to_one(self):
        """Positive logprob should clamp logprob_conf to 1."""
        conf = _compute_confidence(avg_logprob=1.0, no_speech_prob=0.0)
        assert conf <= 1.0

    def test_confidence_is_rounded(self):
        """Confidence should be rounded to 4 decimal places."""
        conf = _compute_confidence(avg_logprob=-0.3, no_speech_prob=0.1)
        assert conf == round(conf, 4)


# =============================================================================
# Speaker Diarization Tests
# =============================================================================

class TestSpeakerDiarizer:
    """Test heuristic speaker assignment."""

    def _make_seg(self, text: str, start: float, end: float) -> TranscriptionSegment:
        return TranscriptionSegment(text=text, start=start, end=end, confidence=0.9)

    def test_agent_pattern_detected(self):
        """'Thank you for calling' should be labeled Agent."""
        segs = [self._make_seg("Thank you for calling Acme Corp", 0.0, 3.0)]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Agent"

    def test_customer_pattern_detected(self):
        """'I'm calling about my account' should be labeled Customer."""
        segs = [self._make_seg("I'm calling about my account", 0.0, 3.0)]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Customer"

    def test_gap_based_switching(self):
        """A gap > 1.2s should switch speakers."""
        segs = [
            self._make_seg("Thank you for calling", 0.0, 2.0),
            self._make_seg("Yes hello", 4.0, 5.0),  # 2.0s gap
        ]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Agent"
        assert result[1].speaker == "Customer"

    def test_question_answer_switching(self):
        """A question mark should trigger speaker switch."""
        segs = [
            self._make_seg("How can I help you today?", 0.0, 2.0),
            self._make_seg("I need to check my balance", 2.1, 4.0),
        ]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Agent"
        assert result[1].speaker == "Customer"

    def test_empty_segments(self):
        """Empty list should return empty list."""
        diarizer = SpeakerDiarizer()
        assert diarizer.assign_speakers([]) == []

    def test_first_segment_defaults_to_agent(self):
        """First segment without patterns defaults to Agent."""
        segs = [self._make_seg("Hello there", 0.0, 1.0)]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Agent"

    def test_multiple_agent_patterns(self):
        """'Let me check that for you' should be Agent."""
        segs = [self._make_seg("Let me check that for you", 0.0, 2.0)]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Agent"

    def test_customer_need_pattern(self):
        """'I need help with...' should be Customer."""
        segs = [self._make_seg("I need help with my subscription", 0.0, 3.0)]
        diarizer = SpeakerDiarizer()
        result = diarizer.assign_speakers(segs)
        assert result[0].speaker == "Customer"


# =============================================================================
# SHA-256 Hashing Tests
# =============================================================================

class TestAudioHash:
    """Test SHA-256 audio file hashing."""

    def test_hash_produces_hex_string(self):
        """Hash should be a 64-character hex string."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(b"test audio data")
            f.flush()
            hash_val = _compute_audio_hash(f.name)
        os.unlink(f.name)
        assert len(hash_val) == 64
        assert all(c in "0123456789abcdef" for c in hash_val)

    def test_same_content_same_hash(self):
        """Identical content should produce identical hashes."""
        data = b"identical audio content"
        paths = []
        for _ in range(2):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(data)
                paths.append(f.name)
        
        h1 = _compute_audio_hash(paths[0])
        h2 = _compute_audio_hash(paths[1])
        
        for p in paths:
            os.unlink(p)
        
        assert h1 == h2

    def test_different_content_different_hash(self):
        """Different content should produce different hashes."""
        paths = []
        for i in range(2):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(f"audio content {i}".encode())
                paths.append(f.name)
        
        h1 = _compute_audio_hash(paths[0])
        h2 = _compute_audio_hash(paths[1])
        
        for p in paths:
            os.unlink(p)
        
        assert h1 != h2


# =============================================================================
# Mocked Transcription Tests
# =============================================================================

class TestRunTranscription:
    """Test run_transcription with mocked Whisper model."""

    def _make_mock_segment(
        self, text: str, start: float, end: float,
        avg_logprob: float = -0.2, no_speech_prob: float = 0.1,
    ):
        """Create a mock Whisper segment object."""
        seg = MagicMock()
        seg.text = text
        seg.start = start
        seg.end = end
        seg.avg_logprob = avg_logprob
        seg.no_speech_prob = no_speech_prob
        return seg

    def _make_intake(self, tmp_path) -> IntakeResult:
        """Create an IntakeResult with a temp audio file."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio data for testing")
        return IntakeResult(
            call_id="test-call-123",
            validation_passed=True,
            temp_file_path=str(audio_file),
            detected_format="wav",
        )

    @patch("src.agents.transcription._get_whisper_model")
    def test_basic_transcription(self, mock_get_model, tmp_path):
        """Mocked Whisper should produce a TranscriptionResult."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        
        mock_segments = [
            self._make_mock_segment("Thank you for calling Acme Corp", 0.0, 3.0),
            self._make_mock_segment("I need help with my account", 3.5, 6.0),
        ]
        mock_model.transcribe.return_value = (iter(mock_segments), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        result = run_transcription(intake)
        
        assert result.call_id == "test-call-123"
        assert len(result.segments) == 2
        assert result.full_text  # Non-empty
        assert result.language == "en"

    @patch("src.agents.transcription._get_whisper_model")
    def test_speaker_labels_assigned(self, mock_get_model, tmp_path):
        """Segments should get Agent/Customer labels."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        
        mock_segments = [
            self._make_mock_segment("Thank you for calling", 0.0, 2.0),
            self._make_mock_segment("I'm calling about my bill", 3.5, 6.0),
        ]
        mock_model.transcribe.return_value = (iter(mock_segments), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        result = run_transcription(intake)
        
        assert result.segments[0].speaker == "Agent"
        assert result.segments[1].speaker == "Customer"

    @patch("src.agents.transcription._get_whisper_model")
    def test_blank_audio_cleaned(self, mock_get_model, tmp_path):
        """[BLANK_AUDIO] segments should be removed."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        
        mock_segments = [
            self._make_mock_segment("[BLANK_AUDIO]", 0.0, 1.0),
            self._make_mock_segment("Hello there", 1.0, 2.0),
        ]
        mock_model.transcribe.return_value = (iter(mock_segments), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        result = run_transcription(intake)
        
        # BLANK_AUDIO segment should be filtered out (empty after cleaning)
        assert len(result.segments) == 1
        assert result.segments[0].text == "Hello there"

    @patch("src.agents.transcription._get_whisper_model")
    def test_confidence_computed(self, mock_get_model, tmp_path):
        """Each segment should have a computed confidence score."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        
        mock_segments = [
            self._make_mock_segment("Hello", 0.0, 1.0, avg_logprob=-0.1, no_speech_prob=0.05),
        ]
        mock_model.transcribe.return_value = (iter(mock_segments), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        result = run_transcription(intake)
        
        assert result.segments[0].confidence > 0.0
        assert result.segments[0].confidence <= 1.0

    @patch("src.agents.transcription._get_whisper_model")
    def test_low_confidence_flagging(self, mock_get_model, tmp_path):
        """Mostly low-confidence segments should flag the result."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        
        # All segments with very low confidence
        mock_segments = [
            self._make_mock_segment("mumble", 0.0, 1.0, avg_logprob=-3.0, no_speech_prob=0.9),
            self._make_mock_segment("unclear", 1.0, 2.0, avg_logprob=-3.0, no_speech_prob=0.9),
            self._make_mock_segment("noise", 2.0, 3.0, avg_logprob=-3.0, no_speech_prob=0.9),
        ]
        mock_model.transcribe.return_value = (iter(mock_segments), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        result = run_transcription(intake, confidence_threshold=0.6, low_confidence_halt_ratio=0.5)
        
        assert result.is_flagged is True
        assert result.flag_reason is not None

    def test_no_audio_path_returns_flagged(self):
        """Missing audio path should return flagged result."""
        intake = IntakeResult(
            call_id="no-path",
            validation_passed=True,
            temp_file_path=None,
        )
        result = run_transcription(intake)
        assert result.is_flagged is True
        assert "No audio file path" in result.flag_reason

    @patch("src.agents.transcription._get_whisper_model")
    def test_call_id_propagated(self, mock_get_model, tmp_path):
        """Result call_id should match intake call_id."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_model.transcribe.return_value = (iter([
            self._make_mock_segment("Hello", 0.0, 1.0),
        ]), mock_info)
        mock_get_model.return_value = mock_model
        
        intake = self._make_intake(tmp_path)
        intake.call_id = "unique-id-xyz"
        result = run_transcription(intake)
        
        assert result.call_id == "unique-id-xyz"
