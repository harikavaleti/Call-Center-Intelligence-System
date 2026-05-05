"""
Shared test fixtures for the Call Center Intelligence System.

This file is automatically loaded by pytest before any test runs.
Fixtures defined here are available to ALL test files across all suites
(unit, integration, security) without needing to import them.

Key fixtures:
- make_wav_bytes: Generates valid WAV audio bytes for testing
- db_engine: Creates a fresh temporary SQLite database per test session
"""

from __future__ import annotations

import io
import struct
import wave
import tempfile
import os

import pytest


@pytest.fixture
def make_wav_bytes():
    """
    Factory fixture that generates valid WAV audio bytes.
    
    Returns a function that creates WAV audio data with configurable
    duration, sample rate, and channels. The generated audio is silence
    (all zeros) — we don't need actual sound for testing pipeline logic.
    
    Usage in tests:
        def test_something(make_wav_bytes):
            wav_data = make_wav_bytes(duration=5.0, sample_rate=16000)
            # wav_data is valid WAV bytes that pass format detection
    
    Why a factory fixture?
    Different tests need different durations (5s for valid, 3601s for too-long).
    A factory lets each test specify exactly what it needs.
    """
    def _make(
        duration: float = 5.0,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,  # 16-bit audio
    ) -> bytes:
        """
        Generate valid WAV audio bytes.
        
        Args:
            duration: Audio length in seconds
            sample_rate: Samples per second (Hz)
            channels: Number of channels (1=mono, 2=stereo)
            sample_width: Bytes per sample (2=16-bit)
            
        Returns:
            Valid WAV file as bytes
        """
        num_frames = int(duration * sample_rate)
        # Generate silence (zero bytes) — actual audio content doesn't matter for tests
        audio_data = b"\x00" * (num_frames * channels * sample_width)
        
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)
        
        return buf.getvalue()
    
    return _make


@pytest.fixture
def sample_wav_5s(make_wav_bytes) -> bytes:
    """Pre-built 5-second WAV file for quick use in tests."""
    return make_wav_bytes(duration=5.0, sample_rate=16000)


@pytest.fixture
def tmp_db_path():
    """
    Create a temporary database path for testing.
    
    Returns a path to a temporary file that will be cleaned up
    after the test completes. Used for database integration tests
    to ensure each test gets a fresh, isolated database.
    """
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    # Cleanup after test
    if os.path.exists(path):
        os.unlink(path)
