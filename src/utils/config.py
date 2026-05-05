"""
Configuration loader for the Call Center Intelligence System.

Reads all required and optional environment variables from a .env file
and returns a frozen dataclass. The frozen dataclass ensures no code can
accidentally modify configuration values at runtime.

Usage:
    from src.utils.config import load_config
    config = load_config()
    print(config.llm_provider)  # "openai"
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """
    Immutable application configuration.

    All values come from environment variables (via .env file).
    frozen=True means once created, no attribute can be changed —
    this prevents accidental mutation of config at runtime.
    """

    # --- LLM Provider ---
    llm_provider: str          # "openai", "gemini", or "groq"
    openai_api_key: str        # OpenAI API key
    google_api_key: str        # Google Gemini API key
    groq_api_key: str          # Groq API key

    # --- Whisper ---
    whisper_model_size: str    # "tiny", "base", "small", "medium", "large-v3"

    # --- Transcription Quality ---
    confidence_threshold: float      # Min confidence for a segment (0.0-1.0)
    low_confidence_halt_ratio: float  # Max ratio of low-conf segments before flagging

    # --- Database ---
    db_path: str               # Path to SQLite database file
    db_encryption_key: str     # Optional encryption key for SQLite

    # --- Pipeline ---
    max_retries: int           # Max retry attempts per LLM call
    llm_timeout: int           # Timeout in seconds for LLM calls

    # --- LangSmith (Optional) ---
    langsmith_tracing: bool    # Whether LangSmith tracing is enabled
    langsmith_api_key: str     # LangSmith API key
    langsmith_project: str     # LangSmith project name


def load_config(env_path: str | None = None) -> Config:
    """
    Load configuration from environment variables.

    Args:
        env_path: Optional path to .env file. If None, searches current
                  directory and parent directories automatically.

    Returns:
        Frozen Config dataclass with all settings.

    The function:
    1. Loads .env file using python-dotenv
    2. Reads each variable with sensible defaults
    3. Returns an immutable Config object
    """
    # Load .env file — override=False means existing env vars take precedence
    if env_path:
        load_dotenv(env_path, override=False)
    else:
        # Search for .env in the project root
        project_root = Path(__file__).parent.parent.parent
        env_file = project_root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

    return Config(
        # LLM Provider
        llm_provider=os.getenv("LLM_PROVIDER", "openai").lower().strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),

        # Whisper
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "tiny").lower().strip(),

        # Transcription Quality
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.6")),
        low_confidence_halt_ratio=float(os.getenv("LOW_CONFIDENCE_HALT_RATIO", "0.5")),

        # Database
        db_path=os.getenv("DB_PATH", "data/calls.db"),
        db_encryption_key=os.getenv("DB_ENCRYPTION_KEY", ""),

        # Pipeline
        max_retries=int(os.getenv("MAX_RETRIES_PER_NODE", "3")),
        llm_timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "60")),

        # LangSmith
        langsmith_tracing=os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true",
        langsmith_api_key=os.getenv("LANGCHAIN_API_KEY", ""),
        langsmith_project=os.getenv("LANGCHAIN_PROJECT", "call-center-intelligence"),
    )
