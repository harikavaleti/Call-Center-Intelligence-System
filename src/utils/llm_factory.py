"""
LLM Provider Factory — Switch between OpenAI, Gemini, and Groq with one env var.

Supports three providers:
- "openai"  → ChatOpenAI(model="gpt-4o")         ~$0.03/call
- "gemini"  → ChatGoogleGenerativeAI(model="gemini-2.0-flash")  1,500 req/day free
- "groq"    → ChatGroq(model="llama-3.3-70b-versatile")  30 RPM free

WHY A FACTORY?
Without provider abstraction, switching from a paid to a free LLM requires
code changes throughout the codebase. With the factory, changing one env var
(LLM_PROVIDER=gemini) switches the entire system. Zero code changes.
This is critical for cost control at 5,000 calls/day.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Default models per provider
_DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.0-flash",
    "groq": "llama-3.3-70b-versatile",
}


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    timeout: int | None = None,
    temperature: float = 0.0,
) -> Any:
    """
    Create an LLM instance for the specified provider.
    
    Args:
        provider: "openai", "gemini", or "groq". Defaults to LLM_PROVIDER env var.
        model: Model name. Defaults to the provider's default model.
        timeout: Request timeout in seconds. Defaults to LLM_TIMEOUT_SECONDS env var.
        temperature: Sampling temperature. 0.0 for deterministic output.
    
    Returns:
        A LangChain chat model instance.
    
    Raises:
        ValueError: If provider is not supported.
    """
    # Read from env if not provided
    provider = provider or os.getenv("LLM_PROVIDER", "openai")
    provider = provider.lower().strip()
    model = model or os.getenv("LLM_MODEL") or _DEFAULT_MODELS.get(provider)
    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    
    logger.info(f"Creating LLM: provider={provider}, model={model}, timeout={timeout}s")
    
    if provider == "openai":
        return _create_openai(model, timeout, temperature)
    elif provider == "gemini":
        return _create_gemini(model, timeout, temperature)
    elif provider == "groq":
        return _create_groq(model, timeout, temperature)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            f"Supported: openai, gemini, groq"
        )


def _create_openai(model: str, timeout: int, temperature: float) -> Any:
    """Create OpenAI ChatGPT instance."""
    from langchain_openai import ChatOpenAI
    
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        timeout=timeout,
    )


def _create_gemini(model: str, timeout: int, temperature: float) -> Any:
    """Create Google Gemini instance."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        timeout=timeout,
    )


def _create_groq(model: str, timeout: int, temperature: float) -> Any:
    """Create Groq (Llama) instance."""
    from langchain_groq import ChatGroq
    
    return ChatGroq(
        model=model,
        temperature=temperature,
        timeout=timeout,
    )
