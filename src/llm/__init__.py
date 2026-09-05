"""LLM / response layer.

`get_llm()` returns the backend named by LLM_BACKEND, falling back to the
deterministic responder when a local LLM is configured but unreachable. That
degradation is deliberate: a missing Ollama server should not break the
voice pipeline, which is the thing under test.
"""

from __future__ import annotations

import threading

from src.app.config import Settings, settings as default_settings
from src.llm.fallback import FallbackLLM
from src.llm.interface import (
    LLMGenerationError,
    LLMProvider,
    LLMResponse,
    LLMUnavailableError,
    Turn,
)
from src.llm.ollama_engine import OllamaLLM

__all__ = [
    "FallbackLLM",
    "LLMGenerationError",
    "LLMProvider",
    "LLMResponse",
    "LLMUnavailableError",
    "OllamaLLM",
    "Turn",
    "build_llm",
    "get_llm",
]


def build_llm(
    config: Settings | None = None, *, strict: bool = False
) -> tuple[LLMProvider, str | None]:
    """Construct the configured backend.

    Returns ``(provider, warning)``. `warning` is non-None when the requested
    backend was unavailable and the fallback was substituted.

    Args:
        strict: raise LLMUnavailableError instead of substituting.
    """
    cfg = config or default_settings

    if cfg.llm_backend == "ollama":
        ollama = OllamaLLM(cfg)
        ok, reason = ollama.is_available()
        if ok:
            return ollama, None
        if strict:
            raise LLMUnavailableError(reason)
        return (
            FallbackLLM(seed=None),
            f"LLM_BACKEND=ollama is unavailable, using the deterministic "
            f"fallback instead. Reason: {reason}",
        )

    return FallbackLLM(seed=None), None


_singleton: LLMProvider | None = None
_singleton_lock = threading.Lock()


def get_llm(config: Settings | None = None) -> LLMProvider:
    """Process-wide LLM provider."""
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton, _ = build_llm(config)
    return _singleton
