"""LLM / response-layer contract.

`LLMProvider` is intentionally minimal: text in, text out. The first
prototype needs the voice loop working, not a sophisticated agent.

Two implementations ship:
  * FallbackLLM  - deterministic, no download, always available
  * OllamaLLM    - a real local model served by Ollama
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class LLMUnavailableError(RuntimeError):
    """The backend cannot be reached or is not installed."""


class LLMGenerationError(RuntimeError):
    """The backend was reachable but failed to produce a response."""


@dataclass
class Turn:
    """One message in the conversation."""

    role: str  # "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    """A generated reply."""

    text: str
    latency_s: float = 0.0
    backend: str = "unknown"
    model: str | None = None

    # Populated by backends that report usage; None when unknown.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProvider(ABC):
    """text -> response text."""

    name: str = "llm"

    @abstractmethod
    def generate_response(
        self, text: str, history: list[Turn] | None = None
    ) -> LLMResponse:
        """Produce a reply to `text`.

        Args:
            text: The user's message (typically an ASR transcript).
            history: Prior turns, oldest first. Backends may ignore this.

        Raises:
            LLMUnavailableError: backend unreachable.
            LLMGenerationError: generation failed.
            ValueError: `text` is empty.
        """

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Cheap readiness probe returning ``(ok, reason)``."""
