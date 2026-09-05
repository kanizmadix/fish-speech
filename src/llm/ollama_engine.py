"""Local LLM responses via an Ollama server.

Still local-first: Ollama runs on this machine and the default host is
127.0.0.1. Nothing leaves the box. Enable with:

    LLM_BACKEND=ollama
    OLLAMA_MODEL=llama3.2:1b

Setup (see README "Replacing components"):

    brew install ollama
    ollama serve            # in one terminal
    ollama pull llama3.2:1b # ~1.3 GB

Implemented against Ollama's HTTP API using only the standard library, so
there is no extra dependency and no risk of an SDK version drifting from the
server. The /api/chat endpoint is stable and documented.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.app.config import Settings, settings as default_settings
from src.llm.interface import (
    LLMGenerationError,
    LLMProvider,
    LLMResponse,
    LLMUnavailableError,
    Turn,
)

# Kept short on purpose: TTS runs at roughly 3x realtime, so a chatty model
# turns into a long wait before the user hears anything.
SYSTEM_PROMPT = (
    "You are FishVoice, a voice assistant running entirely locally on the "
    "user's Mac. Your replies are spoken aloud, so keep them short: two "
    "sentences at most. Use plain words, no markdown, no bullet points, no "
    "emoji, and no code blocks. Write numbers as digits. If you do not know "
    "something, say so briefly."
)

# Cap the reply length in tokens as a second line of defence against a model
# that ignores the system prompt and monologues.
MAX_TOKENS = 160


class OllamaLLM(LLMProvider):
    """Chat completions from a local Ollama server."""

    name = "ollama"

    def __init__(self, config: Settings | None = None) -> None:
        self.settings = config or default_settings
        self.host = self.settings.ollama_host
        self.model = self.settings.ollama_model
        self.timeout = self.settings.ollama_timeout

    # ------------------------------------------------------------------
    def _get_json(self, path: str, timeout: float) -> dict:
        request = urllib.request.Request(
            f"{self.host}{path}", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def list_models(self) -> list[str]:
        """Model tags known to the server. Raises LLMUnavailableError if down."""
        try:
            payload = self._get_json("/api/tags", timeout=5)
        except urllib.error.URLError as exc:
            raise LLMUnavailableError(
                f"Cannot reach the Ollama server at {self.host} ({exc.reason}).\n"
                "Start it with:  ollama serve\n"
                "Or switch to the offline fallback with LLM_BACKEND=fallback in .env"
            ) from exc
        except (TimeoutError, OSError) as exc:
            raise LLMUnavailableError(
                f"Cannot reach the Ollama server at {self.host} ({exc}).\n"
                "Start it with:  ollama serve"
            ) from exc

        return [m.get("name", "") for m in payload.get("models", [])]

    def is_available(self) -> tuple[bool, str]:
        try:
            tags = self.list_models()
        except LLMUnavailableError as exc:
            return False, str(exc).splitlines()[0]

        if not tags:
            return False, (
                f"Ollama is running at {self.host} but has no models installed.\n"
                f"Pull one with:  ollama pull {self.model}"
            )

        # Ollama reports "llama3.2:1b"; accept a bare "llama3.2" as a match.
        wanted = self.model
        if wanted not in tags and f"{wanted}:latest" not in tags:
            base_matches = [t for t in tags if t.split(":")[0] == wanted.split(":")[0]]
            if not base_matches:
                return False, (
                    f"Ollama model {wanted!r} is not installed. Available: "
                    f"{', '.join(tags) or 'none'}\n"
                    f"Pull it with:  ollama pull {wanted}"
                )

        return True, f"ready ({self.model} @ {self.host})"

    # ------------------------------------------------------------------
    def generate_response(
        self, text: str, history: list[Turn] | None = None
    ) -> LLMResponse:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Cannot generate a response to empty text.")

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history or []:
            if turn.content.strip():
                messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": cleaned})

        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": MAX_TOKENS,
                },
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code == 404:
                raise LLMUnavailableError(
                    f"Ollama returned 404 for model {self.model!r}. "
                    f"Pull it first:  ollama pull {self.model}\n  {detail}"
                ) from exc
            raise LLMGenerationError(
                f"Ollama returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMUnavailableError(
                f"Cannot reach the Ollama server at {self.host} ({exc.reason}).\n"
                "Start it with:  ollama serve\n"
                "Or set LLM_BACKEND=fallback in .env to run without it."
            ) from exc
        except TimeoutError as exc:
            raise LLMGenerationError(
                f"Ollama did not respond within {self.timeout}s. "
                "Try a smaller model such as llama3.2:1b, or raise "
                "OLLAMA_TIMEOUT in .env"
            ) from exc
        latency = time.perf_counter() - start

        reply = (payload.get("message") or {}).get("content", "")
        reply = _clean_for_speech(reply)

        if not reply:
            raise LLMGenerationError(
                f"Ollama returned an empty reply for {cleaned!r}. "
                f"Raw payload keys: {sorted(payload)}"
            )

        return LLMResponse(
            text=reply,
            latency_s=latency,
            backend=self.name,
            model=payload.get("model", self.model),
            prompt_tokens=payload.get("prompt_eval_count"),
            completion_tokens=payload.get("eval_count"),
        )


def _clean_for_speech(text: str) -> str:
    """Strip artefacts that a TTS engine would read out literally.

    Small models emit markdown despite being told not to, and Fish Speech
    will happily pronounce "asterisk asterisk".
    """
    import re

    cleaned = text.strip()

    # Drop <think>...</think> blocks emitted by reasoning models.
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    # Fenced code blocks read terribly aloud.
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    # Inline code, bold and italic markers.
    cleaned = re.sub(r"[`*_#]+", "", cleaned)
    # Leading list bullets.
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    # Collapse whitespace, including the newlines lists leave behind.
    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip()
