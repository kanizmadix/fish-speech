"""Deterministic response layer. No model, no download, always available.

Purpose: let the voice path (ASR -> response -> TTS) be tested and debugged
before committing to a multi-GB local LLM download. Because it is
deterministic, a wrong answer here is always a bug in the pipeline rather
than model randomness.

Replies are deliberately short. Fish Speech synthesises at roughly 3x
realtime on this hardware, so every extra spoken second costs ~3 seconds of
waiting. Terse replies keep the loop usable.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

from src.llm.interface import LLMProvider, LLMResponse, Turn


@dataclass(frozen=True)
class Rule:
    """A regex matched against the lower-cased transcript."""

    pattern: re.Pattern[str]
    replies: tuple[str, ...]


def _rule(pattern: str, *replies: str) -> Rule:
    return Rule(re.compile(pattern, re.IGNORECASE), replies)


# Order matters: the first match wins, so put specific patterns first.
_RULES: tuple[Rule, ...] = (
    # --- Identity -------------------------------------------------------
    _rule(
        r"\b(what|who)(\s+is|'s|\s+are)?\s+your\s+name\b|\bwho\s+are\s+you\b",
        "I am FishVoice, a local voice assistant running entirely on your Mac.",
    ),
    _rule(
        r"\bwhat\s+(can|do)\s+you\s+do\b|\bhelp\b",
        "I listen with Whisper, think locally, and speak with Fish Speech. "
        "Ask me the time, or say hello to test the pipeline.",
    ),
    # --- Greetings ------------------------------------------------------
    _rule(
        r"^\s*(hello|hi|hey|yo|greetings)\b",
        "Hello! The local voice pipeline is working.",
    ),
    _rule(
        r"\bgood\s+(morning|afternoon|evening)\b",
        "Good day. The local voice pipeline is working.",
    ),
    # --- Pipeline self-checks -------------------------------------------
    _rule(
        r"\b(are\s+you\s+(there|working)|can\s+you\s+hear\s+me|test(ing)?)\b",
        "Yes, I can hear you. Speech recognition and synthesis are both working.",
    ),
    _rule(
        r"\b(how\s+are\s+you|how'?s\s+it\s+going)\b",
        "Running locally and working correctly. How can I help?",
    ),
    # --- Capability questions the fallback genuinely cannot answer -------
    _rule(
        r"\b(weather|forecast|temperature\s+outside)\b",
        "I have no internet access, so I cannot check the weather. "
        "That is the trade-off for running entirely offline.",
    ),
    _rule(
        r"\b(search|google|look\s+up)\b",
        "I cannot search the web. Everything I do runs locally on this machine.",
    ),
    # --- Closing --------------------------------------------------------
    _rule(
        r"\b(thanks|thank\s+you|cheers)\b",
        "You are welcome.",
    ),
    _rule(
        r"\b(bye|goodbye|see\s+you|good\s?night)\b",
        "Goodbye. Say hello any time to start again.",
    ),
)

# Used when nothing matches. Echoes the transcript so it is obvious from the
# audio alone whether ASR heard the right words.
#
# Kept short deliberately. An earlier, chattier version ("...the fallback
# response layer has no answer for that. Set LLM_BACKEND to ollama for real
# replies.") took 240 tokens and 31s to synthesise, which made every
# unmatched question feel broken. Synthesis costs ~3x the audio length, so
# wording here is a latency decision, not just a style one.
_ECHO_TEMPLATES: tuple[str, ...] = (
    "I heard: {text}. Enable Ollama for a real answer.",
    "You said: {text}. The fallback cannot answer that.",
)

# Long transcripts are truncated before being echoed, so a rambling question
# does not produce a minute of synthesis.
_ECHO_MAX_CHARS = 90

_TIME_PATTERN = re.compile(
    r"\bwhat(\s+is|'s)?\s+the\s+time\b|\bwhat\s+time\s+is\s+it\b", re.IGNORECASE
)
_DATE_PATTERN = re.compile(
    r"\bwhat(\s+is|'s)?\s+(the\s+)?(date|day)\b|\bwhat\s+day\s+is\s+it\b",
    re.IGNORECASE,
)

# Trailing punctuation and filler that Whisper adds, stripped before matching.
_STRIP_CHARS = " \t\n.,!?;:\"'"


class FallbackLLM(LLMProvider):
    """Rule-based replies. Deterministic unless `seed` is None."""

    name = "fallback"

    def __init__(self, seed: int | None = 0) -> None:
        # A fixed seed keeps multi-reply rules reproducible for tests. Pass
        # seed=None for variety in interactive use.
        self._rng = random.Random(seed)

    def is_available(self) -> tuple[bool, str]:
        # No model, no network, no files. Cannot be unavailable.
        return True, "ready (deterministic, no model required)"

    def generate_response(
        self, text: str, history: list[Turn] | None = None
    ) -> LLMResponse:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Cannot generate a response to empty text.")

        start = time.perf_counter()
        reply = self._reply_for(cleaned)
        latency = time.perf_counter() - start

        return LLMResponse(
            text=reply,
            latency_s=latency,
            backend=self.name,
            model="rule-based",
        )

    # ------------------------------------------------------------------
    def _reply_for(self, text: str) -> str:
        probe = text.strip(_STRIP_CHARS)

        # Time and date are computed, so they cannot be plain rules.
        if _TIME_PATTERN.search(probe):
            return f"It is {time.strftime('%-I:%M %p').lower()}."
        if _DATE_PATTERN.search(probe):
            return f"Today is {time.strftime('%A, %B %-d, %Y')}."

        for rule in _RULES:
            if rule.pattern.search(probe):
                return self._rng.choice(rule.replies)

        echo = probe.rstrip(_STRIP_CHARS)
        if len(echo) > _ECHO_MAX_CHARS:
            echo = echo[:_ECHO_MAX_CHARS].rsplit(" ", 1)[0] + ", and so on"

        template = self._rng.choice(_ECHO_TEMPLATES)
        return template.format(text=echo)
