"""TTS provider contract.

Any text-to-speech backend used by FishVoice implements `TTSProvider`. The
pipeline only ever talks to this interface, so Fish Speech can be swapped
for another engine without touching the rest of the app.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class TTSUnavailableError(RuntimeError):
    """The backend cannot run: missing source, missing weights, bad config.

    Raised with an actionable message (which script to run), never a bare
    "something went wrong".
    """


class TTSSynthesisError(RuntimeError):
    """The backend loaded but failed to produce audio for this input."""


@dataclass
class SynthesisResult:
    """Audio produced by a TTS backend."""

    path: Path
    """WAV file written to disk."""

    audio: np.ndarray
    """Mono float32 samples in roughly [-1, 1]."""

    sample_rate: int

    latency_s: float
    """Wall-clock seconds spent in synthesis (excludes model load)."""

    @property
    def duration_s(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.audio) / self.sample_rate

    @property
    def realtime_factor(self) -> float:
        """Synthesis seconds per second of audio. Lower is better; <1 is faster than realtime."""
        duration = self.duration_s
        return self.latency_s / duration if duration > 0 else float("inf")


class TTSProvider(ABC):
    """text -> audio."""

    name: str = "tts"

    @abstractmethod
    def synthesize(self, text: str, out_path: Path | str | None = None) -> SynthesisResult:
        """Generate speech for `text` and write a WAV file.

        Args:
            text: Text to speak. Must be non-empty.
            out_path: Where to write the WAV. A timestamped file under
                `outputs/` is used when omitted.

        Raises:
            TTSUnavailableError: backend or weights not installed.
            TTSSynthesisError: generation failed or produced no audio.
            ValueError: `text` is empty.
        """

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Cheap readiness probe. Returns ``(ok, human_readable_reason)``.

        Must not load models. Used by the healthcheck and the UI status panel.
        """

    def load(self) -> None:
        """Eagerly load models. Optional; `synthesize` loads lazily anyway."""

    def unload(self) -> None:
        """Release model memory. Optional."""

    @property
    def is_loaded(self) -> bool:
        return True
