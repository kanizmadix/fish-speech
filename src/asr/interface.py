"""ASR provider contract.

Any speech-to-text backend implements `ASRProvider`. The pipeline only talks
to this interface, so Whisper can be replaced (e.g. with an MLX or
wav2vec-based engine) without touching anything else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


class ASRUnavailableError(RuntimeError):
    """The backend cannot run: package missing, model weights missing.

    Carries an actionable message naming the script to run.
    """


class ASRTranscriptionError(RuntimeError):
    """The backend loaded but failed on this particular audio input."""


@dataclass
class Segment:
    """One timestamped chunk of recognised speech."""

    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    """Text recovered from audio."""

    text: str
    """Full transcript, whitespace-trimmed. May be empty for silence."""

    language: str | None = None
    language_probability: float | None = None

    audio_duration_s: float = 0.0
    latency_s: float = 0.0
    """Wall-clock seconds spent transcribing (excludes model load)."""

    segments: list[Segment] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def realtime_factor(self) -> float:
        """Transcription seconds per second of audio. Lower is better."""
        if self.audio_duration_s <= 0:
            return float("inf")
        return self.latency_s / self.audio_duration_s


class ASRProvider(ABC):
    """audio -> text."""

    name: str = "asr"

    @abstractmethod
    def transcribe(self, audio_path: Path | str) -> TranscriptionResult:
        """Transcribe an audio file.

        Args:
            audio_path: Path to a readable audio file (WAV recommended).

        Raises:
            ASRUnavailableError: backend or weights not installed.
            ASRTranscriptionError: decoding failed.
            FileNotFoundError: `audio_path` does not exist.
        """

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Cheap readiness probe returning ``(ok, reason)``. Must not load models."""

    def load(self) -> None:
        """Eagerly load the model. Optional; `transcribe` loads lazily."""

    def unload(self) -> None:
        """Release model memory. Optional."""

    @property
    def is_loaded(self) -> bool:
        return True
