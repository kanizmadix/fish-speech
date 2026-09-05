"""The voice pipeline: microphone -> ASR -> LLM -> TTS -> speaker.

This module owns orchestration and timing only. It holds no model code: it
talks to the ASRProvider / LLMProvider / TTSProvider interfaces, so any stage
can be replaced without editing this file.

    from src.app.pipeline import VoicePipeline

    pipe = VoicePipeline()
    turn = pipe.voice_turn()      # record, transcribe, answer, speak
    print(turn.transcript, turn.response)
    print(turn.timing.format())
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.app.config import Settings, settings as default_settings
from src.asr.interface import ASRProvider, TranscriptionResult
from src.audio.player import AudioPlayer, PlaybackResult
from src.audio.recorder import MicrophoneRecorder, Recording
from src.llm.interface import LLMProvider, LLMResponse, Turn
from src.tts.interface import SynthesisResult, TTSProvider

# Spoken when ASR returns nothing, so a failed turn is still audible rather
# than silently doing nothing.
EMPTY_TRANSCRIPT_REPLY = "I did not catch that. Please try again."

# Whisper does not always return an empty string for silence. Fed near-silent
# room noise it commonly emits a single token such as "I", "You", "Thanks" or
# "[BLANK_AUDIO]". Observed live in the Streamlit UI: a recording of quiet
# transcribed as "I", which the response layer then answered earnestly.
# Anything at or below this many letters is treated as no speech.
_MIN_TRANSCRIPT_LETTERS = 2

# Single words Whisper hallucinates from silence. Only rejected when they are
# the *entire* transcript, so "yes please do that" is unaffected.
_HALLUCINATION_SINGLETONS = frozenset(
    {
        "i", "you", "the", "a", "and", "so", "oh", "um", "uh", "mm", "hmm",
        "yeah", "yes", "no", "ok", "okay", "thanks", "thank", "bye",
        "blankaudio", "silence", "music", "applause", "inaudible",
    }
)


# Whisper marks non-speech with bracketed or parenthesised annotations such as
# "[BLANK_AUDIO]", "(music)" or "[ Silence ]". These are removed before the
# word checks below, because otherwise "[BLANK_AUDIO]" tokenises into two
# words ("blank", "audio") and slips past the single-word filter.
_ANNOTATION_RE = re.compile(r"[\[\(\{][^\]\)\}]*[\]\)\}]")


def is_meaningful_transcript(text: str) -> bool:
    """Decide whether a transcript represents real speech.

    Guards against Whisper's tendency to invent a word for silence. Returns
    False for empty text, for bracketed non-speech annotations, for
    transcripts with too few letters, and for a lone filler word.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False

    # Drop non-speech annotations; if that empties the string, it was noise.
    stripped = _ANNOTATION_RE.sub(" ", stripped).strip()
    if not stripped:
        return False

    lowered = stripped.lower()

    letters = [c for c in lowered if c.isalpha()]
    if len(letters) <= _MIN_TRANSCRIPT_LETTERS:
        return False

    words = [
        word
        for word in "".join(
            c if (c.isalnum() or c.isspace()) else " " for c in lowered
        ).split()
        if word
    ]

    if len(words) == 1 and words[0] in _HALLUCINATION_SINGLETONS:
        return False

    return True


@dataclass
class Timing:
    """Per-stage wall-clock latency in seconds. None means the stage was skipped."""

    record: float | None = None
    asr: float | None = None
    llm: float | None = None
    tts: float | None = None
    playback: float | None = None

    @property
    def total(self) -> float:
        """Total processing time, excluding recording and playback.

        Those two are dominated by how long the human spoke and how long the
        reply is, so including them would obscure the compute cost.
        """
        return sum(v for v in (self.asr, self.llm, self.tts) if v is not None)

    def format(self, *, indent: str = "") -> str:
        """Human-readable timing block, matching the spec's format."""
        rows: list[tuple[str, float]] = []
        if self.record is not None:
            rows.append(("Record", self.record))
        if self.asr is not None:
            rows.append(("ASR", self.asr))
        if self.llm is not None:
            rows.append(("LLM", self.llm))
        if self.tts is not None:
            rows.append(("TTS", self.tts))
        if self.playback is not None:
            rows.append(("Playback", self.playback))

        lines = [f"{indent}{label}: {value:.1f}s" for label, value in rows]
        lines.append(f"{indent}Total: {self.total:.1f}s")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, float | None]:
        return {
            "record": self.record,
            "asr": self.asr,
            "llm": self.llm,
            "tts": self.tts,
            "playback": self.playback,
            "total": self.total,
        }


@dataclass
class TurnResult:
    """Everything one pass through the pipeline produced."""

    transcript: str = ""
    response: str = ""
    timing: Timing = field(default_factory=Timing)

    recording: Recording | None = None
    transcription: TranscriptionResult | None = None
    llm_response: LLMResponse | None = None
    synthesis: SynthesisResult | None = None
    playback: PlaybackResult | None = None

    warnings: list[str] = field(default_factory=list)

    @property
    def audio_path(self) -> Path | None:
        return self.synthesis.path if self.synthesis else None

    @property
    def heard_nothing(self) -> bool:
        return not self.transcript.strip()


class VoicePipeline:
    """Wires the four stages together and records latency at each step.

    Providers are injected so tests can substitute doubles. When omitted, the
    shared process-wide singletons are used so models load only once.
    """

    def __init__(
        self,
        config: Settings | None = None,
        *,
        asr: ASRProvider | None = None,
        llm: LLMProvider | None = None,
        tts: TTSProvider | None = None,
        recorder: MicrophoneRecorder | None = None,
        player: AudioPlayer | None = None,
        keep_history: bool = True,
        max_history_turns: int = 8,
    ) -> None:
        self.settings = config or default_settings
        self.settings.ensure_dirs()

        # Imported lazily so constructing a pipeline with injected providers
        # never pulls in torch or faster-whisper.
        if asr is None:
            from src.asr.whisper_engine import get_asr

            asr = get_asr(self.settings)
        if llm is None:
            from src.llm import get_llm

            llm = get_llm(self.settings)
        if tts is None:
            from src.tts.fish_speech import get_tts

            tts = get_tts(self.settings)

        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.recorder = recorder or MicrophoneRecorder(self.settings)
        self.player = player or AudioPlayer()

        self.keep_history = keep_history
        self.max_history_turns = max_history_turns
        self.history: list[Turn] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def status(self) -> dict[str, tuple[bool, str]]:
        """Readiness of every component. Cheap: loads no models."""
        from src.audio.player import check_playback
        from src.audio.recorder import check_microphone

        return {
            "ASR": self.asr.is_available(),
            "LLM": self.llm.is_available(),
            "TTS": self.tts.is_available(),
            "Microphone": check_microphone(),
            "Speaker": check_playback(),
        }

    def warm_up(self, progress: Callable[[str], None] | None = None) -> None:
        """Load ASR and TTS models now so the first turn is not slow.

        Costs roughly 9 s and ~3 GB of RAM on an M4.
        """
        def note(message: str) -> None:
            if progress:
                progress(message)

        note("Loading Whisper ASR model...")
        self.asr.load()
        note("Loading Fish Speech TTS models...")
        self.tts.load()
        note("Models ready.")

    # ------------------------------------------------------------------
    # Individual stages
    # ------------------------------------------------------------------
    def transcribe(self, audio_path: Path | str) -> TranscriptionResult:
        """audio file -> transcript."""
        return self.asr.transcribe(audio_path)

    def respond(self, text: str) -> LLMResponse:
        """transcript -> reply text, threading conversation history through."""
        history = self.history[-self.max_history_turns :] if self.keep_history else None
        result = self.llm.generate_response(text, history=history)
        if self.keep_history:
            self.history.append(Turn(role="user", content=text))
            self.history.append(Turn(role="assistant", content=result.text))
        return result

    def speak(
        self,
        text: str,
        out_path: Path | str | None = None,
        *,
        play: bool = True,
    ) -> tuple[SynthesisResult, PlaybackResult | None]:
        """text -> WAV, optionally played through the speakers."""
        synthesis = self.tts.synthesize(text, out_path=out_path)
        playback = self.player.play(synthesis.path) if play else None
        return synthesis, playback

    # ------------------------------------------------------------------
    # Composed turns
    # ------------------------------------------------------------------
    def text_turn(
        self,
        text: str,
        *,
        play: bool = True,
        out_path: Path | str | None = None,
    ) -> TurnResult:
        """text -> response -> speech. Skips the microphone and ASR.

        This is Test 3 in the spec, and the way to exercise the LLM and TTS
        stages without depending on a microphone.
        """
        result = TurnResult(transcript=text)

        with self._lock:
            llm_response = self.respond(text)
            result.llm_response = llm_response
            result.response = llm_response.text
            result.timing.llm = llm_response.latency_s

            synthesis, playback = self.speak(
                llm_response.text, out_path=out_path, play=play
            )
            result.synthesis = synthesis
            result.timing.tts = synthesis.latency_s
            if playback is not None:
                result.playback = playback
                result.timing.playback = playback.latency_s

        return result

    def speak_turn(
        self,
        text: str,
        *,
        play: bool = True,
        out_path: Path | str | None = None,
    ) -> TurnResult:
        """text -> speech verbatim, with no LLM in between.

        This is Test 1 in the spec: TTS in isolation.
        """
        result = TurnResult(transcript=text, response=text)
        with self._lock:
            synthesis, playback = self.speak(text, out_path=out_path, play=play)
        result.synthesis = synthesis
        result.timing.tts = synthesis.latency_s
        if playback is not None:
            result.playback = playback
            result.timing.playback = playback.latency_s
        return result

    def audio_turn(
        self,
        audio_path: Path | str,
        *,
        play: bool = True,
        out_path: Path | str | None = None,
    ) -> TurnResult:
        """audio file -> ASR -> LLM -> TTS. The full pipeline minus recording.

        Used by the Streamlit UI, which receives an uploaded or
        browser-recorded file rather than opening the microphone itself.
        """
        result = TurnResult()

        with self._lock:
            transcription = self.transcribe(audio_path)
            result.transcription = transcription
            result.transcript = transcription.text
            result.timing.asr = transcription.latency_s

            if not is_meaningful_transcript(transcription.text):
                if transcription.is_empty:
                    result.warnings.append(
                        "No speech detected in the audio. Speak louder or "
                        "closer to the microphone, or lower VAD_THRESHOLD "
                        "in .env"
                    )
                else:
                    # Report what was discarded, otherwise this looks like the
                    # transcript vanished for no reason.
                    result.warnings.append(
                        f"Discarded {transcription.text.strip()!r} as noise "
                        "rather than speech. Whisper tends to emit a single "
                        "filler word for near-silent audio."
                    )
                    result.transcript = ""
                reply_text = EMPTY_TRANSCRIPT_REPLY
                result.response = reply_text
            else:
                llm_response = self.respond(transcription.text)
                result.llm_response = llm_response
                result.response = llm_response.text
                result.timing.llm = llm_response.latency_s
                reply_text = llm_response.text

            synthesis, playback = self.speak(reply_text, out_path=out_path, play=play)
            result.synthesis = synthesis
            result.timing.tts = synthesis.latency_s
            if playback is not None:
                result.playback = playback
                result.timing.playback = playback.latency_s

        return result

    def voice_turn(
        self,
        *,
        max_seconds: float | None = None,
        play: bool = True,
        on_level: Callable[[float, float], None] | None = None,
        stop_event: threading.Event | None = None,
        out_path: Path | str | None = None,
    ) -> TurnResult:
        """The complete loop: microphone -> ASR -> LLM -> TTS -> speaker.

        This is Test 4 in the spec.
        """
        recording = self.recorder.record(
            max_seconds=max_seconds, on_level=on_level, stop_event=stop_event
        )

        result = self.audio_turn(recording.path, play=play, out_path=out_path)
        result.recording = recording
        result.timing.record = recording.duration_s

        if recording.is_silent:
            result.warnings.append(
                f"The recording is almost silent (peak {recording.peak:.5f}). "
                "Check that the right input device is selected."
            )

        return result

    def reset_history(self) -> None:
        self.history.clear()
