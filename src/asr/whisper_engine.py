"""Local Whisper ASR via faster-whisper (CTranslate2).

Runs entirely offline once the weights are cached. No cloud speech API.

Why faster-whisper rather than openai-whisper:
  * 3-4x faster on CPU for the same model size, and lower memory.
  * int8 quantised weights load in a fraction of the RAM.
  * No ffmpeg subprocess per call; audio is decoded in-process.

Why CPU: CTranslate2 has no Metal/MPS backend, so Whisper runs on CPU
regardless of DEVICE. On an M-series Mac this is fast enough that ASR is not
the bottleneck (the TTS step dominates end-to-end latency by ~10x).

Note on quantisation: `ASR_COMPUTE_TYPE=int8` here is not a workaround for
insufficient memory. int8 is what the upstream project distributes and
recommends for CPU inference, and it is faster than float32 with no
meaningful accuracy loss at these model sizes. Set ASR_COMPUTE_TYPE=float32
if you want the unquantised path.
"""

from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

from src.app.config import Settings, settings as default_settings
from src.asr.interface import (
    ASRProvider,
    ASRTranscriptionError,
    ASRUnavailableError,
    Segment,
    TranscriptionResult,
)

# Model sizes accepted by faster-whisper's registry. Anything else is treated
# as a local directory path or an explicit HF repo id.
_KNOWN_SIZES = {
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large",
    "distil-small.en", "distil-medium.en", "distil-large-v2", "distil-large-v3",
    "turbo", "large-v3-turbo",
}


def _wav_duration(path: Path) -> float | None:
    """Duration of a RIFF WAV without pulling in a decoder. None if not WAV."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            return handle.getnframes() / rate if rate else None
    except (wave.Error, OSError, EOFError):
        return None


class WhisperASR(ASRProvider):
    """faster-whisper backed speech recognition."""

    name = "faster-whisper"

    def __init__(self, config: Settings | None = None) -> None:
        self.settings = config or default_settings
        self._model = None
        self._load_lock = threading.Lock()
        self._load_seconds: float | None = None

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------
    def is_available(self) -> tuple[bool, str]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False, (
                "faster-whisper is not installed. Run ./scripts/setup.sh"
            )

        model = self.settings.asr_model

        # A path-like value must exist on disk.
        if "/" in model or model.startswith("."):
            candidate = Path(model).expanduser()
            if not candidate.is_absolute():
                candidate = self.settings.root / candidate
            if not candidate.exists():
                return False, (
                    f"ASR model directory not found at {candidate}. "
                    "Fix ASR_MODEL in .env or run ./scripts/download_models.sh"
                )
            return True, f"ready (local model at {candidate})"

        if model not in _KNOWN_SIZES:
            return False, (
                f"ASR_MODEL={model!r} is not a recognised Whisper size.\n"
                f"Valid sizes: {', '.join(sorted(_KNOWN_SIZES))}"
            )

        # Weights are cached under models/whisper by download_models.sh.
        cache = self.settings.whisper_cache
        cached = cache.is_dir() and any(cache.rglob("model.bin"))
        if not cached:
            return False, (
                f"Whisper '{model}' weights not found under {cache}. "
                "Run ./scripts/download_models.sh"
            )

        return True, f"ready ({model}, {self.settings.asr_compute_type}, CPU)"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_seconds(self) -> float | None:
        return self._load_seconds

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load the Whisper model. Idempotent and thread-safe."""
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return

            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ASRUnavailableError(
                    "faster-whisper is not installed. Run ./scripts/setup.sh"
                ) from exc

            cache = self.settings.whisper_cache
            cache.mkdir(parents=True, exist_ok=True)

            start = time.perf_counter()
            try:
                self._model = WhisperModel(
                    self.settings.asr_model,
                    # CTranslate2 has no Metal backend; CPU is the only option.
                    device="cpu",
                    compute_type=self.settings.asr_compute_type,
                    download_root=str(cache),
                    # 0 lets CTranslate2 pick based on core count.
                    cpu_threads=0,
                )
            except Exception as exc:
                raise ASRUnavailableError(
                    f"Failed to load Whisper model {self.settings.asr_model!r} "
                    f"from {cache}.\n"
                    f"  {type(exc).__name__}: {exc}\n"
                    "If the download is incomplete, delete models/whisper and "
                    "re-run ./scripts/download_models.sh"
                ) from exc
            self._load_seconds = time.perf_counter() - start

    def unload(self) -> None:
        with self._load_lock:
            self._model = None

    # ------------------------------------------------------------------
    # Transcription
    # ------------------------------------------------------------------
    def transcribe(self, audio_path: Path | str) -> TranscriptionResult:
        path = Path(audio_path).expanduser()
        if not path.is_absolute():
            path = self.settings.root / path

        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.stat().st_size == 0:
            raise ASRTranscriptionError(f"Audio file is empty: {path}")

        self.load()

        language = self.settings.asr_language
        # An English-only checkpoint rejects an explicit non-English language,
        # and passing language="en" to a *.en model is redundant.
        if self.settings.asr_model.endswith(".en"):
            language = None

        start = time.perf_counter()
        try:
            segments_iter, info = self._model.transcribe(
                str(path),
                language=language,
                beam_size=5,
                # Drop non-speech so room noise does not become hallucinated text.
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                # Whisper is prone to inventing text for silent input; these
                # thresholds make it return nothing instead.
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            # faster-whisper is lazy: decoding happens while consuming this.
            segments = [
                Segment(start=s.start, end=s.end, text=s.text.strip())
                for s in segments_iter
            ]
        except Exception as exc:
            raise ASRTranscriptionError(
                f"Whisper failed to transcribe {path.name}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        latency = time.perf_counter() - start

        text = " ".join(s.text for s in segments if s.text).strip()

        duration = getattr(info, "duration", None) or _wav_duration(path) or 0.0

        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            audio_duration_s=float(duration),
            latency_s=latency,
            segments=segments,
        )


# --------------------------------------------------------------------------
# Process-wide singleton (model load costs seconds and hundreds of MB)
# --------------------------------------------------------------------------
_singleton: WhisperASR | None = None
_singleton_lock = threading.Lock()


def get_asr(config: Settings | None = None) -> WhisperASR:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = WhisperASR(config)
    return _singleton
