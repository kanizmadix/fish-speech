"""Central configuration for FishVoice.

Everything machine-specific lives here and is driven by environment
variables (optionally via a `.env` file). No absolute paths are hard-coded:
all paths are derived from the repository root.

Import `settings` for the resolved, validated configuration:

    from src.app.config import settings
    print(settings.device, settings.tts_checkpoint_dir)
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# --------------------------------------------------------------------------
# Repository layout
# --------------------------------------------------------------------------
# config.py lives at <root>/src/app/config.py -> parents[2] is <root>.
ROOT: Path = Path(__file__).resolve().parents[2]

MODELS_DIR: Path = ROOT / "models"
OUTPUTS_DIR: Path = ROOT / "outputs"
AUDIO_DIR: Path = ROOT / "audio"
VENDOR_DIR: Path = ROOT / "vendor"
FISH_SPEECH_SRC: Path = VENDOR_DIR / "fish-speech"
WHISPER_CACHE: Path = MODELS_DIR / "whisper"


# --------------------------------------------------------------------------
# .env loading
# --------------------------------------------------------------------------
def _load_dotenv() -> None:
    """Load <root>/.env without overriding real environment variables."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        # Tiny fallback parser so config works even without python-dotenv.
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()


# --------------------------------------------------------------------------
# Typed env helpers
# --------------------------------------------------------------------------
def _str(key: str, default: str) -> str:
    value = os.environ.get(key)
    return default if value is None or value.strip() == "" else value.strip()


def _opt_str(key: str) -> str | None:
    value = os.environ.get(key)
    return None if value is None or value.strip() == "" else value.strip()


def _int(key: str, default: int) -> int:
    raw = _opt_str(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key}={raw!r} is not an integer") from exc


def _opt_int(key: str) -> int | None:
    raw = _opt_str(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key}={raw!r} is not an integer") from exc


def _float(key: str, default: float) -> float:
    raw = _opt_str(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{key}={raw!r} is not a number") from exc


def _bool(key: str, default: bool) -> bool:
    raw = _opt_str(key)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------
# Device resolution
# --------------------------------------------------------------------------
def resolve_device(requested: str = "auto") -> tuple[str, str | None]:
    """Resolve a torch device string.

    Returns ``(device, note)`` where ``note`` is a human-readable
    explanation when the requested device could not be honoured.

    Importing torch is deferred so that config stays importable in
    environments where torch is not installed (e.g. system-Python tooling).
    """
    requested = (requested or "auto").lower()

    try:
        import torch
    except ImportError:
        return "cpu", "PyTorch is not installed; assuming CPU."

    mps_ok = torch.backends.mps.is_available()

    if requested == "cpu":
        return "cpu", None

    if requested == "mps":
        if mps_ok:
            return "mps", None
        return "cpu", (
            "MPS was requested but is unavailable; falling back to CPU. "
            "TTS will be noticeably slower."
        )

    # "auto" (and anything unrecognised): prefer MPS, then CUDA, then CPU.
    if mps_ok:
        return "mps", None
    if torch.cuda.is_available():
        return "cuda", None
    return "cpu", "MPS unavailable; falling back to CPU."


# Torch precision names accepted in TTS_PRECISION.
_PRECISIONS = {"float16", "half", "bfloat16", "float32", "float"}


@dataclass(frozen=True)
class Settings:
    """Resolved configuration. Treat as read-only."""

    # ---- Device -----------------------------------------------------------
    device_requested: str
    device: str
    device_note: str | None
    tts_precision: str

    # ---- ASR --------------------------------------------------------------
    asr_model: str
    asr_compute_type: str
    asr_language: str | None

    # ---- LLM --------------------------------------------------------------
    llm_backend: str
    ollama_host: str
    ollama_model: str
    ollama_timeout: int

    # ---- TTS --------------------------------------------------------------
    tts_model: str
    tts_temperature: float
    tts_top_p: float
    tts_repetition_penalty: float
    tts_max_new_tokens: int
    tts_chunk_length: int
    tts_reference_audio: Path | None
    tts_reference_text: str | None
    tts_seed: int | None

    # ---- Audio ------------------------------------------------------------
    sample_rate: int
    channels: int
    record_max_seconds: float
    vad_enabled: bool
    vad_silence_seconds: float
    vad_threshold: float

    # ---- Paths ------------------------------------------------------------
    root: Path = ROOT
    models_dir: Path = MODELS_DIR
    outputs_dir: Path = OUTPUTS_DIR
    audio_dir: Path = AUDIO_DIR
    fish_speech_src: Path = FISH_SPEECH_SRC
    whisper_cache: Path = WHISPER_CACHE

    # ---- Derived ----------------------------------------------------------
    @property
    def tts_checkpoint_dir(self) -> Path:
        return self.models_dir / self.tts_model

    @property
    def tts_decoder_checkpoint(self) -> Path:
        """Path to the firefly-GAN vocoder weights inside the checkpoint dir.

        fish-speech-1.5 ships the 8x1024-21hz generator. Older checkpoints
        used a different codec filename, so glob rather than hard-code and
        give a precise error if nothing matches.
        """
        preferred = (
            self.tts_checkpoint_dir / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
        )
        if preferred.is_file():
            return preferred
        matches = sorted(self.tts_checkpoint_dir.glob("firefly-gan-vq-*.pth"))
        if matches:
            return matches[0]
        return preferred  # non-existent; callers raise a helpful error

    @property
    def torch_dtype(self):
        """Map tts_precision onto a torch dtype, honouring device limits."""
        import torch

        name = self.tts_precision.lower()
        if self.device == "cpu":
            # MPS-oriented half precision is slow and partly unimplemented on
            # CPU; float32 is both faster and safer there.
            return torch.float32
        return {
            "float16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float": torch.float32,
        }.get(name, torch.float16)

    def ensure_dirs(self) -> None:
        for path in (self.outputs_dir, self.audio_dir, self.models_dir):
            path.mkdir(parents=True, exist_ok=True)

    def describe(self) -> str:
        lines = [
            f"device          : {self.device} (requested: {self.device_requested})",
            f"tts precision   : {self.tts_precision}",
            f"tts model       : {self.tts_model}  -> {self.tts_checkpoint_dir}",
            f"asr model       : {self.asr_model} ({self.asr_compute_type}, CPU)",
            f"llm backend     : {self.llm_backend}",
            f"sample rate     : {self.sample_rate} Hz, {self.channels} ch",
        ]
        if self.llm_backend == "ollama":
            lines.append(f"ollama          : {self.ollama_model} @ {self.ollama_host}")
        if self.tts_reference_audio:
            lines.append(f"voice reference : {self.tts_reference_audio}")
        if self.device_note:
            lines.append(f"note            : {self.device_note}")
        return "\n".join(lines)


#: Voice seed used when TTS_SEED is not configured at all.
#
# Without a fixed seed, Fish Speech invents a new timbre *and* speaking style
# for every request. Some of those styles insert long mid-sentence pauses,
# which costs real wall-clock time because synthesis runs at roughly 3x the
# audio length. Measured on "Hello, this is a local Fish Speech test.":
#     seed 7 -> 0.14s internal silence, seed 123 -> 0.56s, seed 42 -> 1.22s
# A fixed seed also keeps the assistant's voice stable between turns.
DEFAULT_TTS_SEED = 7


def _resolve_seed() -> int | None:
    """Three distinct cases, which `_opt_int` alone cannot express.

    TTS_SEED unset        -> DEFAULT_TTS_SEED (stable voice out of the box)
    TTS_SEED= (empty)     -> None, a new random voice each turn
    TTS_SEED=123          -> 123
    """
    raw = os.environ.get("TTS_SEED")
    if raw is None:
        return DEFAULT_TTS_SEED
    if raw.strip() == "":
        return None
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"TTS_SEED={raw!r} is not an integer") from exc


def _build_settings() -> Settings:
    # Default is "cpu" on purpose. Measured on an Apple M4 with
    # fish-speech-1.5 (reproduce with `python scripts/benchmark.py`):
    #     cpu/float32    5.4-5.7 tok/s   4.2-4.5x realtime
    #     mps/float16    3.6-3.7 tok/s   6.0-6.2x realtime
    #     mps/bfloat16   2.9-3.1 tok/s   7.1-7.6x realtime
    # Fish Speech decodes one token at a time at batch size 1, so Metal
    # dispatch overhead dominates the small amount of compute. MPS works,
    # it is simply slower for this model. Set DEVICE=mps or auto to use it.
    device_requested = _str("DEVICE", "cpu")
    device, note = resolve_device(device_requested)

    precision = _str("TTS_PRECISION", "float32").lower()
    if precision not in _PRECISIONS:
        raise ValueError(
            f"TTS_PRECISION={precision!r} is not supported. "
            f"Choose one of: {', '.join(sorted(_PRECISIONS))}"
        )

    llm_backend = _str("LLM_BACKEND", "fallback").lower()
    if llm_backend not in {"fallback", "ollama"}:
        raise ValueError(
            f"LLM_BACKEND={llm_backend!r} is not supported. Use 'fallback' or 'ollama'."
        )

    ref_audio_raw = _opt_str("TTS_REFERENCE_AUDIO")
    ref_audio: Path | None = None
    if ref_audio_raw:
        candidate = Path(ref_audio_raw).expanduser()
        ref_audio = candidate if candidate.is_absolute() else (ROOT / candidate)

    return Settings(
        device_requested=device_requested,
        device=device,
        device_note=note,
        tts_precision=precision,
        asr_model=_str("ASR_MODEL", "small.en"),
        asr_compute_type=_str("ASR_COMPUTE_TYPE", "int8"),
        asr_language=_opt_str("ASR_LANGUAGE"),
        llm_backend=llm_backend,
        ollama_host=_str("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=_str("OLLAMA_MODEL", "llama3.2:1b"),
        ollama_timeout=_int("OLLAMA_TIMEOUT", 60),
        tts_model=_str("TTS_MODEL", "fish-speech-1.5"),
        tts_temperature=_float("TTS_TEMPERATURE", 0.7),
        tts_top_p=_float("TTS_TOP_P", 0.7),
        tts_repetition_penalty=_float("TTS_REPETITION_PENALTY", 1.2),
        tts_max_new_tokens=_int("TTS_MAX_NEW_TOKENS", 1024),
        tts_chunk_length=_int("TTS_CHUNK_LENGTH", 200),
        tts_reference_audio=ref_audio,
        tts_reference_text=_opt_str("TTS_REFERENCE_TEXT"),
        tts_seed=_resolve_seed(),
        sample_rate=_int("AUDIO_SAMPLE_RATE", 16000),
        channels=_int("AUDIO_CHANNELS", 1),
        record_max_seconds=_float("RECORD_MAX_SECONDS", 15.0),
        vad_enabled=_bool("VAD_ENABLED", True),
        vad_silence_seconds=_float("VAD_SILENCE_SECONDS", 1.5),
        vad_threshold=_float("VAD_THRESHOLD", 0.015),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return _build_settings()


settings: Settings = get_settings()


# --------------------------------------------------------------------------
# Misc environment facts used by healthcheck / UI
# --------------------------------------------------------------------------
def disk_free_gb(path: Path | None = None) -> float:
    return round(shutil.disk_usage(path or ROOT).free / 1024**3, 2)


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1024**3, 2)
