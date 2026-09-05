"""Fish Speech TTS running fully locally on this machine.

No network calls, no Fish Audio cloud API. Inference goes through the
supported in-process API of the vendored fish-speech v1.5.1 source:

    fish_speech.models.text2semantic.inference.launch_thread_safe_queue
    fish_speech.models.vqgan.inference.load_model
    fish_speech.inference_engine.TTSInferenceEngine

That is the same code path upstream's own `tools/run_webui.py` uses, which
is why it already handles Apple Silicon (`autocast_exclude_mps`) correctly.

Two models are loaded:
  * text2semantic ("llama"): text -> semantic/VQ tokens. 1.3 GB.
  * firefly-GAN vocoder: VQ tokens -> 44.1 kHz waveform. 189 MB.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.app.config import Settings, settings as default_settings
from src.tts.interface import (
    SynthesisResult,
    TTSProvider,
    TTSSynthesisError,
    TTSUnavailableError,
)

# Files that must exist for the checkpoint to be usable, with a minimum size
# so a truncated download is reported as truncated rather than as a cryptic
# unpickling error.
_REQUIRED_CHECKPOINT_FILES: dict[str, int] = {
    "model.pth": 1_000_000_000,
    "config.json": 100,
    "tokenizer.tiktoken": 100_000,
    "special_tokens.json": 100,
}

_IMPORT_LOCK = threading.Lock()
_imported: dict[str, object] = {}


def _import_fish_speech(src_dir: Path) -> dict[str, object]:
    """Put the vendored fish-speech package on sys.path and import it.

    Cached: importing twice would re-register hydra resolvers and warn.
    """
    with _IMPORT_LOCK:
        if _imported:
            return _imported

        if not (src_dir / "fish_speech").is_dir():
            raise TTSUnavailableError(
                "Fish Speech backend is unavailable: no fish-speech source found at\n"
                f"    {src_dir}\n"
                "Run ./scripts/setup.sh to clone it (pinned to tag v1.5.1)."
            )

        # pyrootutils inside the vendored code looks for this marker file.
        marker = src_dir / ".project-root"
        if not marker.exists():
            try:
                marker.touch()
            except OSError:
                pass

        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

        # Upstream sets this so einx tracebacks stay readable.
        os.environ.setdefault("EINX_FILTER_TRACEBACK", "false")
        # Keep tokenizers quiet about forking under Streamlit.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        try:
            from fish_speech.inference_engine import TTSInferenceEngine
            from fish_speech.models.text2semantic.inference import (
                launch_thread_safe_queue,
            )
            from fish_speech.models.vqgan.inference import (
                load_model as load_decoder_model,
            )
            from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
        except ImportError as exc:
            raise TTSUnavailableError(
                "Fish Speech source is present but its dependencies are not "
                f"importable ({exc}).\n"
                "Run ./scripts/setup.sh to install them into .venv."
            ) from exc

        _imported.update(
            TTSInferenceEngine=TTSInferenceEngine,
            launch_thread_safe_queue=launch_thread_safe_queue,
            load_decoder_model=load_decoder_model,
            ServeTTSRequest=ServeTTSRequest,
            ServeReferenceAudio=ServeReferenceAudio,
        )
        return _imported


class FishSpeechTTS(TTSProvider):
    """Local Fish Speech 1.5 text-to-speech.

    Model loading is lazy and happens once per instance. `synthesize` is
    guarded by a lock because the underlying llama worker is a single
    thread with a single KV cache and is not safe to drive concurrently.
    """

    name = "fish-speech"

    def __init__(self, config: Settings | None = None) -> None:
        self.settings = config or default_settings
        self._engine = None
        self._llama_queue = None
        self._decoder = None
        self._sample_rate: int | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_seconds: float | None = None
        self._references: list | None = None

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------
    def is_available(self) -> tuple[bool, str]:
        """Check source + weights without importing torch or loading models."""
        src = self.settings.fish_speech_src
        if not (src / "fish_speech").is_dir():
            return False, (
                f"Fish Speech source missing at {src}. Run ./scripts/setup.sh"
            )

        ckpt = self.settings.tts_checkpoint_dir
        if not ckpt.is_dir():
            return False, (
                f"Fish Speech model not found at {ckpt}. "
                "Run ./scripts/download_models.sh"
            )

        for filename, min_size in _REQUIRED_CHECKPOINT_FILES.items():
            path = ckpt / filename
            if not path.is_file():
                return False, (
                    f"Fish Speech model incomplete: {path} is missing. "
                    "Run ./scripts/download_models.sh"
                )
            size = path.stat().st_size
            if size < min_size:
                return False, (
                    f"Fish Speech model file looks truncated: {path} is "
                    f"{size / 1e6:.1f} MB, expected at least "
                    f"{min_size / 1e6:.0f} MB. Delete {ckpt} and re-run "
                    "./scripts/download_models.sh"
                )

        decoder = self.settings.tts_decoder_checkpoint
        if not decoder.is_file():
            return False, (
                f"Fish Speech vocoder not found at {decoder}. "
                "Run ./scripts/download_models.sh"
            )

        return True, f"ready ({self.settings.tts_model} on {self.settings.device})"

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    @property
    def load_seconds(self) -> float | None:
        return self._load_seconds

    @property
    def sample_rate(self) -> int:
        if self._sample_rate is None:
            raise TTSUnavailableError("Model not loaded yet; call load() first.")
        return self._sample_rate

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load both models. Idempotent, thread-safe, ~10 s cold on an M4."""
        if self._engine is not None:
            return

        with self._load_lock:
            if self._engine is not None:
                return

            ok, reason = self.is_available()
            if not ok:
                raise TTSUnavailableError(reason)

            mod = _import_fish_speech(self.settings.fish_speech_src)
            import torch

            device = self.settings.device
            dtype = self.settings.torch_dtype
            ckpt = self.settings.tts_checkpoint_dir

            start = time.perf_counter()
            try:
                self._llama_queue = mod["launch_thread_safe_queue"](
                    checkpoint_path=ckpt,
                    device=device,
                    precision=dtype,
                    # torch.compile targets CUDA/inductor; on MPS it is slower
                    # to warm up than it saves, so it stays off.
                    compile=False,
                )
            except Exception as exc:
                raise TTSUnavailableError(
                    f"Failed to load the Fish Speech text2semantic model from {ckpt}.\n"
                    f"  {type(exc).__name__}: {exc}\n"
                    "If this mentions a corrupt or unexpected file, delete the "
                    "directory and re-run ./scripts/download_models.sh"
                ) from exc

            try:
                self._decoder = mod["load_decoder_model"](
                    config_name="firefly_gan_vq",
                    checkpoint_path=self.settings.tts_decoder_checkpoint,
                    device=device,
                )
            except Exception as exc:
                raise TTSUnavailableError(
                    "Failed to load the Fish Speech firefly-GAN vocoder from "
                    f"{self.settings.tts_decoder_checkpoint}.\n"
                    f"  {type(exc).__name__}: {exc}"
                ) from exc

            self._engine = mod["TTSInferenceEngine"](
                llama_queue=self._llama_queue,
                decoder_model=self._decoder,
                compile=False,
                precision=dtype,
            )
            self._sample_rate = int(self._decoder.spec_transform.sample_rate)
            self._load_seconds = time.perf_counter() - start

            del torch  # only needed to trigger import errors early

    def unload(self) -> None:
        """Stop the llama worker thread and drop model references."""
        with self._load_lock:
            if self._llama_queue is not None:
                # The worker loop exits on a None sentinel.
                try:
                    self._llama_queue.put(None)
                except Exception:  # noqa: BLE001 - best-effort shutdown
                    pass
            self._engine = None
            self._decoder = None
            self._llama_queue = None
            self._sample_rate = None
            self._references = None

    # ------------------------------------------------------------------
    # Voice reference (optional zero-shot cloning)
    # ------------------------------------------------------------------
    def _build_references(self) -> list:
        """Load the optional reference WAV used for zero-shot voice cloning.

        With no reference, Fish Speech invents a timbre per request, so the
        voice changes between turns unless TTS_SEED is pinned.
        """
        if self._references is not None:
            return self._references

        ref_audio = self.settings.tts_reference_audio
        ref_text = self.settings.tts_reference_text

        if not ref_audio:
            self._references = []
            return self._references

        if not ref_audio.is_file():
            raise TTSUnavailableError(
                f"TTS_REFERENCE_AUDIO points at {ref_audio}, which does not exist.\n"
                "Either provide a real 10-30 s WAV file or clear "
                "TTS_REFERENCE_AUDIO in .env"
            )
        if not ref_text:
            raise TTSUnavailableError(
                "TTS_REFERENCE_AUDIO is set but TTS_REFERENCE_TEXT is empty.\n"
                "Fish Speech needs the exact transcript of the reference audio "
                "to clone a voice. Set TTS_REFERENCE_TEXT in .env"
            )

        mod = _import_fish_speech(self.settings.fish_speech_src)
        self._references = [
            mod["ServeReferenceAudio"](
                audio=ref_audio.read_bytes(),
                text=ref_text,
            )
        ]
        return self._references

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def synthesize(
        self, text: str, out_path: Path | str | None = None
    ) -> SynthesisResult:
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot synthesize empty text.")

        self.load()
        mod = _import_fish_speech(self.settings.fish_speech_src)
        cfg = self.settings

        request = mod["ServeTTSRequest"](
            text=text,
            references=self._build_references(),
            reference_id=None,
            seed=cfg.tts_seed,
            max_new_tokens=cfg.tts_max_new_tokens,
            chunk_length=cfg.tts_chunk_length,
            top_p=cfg.tts_top_p,
            repetition_penalty=cfg.tts_repetition_penalty,
            temperature=cfg.tts_temperature,
            normalize=True,
            streaming=False,
            format="wav",
        )

        start = time.perf_counter()
        # Single-threaded model with one KV cache: serialise requests.
        with self._infer_lock:
            try:
                results = list(self._engine.inference(request))
            except Exception as exc:
                raise TTSSynthesisError(
                    f"Fish Speech inference raised {type(exc).__name__}: {exc}"
                ) from exc
        latency = time.perf_counter() - start

        # The engine reports failures as a result with code == "error" rather
        # than by raising, so surface those explicitly.
        for result in results:
            if result.code == "error":
                err = result.error or RuntimeError("unknown Fish Speech error")
                raise TTSSynthesisError(
                    f"Fish Speech failed to generate audio: {err}"
                ) from (err if isinstance(err, BaseException) else None)

        final = next((r for r in results if r.code == "final"), None)
        if final is None or final.audio is None:
            raise TTSSynthesisError(
                "Fish Speech returned no audio. This usually means the input "
                "text normalised to nothing. Text was: " + repr(text)
            )

        sample_rate, audio = final.audio
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        if audio.size == 0:
            raise TTSSynthesisError(f"Fish Speech produced 0 samples for: {text!r}")

        path = self._resolve_out_path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        import soundfile as sf

        sf.write(path, audio, int(sample_rate))

        return SynthesisResult(
            path=path,
            audio=audio,
            sample_rate=int(sample_rate),
            latency_s=latency,
        )

    def _resolve_out_path(self, out_path: Path | str | None) -> Path:
        if out_path is not None:
            path = Path(out_path).expanduser()
            return path if path.is_absolute() else (self.settings.root / path)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        return self.settings.outputs_dir / f"tts-{stamp}.wav"


# --------------------------------------------------------------------------
# Process-wide singleton
# --------------------------------------------------------------------------
# Loading costs ~10 s and ~3 GB, so the CLI REPL, pipeline and Streamlit UI
# all share one instance rather than reloading per turn.
_singleton: FishSpeechTTS | None = None
_singleton_lock = threading.Lock()


def get_tts(config: Settings | None = None) -> FishSpeechTTS:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = FishSpeechTTS(config)
    return _singleton
