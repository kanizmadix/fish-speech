"""End-to-end health check.

    python -m src.app.healthcheck            # full check, generates real audio
    python -m src.app.healthcheck --fast     # skip TTS generation and playback
    python -m src.app.healthcheck --no-audio # skip anything that makes sound

Exit code 0 = SYSTEM READY, 1 = SYSTEM NOT READY.

Every check does real work. The TTS check actually synthesises audio and
verifies the waveform is not silent, because a WAV file existing proves
nothing about whether the model produced speech.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.app.config import dir_size_gb, disk_free_gb, settings

_TTY = sys.stdout.isatty()

PASS = "\033[32m[\u2713]\033[0m" if _TTY else "[PASS]"
FAIL = "\033[31m[\u2717]\033[0m" if _TTY else "[FAIL]"
SKIP = "\033[2m[-]\033[0m" if _TTY else "[SKIP]"
WARN = "\033[33m[!]\033[0m" if _TTY else "[WARN]"


def _dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if _TTY else text


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    skipped: bool = False
    warning: bool = False
    seconds: float = 0.0

    @property
    def mark(self) -> str:
        if self.skipped:
            return SKIP
        if self.ok:
            return WARN if self.warning else PASS
        return FAIL


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        label = f"{check.name}:".ljust(22)
        timing = f" {check.seconds:.2f}s" if check.seconds >= 0.01 else ""
        print(f"  {check.mark} {label} {check.detail}{_dim(timing)}")
        return check

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and not c.skipped]

    @property
    def ready(self) -> bool:
        return not self.failures


def timed(fn):  # noqa: ANN001, ANN201
    """Run `fn` returning (ok, detail) and attach elapsed time."""

    def wrapper(*args, **kwargs) -> tuple[bool, str, float]:  # noqa: ANN002
        start = time.perf_counter()
        try:
            ok, detail = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - report, never crash the check run
            return False, f"{type(exc).__name__}: {exc}", time.perf_counter() - start
        return ok, detail, time.perf_counter() - start

    return wrapper


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------
@timed
def check_python() -> tuple[bool, str]:
    version = sys.version_info
    detail = f"{platform.python_version()} at {sys.executable}"
    if version < (3, 10):
        return False, f"{detail} - need >= 3.10"
    if version >= (3, 13):
        return False, (
            f"{detail} - fish-speech pins numpy<=1.26.4 which has no cp313 "
            "wheel. Rebuild the venv with Python 3.12: ./scripts/setup.sh"
        )
    return True, detail


@timed
def check_platform() -> tuple[bool, str]:
    system = platform.system()
    machine = platform.machine()
    if system != "Darwin":
        return True, f"{system} {machine} - not macOS; untested but may work"
    return True, f"macOS {platform.mac_ver()[0]} {machine}"


@timed
def check_torch() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "PyTorch not installed. Run ./scripts/setup.sh"
    # A real tensor op, not just an import.
    result = (torch.ones(8, 8) @ torch.ones(8, 8)).sum().item()
    if result != 512.0:
        return False, f"PyTorch matmul returned {result}, expected 512"
    return True, f"{torch.__version__} (matmul verified)"


@timed
def check_mps() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "PyTorch not installed"

    if not torch.backends.mps.is_built():
        return True, "not built into this PyTorch; using CPU"
    if not torch.backends.mps.is_available():
        return True, "unavailable on this machine; falling back to CPU"

    # Prove MPS actually computes rather than merely reporting available.
    x = torch.ones(64, 64, device="mps")
    total = (x @ x).sum().item()
    if total != 64**3:
        return False, f"MPS matmul returned {total}, expected {64 ** 3}"

    if settings.device == "mps":
        return True, "available and in use"
    return True, (
        f"available but unused (DEVICE={settings.device_requested}); "
        "CPU benchmarked ~1.9x faster for this model"
    )


@timed
def check_disk() -> tuple[bool, str]:
    free = disk_free_gb()
    models = dir_size_gb(settings.models_dir)
    detail = f"{free:.1f} GB free, models use {models:.2f} GB"
    if free < 1.0:
        return False, f"{detail} - under 1 GB free, generation will fail"
    if free < 3.0:
        return True, f"{detail} - low, but enough to run"
    return True, detail


@timed
def check_microphone() -> tuple[bool, str]:
    from src.audio.recorder import check_microphone as probe

    return probe()


@timed
def check_speaker() -> tuple[bool, str]:
    from src.audio.player import check_playback

    return check_playback()


@timed
def check_asr_model() -> tuple[bool, str]:
    from src.asr.whisper_engine import get_asr

    return get_asr(settings).is_available()


@timed
def check_tts_model() -> tuple[bool, str]:
    from src.tts.fish_speech import get_tts

    return get_tts(settings).is_available()


@timed
def check_llm() -> tuple[bool, str]:
    from src.llm import build_llm

    provider, warning = build_llm(settings)
    ok, detail = provider.is_available()
    if warning:
        return ok, f"{provider.name} - {detail} (requested ollama, substituted)"
    return ok, f"{provider.name} - {detail}"


@timed
def check_asr_transcription() -> tuple[bool, str]:
    """Transcribe the bundled fixture and verify the expected words come back."""
    from src.asr.whisper_engine import get_asr

    fixture = settings.root / "tests" / "fixtures" / "asr_sample.wav"
    if not fixture.is_file():
        return False, f"fixture missing at {fixture}"

    result = get_asr(settings).transcribe(fixture)
    if result.is_empty:
        return False, "transcribed the fixture as empty"

    words = set(result.text.lower().replace(",", "").replace(".", "").split())
    expected = {"hello", "speech", "recognition", "test"}
    missing = expected - words
    if missing:
        return False, (
            f"transcript {result.text!r} is missing {sorted(missing)}; "
            "the ASR model may be the wrong one"
        )

    return True, (
        f"{result.text!r} ({result.latency_s:.2f}s, "
        f"{result.realtime_factor:.2f}x realtime)"
    )


@timed
def check_tts_generation(out_path: Path) -> tuple[bool, str]:
    """Synthesise real audio and verify the waveform contains speech."""
    import numpy as np

    from src.tts.fish_speech import get_tts

    tts = get_tts(settings)
    result = tts.synthesize("Health check.", out_path=out_path)

    if not result.path.is_file() or result.path.stat().st_size == 0:
        return False, f"no file written to {result.path}"

    peak = float(np.max(np.abs(result.audio)))
    rms = float(np.sqrt(np.mean(np.square(result.audio))))

    # A model that loads but emits silence would otherwise look like a pass.
    if peak < 0.01:
        return False, (
            f"generated {result.duration_s:.2f}s but it is effectively silent "
            f"(peak {peak:.5f}); the vocoder may have failed"
        )

    return True, (
        f"{result.duration_s:.2f}s audio, peak {peak:.2f}, rms {rms:.3f}, "
        f"{result.latency_s:.1f}s ({result.realtime_factor:.1f}x realtime)"
    )


@timed
def check_playback_real(path: Path) -> tuple[bool, str]:
    """Actually play the generated audio through the speakers."""
    from src.audio.player import AudioPlayer

    if not path.is_file():
        return False, f"nothing to play at {path}"

    result = AudioPlayer().play(path)
    return True, f"played {result.duration_s:.2f}s via {result.backend}"


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.app.healthcheck",
        description="Verify every FishVoice component, for real.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="skip TTS generation and playback (checks presence only)",
    )
    parser.add_argument(
        "--no-audio", action="store_true", help="run TTS but do not play sound"
    )
    args = parser.parse_args(argv)

    settings.ensure_dirs()

    print()
    print("=" * 68)
    print("  FISHVOICE HEALTH CHECK")
    print("=" * 68)
    print()
    for line in settings.describe().splitlines():
        print(_dim(f"  {line}"))
    print()

    report = Report()

    print("Environment")
    for name, fn in (
        ("Python", check_python),
        ("Platform", check_platform),
        ("PyTorch", check_torch),
        ("MPS", check_mps),
        ("Disk", check_disk),
    ):
        ok, detail, seconds = fn()
        report.add(Check(name, ok, detail, seconds=seconds))

    print("\nHardware")
    for name, fn in (("Microphone", check_microphone), ("Speaker", check_speaker)):
        ok, detail, seconds = fn()
        report.add(Check(name, ok, detail, seconds=seconds))

    print("\nModels present")
    for name, fn in (
        ("ASR model", check_asr_model),
        ("Fish Speech model", check_tts_model),
        ("LLM backend", check_llm),
    ):
        ok, detail, seconds = fn()
        report.add(Check(name, ok, detail, seconds=seconds))

    print("\nReal inference")
    asr_present = next(c for c in report.checks if c.name == "ASR model").ok
    tts_present = next(c for c in report.checks if c.name == "Fish Speech model").ok

    if asr_present:
        ok, detail, seconds = check_asr_transcription()
        report.add(Check("ASR transcription", ok, detail, seconds=seconds))
    else:
        report.add(
            Check("ASR transcription", False, "skipped: model missing", skipped=True)
        )

    out_path = settings.outputs_dir / "healthcheck.wav"

    if args.fast:
        report.add(
            Check("TTS generation", True, "skipped (--fast)", skipped=True)
        )
        report.add(Check("Audio playback", True, "skipped (--fast)", skipped=True))
    elif not tts_present:
        report.add(
            Check("TTS generation", False, "skipped: model missing", skipped=True)
        )
        report.add(
            Check("Audio playback", False, "skipped: no audio to play", skipped=True)
        )
    else:
        print(_dim("      (loading Fish Speech, about 10s...)"))
        ok, detail, seconds = check_tts_generation(out_path)
        tts_ok = report.add(Check("TTS generation", ok, detail, seconds=seconds)).ok

        if args.no_audio:
            report.add(
                Check("Audio playback", True, "skipped (--no-audio)", skipped=True)
            )
        elif tts_ok:
            ok, detail, seconds = check_playback_real(out_path)
            report.add(Check("Audio playback", ok, detail, seconds=seconds))
        else:
            report.add(
                Check(
                    "Audio playback",
                    False,
                    "skipped: TTS produced nothing to play",
                    skipped=True,
                )
            )

    # ---- Verdict ----------------------------------------------------------
    print()
    print("=" * 68)
    if report.ready:
        print("  SYSTEM READY")
        print("=" * 68)
        print()
        print("  Start the assistant with:")
        print("    ./start.sh")
        print("  or:")
        print("    python -m src.app.cli")
        print("    streamlit run ui/streamlit_app.py")
        print()
        return 0

    print("  SYSTEM NOT READY")
    print("=" * 68)
    print()
    print(f"  {len(report.failures)} component(s) failed:")
    for check in report.failures:
        print(f"    {FAIL} {check.name}: {check.detail}")
    print()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
