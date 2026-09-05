"""Audio playback through the Mac speakers.

Two backends, tried in order:

1. sounddevice / PortAudio - in-process, gives real playback-finished
   signalling and works on any platform sounddevice supports.
2. macOS `afplay` - a subprocess fallback. Used when PortAudio has no output
   device available (which happens under some screen-sharing and virtual
   audio setups) or when sounddevice is missing.

Both are local. Nothing is uploaded anywhere.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class PlaybackError(RuntimeError):
    """Audio could not be played through any available backend."""


@dataclass
class PlaybackResult:
    path: Path
    backend: str
    duration_s: float
    latency_s: float
    """Wall-clock time spent in the play call (~duration for blocking playback)."""


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV into mono float32 using soundfile, or the stdlib as backup."""
    try:
        import soundfile as sf

        audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return np.asarray(audio, dtype=np.float32), int(sample_rate)
    except ImportError:
        pass

    with wave.open(str(path), "rb") as handle:
        sample_rate = handle.getframerate()
        width = handle.getsampwidth()
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())

    if width != 2:
        raise PlaybackError(
            f"{path.name} is {width * 8}-bit WAV; the stdlib fallback reader "
            "only handles 16-bit. Install soundfile: ./scripts/setup.sh"
        )

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sample_rate


def wav_duration(path: Path | str) -> float:
    """Duration in seconds, or 0.0 if unreadable."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            return handle.getnframes() / rate if rate else 0.0
    except (wave.Error, OSError, EOFError):
        try:
            audio, rate = _read_wav(Path(path))
            return len(audio) / rate if rate else 0.0
        except Exception:  # noqa: BLE001
            return 0.0


def check_playback() -> tuple[bool, str]:
    """Probe for a usable output path without making a sound."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        outputs = [d for d in devices if d.get("max_output_channels", 0) > 0]
        if outputs:
            try:
                index = sd.default.device[1]
                name = (
                    sd.query_devices(index)["name"]
                    if index is not None and index >= 0
                    else outputs[0]["name"]
                )
            except Exception:  # noqa: BLE001
                name = outputs[0]["name"]
            return True, f"ready (sounddevice: {name})"
    except Exception:  # noqa: BLE001 - fall through to afplay
        pass

    if shutil.which("afplay"):
        return True, "ready (afplay fallback)"

    return False, (
        "No audio output available. sounddevice found no output device and "
        "afplay is missing. Check System Settings > Sound > Output."
    )


class AudioPlayer:
    """Plays WAV files through the default output device."""

    def __init__(self, prefer: str = "auto") -> None:
        """Args: prefer - "auto", "sounddevice", or "afplay"."""
        self.prefer = prefer

    def play(self, path: Path | str, *, blocking: bool = True) -> PlaybackResult:
        """Play a WAV file.

        Args:
            path: WAV file to play.
            blocking: Wait for playback to finish. Non-blocking is only
                supported by the sounddevice backend; afplay always blocks.

        Raises:
            FileNotFoundError: the file does not exist.
            PlaybackError: no backend could play it.
        """
        target = Path(path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"Audio file not found: {target}")
        if target.stat().st_size == 0:
            raise PlaybackError(f"Audio file is empty: {target}")

        errors: list[str] = []
        order = (
            ["sounddevice", "afplay"]
            if self.prefer in {"auto", "sounddevice"}
            else ["afplay", "sounddevice"]
        )

        for backend in order:
            try:
                if backend == "sounddevice":
                    return self._play_sounddevice(target, blocking=blocking)
                return self._play_afplay(target)
            except Exception as exc:  # noqa: BLE001 - try the next backend
                errors.append(f"{backend}: {type(exc).__name__}: {exc}")

        raise PlaybackError(
            f"Could not play {target.name}. Backends tried:\n  "
            + "\n  ".join(errors)
            + "\nCheck System Settings > Sound > Output and that the volume is up."
        )

    # ------------------------------------------------------------------
    def _play_sounddevice(self, path: Path, *, blocking: bool) -> PlaybackResult:
        import sounddevice as sd

        audio, sample_rate = _read_wav(path)
        if audio.size == 0:
            raise PlaybackError(f"{path.name} contains no samples")

        start = time.perf_counter()
        sd.play(audio, samplerate=sample_rate)
        if blocking:
            sd.wait()
        latency = time.perf_counter() - start

        return PlaybackResult(
            path=path,
            backend="sounddevice",
            duration_s=len(audio) / sample_rate,
            latency_s=latency,
        )

    def _play_afplay(self, path: Path) -> PlaybackResult:
        afplay = shutil.which("afplay")
        if not afplay:
            raise PlaybackError("afplay not found (expected on macOS)")

        duration = wav_duration(path)
        start = time.perf_counter()
        # Generous timeout so long clips are not cut off, but bounded so a
        # wedged afplay cannot hang the pipeline forever.
        completed = subprocess.run(
            [afplay, str(path)],
            capture_output=True,
            text=True,
            timeout=max(30.0, duration * 3 + 10),
        )
        latency = time.perf_counter() - start

        if completed.returncode != 0:
            raise PlaybackError(
                f"afplay exited {completed.returncode}: "
                f"{completed.stderr.strip() or 'no error output'}"
            )

        return PlaybackResult(
            path=path, backend="afplay", duration_s=duration, latency_s=latency
        )

    def stop(self) -> None:
        """Stop sounddevice playback in progress. No-op for afplay."""
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:  # noqa: BLE001
            pass


def play(path: Path | str, *, blocking: bool = True) -> PlaybackResult:
    """Convenience wrapper around AudioPlayer.play."""
    return AudioPlayer().play(path, blocking=blocking)
