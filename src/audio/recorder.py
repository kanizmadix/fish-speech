"""Microphone capture via sounddevice (PortAudio).

Why sounddevice rather than PyAudio: the macOS arm64 wheel bundles a
prebuilt PortAudio, so there is no `brew install portaudio` step and nothing
compiles from source. PyAudio on Apple Silicon commonly fails to build
against a Homebrew PortAudio.

Recording happens at AUDIO_SAMPLE_RATE (16 kHz by default) in mono, which is
exactly what Whisper wants, avoiding a resample.

macOS microphone permission: the first capture attempt triggers the system
prompt. If it is denied, PortAudio returns empty or all-zero buffers rather
than an error, so `record()` checks the signal level and raises a message
pointing at System Settings.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from src.app.config import Settings, settings as default_settings


class MicrophoneError(RuntimeError):
    """Recording failed: no device, permission denied, or backend missing."""


class MicrophonePermissionError(MicrophoneError):
    """macOS denied microphone access to this process."""


@dataclass
class Recording:
    """Captured audio."""

    path: Path
    audio: np.ndarray  # mono float32
    sample_rate: int
    duration_s: float
    peak: float
    stopped_early: bool = False
    """True when silence detection ended the recording before the time limit."""

    @property
    def is_silent(self) -> bool:
        return self.peak < 1e-4


def _import_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise MicrophoneError(
            "sounddevice is not installed. Run ./scripts/setup.sh"
        ) from exc
    except OSError as exc:
        # Raised when the bundled PortAudio library cannot be loaded.
        raise MicrophoneError(
            f"sounddevice could not load PortAudio: {exc}\n"
            "Try: .venv/bin/pip install --force-reinstall sounddevice"
        ) from exc
    except Exception as exc:
        # Backends can fail during module initialization on a headless host.
        raise MicrophoneError(f"Could not initialize audio input: {exc}") from exc
    return sd


def list_input_devices() -> list[dict]:
    """Input-capable audio devices. Empty list if none."""
    sd = _import_sounddevice()
    try:
        devices = sd.query_devices()
    except Exception as exc:  # noqa: BLE001 - PortAudio raises broad errors
        raise MicrophoneError(f"Could not query audio devices: {exc}") from exc

    result = []
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            result.append(
                {
                    "index": index,
                    "name": device.get("name", f"device {index}"),
                    "channels": device["max_input_channels"],
                    "default_samplerate": device.get("default_samplerate"),
                }
            )
    return result


def default_input_device() -> dict | None:
    """The system default input device, or None if there is none."""
    sd = _import_sounddevice()
    try:
        default_index = sd.default.device[0]
        if default_index is None or default_index < 0:
            devices = list_input_devices()
            return devices[0] if devices else None
        info = sd.query_devices(default_index)
        if info.get("max_input_channels", 0) <= 0:
            devices = list_input_devices()
            return devices[0] if devices else None
        return {
            "index": default_index,
            "name": info.get("name", "default"),
            "channels": info["max_input_channels"],
            "default_samplerate": info.get("default_samplerate"),
        }
    except Exception:  # noqa: BLE001
        devices = list_input_devices()
        return devices[0] if devices else None


def check_microphone() -> tuple[bool, str]:
    """Probe for a usable input device without opening a stream."""
    try:
        devices = list_input_devices()
    except MicrophoneError as exc:
        return False, str(exc)

    if not devices:
        return False, (
            "No audio input device found. Connect a microphone, then check "
            "System Settings > Sound > Input."
        )

    device = default_input_device()
    name = device["name"] if device else devices[0]["name"]
    return True, f"ready ({name})"


class MicrophoneRecorder:
    """Records mono audio from the default input device to a WAV file."""

    def __init__(self, config: Settings | None = None) -> None:
        self.settings = config or default_settings

    # ------------------------------------------------------------------
    def record(
        self,
        max_seconds: float | None = None,
        out_path: Path | str | None = None,
        *,
        use_vad: bool | None = None,
        on_level: Callable[[float, float], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> Recording:
        """Capture audio from the microphone.

        Args:
            max_seconds: Hard time limit. Defaults to RECORD_MAX_SECONDS.
            out_path: WAV destination. Defaults to a timestamped file in audio/.
            use_vad: Stop after VAD_SILENCE_SECONDS of quiet. Defaults to
                VAD_ENABLED. Silence detection only arms after speech is heard,
                so a slow start does not end the recording immediately.
            on_level: Called as ``(elapsed_s, rms)`` per block, for meters.
            stop_event: Set it from another thread to stop early.

        Raises:
            MicrophonePermissionError: macOS denied access (all-zero audio).
            MicrophoneError: no device, or the stream failed to open.
        """
        cfg = self.settings

        limit = float(max_seconds if max_seconds is not None else cfg.record_max_seconds)
        if limit <= 0:
            raise ValueError(f"max_seconds must be positive, got {limit}")

        sd = _import_sounddevice()
        vad_on = cfg.vad_enabled if use_vad is None else use_vad
        sample_rate = cfg.sample_rate
        channels = max(1, cfg.channels)

        ok, reason = check_microphone()
        if not ok:
            raise MicrophoneError(reason)

        # ~64 ms blocks: responsive enough for level meters and VAD without
        # excessive callback overhead.
        block = max(256, int(sample_rate * 0.064))

        chunks: list[np.ndarray] = []
        pending: queue.Queue = queue.Queue()
        overflow_count = 0

        def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
            nonlocal overflow_count
            if status and status.input_overflow:
                overflow_count += 1
            pending.put(indata.copy())

        speech_seen = False
        silence_started: float | None = None
        stopped_early = False

        try:
            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                blocksize=block,
                callback=callback,
            )
        except Exception as exc:  # noqa: BLE001 - PortAudio raises broad errors
            raise MicrophoneError(
                f"Could not open the microphone at {sample_rate} Hz / "
                f"{channels} ch: {exc}\n"
                "If this mentions an invalid sample rate, try "
                "AUDIO_SAMPLE_RATE=48000 in .env"
            ) from exc

        try:
            with stream:
                # Start the clock only once the stream is actually open, so
                # device-open latency is not deducted from the user's window.
                start = time.perf_counter()
                while True:
                    elapsed = time.perf_counter() - start

                    if elapsed >= limit:
                        break
                    if stop_event is not None and stop_event.is_set():
                        stopped_early = True
                        break

                    try:
                        data = pending.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    mono = data.mean(axis=1) if data.ndim > 1 else data
                    chunks.append(mono.astype(np.float32, copy=False))

                    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
                    if on_level is not None:
                        on_level(elapsed, rms)

                    if not vad_on:
                        continue

                    if rms >= cfg.vad_threshold:
                        speech_seen = True
                        silence_started = None
                    elif speech_seen:
                        # Only start the silence clock once speech has occurred.
                        if silence_started is None:
                            silence_started = elapsed
                        elif elapsed - silence_started >= cfg.vad_silence_seconds:
                            stopped_early = True
                            break
        except KeyboardInterrupt:
            stopped_early = True
        except Exception as exc:  # noqa: BLE001
            raise MicrophoneError(f"Recording failed: {exc}") from exc

        # Drain anything the callback queued after the loop exited.
        while True:
            try:
                data = pending.get_nowait()
            except queue.Empty:
                break
            mono = data.mean(axis=1) if data.ndim > 1 else data
            chunks.append(mono.astype(np.float32, copy=False))

        audio = (
            np.concatenate(chunks)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )

        if audio.size == 0:
            # PortAudio opened the stream but the callback never fired once.
            # On macOS the usual cause is that the OS is holding the first
            # capture attempt while it decides on (or denies) the microphone
            # permission prompt, which is why this is worded as permission
            # first and hardware second. Observed on a real first run: the
            # very first attempt yields zero blocks, and the next one works.
            raise MicrophonePermissionError(
                "The microphone opened but delivered no audio at all.\n"
                "On the first run this is normally the macOS permission "
                "prompt: the OS blocks the initial capture attempt while it "
                "waits for you to allow access.\n"
                "  1. Allow microphone access if you were prompted, or enable "
                "it under System Settings > Privacy & Security > Microphone.\n"
                "  2. Run the same command again; the second attempt succeeds "
                "once permission is granted.\n"
                "If permission is already granted, check that the input device "
                "is still connected and selected in System Settings > Sound."
            )

        peak = float(np.max(np.abs(audio)))

        # macOS returns digital silence rather than an error when microphone
        # permission is denied, so an exactly-flat signal is the tell.
        if peak == 0.0:
            raise MicrophonePermissionError(
                "The microphone returned pure silence (every sample is zero).\n"
                "This is what macOS does when microphone permission is denied.\n"
                "Enable microphone access for your terminal or Python:\n"
                "  System Settings > Privacy & Security > Microphone\n"
                "Then restart the terminal and try again."
            )

        path = self._resolve_out_path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(path, audio, sample_rate)

        if overflow_count and sys.stderr.isatty():
            print(
                f"  note: {overflow_count} input overflow(s); some audio may be "
                "missing. Close other audio apps if this recurs.",
                file=sys.stderr,
            )

        return Recording(
            path=path,
            audio=audio,
            sample_rate=sample_rate,
            duration_s=len(audio) / sample_rate,
            peak=peak,
            stopped_early=stopped_early,
        )

    def _resolve_out_path(self, out_path: Path | str | None) -> Path:
        if out_path is not None:
            path = Path(out_path).expanduser()
            return path if path.is_absolute() else (self.settings.root / path)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return self.settings.audio_dir / f"mic-{stamp}.wav"


def write_wav(path: Path | str, audio: np.ndarray, sample_rate: int) -> Path:
    """Write mono float32 samples as 16-bit PCM WAV using the stdlib."""
    target = Path(path)
    flat = np.asarray(audio, dtype=np.float32).squeeze()
    clipped = np.clip(flat, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")

    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return target
