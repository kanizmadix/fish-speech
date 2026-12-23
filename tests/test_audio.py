"""Audio recording and playback tests.

Tests that need real hardware are marked `hardware` and skip automatically
when no device is present.
"""

from __future__ import annotations

import wave

import numpy as np
import pytest

from src.audio.player import AudioPlayer, PlaybackError, check_playback, wav_duration
from src.audio.recorder import (
    MicrophoneRecorder,
    check_microphone,
    list_input_devices,
    write_wav,
)

from .conftest import requires_fixture, requires_mic, requires_speaker


# ---------------------------------------------------------------------------
# WAV writing, pure logic
# ---------------------------------------------------------------------------
def test_write_wav_produces_valid_16bit_mono(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.linspace(0, 1, 16000, endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)

    write_wav(path, tone, 16000)

    assert path.is_file()
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.getnframes() == 16000


def test_write_wav_clips_instead_of_wrapping(tmp_path):
    """Out-of-range samples must clamp, not wrap around to the opposite sign."""
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([3.0, -3.0, 0.0], dtype=np.float32), 16000)

    with wave.open(str(path), "rb") as handle:
        pcm = np.frombuffer(handle.readframes(3), dtype="<i2")

    assert pcm[0] > 32000, "positive overshoot should clamp near +full scale"
    assert pcm[1] < -32000, "negative overshoot should clamp near -full scale"
    assert pcm[2] == 0


def test_wav_duration_matches_written_length(tmp_path):
    path = tmp_path / "two_seconds.wav"
    write_wav(path, np.zeros(32000, dtype=np.float32), 16000)
    assert wav_duration(path) == pytest.approx(2.0)


def test_wav_duration_of_missing_file_is_zero():
    assert wav_duration("nope.wav") == 0.0


@requires_fixture
def test_wav_duration_reads_fixture(fixture_wav):
    assert wav_duration(fixture_wav) > 1.0


# ---------------------------------------------------------------------------
# Device probes
# ---------------------------------------------------------------------------
def test_check_microphone_returns_reason():
    ok, reason = check_microphone()
    assert isinstance(ok, bool)
    assert reason


def test_check_playback_returns_reason():
    ok, reason = check_playback()
    assert isinstance(ok, bool)
    assert reason


def test_list_input_devices_shape():
    for device in list_input_devices():
        assert device["channels"] > 0
        assert device["name"]


# ---------------------------------------------------------------------------
# Playback error handling
# ---------------------------------------------------------------------------
def test_play_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        AudioPlayer().play("definitely/not/here.wav")


def test_play_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(PlaybackError):
        AudioPlayer().play(empty)


def test_record_rejects_nonpositive_duration():
    with pytest.raises(ValueError):
        MicrophoneRecorder().record(max_seconds=0)


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
@requires_speaker
@pytest.mark.hardware
def test_plays_a_short_tone(tmp_path):
    """Play a quiet 0.2 s tone through the real output device."""
    path = tmp_path / "beep.wav"
    t = np.linspace(0, 0.2, 8820, endpoint=False, dtype=np.float32)
    write_wav(path, (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 44100)

    result = AudioPlayer().play(path)

    assert result.backend in {"sounddevice", "afplay"}
    assert result.duration_s == pytest.approx(0.2, abs=0.05)


@requires_mic
@pytest.mark.hardware
def test_records_from_microphone(tmp_path):
    """Capture 1.5 s and verify the buffer is not digital silence.

    A recording of an all-zero signal indicates denied microphone permission,
    which the recorder reports as MicrophonePermissionError.
    """
    recording = MicrophoneRecorder().record(
        max_seconds=1.5, use_vad=False, out_path=tmp_path / "mic.wav"
    )

    assert recording.path.is_file()
    assert recording.sample_rate == 16000
    assert recording.duration_s == pytest.approx(1.5, abs=0.4)
    assert recording.audio.size > 0
    assert recording.peak > 0.0, "all-zero audio means permission was denied"


@requires_mic
@pytest.mark.hardware
def test_level_callback_fires(tmp_path):
    levels: list[tuple[float, float]] = []

    MicrophoneRecorder().record(
        max_seconds=1.0,
        use_vad=False,
        out_path=tmp_path / "levels.wav",
        on_level=lambda elapsed, rms: levels.append((elapsed, rms)),
    )

    assert levels, "on_level was never called"
    assert all(rms >= 0.0 for _, rms in levels)
    assert levels[-1][0] > levels[0][0], "elapsed time should increase"


def test_backend_initialization_error_is_reported(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "sounddevice":
            raise RuntimeError("audio backend offline")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    ok, reason = check_microphone()
    assert not ok and "audio backend offline" in reason
    with pytest.raises(ValueError):
        MicrophoneRecorder().record(max_seconds=0)
