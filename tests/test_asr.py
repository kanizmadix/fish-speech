"""Whisper ASR tests."""

from __future__ import annotations

import pytest

from src.asr.interface import (
    ASRProvider,
    Segment,
    TranscriptionResult,
)
from src.asr.whisper_engine import WhisperASR

from .conftest import FIXTURE_TEXT_WORDS, requires_asr, requires_fixture


# ---------------------------------------------------------------------------
# Fast: contract and validation
# ---------------------------------------------------------------------------
def test_implements_provider_interface():
    assert issubclass(WhisperASR, ASRProvider)


def test_is_available_returns_reason():
    ok, reason = WhisperASR().is_available()
    assert isinstance(ok, bool)
    assert reason


def test_unknown_model_rejected():
    import dataclasses

    from src.app.config import settings

    engine = WhisperASR(dataclasses.replace(settings, asr_model="not-a-real-size"))
    ok, reason = engine.is_available()

    assert ok is False
    assert "not a recognised" in reason


def test_missing_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        WhisperASR().transcribe("does/not/exist.wav")


def test_result_realtime_factor():
    result = TranscriptionResult(text="hi", audio_duration_s=4.0, latency_s=2.0)
    assert result.realtime_factor == pytest.approx(0.5)
    assert result.is_empty is False


def test_result_empty_detection():
    assert TranscriptionResult(text="").is_empty
    assert TranscriptionResult(text="   ").is_empty
    assert not TranscriptionResult(text="hello").is_empty


def test_result_zero_duration_is_infinite():
    result = TranscriptionResult(text="hi", audio_duration_s=0.0, latency_s=1.0)
    assert result.realtime_factor == float("inf")


def test_segment_dataclass():
    segment = Segment(start=0.0, end=1.5, text="hello")
    assert segment.end > segment.start


# ---------------------------------------------------------------------------
# Slow: real transcription
# ---------------------------------------------------------------------------
@requires_asr
@requires_fixture
@pytest.mark.slow
def test_transcribes_fixture(asr, fixture_wav):
    """TEST 2 from the spec, as an automated check."""
    result = asr.transcribe(fixture_wav)

    assert not result.is_empty, "fixture transcribed as empty"

    words = set(result.text.lower().replace(",", "").replace(".", "").split())
    missing = FIXTURE_TEXT_WORDS - words
    assert not missing, f"transcript {result.text!r} is missing {sorted(missing)}"

    assert result.audio_duration_s > 1.0
    assert result.segments, "expected at least one timestamped segment"


@requires_asr
@requires_fixture
@pytest.mark.slow
def test_transcription_is_faster_than_realtime(asr, fixture_wav):
    """ASR should not be the pipeline bottleneck on Apple Silicon."""
    result = asr.transcribe(fixture_wav)
    assert result.realtime_factor < 2.0, (
        f"ASR took {result.realtime_factor:.2f}x realtime; "
        "consider ASR_MODEL=base.en"
    )


@requires_asr
@pytest.mark.slow
def test_silence_does_not_produce_speech(asr, tmp_path):
    """Digital silence must not be transcribed as words.

    Whisper hallucinates readily on silence, which is why the engine enables
    vad_filter and raises no_speech_threshold.
    """
    import numpy as np

    from src.audio.recorder import write_wav

    silent = tmp_path / "silence.wav"
    write_wav(silent, np.zeros(16000 * 3, dtype=np.float32), 16000)

    result = asr.transcribe(silent)

    # Allow a stray filler token, but not a real sentence.
    letters = [c for c in result.text if c.isalpha()]
    assert len(letters) < 15, (
        f"silence transcribed as {result.text!r}, which suggests the VAD "
        "filter is not working"
    )
