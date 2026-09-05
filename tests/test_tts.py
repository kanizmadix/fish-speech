"""Fish Speech TTS tests.

The slow tests generate real audio and inspect the waveform. A WAV file
existing proves nothing, so they assert the samples actually contain signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tts.fish_speech import FishSpeechTTS
from src.tts.interface import SynthesisResult, TTSProvider

from .conftest import requires_asr, requires_tts


# ---------------------------------------------------------------------------
# Fast: contract and validation, no models
# ---------------------------------------------------------------------------
def test_implements_provider_interface():
    assert issubclass(FishSpeechTTS, TTSProvider)
    engine = FishSpeechTTS()
    assert callable(engine.synthesize)
    assert callable(engine.is_available)


def test_is_available_returns_reason():
    ok, reason = FishSpeechTTS().is_available()
    assert isinstance(ok, bool)
    assert reason, "is_available must always explain itself"


def test_empty_text_rejected():
    engine = FishSpeechTTS()
    for bad in ("", "   ", "\n\t"):
        with pytest.raises(ValueError, match="empty"):
            engine.synthesize(bad)


def test_missing_model_message_is_actionable(tmp_path, monkeypatch):
    """An absent checkpoint must name the script that fixes it."""
    import dataclasses

    from src.app.config import settings

    broken = dataclasses.replace(settings, models_dir=tmp_path)
    engine = FishSpeechTTS(broken)

    ok, reason = engine.is_available()
    assert ok is False
    assert "download_models.sh" in reason


def test_truncated_checkpoint_is_detected(tmp_path):
    """A short model.pth must be reported as truncated, not as 'ready'."""
    import dataclasses

    from src.app.config import settings

    checkpoint = tmp_path / settings.tts_model
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.pth").write_bytes(b"0" * 1024)  # far too small
    (checkpoint / "config.json").write_text("{}" * 100)
    (checkpoint / "tokenizer.tiktoken").write_bytes(b"0" * 200_000)
    (checkpoint / "special_tokens.json").write_text("{}" * 100)

    engine = FishSpeechTTS(dataclasses.replace(settings, models_dir=tmp_path))
    ok, reason = engine.is_available()

    assert ok is False
    assert "truncated" in reason.lower()


def test_synthesis_result_metrics():
    """realtime_factor and duration must be derived correctly."""
    from pathlib import Path

    result = SynthesisResult(
        path=Path("x.wav"),
        audio=np.zeros(44100, dtype=np.float32),
        sample_rate=44100,
        latency_s=3.0,
    )
    assert result.duration_s == pytest.approx(1.0)
    assert result.realtime_factor == pytest.approx(3.0)


def test_synthesis_result_handles_zero_length():
    from pathlib import Path

    result = SynthesisResult(
        path=Path("x.wav"),
        audio=np.zeros(0, dtype=np.float32),
        sample_rate=44100,
        latency_s=1.0,
    )
    assert result.duration_s == 0.0
    assert result.realtime_factor == float("inf")


# ---------------------------------------------------------------------------
# Slow: real generation
# ---------------------------------------------------------------------------
@requires_tts
@pytest.mark.slow
def test_generates_real_audio(tts, out_wav):
    """TEST 1 from the spec, as an automated check."""
    result = tts.synthesize("Hello, this is a local Fish Speech test.", out_path=out_wav)

    assert result.path == out_wav
    assert out_wav.is_file()
    assert out_wav.stat().st_size > 10_000, "WAV is implausibly small"

    assert result.sample_rate == 44100
    assert result.duration_s > 0.5, f"only {result.duration_s:.2f}s generated"

    peak = float(np.max(np.abs(result.audio)))
    rms = float(np.sqrt(np.mean(np.square(result.audio))))

    # The point of these two: a model that loads but emits digital silence
    # would still write a valid WAV and pass a file-exists check.
    assert peak > 0.05, f"audio is effectively silent (peak {peak:.5f})"
    assert rms > 0.005, f"audio has almost no energy (rms {rms:.5f})"
    assert peak <= 1.001, f"audio clips (peak {peak:.3f})"


@requires_tts
@pytest.mark.slow
def test_seed_is_reproducible(tts, tmp_path):
    """A fixed seed must produce identical audio across calls."""
    first = tts.synthesize("Reproducible voice check.", out_path=tmp_path / "a.wav")
    second = tts.synthesize("Reproducible voice check.", out_path=tmp_path / "b.wav")

    if tts.settings.tts_seed is None:
        pytest.skip("TTS_SEED is blank, so output is intentionally random")

    assert first.audio.shape == second.audio.shape
    np.testing.assert_allclose(first.audio, second.audio, atol=1e-4)


@requires_tts
@pytest.mark.slow
def test_longer_text_produces_longer_audio(tts, tmp_path):
    short = tts.synthesize("Hello.", out_path=tmp_path / "short.wav")
    long = tts.synthesize(
        "Hello. This sentence is considerably longer than the previous one, "
        "so the audio it produces should last noticeably longer too.",
        out_path=tmp_path / "long.wav",
    )
    assert long.duration_s > short.duration_s


@requires_tts
@requires_asr
@pytest.mark.slow
def test_round_trip_through_asr(tts, asr, tmp_path):
    """Synthesise a sentence, then read it back with Whisper.

    This is the strongest available check that the audio is intelligible
    speech and not noise that merely has the right statistics.
    """
    spoken = "The quick brown fox jumps over the lazy dog."
    result = tts.synthesize(spoken, out_path=tmp_path / "round.wav")

    transcription = asr.transcribe(result.path)
    heard = set(transcription.text.lower().replace(".", "").split())

    for word in ("quick", "brown", "fox", "lazy", "dog"):
        assert word in heard, (
            f"{word!r} missing from the transcript {transcription.text!r}; "
            "synthesised speech may be unintelligible"
        )
