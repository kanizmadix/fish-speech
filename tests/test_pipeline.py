"""Pipeline, config and response-layer tests.

Most of these use stub providers, so they exercise orchestration without
loading any models and run in milliseconds.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.app.pipeline import (
    EMPTY_TRANSCRIPT_REPLY,
    Timing,
    VoicePipeline,
    is_meaningful_transcript,
)
from src.asr.interface import ASRProvider, TranscriptionResult
from src.llm.fallback import FallbackLLM
from src.llm.interface import LLMProvider, LLMResponse, Turn
from src.tts.interface import SynthesisResult, TTSProvider

from .conftest import requires_asr, requires_tts


# ---------------------------------------------------------------------------
# Stub providers
# ---------------------------------------------------------------------------
class StubASR(ASRProvider):
    name = "stub-asr"

    def __init__(self, text: str = "hello there") -> None:
        self.text = text
        self.calls: list[str] = []

    def transcribe(self, audio_path):  # noqa: ANN001
        self.calls.append(str(audio_path))
        return TranscriptionResult(
            text=self.text, audio_duration_s=2.0, latency_s=0.5, language="en"
        )

    def is_available(self):
        return True, "stub"


class StubLLM(LLMProvider):
    name = "stub-llm"

    def __init__(self, reply: str = "stub reply") -> None:
        self.reply = reply
        self.seen: list[str] = []
        self.histories: list[list[Turn] | None] = []

    def generate_response(self, text, history=None):  # noqa: ANN001
        self.seen.append(text)
        self.histories.append(list(history) if history else None)
        return LLMResponse(text=self.reply, latency_s=0.1, backend=self.name)

    def is_available(self):
        return True, "stub"


class StubTTS(TTSProvider):
    name = "stub-tts"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text, out_path=None):  # noqa: ANN001
        self.spoken.append(text)
        path = Path(out_path) if out_path else Path("stub.wav")
        return SynthesisResult(
            path=path,
            audio=np.zeros(4410, dtype=np.float32),
            sample_rate=44100,
            latency_s=1.5,
        )

    def is_available(self):
        return True, "stub"


class StubPlayer:
    def __init__(self) -> None:
        self.played: list[Path] = []

    def play(self, path, blocking=True):  # noqa: ANN001
        from src.audio.player import PlaybackResult

        self.played.append(Path(path))
        return PlaybackResult(
            path=Path(path), backend="stub", duration_s=0.1, latency_s=0.1
        )


@pytest.fixture
def stub_pipeline():
    asr, llm, tts = StubASR(), StubLLM(), StubTTS()
    player = StubPlayer()
    pipeline = VoicePipeline(asr=asr, llm=llm, tts=tts, player=player)
    return pipeline, asr, llm, tts, player


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def test_timing_total_excludes_record_and_playback():
    """Record and playback depend on humans, not compute, so they are excluded."""
    timing = Timing(record=5.0, asr=1.0, llm=0.5, tts=3.0, playback=2.0)
    assert timing.total == pytest.approx(4.5)


def test_timing_total_ignores_missing_stages():
    assert Timing(tts=2.0).total == pytest.approx(2.0)
    assert Timing().total == pytest.approx(0.0)


def test_timing_format_matches_spec_shape():
    text = Timing(asr=1.2, llm=0.8, tts=3.4).format()
    assert "ASR: 1.2s" in text
    assert "LLM: 0.8s" in text
    assert "TTS: 3.4s" in text
    assert "Total: 5.4s" in text


def test_timing_as_dict_round_trips():
    data = Timing(asr=1.0, tts=2.0).as_dict()
    assert data["asr"] == 1.0
    assert data["llm"] is None
    assert data["total"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Transcript sanity guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    ["", "   ", "I", "you", "Thanks", "  Okay  ", "a", "um", "[BLANK_AUDIO]"],
)
def test_noise_transcripts_rejected(text):
    assert is_meaningful_transcript(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "hello there",
        "what is your name",
        "yes please do that",
        "thanks for the help",
        "okay let us begin",
    ],
)
def test_real_transcripts_accepted(text):
    assert is_meaningful_transcript(text) is True


# ---------------------------------------------------------------------------
# Composed turns
# ---------------------------------------------------------------------------
def test_speak_turn_bypasses_llm(stub_pipeline):
    pipeline, _, llm, tts, player = stub_pipeline
    result = pipeline.speak_turn("read this verbatim")

    assert tts.spoken == ["read this verbatim"]
    assert llm.seen == [], "speak_turn must not call the LLM"
    assert result.timing.llm is None
    assert result.timing.tts == pytest.approx(1.5)
    assert player.played, "audio should have been played"


def test_text_turn_runs_llm_then_tts(stub_pipeline):
    pipeline, asr, llm, tts, _ = stub_pipeline
    result = pipeline.text_turn("Hello")

    assert llm.seen == ["Hello"]
    assert tts.spoken == ["stub reply"]
    assert asr.calls == [], "text_turn must not touch ASR"
    assert result.response == "stub reply"
    assert result.timing.asr is None


def test_audio_turn_runs_all_three_stages(stub_pipeline):
    pipeline, asr, llm, tts, _ = stub_pipeline
    result = pipeline.audio_turn("some.wav")

    assert asr.calls == ["some.wav"]
    assert llm.seen == ["hello there"]
    assert tts.spoken == ["stub reply"]
    assert result.transcript == "hello there"
    assert result.timing.total == pytest.approx(0.5 + 0.1 + 1.5)


def test_no_play_skips_playback(stub_pipeline):
    pipeline, _, _, _, player = stub_pipeline
    result = pipeline.text_turn("Hello", play=False)

    assert player.played == []
    assert result.timing.playback is None


def test_empty_transcript_still_speaks(stub_pipeline):
    """A failed turn must be audible, not silent."""
    pipeline, asr, llm, tts, _ = stub_pipeline
    asr.text = ""

    result = pipeline.audio_turn("quiet.wav")

    assert result.response == EMPTY_TRANSCRIPT_REPLY
    assert tts.spoken == [EMPTY_TRANSCRIPT_REPLY]
    assert llm.seen == [], "the LLM should not be asked about silence"
    assert result.warnings


def test_hallucinated_transcript_is_discarded(stub_pipeline):
    """A single filler word from silence must not reach the LLM."""
    pipeline, asr, llm, tts, _ = stub_pipeline
    asr.text = "I"

    result = pipeline.audio_turn("quiet.wav")

    assert result.transcript == ""
    assert result.response == EMPTY_TRANSCRIPT_REPLY
    assert llm.seen == []
    assert any("noise" in w for w in result.warnings)


def test_history_is_threaded_through(stub_pipeline):
    pipeline, _, llm, _, _ = stub_pipeline

    pipeline.text_turn("first", play=False)
    pipeline.text_turn("second", play=False)

    assert llm.histories[0] is None, "first turn has no prior history"
    assert llm.histories[1] is not None
    roles = [t.role for t in llm.histories[1]]
    assert roles == ["user", "assistant"]


def test_reset_history_clears_state(stub_pipeline):
    pipeline, _, _, _, _ = stub_pipeline
    pipeline.text_turn("hello", play=False)
    assert pipeline.history

    pipeline.reset_history()
    assert pipeline.history == []


def test_status_reports_every_component(stub_pipeline):
    pipeline, _, _, _, _ = stub_pipeline
    status = pipeline.status()

    assert set(status) == {"ASR", "LLM", "TTS", "Microphone", "Speaker"}
    for ok, reason in status.values():
        assert isinstance(ok, bool)
        assert reason


# ---------------------------------------------------------------------------
# Fallback response layer
# ---------------------------------------------------------------------------
def test_fallback_always_available():
    ok, reason = FallbackLLM().is_available()
    assert ok is True
    assert reason


def test_fallback_hello_matches_spec():
    """The spec names this exact exchange."""
    reply = FallbackLLM().generate_response("Hello").text
    assert reply == "Hello! The local voice pipeline is working."


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is your name?", "FishVoice"),
        ("who are you", "FishVoice"),
        ("thanks", "welcome"),
        ("goodbye", "Goodbye"),
        ("can you hear me", "hear you"),
    ],
)
def test_fallback_rules(question, expected):
    reply = FallbackLLM().generate_response(question).text
    assert expected.lower() in reply.lower()


def test_fallback_reports_time():
    reply = FallbackLLM().generate_response("what time is it").text
    assert "It is" in reply


def test_fallback_is_deterministic_with_seed():
    a = FallbackLLM(seed=0).generate_response("something unmatched entirely").text
    b = FallbackLLM(seed=0).generate_response("something unmatched entirely").text
    assert a == b


def test_fallback_echoes_unmatched_input():
    reply = FallbackLLM(seed=0).generate_response("explain tensor calculus").text
    assert "tensor calculus" in reply


def test_fallback_truncates_long_input():
    """Echoing a long question would cost minutes of synthesis."""
    long_question = " ".join(["word"] * 200)
    reply = FallbackLLM(seed=0).generate_response(long_question).text
    assert len(reply) < 160
    assert "and so on" in reply


def test_fallback_rejects_empty():
    with pytest.raises(ValueError):
        FallbackLLM().generate_response("")


def test_fallback_replies_stay_short():
    """Replies are spoken, and synthesis costs ~3x the audio length."""
    llm = FallbackLLM(seed=0)
    for question in ("Hello", "who are you", "what can you do", "thanks"):
        assert len(llm.generate_response(question).text) < 200


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_paths_are_relative_to_repo_root():
    """No machine-specific absolute paths may be baked in."""
    from src.app.config import ROOT, settings

    assert settings.models_dir == ROOT / "models"
    assert settings.outputs_dir == ROOT / "outputs"
    assert settings.tts_checkpoint_dir.parent == settings.models_dir


def test_seed_resolution_distinguishes_unset_from_blank(monkeypatch):
    from src.app.config import DEFAULT_TTS_SEED, _resolve_seed

    monkeypatch.delenv("TTS_SEED", raising=False)
    assert _resolve_seed() == DEFAULT_TTS_SEED

    monkeypatch.setenv("TTS_SEED", "")
    assert _resolve_seed() is None

    monkeypatch.setenv("TTS_SEED", "99")
    assert _resolve_seed() == 99


def test_invalid_seed_raises(monkeypatch):
    from src.app.config import _resolve_seed

    monkeypatch.setenv("TTS_SEED", "not-a-number")
    with pytest.raises(ValueError, match="TTS_SEED"):
        _resolve_seed()


def test_cpu_device_forces_float32():
    """Half precision on CPU is slower and partly unimplemented."""
    import dataclasses

    import torch

    from src.app.config import settings

    cpu = dataclasses.replace(settings, device="cpu", tts_precision="float16")
    assert cpu.torch_dtype is torch.float32


def test_resolve_device_honours_explicit_cpu():
    from src.app.config import resolve_device

    device, note = resolve_device("cpu")
    assert device == "cpu"
    assert note is None


def test_describe_mentions_key_settings():
    from src.app.config import settings

    text = settings.describe()
    assert "device" in text
    assert settings.tts_model in text


# ---------------------------------------------------------------------------
# Slow: the real thing
# ---------------------------------------------------------------------------
@requires_tts
@pytest.mark.slow
def test_real_text_turn_end_to_end(tmp_path):
    """TEST 3 from the spec: text -> response -> real audio."""
    pipeline = VoicePipeline(player=StubPlayer())
    result = pipeline.text_turn("Hello", play=False, out_path=tmp_path / "reply.wav")

    assert result.response == "Hello! The local voice pipeline is working."
    assert result.audio_path.is_file()

    peak = float(np.max(np.abs(result.synthesis.audio)))
    assert peak > 0.05, f"reply audio is silent (peak {peak:.5f})"
    assert result.timing.tts > 0


@requires_tts
@requires_asr
@pytest.mark.slow
def test_real_audio_turn_end_to_end(fixture_wav, tmp_path):
    """Full pipeline minus the microphone, using the bundled fixture."""
    pipeline = VoicePipeline(player=StubPlayer())
    result = pipeline.audio_turn(
        fixture_wav, play=False, out_path=tmp_path / "reply.wav"
    )

    assert "test" in result.transcript.lower()
    assert result.response
    assert result.audio_path.is_file()
    assert result.timing.asr and result.timing.tts
