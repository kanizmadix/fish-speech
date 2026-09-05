"""Shared pytest fixtures.

Tests are split by cost:

  * plain tests        pure logic, no models, run in milliseconds
  * @pytest.mark.slow  needs model weights on disk (tens of seconds)
  * @pytest.mark.hardware  needs a real microphone or speaker

Run the fast subset with:

    pytest -m "not slow and not hardware"
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.config import settings  # noqa: E402

FIXTURE_WAV = ROOT / "tests" / "fixtures" / "asr_sample.wav"
FIXTURE_TEXT_WORDS = {"hello", "speech", "recognition", "test"}


# ---------------------------------------------------------------------------
# Availability guards, so a missing model skips rather than fails
# ---------------------------------------------------------------------------
def _tts_ready() -> bool:
    try:
        from src.tts.fish_speech import FishSpeechTTS

        return FishSpeechTTS().is_available()[0]
    except Exception:  # noqa: BLE001
        return False


def _asr_ready() -> bool:
    try:
        from src.asr.whisper_engine import WhisperASR

        return WhisperASR().is_available()[0]
    except Exception:  # noqa: BLE001
        return False


def _mic_ready() -> bool:
    try:
        from src.audio.recorder import check_microphone

        return check_microphone()[0]
    except Exception:  # noqa: BLE001
        return False


def _speaker_ready() -> bool:
    try:
        from src.audio.player import check_playback

        return check_playback()[0]
    except Exception:  # noqa: BLE001
        return False


requires_tts = pytest.mark.skipif(
    not _tts_ready(),
    reason="Fish Speech weights missing; run ./scripts/download_models.sh",
)
requires_asr = pytest.mark.skipif(
    not _asr_ready(),
    reason="Whisper weights missing; run ./scripts/download_models.sh",
)
requires_mic = pytest.mark.skipif(not _mic_ready(), reason="no microphone available")
requires_speaker = pytest.mark.skipif(
    not _speaker_ready(), reason="no audio output available"
)
requires_fixture = pytest.mark.skipif(
    not FIXTURE_WAV.is_file(), reason=f"fixture missing at {FIXTURE_WAV}"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def config():
    return settings


@pytest.fixture(scope="session")
def fixture_wav() -> Path:
    return FIXTURE_WAV


@pytest.fixture(scope="session")
def tts():
    """Session-scoped so the 1.5 GB models load once for the whole run."""
    from src.tts.fish_speech import FishSpeechTTS

    return FishSpeechTTS()


@pytest.fixture(scope="session")
def asr():
    from src.asr.whisper_engine import WhisperASR

    return WhisperASR()


@pytest.fixture
def out_wav(tmp_path) -> Path:
    return tmp_path / "out.wav"
