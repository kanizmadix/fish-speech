"""FishVoice Streamlit UI.

    streamlit run ui/streamlit_app.py

Opens at http://localhost:8501. Everything runs on this machine.

Two ways to record:
  * Browser microphone (st.audio_input) - the browser asks for permission,
    which avoids the terminal needing its own microphone grant.
  * Server microphone (sounddevice) - records with the same code path as the
    CLI, useful for verifying that path from the UI.

Streamlit re-runs this script top to bottom on every interaction, so the
models are held in @st.cache_resource. Without that, each click would reload
1.5 GB of weights.
"""

from __future__ import annotations

import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# Allow `streamlit run ui/streamlit_app.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.app.config import dir_size_gb, disk_free_gb, settings  # noqa: E402

st.set_page_config(
    page_title="FishVoice - Local Voice Assistant",
    page_icon="\U0001f41f",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline():  # noqa: ANN201
    """One pipeline per Streamlit server process."""
    from src.app.pipeline import VoicePipeline
    from src.llm import build_llm

    llm, warning = build_llm(settings)
    return VoicePipeline(settings, llm=llm), warning


@st.cache_data(ttl=10, show_spinner=False)
def get_status() -> dict[str, tuple[bool, str]]:
    """Component readiness, cached briefly so reruns are not expensive."""
    pipeline, _ = get_pipeline()
    return pipeline.status()


def save_upload(data: bytes, suffix: str = ".wav") -> Path:
    """Persist uploaded/recorded bytes so ASR can read them from disk."""
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    path = settings.audio_dir / f"ui-{stamp}{suffix}"
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "turns" not in st.session_state:
    st.session_state.turns = []  # list of dicts, newest last
if "warmed" not in st.session_state:
    st.session_state.warmed = False
if "last_audio_key" not in st.session_state:
    st.session_state.last_audio_key = None


def record_turn(turn: dict) -> None:
    st.session_state.turns.append(turn)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("\U0001f41f LOCAL VOICE ASSISTANT")
st.caption(
    "Microphone \u2192 Whisper \u2192 response \u2192 Fish Speech \u2192 speakers. "
    "Runs entirely on this Mac; no cloud voice API."
)

pipeline, llm_warning = get_pipeline()
if llm_warning:
    st.warning(llm_warning, icon="\u26a0\ufe0f")


# ---------------------------------------------------------------------------
# Sidebar: status and configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Status")

    status = get_status()
    for name, (ok, reason) in status.items():
        if ok:
            st.markdown(f"**{name}:** :green[Ready]")
            st.caption(reason)
        else:
            st.markdown(f"**{name}:** :red[Not ready]")
            st.caption(reason)

    all_ready = all(ok for ok, _ in status.values())

    st.divider()
    st.header("Configuration")
    st.code(settings.describe(), language="text")

    st.caption(
        f"Models on disk: {dir_size_gb(settings.models_dir):.2f} GB \u00b7 "
        f"{disk_free_gb():.1f} GB free"
    )

    st.divider()
    if st.button("Warm up models", use_container_width=True, disabled=not all_ready):
        with st.status("Loading models...", expanded=True) as box:
            pipeline.warm_up(progress=lambda m: box.write(m))
            box.update(label="Models loaded", state="complete")
        st.session_state.warmed = True

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.turns = []
        pipeline.reset_history()
        st.rerun()

    st.divider()
    st.caption(
        "Fish Speech weights are CC-BY-NC-SA-4.0 (non-commercial). "
        "See LICENSES.md."
    )

if not all_ready:
    st.error(
        "Some components are not ready. Check the sidebar for details, then "
        "run `./scripts/setup.sh` and `./scripts/download_models.sh`.",
        icon="\U0001f6a8",
    )

play_audio = st.toggle(
    "Play responses automatically",
    value=True,
    help=(
        "Plays through the Mac speakers from the server process. The audio "
        "player below always appears, so you can replay it in the browser."
    ),
)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def show_turn(turn: dict) -> None:
    """Render one completed turn."""
    if turn.get("transcript"):
        st.markdown("**Transcript:**")
        st.info(turn["transcript"])
    elif turn.get("mode") in {"voice", "audio"}:
        st.markdown("**Transcript:**")
        st.warning("Nothing recognised. Try speaking louder or closer.")

    st.markdown("**Assistant:**")
    st.success(turn["response"])

    audio_path = turn.get("audio_path")
    if audio_path and Path(audio_path).is_file():
        st.audio(str(audio_path), format="audio/wav")
        st.caption("\U0001f50a Play response")

    timing = turn.get("timing") or {}
    labels = [
        ("asr", "ASR"),
        ("llm", "LLM"),
        ("tts", "TTS"),
    ]
    present = [(label, timing[key]) for key, label in labels if timing.get(key) is not None]
    if present:
        columns = st.columns(len(present) + 1)
        for column, (label, value) in zip(columns, present):
            column.metric(label, f"{value:.1f}s")
        columns[-1].metric("Total", f"{timing.get('total', 0.0):.1f}s")

    for warning in turn.get("warnings", []):
        st.warning(warning, icon="\u26a0\ufe0f")


def run_and_store(label: str, fn, mode: str) -> None:  # noqa: ANN001
    """Execute a pipeline call, store the turn, and surface real errors."""
    with st.spinner(label):
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - show the actual problem
            st.error(f"{type(exc).__name__}: {exc}", icon="\U0001f6a8")
            return

    record_turn(
        {
            "mode": mode,
            "transcript": result.transcript,
            "response": result.response,
            "audio_path": str(result.audio_path) if result.audio_path else None,
            "timing": result.timing.as_dict(),
            "warnings": list(result.warnings),
        }
    )
    st.rerun()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_voice, tab_text, tab_tts = st.tabs(
    ["\U0001f3a4 Speak", "\u2328\ufe0f Type", "\U0001f50a TTS only"]
)

# --- Voice -----------------------------------------------------------------
with tab_voice:
    st.subheader("Record from the microphone")

    browser_col, server_col = st.columns([3, 2])

    with browser_col:
        st.markdown("**Browser microphone**")
        audio_value = st.audio_input(
            "Record, then stop to run the pipeline",
            disabled=not all_ready,
            key="browser_mic",
        )
        if audio_value is not None:
            payload = audio_value.getvalue()
            # Streamlit hands back the same object on every rerun, so key on
            # the content to avoid reprocessing the identical clip in a loop.
            key = (len(payload), hash(payload[:2048]))
            if key != st.session_state.last_audio_key:
                st.session_state.last_audio_key = key
                path = save_upload(payload)
                run_and_store(
                    "Transcribing, thinking and synthesising...",
                    lambda: pipeline.audio_turn(path, play=play_audio),
                    "audio",
                )

    with server_col:
        st.markdown("**Server microphone**")
        seconds = st.slider(
            "Max seconds",
            min_value=2,
            max_value=30,
            value=int(settings.record_max_seconds),
            help="Recording also stops on its own after a pause.",
        )
        st.caption(
            "Uses the same sounddevice path as the CLI. Needs microphone "
            "permission for the terminal running Streamlit."
        )
        if st.button(
            "\U0001f3a4 Start Recording",
            type="primary",
            use_container_width=True,
            disabled=not all_ready,
        ):
            run_and_store(
                f"Recording up to {seconds}s, then processing...",
                lambda: pipeline.voice_turn(max_seconds=float(seconds), play=play_audio),
                "voice",
            )

    st.divider()
    uploaded = st.file_uploader(
        "...or upload an audio file", type=["wav", "mp3", "m4a", "flac", "ogg"]
    )
    if uploaded is not None and st.button("Transcribe uploaded file"):
        path = save_upload(uploaded.getvalue(), suffix=Path(uploaded.name).suffix)
        run_and_store(
            "Processing uploaded audio...",
            lambda: pipeline.audio_turn(path, play=play_audio),
            "audio",
        )

# --- Text ------------------------------------------------------------------
with tab_text:
    st.subheader("Type instead of speaking")
    st.caption("Skips the microphone and ASR: text \u2192 response \u2192 Fish Speech.")

    with st.form("text_form", clear_on_submit=False):
        text = st.text_input("Your message", placeholder="Hello")
        submitted = st.form_submit_button(
            "Send", type="primary", disabled=not all_ready
        )
    if submitted:
        if not text.strip():
            st.warning("Type something first.")
        else:
            run_and_store(
                "Thinking and synthesising...",
                lambda: pipeline.text_turn(text, play=play_audio),
                "text",
            )

# --- TTS only --------------------------------------------------------------
with tab_tts:
    st.subheader("Speak text verbatim")
    st.caption(
        "No LLM. Fish Speech reads exactly what you type, which isolates the "
        "TTS stage."
    )

    with st.form("tts_form"):
        tts_text = st.text_area(
            "Text to speak",
            value="Hello, this is a local Fish Speech test.",
            height=100,
        )
        tts_submitted = st.form_submit_button(
            "\U0001f50a Generate speech", type="primary", disabled=not all_ready
        )
    if tts_submitted:
        if not tts_text.strip():
            st.warning("Type something first.")
        else:
            run_and_store(
                "Synthesising with Fish Speech...",
                lambda: pipeline.speak_turn(tts_text, play=play_audio),
                "tts",
            )


# ---------------------------------------------------------------------------
# Conversation history, newest first
# ---------------------------------------------------------------------------
st.divider()

if not st.session_state.turns:
    st.markdown(
        """
        ### Getting started

        1. Click **Warm up models** in the sidebar (about 10 s) so the first
           turn is not slow.
        2. Go to **Type** and send `Hello` to test response plus speech.
        3. Go to **Speak** and record to test the full pipeline.

        Synthesis runs at roughly 3x realtime on Apple Silicon, so a 3 s reply
        takes about 9 s to generate. Short replies stay responsive.
        """
    )
else:
    st.subheader(f"Conversation ({len(st.session_state.turns)})")
    for index, turn in enumerate(reversed(st.session_state.turns)):
        number = len(st.session_state.turns) - index
        label = {
            "voice": "\U0001f3a4 Voice",
            "audio": "\U0001f3a4 Audio",
            "text": "\u2328\ufe0f Text",
            "tts": "\U0001f50a TTS",
        }.get(turn.get("mode", ""), "Turn")
        with st.expander(f"{label} #{number}: {turn['response'][:60]}", expanded=(index == 0)):
            show_turn(turn)
