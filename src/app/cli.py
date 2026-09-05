"""FishVoice command line interface.

    python -m src.app.cli                    # interactive voice assistant
    python -m src.app.cli --tts-test         # Test 1: TTS only
    python -m src.app.cli --asr-test         # Test 2: ASR only
    python -m src.app.cli --text "Hello"     # Test 3: text -> response -> speech
    python -m src.app.cli --say "Read this"  # speak text verbatim, no LLM
    python -m src.app.cli --once             # Test 4: a single voice turn

Run `--help` for the full list.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from src.app.config import settings

# ANSI colours, disabled when stdout is not a terminal.
_TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def bold(text: str) -> str:
    return _c("1", text)


def dim(text: str) -> str:
    return _c("2", text)


def green(text: str) -> str:
    return _c("32", text)


def red(text: str) -> str:
    return _c("31", text)


def yellow(text: str) -> str:
    return _c("33", text)


def cyan(text: str) -> str:
    return _c("36", text)


BANNER = r"""
   ___    _        _   __     _
  | __|__| |_  _ _| | / /__ (_)__ ___
  | _|/ (_-< ' \| |V / / _ \| / _/ -_)
  |_| /_/__/_||_|_| \_/  \___/|_\__\___|

  Fully local voice assistant. Nothing leaves this Mac.
"""

TTS_TEST_TEXT = "Hello, this is a local Fish Speech test."
ASR_TEST_FIXTURE = Path("tests/fixtures/asr_sample.wav")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def print_status(pipeline) -> bool:  # noqa: ANN001
    """Print component readiness. Returns True when everything is ready."""
    print(bold("\nStatus:"))
    all_ok = True
    for name, (ok, reason) in pipeline.status().items():
        mark = green("[OK]") if ok else red("[FAIL]")
        label = f"{name}:".ljust(13)
        print(f"  {mark} {label} {reason if ok else red(reason)}")
        all_ok = all_ok and ok
    print()
    return all_ok


def print_timing(result) -> None:  # noqa: ANN001
    print(dim("\n" + result.timing.format(indent="  ")))
    if result.synthesis:
        synthesis = result.synthesis
        print(
            dim(
                f"  ({synthesis.duration_s:.1f}s of audio, "
                f"{synthesis.realtime_factor:.1f}x realtime)"
            )
        )


def print_warnings(result) -> None:  # noqa: ANN001
    for warning in result.warnings:
        print(yellow(f"  ! {warning}"))


def build_pipeline(quiet: bool = False):  # noqa: ANN201
    """Construct the pipeline, reporting a configuration summary."""
    from src.app.pipeline import VoicePipeline
    from src.llm import build_llm

    llm, warning = build_llm(settings)
    if warning:
        print(yellow(f"\n! {warning}"))

    if not quiet:
        print(dim("\nConfiguration:"))
        for line in settings.describe().splitlines():
            print(dim(f"  {line}"))

    return VoicePipeline(settings, llm=llm)


# ---------------------------------------------------------------------------
# Test 1 - TTS only
# ---------------------------------------------------------------------------
def cmd_tts_test(args: argparse.Namespace) -> int:
    """Generate a WAV with Fish Speech. Proves TTS works in isolation."""
    from src.tts.interface import TTSSynthesisError, TTSUnavailableError

    text = args.text or TTS_TEST_TEXT
    out_path = Path(args.out) if args.out else Path("outputs/test_output.wav")

    print(bold("\n=== TEST 1: Fish Speech TTS only ==="))
    print(f'  Text : "{text}"')
    print(f"  Out  : {out_path}")

    pipeline = build_pipeline()

    ok, reason = pipeline.tts.is_available()
    if not ok:
        print(red(f"\nFAIL: {reason}"))
        return 1

    print(dim("\n  Loading Fish Speech models (about 8s)..."))
    try:
        start = time.perf_counter()
        result = pipeline.speak_turn(text, out_path=out_path, play=not args.no_play)
        elapsed = time.perf_counter() - start
    except (TTSUnavailableError, TTSSynthesisError) as exc:
        print(red(f"\nFAIL: {exc}"))
        return 1

    synthesis = result.synthesis
    assert synthesis is not None

    print(green(f"\n  Wrote {synthesis.path}"))
    print(f"    {synthesis.duration_s:.2f}s of audio at {synthesis.sample_rate} Hz")
    print(f"    {synthesis.path.stat().st_size / 1024:.0f} KB")
    print_timing(result)
    print(dim(f"  (including model load: {elapsed:.1f}s)"))

    if result.playback:
        print(green(f"\n  Played through: {result.playback.backend}"))
    print(green("\nPASS: Fish Speech generated audio locally.\n"))
    return 0


# ---------------------------------------------------------------------------
# Test 2 - ASR only
# ---------------------------------------------------------------------------
def cmd_asr_test(args: argparse.Namespace) -> int:
    """Transcribe audio. Uses the microphone unless a file is supplied."""
    from src.asr.interface import ASRTranscriptionError, ASRUnavailableError
    from src.audio.recorder import MicrophoneError

    print(bold("\n=== TEST 2: Whisper ASR only ==="))

    pipeline = build_pipeline()

    ok, reason = pipeline.asr.is_available()
    if not ok:
        print(red(f"\nFAIL: {reason}"))
        return 1

    audio_path: Path
    if args.audio:
        audio_path = Path(args.audio)
        if not audio_path.is_file():
            print(red(f"\nFAIL: audio file not found: {audio_path}"))
            return 1
        print(f"  Input: {audio_path}")
    elif args.mic:
        seconds = args.seconds or settings.record_max_seconds
        print(f"\n  Recording up to {seconds:.0f}s. Say:")
        print(cyan('    "Hello, this is a speech recognition test."'))
        print(dim("  (stops automatically after a pause; Ctrl-C to cut short)\n"))
        try:
            recording = _record_with_meter(pipeline, seconds)
        except MicrophoneError as exc:
            print(red(f"\nFAIL: {exc}"))
            return 1
        audio_path = recording.path
        print(
            f"\n  Captured {recording.duration_s:.2f}s "
            f"(peak {recording.peak:.3f}) -> {audio_path}"
        )
    else:
        audio_path = settings.root / ASR_TEST_FIXTURE
        if not audio_path.is_file():
            print(red(f"\nFAIL: fixture missing at {audio_path}"))
            print("  Pass --mic to record instead, or --audio PATH for a file.")
            return 1
        print(f"  Input: {audio_path} " + dim("(bundled fixture; use --mic for live)"))

    print(dim("\n  Transcribing..."))
    try:
        result = pipeline.transcribe(audio_path)
    except (ASRUnavailableError, ASRTranscriptionError) as exc:
        print(red(f"\nFAIL: {exc}"))
        return 1

    if result.is_empty:
        print(yellow("\n  Transcript: (empty - no speech detected)"))
        print(
            yellow(
                "  Whisper found no speech. Speak louder, move closer, or lower "
                "VAD_THRESHOLD in .env"
            )
        )
        return 1

    print(bold("\n  Transcript:"))
    print(f"    {cyan(result.text)}")
    print(
        dim(
            f"\n  language={result.language} "
            f"({(result.language_probability or 0):.2f}) "
            f"audio={result.audio_duration_s:.2f}s "
            f"asr={result.latency_s:.2f}s "
            f"({result.realtime_factor:.2f}x realtime)"
        )
    )
    if len(result.segments) > 1:
        print(dim("  segments:"))
        for segment in result.segments:
            print(dim(f"    [{segment.start:6.2f} - {segment.end:6.2f}] {segment.text}"))

    print(green("\nPASS: audio transcribed locally.\n"))
    return 0


# ---------------------------------------------------------------------------
# Test 3 - text -> response -> TTS
# ---------------------------------------------------------------------------
def cmd_text(args: argparse.Namespace) -> int:
    """Full pipeline minus the microphone and ASR."""
    print(bold("\n=== TEST 3: text -> response -> Fish Speech ==="))
    text = args.text
    print(f'  You  : "{text}"')

    pipeline = build_pipeline()
    if not _require(pipeline, ("LLM", "TTS")):
        return 1

    print(dim("\n  Thinking and speaking..."))
    try:
        result = pipeline.text_turn(text, play=not args.no_play, out_path=args.out)
    except Exception as exc:  # noqa: BLE001 - surface the real error verbatim
        print(red(f"\nFAIL: {type(exc).__name__}: {exc}"))
        return 1

    print(bold("\n  Assistant:"))
    print(f"    {cyan(result.response)}")
    if result.synthesis:
        print(dim(f"\n  Audio: {result.synthesis.path}"))
    print_timing(result)
    print_warnings(result)
    print(green("\nPASS: response generated and spoken.\n"))
    return 0


def cmd_say(args: argparse.Namespace) -> int:
    """Speak text verbatim. No LLM."""
    print(bold("\n=== Speak verbatim (no LLM) ==="))
    print(f'  Text : "{args.say}"')

    pipeline = build_pipeline()
    ok, reason = pipeline.tts.is_available()
    if not ok:
        print(red(f"\nFAIL: {reason}"))
        return 1

    try:
        result = pipeline.speak_turn(
            args.say, play=not args.no_play, out_path=args.out
        )
    except Exception as exc:  # noqa: BLE001
        print(red(f"\nFAIL: {type(exc).__name__}: {exc}"))
        return 1

    print(green(f"\n  Wrote {result.synthesis.path}"))
    print_timing(result)
    print()
    return 0


# ---------------------------------------------------------------------------
# Test 4 - full voice loop
# ---------------------------------------------------------------------------
def _record_with_meter(pipeline, seconds: float):  # noqa: ANN001, ANN202
    """Record while drawing a live level meter."""
    last_drawn = [0.0]

    def on_level(elapsed: float, rms: float) -> None:
        # Redraw at ~10 Hz to keep the terminal readable.
        if elapsed - last_drawn[0] < 0.1:
            return
        last_drawn[0] = elapsed
        if not _TTY:
            return
        filled = min(28, int(rms * 28 / 0.25))
        bar = "#" * filled + "-" * (28 - filled)
        above = "*" if rms >= settings.vad_threshold else " "
        sys.stdout.write(f"\r  [{bar}] {elapsed:4.1f}s {above}")
        sys.stdout.flush()

    try:
        recording = pipeline.recorder.record(max_seconds=seconds, on_level=on_level)
    finally:
        if _TTY:
            sys.stdout.write("\r" + " " * 52 + "\r")
            sys.stdout.flush()
    return recording


def _voice_turn(pipeline, args: argparse.Namespace) -> int:
    """One microphone turn end to end."""
    from src.audio.recorder import MicrophoneError, MicrophonePermissionError

    seconds = args.seconds or settings.record_max_seconds
    print(cyan(f"\n  Listening (up to {seconds:.0f}s)... speak now"))

    try:
        recording = _record_with_meter(pipeline, seconds)
    except MicrophonePermissionError as exc:
        print(red(f"\n{exc}"))
        return 2
    except MicrophoneError as exc:
        print(red(f"\nMicrophone error: {exc}"))
        return 1

    reason = "pause detected" if recording.stopped_early else "time limit"
    print(dim(f"  Captured {recording.duration_s:.1f}s ({reason})"))

    if recording.is_silent:
        print(yellow("  ! Recording is silent. Check your input device."))

    print(dim("  Transcribing..."))
    try:
        result = pipeline.audio_turn(
            recording.path, play=not args.no_play, out_path=args.out
        )
    except Exception as exc:  # noqa: BLE001
        print(red(f"  FAIL: {type(exc).__name__}: {exc}"))
        return 1

    result.recording = recording
    result.timing.record = recording.duration_s

    if result.heard_nothing:
        print(yellow("\n  You: (nothing recognised)"))
    else:
        print(bold("\n  You:"))
        print(f"    {result.transcript}")

    print(bold("  Assistant:"))
    print(f"    {cyan(result.response)}")

    print_timing(result)
    print_warnings(result)
    return 0


def cmd_once(args: argparse.Namespace) -> int:
    print(bold("\n=== TEST 4: full voice pipeline (single turn) ==="))
    pipeline = build_pipeline()
    if not _require(pipeline, ("ASR", "LLM", "TTS", "Microphone", "Speaker")):
        return 1

    print(dim("\n  Warming up models..."))
    pipeline.warm_up(progress=lambda m: print(dim(f"    {m}")))

    code = _voice_turn(pipeline, args)
    if code == 0:
        print(green("\nPASS: full pipeline completed.\n"))
    return code


def cmd_interactive(args: argparse.Namespace) -> int:
    """The default mode: a conversational loop."""
    print(BANNER)
    pipeline = build_pipeline()

    if not print_status(pipeline):
        print(red("Some components are not ready. Fix the items above first."))
        print(dim("Run `python -m src.app.healthcheck` for detail.\n"))
        return 1

    print(dim("Warming up models (about 9s)..."))
    pipeline.warm_up(progress=lambda m: print(dim(f"  {m}")))

    print(bold("\nCommands:"))
    print("  " + cyan("Enter") + "        record from the microphone")
    print("  " + cyan("<text>") + "       type instead of speaking")
    print("  " + cyan("/say <text>") + "  speak text verbatim, no LLM")
    print("  " + cyan("/status") + "      component readiness")
    print("  " + cyan("/reset") + "       clear conversation history")
    print("  " + cyan("/quit") + "        exit")
    print()

    while True:
        try:
            raw = input(bold("> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(dim("\nBye.\n"))
            return 0

        if raw in {"/quit", "/exit", "/q"}:
            print(dim("Bye.\n"))
            return 0
        if raw == "/status":
            print_status(pipeline)
            continue
        if raw == "/reset":
            pipeline.reset_history()
            print(dim("  History cleared.\n"))
            continue
        if raw.startswith("/say "):
            text = raw[5:].strip()
            if text:
                try:
                    result = pipeline.speak_turn(text, play=not args.no_play)
                    print(dim(f"  {result.synthesis.path}"))
                    print_timing(result)
                except Exception as exc:  # noqa: BLE001
                    print(red(f"  FAIL: {type(exc).__name__}: {exc}"))
            print()
            continue
        if raw.startswith("/"):
            print(yellow(f"  Unknown command: {raw}\n"))
            continue

        try:
            if raw:
                result = pipeline.text_turn(raw, play=not args.no_play)
                print(bold("  Assistant:"))
                print(f"    {cyan(result.response)}")
                print_timing(result)
                print_warnings(result)
            else:
                _voice_turn(pipeline, args)
        except KeyboardInterrupt:
            print(yellow("\n  Interrupted."))
        except Exception as exc:  # noqa: BLE001
            print(red(f"  FAIL: {type(exc).__name__}: {exc}"))
        print()


# ---------------------------------------------------------------------------
def _require(pipeline, names: tuple[str, ...]) -> bool:  # noqa: ANN001
    """Verify the named components are ready, printing failures."""
    status = pipeline.status()
    all_ok = True
    for name in names:
        ok, reason = status[name]
        if not ok:
            print(red(f"\nFAIL [{name}]: {reason}"))
            all_ok = False
    return all_ok


def cmd_status(args: argparse.Namespace) -> int:
    pipeline = build_pipeline()
    return 0 if print_status(pipeline) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.app.cli",
        description="FishVoice - fully local voice assistant for macOS.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python -m src.app.cli                         interactive assistant
  python -m src.app.cli --tts-test              Test 1: Fish Speech only
  python -m src.app.cli --asr-test              Test 2: ASR on the bundled fixture
  python -m src.app.cli --asr-test --mic        Test 2: ASR from the microphone
  python -m src.app.cli --text "Hello"          Test 3: text -> response -> speech
  python -m src.app.cli --once                  Test 4: one full voice turn
  python -m src.app.cli --say "Read this back"  speak verbatim, no LLM
""",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tts-test", action="store_true", help="Test 1: generate a WAV with Fish Speech")
    mode.add_argument("--asr-test", action="store_true", help="Test 2: transcribe audio")
    mode.add_argument("--text", metavar="TEXT", help="Test 3: text -> response -> speech")
    mode.add_argument("--say", metavar="TEXT", help="speak text verbatim, no LLM")
    mode.add_argument("--once", action="store_true", help="Test 4: a single microphone turn")
    mode.add_argument("--status", action="store_true", help="print component readiness and exit")

    parser.add_argument("--mic", action="store_true", help="with --asr-test, record from the microphone")
    parser.add_argument("--audio", metavar="PATH", help="with --asr-test, transcribe this file")
    parser.add_argument("--seconds", type=float, metavar="N", help="recording time limit")
    parser.add_argument("--out", metavar="PATH", help="where to write generated audio")
    parser.add_argument("--no-play", action="store_true", help="generate audio but do not play it")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.tts_test:
            return cmd_tts_test(args)
        if args.asr_test:
            return cmd_asr_test(args)
        if args.text:
            return cmd_text(args)
        if args.say:
            return cmd_say(args)
        if args.once:
            return cmd_once(args)
        if args.status:
            return cmd_status(args)
        return cmd_interactive(args)
    except KeyboardInterrupt:
        print(dim("\nInterrupted.\n"))
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
