#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# FishVoice launcher.
#
#   ./start.sh              interactive CLI voice assistant (default)
#   ./start.sh ui           Streamlit UI at http://127.0.0.1:8501
#   ./start.sh check        health check
#   ./start.sh tts          TTS-only test
#   ./start.sh asr          ASR-only test
#   ./start.sh once         one full voice turn, then exit
#   ./start.sh say "text"   speak text verbatim
#
# Verifies the environment before launching so failures name the fix rather
# than surfacing as an ImportError.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VPY="$ROOT/.venv/bin/python"
VSTREAMLIT="$ROOT/.venv/bin/streamlit"

red()  { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }
dim()  { printf '\033[2m%s\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
if [[ ! -x "$VPY" ]]; then
  red "No virtual environment found at .venv"
  echo "Run setup first:" >&2
  echo "    ./scripts/setup.sh" >&2
  exit 1
fi

if [[ ! -d "$ROOT/vendor/fish-speech/fish_speech" ]]; then
  red "Fish Speech source is missing from vendor/fish-speech"
  echo "Run:  ./scripts/setup.sh" >&2
  exit 1
fi

if [[ ! -f "$ROOT/models/fish-speech-1.5/model.pth" ]]; then
  red "Fish Speech model weights are missing"
  echo "Run:  ./scripts/download_models.sh" >&2
  exit 1
fi

if [[ ! -f "$ROOT/.env" && -f "$ROOT/.env.example" ]]; then
  cp "$ROOT/.env.example" "$ROOT/.env"
  dim "Created .env from .env.example"
fi

MODE="${1:-cli}"
shift || true

case "$MODE" in
  ui|streamlit|web)
    if [[ ! -x "$VSTREAMLIT" ]]; then
      red "streamlit is not installed in .venv"
      echo "Run:  ./scripts/setup.sh" >&2
      exit 1
    fi
    echo
    dim "Starting the Streamlit UI. It binds to 127.0.0.1 only."
    dim "Open http://127.0.0.1:8501 - press Ctrl-C here to stop."
    echo
    exec "$VSTREAMLIT" run ui/streamlit_app.py "$@"
    ;;

  check|health|healthcheck)
    exec "$VPY" -m src.app.healthcheck "$@"
    ;;

  tts)
    exec "$VPY" -m src.app.cli --tts-test "$@"
    ;;

  asr)
    exec "$VPY" -m src.app.cli --asr-test "$@"
    ;;

  once)
    exec "$VPY" -m src.app.cli --once "$@"
    ;;

  say)
    if [[ $# -eq 0 ]]; then
      red 'Usage: ./start.sh say "text to speak"'
      exit 1
    fi
    exec "$VPY" -m src.app.cli --say "$*"
    ;;

  status)
    exec "$VPY" -m src.app.cli --status
    ;;

  test|tests)
    exec "$ROOT/.venv/bin/pytest" "$@"
    ;;

  cli|"")
    exec "$VPY" -m src.app.cli "$@"
    ;;

  -h|--help|help)
    # Print the usage comment block: comment lines only, stopping at the
    # first non-comment line. Line numbers would drift as this file changes.
    awk 'NR==1 {next}
         /^#/  {sub(/^# ?/, ""); if ($0 !~ /^-+$/) print; next}
         {exit}' "$0"
    exit 0
    ;;

  *)
    red "Unknown mode: $MODE"
    echo "Try: ./start.sh --help" >&2
    exit 1
    ;;
esac
