#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# FishVoice setup: creates the venv, installs dependencies, and vendors the
# Fish Speech source at a pinned tag.
#
#   ./scripts/setup.sh
#
# Idempotent: safe to re-run. Does NOT download model weights - that is
# ./scripts/download_models.sh, kept separate so a failed 1.4 GB download
# does not force a full dependency reinstall.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
VENDOR_DIR="$ROOT/vendor/fish-speech"

# fish-speech v1.5.1 is the last release before the v2.0 rewrite that targets
# the s2-pro checkpoint (documented as needing a 24 GB GPU). v1.5.1 supports
# the 1.4 GB fish-speech-1.5 checkpoint and has explicit MPS handling.
FISH_SPEECH_TAG="v1.5.1"
FISH_SPEECH_REPO="https://github.com/fishaudio/fish-speech.git"

PY_TARGET="3.12"

info()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()    { printf '\033[1;32m  ok\033[0m %s\n' "$*"; }
warn()  { printf '\033[1;33m  !!\033[0m %s\n' "$*" >&2; }
die()   { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 0. Sanity checks
# ---------------------------------------------------------------------------
info "Checking prerequisites"

[[ "$(uname -s)" == "Darwin" ]] || warn "Not macOS - this project targets macOS."

if [[ "$(uname -m)" != "arm64" ]]; then
  warn "Not arm64. MPS acceleration will be unavailable; CPU only."
fi

command -v git >/dev/null 2>&1 || die "git not found. Install Xcode command line tools: xcode-select --install"

# Find a usable Python 3.12. numpy<=1.26.4 (pinned by fish-speech) has no
# cp313 wheels, so 3.13 cannot be used.
PYBIN=""
for cand in "python$PY_TARGET" \
            "/opt/homebrew/bin/python$PY_TARGET" \
            "/usr/local/bin/python$PY_TARGET" \
            "python3.11" "python3.10"; do
  if command -v "$cand" >/dev/null 2>&1; then PYBIN="$(command -v "$cand")"; break; fi
done

if [[ -z "$PYBIN" ]]; then
  die "No Python 3.10-3.12 found. Install one:
    brew install python@3.12
  (Python 3.13 will not work: fish-speech pins numpy<=1.26.4, which has no
   cp313 wheel.)"
fi
ok "Python: $PYBIN ($("$PYBIN" --version 2>&1))"

# ---------------------------------------------------------------------------
# 1. System report / disk guard
# ---------------------------------------------------------------------------
info "System check"
if ! "$PYBIN" scripts/check_system.py; then
  die "System check reported blockers (see above). Resolve them and re-run."
fi

# ---------------------------------------------------------------------------
# 2. Virtual environment
# ---------------------------------------------------------------------------
if [[ -d "$VENV" ]]; then
  ok "venv already exists at .venv"
else
  info "Creating virtual environment (.venv)"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYBIN" "$VENV"
  else
    "$PYBIN" -m venv "$VENV"
  fi
  ok "created .venv"
fi

VPY="$VENV/bin/python"
[[ -x "$VPY" ]] || die "venv python missing at $VPY. Delete .venv and re-run."

# ---------------------------------------------------------------------------
# 3. Dependencies
# ---------------------------------------------------------------------------
info "Installing Python dependencies (this takes a few minutes)"
if command -v uv >/dev/null 2>&1; then
  VIRTUAL_ENV="$VENV" uv pip install -r requirements.txt
else
  "$VPY" -m pip install --upgrade pip
  "$VPY" -m pip install -r requirements.txt
fi
ok "dependencies installed"

# ---------------------------------------------------------------------------
# 4. Vendor the Fish Speech source at a pinned tag
# ---------------------------------------------------------------------------
if [[ -d "$VENDOR_DIR/fish_speech" ]]; then
  ok "fish-speech source already present at vendor/fish-speech"
else
  info "Cloning fish-speech $FISH_SPEECH_TAG into vendor/fish-speech"
  mkdir -p "$ROOT/vendor"
  rm -rf "$VENDOR_DIR"
  git clone --depth 1 --branch "$FISH_SPEECH_TAG" "$FISH_SPEECH_REPO" "$VENDOR_DIR" \
    || die "Failed to clone $FISH_SPEECH_REPO at $FISH_SPEECH_TAG. Check your network."
  ok "cloned fish-speech $FISH_SPEECH_TAG"
fi

# pyrootutils in the vendored code locates the project root via this marker.
[[ -f "$VENDOR_DIR/.project-root" ]] || touch "$VENDOR_DIR/.project-root"

# Verify the specific modules we import actually exist at this tag. If
# upstream ever moves them, fail loudly here rather than at runtime.
info "Verifying vendored fish-speech layout"
for f in \
  "fish_speech/inference_engine/__init__.py" \
  "fish_speech/models/text2semantic/inference.py" \
  "fish_speech/models/vqgan/inference.py" \
  "fish_speech/configs/firefly_gan_vq.yaml" ; do
  [[ -f "$VENDOR_DIR/$f" ]] || die "Expected $f in vendor/fish-speech but it is missing."
done
ok "layout verified"

# ---------------------------------------------------------------------------
# 5. Import smoke test (catches missing transitive deps immediately)
# ---------------------------------------------------------------------------
info "Import smoke test"
"$VPY" - <<'PYEOF' || die "Imports failed. See traceback above."
import os, sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / "vendor" / "fish-speech"))
os.environ["EINX_FILTER_TRACEBACK"] = "false"
import torch
from fish_speech.inference_engine import TTSInferenceEngine  # noqa: F401
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue  # noqa: F401
from fish_speech.models.vqgan.inference import load_model  # noqa: F401
import sounddevice, soundfile, faster_whisper, streamlit  # noqa: F401
print(f"  torch {torch.__version__}  mps={torch.backends.mps.is_available()}")
print("  all imports OK")
PYEOF
ok "imports OK"

# ---------------------------------------------------------------------------
# 6. .env
# ---------------------------------------------------------------------------
if [[ ! -f "$ROOT/.env" ]]; then
  cp "$ROOT/.env.example" "$ROOT/.env"
  ok "created .env from .env.example"
else
  ok ".env already exists (left untouched)"
fi

echo
printf '\033[1;32mSetup complete.\033[0m\n'
echo
echo "Next:"
echo "  ./scripts/download_models.sh      # ~1.9 GB of model weights"
echo "  source .venv/bin/activate"
echo "  python -m src.app.healthcheck"
echo
