#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Downloads the model weights FishVoice needs.
#
#   ./scripts/download_models.sh
#
# Downloads:
#   1. fishaudio/fish-speech-1.5  -> models/fish-speech-1.5   (~1.4 GB)
#   2. faster-whisper ASR model   -> models/whisper/          (~0.5 GB for small.en)
#
# LICENSE NOTICE
#   The Fish Speech model weights are CC-BY-NC-SA-4.0: NON-COMMERCIAL.
#   The fish-speech source code at tag v1.5.1 is Apache-2.0.
#   These are different licences. See LICENSES.md before any commercial use.
#
# Fails loudly. Never leaves a half-downloaded checkpoint looking valid.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VPY="$ROOT/.venv/bin/python"
HF="$ROOT/.venv/bin/hf"

TTS_REPO="fishaudio/fish-speech-1.5"
TTS_DIR="$ROOT/models/fish-speech-1.5"

# Read ASR_MODEL from .env if present, else default.
ASR_MODEL="${ASR_MODEL:-}"
if [[ -z "$ASR_MODEL" && -f "$ROOT/.env" ]]; then
  ASR_MODEL="$(grep -E '^ASR_MODEL=' "$ROOT/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ' || true)"
fi
ASR_MODEL="${ASR_MODEL:-small.en}"

# Files that must exist for the TTS checkpoint to be considered complete.
TTS_REQUIRED=(
  "model.pth"
  "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
  "config.json"
  "tokenizer.tiktoken"
  "special_tokens.json"
)

info()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()    { printf '\033[1;32m  ok\033[0m %s\n' "$*"; }
die()   { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 0. Tooling
# ---------------------------------------------------------------------------
[[ -x "$VPY" ]] || die "venv not found. Run ./scripts/setup.sh first."

if [[ ! -x "$HF" ]]; then
  die "Hugging Face CLI not found at .venv/bin/hf.
Install it into the venv:
    .venv/bin/python -m pip install 'huggingface_hub[cli]'"
fi
ok "hf CLI: $("$HF" version 2>&1 | tail -1)"

# ---------------------------------------------------------------------------
# 1. Disk guard - refuse to start a download that cannot finish
# ---------------------------------------------------------------------------
NEEDED_GB=3
FREE_GB="$("$VPY" -c "import shutil;print(int(shutil.disk_usage('.').free/1024**3))")"
info "Disk: ${FREE_GB} GB free, need about ${NEEDED_GB} GB"
if (( FREE_GB < NEEDED_GB )); then
  die "Not enough free disk space (${FREE_GB} GB free, need ~${NEEDED_GB} GB).
Free some space and re-run."
fi

# ---------------------------------------------------------------------------
# 2. Fish Speech weights
# ---------------------------------------------------------------------------
echo
info "Model 1/2: $TTS_REPO  ->  models/fish-speech-1.5"
echo "    Licence: CC-BY-NC-SA-4.0 (NON-COMMERCIAL). See LICENSES.md."

already=1
for f in "${TTS_REQUIRED[@]}"; do
  [[ -f "$TTS_DIR/$f" ]] || already=0
done

if (( already == 1 )); then
  ok "already downloaded, skipping"
else
  "$HF" download "$TTS_REPO" --local-dir "$TTS_DIR" \
    || die "Download of $TTS_REPO failed.
  - Check your network connection.
  - If you see a 401/403, the repo may now be gated: log in with
        .venv/bin/hf auth login
  Nothing was left in a usable state; re-run this script to retry."
fi

# ---------------------------------------------------------------------------
# 3. Verify every required file, with a size floor to catch truncation
# ---------------------------------------------------------------------------
info "Verifying Fish Speech checkpoint"
for f in "${TTS_REQUIRED[@]}"; do
  path="$TTS_DIR/$f"
  [[ -f "$path" ]] || die "Missing expected file after download: $path
Delete models/fish-speech-1.5 and re-run this script."
  size=$(stat -f%z "$path")
  printf '  %-52s %8.1f MB\n' "$f" "$(echo "scale=1; $size/1048576" | bc)"
done

# model.pth is ~1276 MB upstream; anything under 1000 MB is a truncated file.
main_size=$(stat -f%z "$TTS_DIR/model.pth")
if (( main_size < 1000000000 )); then
  die "models/fish-speech-1.5/model.pth is only $((main_size/1048576)) MB but should be ~1276 MB.
The download was truncated. Delete the directory and re-run."
fi
ok "Fish Speech checkpoint verified at $TTS_DIR"

# ---------------------------------------------------------------------------
# 4. Whisper (faster-whisper / CTranslate2 weights from the HF hub)
# ---------------------------------------------------------------------------
echo
info "Model 2/2: faster-whisper '$ASR_MODEL'  ->  models/whisper"
echo "    Licence: MIT (OpenAI Whisper weights). See LICENSES.md."

"$VPY" - "$ASR_MODEL" <<'PYEOF' || die "Whisper model download failed. Check your network and re-run."
import sys
from pathlib import Path

model = sys.argv[1]
cache = Path("models/whisper").resolve()
cache.mkdir(parents=True, exist_ok=True)

from faster_whisper import WhisperModel

# Instantiating WhisperModel downloads the CTranslate2 weights into
# download_root and then loads them, which doubles as a real verification
# that the files are usable rather than merely present.
m = WhisperModel(model, device="cpu", compute_type="int8", download_root=str(cache))
print(f"  loaded '{model}' successfully (multilingual={m.model.is_multilingual})")

total = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
print(f"  models/whisper on disk: {total/1024**3:.2f} GB")
PYEOF
ok "Whisper model verified at $ROOT/models/whisper"

# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------
echo
info "Disk usage"
du -sh "$ROOT/models"/* 2>/dev/null || true
echo
printf '\033[1;32mAll models downloaded and verified.\033[0m\n'
echo
echo "Locations:"
echo "  Fish Speech TTS : $TTS_DIR"
echo "  Whisper ASR     : $ROOT/models/whisper"
echo
echo "Next:"
echo "  source .venv/bin/activate"
echo "  python -m src.app.healthcheck"
echo "  python -m src.app.cli --tts-test"
echo
