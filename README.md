# FishVoice

A fully local voice assistant for macOS. You speak, it listens, it answers,
it speaks back — and nothing leaves your Mac.

Microphone audio is transcribed by Whisper running on-device, the transcript
goes to a local response layer, and the reply is spoken by
[Fish Speech](https://github.com/fishaudio/fish-speech) running locally
through PyTorch. There is no OpenAI API, no Fish Audio cloud API, no
ElevenLabs, and no Google/AWS/Azure speech service anywhere in the default
path. The only time this project touches the network is when you download the
model weights.

> **Licence warning up front:** the Fish Speech model weights are
> CC-BY-NC-SA-4.0, which means **non-commercial only**, and that restriction
> covers the audio you generate. The code here is MIT, but permissive code
> under non-commercial weights still gives you a non-commercial system. See
> [LICENSES.md](LICENSES.md).

---

## Architecture

```
                    ┌────────────────────┐
                    │     Microphone     │
                    │   (sounddevice)    │
                    └─────────┬──────────┘
                              │  16 kHz mono WAV
                              ▼
                    ┌────────────────────┐
                    │  ASR: Whisper      │   src/asr/
                    │  faster-whisper    │   interface.py
                    │  small.en, CPU     │   whisper_engine.py
                    └─────────┬──────────┘
                              │
                         TRANSCRIPT
                              │
                              ▼
                    ┌────────────────────┐
                    │  Response layer    │   src/llm/
                    │  fallback (rules)  │   interface.py
                    │  or local Ollama   │   fallback.py
                    └─────────┬──────────┘   ollama_engine.py
                              │
                        RESPONSE TEXT
                              │
                              ▼
                    ┌────────────────────┐
                    │  TTS: Fish Speech  │   src/tts/
                    │  1.5, local torch  │   interface.py
                    │  DualAR + firefly  │   fish_speech.py
                    └─────────┬──────────┘
                              │  44.1 kHz WAV
                              ▼
                    ┌────────────────────┐
                    │   Mac speakers     │
                    │ sounddevice/afplay │
                    └────────────────────┘

        Orchestration + timing:  src/app/pipeline.py
        Everything talks through the three interfaces above,
        so any single stage can be swapped independently.
```

---

## Requirements

| | Minimum | Recommended |
|---|---|---|
| macOS | 13 Ventura | 14+ |
| Chip | Apple Silicon (M1+) | M2 or newer |
| RAM | 8 GB | 16 GB |
| Free disk | 6 GB | 10 GB |
| Python | 3.10 | **3.12** |

**Python 3.13 will not work.** `fish-speech` v1.5.1 pins `numpy<=1.26.4`, and
numpy 1.26.4 publishes no cp313 wheels. `scripts/setup.sh` builds the venv
with Python 3.12 for this reason.

Intel Macs will run on CPU but are untested.

Check your machine before installing anything:

```bash
python3 scripts/check_system.py
```

It reports OS, chip, RAM, disk and MPS, recommends settings for your
hardware, and exits non-zero on a real blocker rather than letting you
download 2 GB first.

---

## Installation

```bash
git clone https://github.com/kanizmadix/fish-speech.git FishVoice
cd FishVoice

./scripts/setup.sh
```

`setup.sh` creates `.venv` on Python 3.12, installs dependencies, clones
`fish-speech` at tag `v1.5.1` into `vendor/`, verifies the expected module
layout is present, runs an import smoke test, and creates `.env` from
`.env.example`.

It does **not** download weights, so a failed download never forces a full
dependency reinstall.

### Model download

```bash
./scripts/download_models.sh
```

| Model | Destination | Size |
|---|---|---|
| `fishaudio/fish-speech-1.5` | `models/fish-speech-1.5/` | 1.4 GB |
| `Systran/faster-whisper-small.en` | `models/whisper/` | 464 MB |

The script guards on free disk before starting, verifies every expected file
afterwards, and rejects a truncated `model.pth` by size so a partial download
cannot masquerade as a working one. Weights are never committed to git.

### Verify the install

```bash
source .venv/bin/activate
python -m src.app.healthcheck
```

Every check does real work: it runs a PyTorch matmul, transcribes the bundled
fixture, synthesises audio and asserts the waveform is not silent, then plays
it. Ends in `SYSTEM READY` or `SYSTEM NOT READY` with the exact failures.

---

## Usage

Easiest entry point:

```bash
./start.sh              # interactive voice assistant
./start.sh ui           # Streamlit UI
./start.sh check        # health check
./start.sh tts          # TTS-only test
./start.sh asr          # ASR-only test
./start.sh once         # one full voice turn, then exit
./start.sh say "text"   # speak text verbatim
./start.sh test         # run the test suite
```

Or with the venv activated:

### Run TTS only

```bash
python -m src.app.cli --tts-test
```

Writes `outputs/test_output.wav` and plays it. Proves Fish Speech works
without involving the microphone. Add `--no-play` to only write the file, or
`--text "your words"` to change what it says.

### Run ASR only

```bash
python -m src.app.cli --asr-test          # bundled fixture, no mic needed
python -m src.app.cli --asr-test --mic    # record and transcribe
python -m src.app.cli --asr-test --audio path/to/file.wav
```

### Run text → response → speech

```bash
python -m src.app.cli --text "Hello"
```

Skips the microphone and ASR. Useful for testing the response and TTS stages
in isolation.

### Run the full voice assistant

```bash
python -m src.app.cli          # interactive loop
python -m src.app.cli --once   # a single turn
```

In the interactive loop: press **Enter** to record, or type text to skip the
microphone. `/say <text>` speaks verbatim, `/status` shows readiness,
`/reset` clears history, `/quit` exits. Recording stops automatically after a
pause, or at `RECORD_MAX_SECONDS`.

### Streamlit UI

```bash
streamlit run ui/streamlit_app.py
```

Opens **<http://127.0.0.1:8501>**.

Three tabs: **Speak** (browser mic, server mic, or file upload), **Type**, and
**TTS only**. The sidebar shows live component status, the resolved
configuration, a warm-up button and disk usage. Each turn displays transcript,
response, an audio player and per-stage timings.

`.streamlit/config.toml` binds the server to `127.0.0.1`. Streamlit's default
is `0.0.0.0`, which would publish an unauthenticated app with microphone
access to your whole network. Do not change `address` without putting
authentication in front of it.

---

## Performance

Measured on an Apple M4, 16 GB, macOS 26.6.1, with `fish-speech-1.5`.

Reproduce with `python scripts/benchmark.py`.

| Device / precision | tok/s | Realtime factor |
|---|---|---|
| **cpu / float32** | **8.0** | **3.0×** ← default |
| mps / float16 | 3.8 | 5.8× |
| mps / bfloat16 | 3.0 | 7.1× |

### Why the default is CPU, not the GPU

**MPS works.** It is detected, functional and one env var away
(`DEVICE=mps`). It is simply **1.9× slower** for this model, and that is
structural rather than a bug: Fish Speech decodes one token at a time at
batch size 1, so per-operation Metal dispatch overhead dominates the tiny
amount of compute in a 0.5B-class model. Larger batches or bigger models
would flip this. The healthcheck reports MPS as `available but unused` so the
choice is visible rather than hidden.

### Typical end-to-end latency

```
ASR:   1.3s     Whisper small.en, faster than realtime (~0.5×)
LLM:   0.0s     rule-based fallback; ~1-3s with Ollama
TTS:   9.3s     Fish Speech, ~3× realtime
Total: 10.6s
```

TTS dominates by roughly 7×. Model load is about 10 s once per process, which
`warm_up()` and the sidebar button pay upfront.

### No quantisation is used or needed

`fish-speech-1.5` is 1.4 GB and loads in float32 within about 3 GB of RSS,
comfortably inside 16 GB. Quantising it was never necessary, so it is not
done, and the non-quantised path is the only TTS path.

The one place quantisation appears is `ASR_COMPUTE_TYPE=int8` for Whisper.
That is **not** a memory workaround: int8 is the CTranslate2-recommended CPU
configuration and is faster than float32 with no meaningful accuracy loss at
this size. Set `ASR_COMPUTE_TYPE=float32` for the unquantised path.

---

## Configuration

Everything is environment-driven via `.env` (copied from `.env.example`). No
machine-specific absolute paths are baked in; all paths derive from the repo
root.

```ini
DEVICE=cpu               # cpu | mps | auto
TTS_PRECISION=float32    # float32 | float16 | bfloat16 (float32 forced on cpu)
TTS_MODEL=fish-speech-1.5
TTS_SEED=7               # fixed voice; blank for a random voice each turn
ASR_MODEL=small.en       # tiny.en | base.en | small.en | medium | large-v3
ASR_COMPUTE_TYPE=int8
LLM_BACKEND=fallback     # fallback | ollama
AUDIO_SAMPLE_RATE=16000
RECORD_MAX_SECONDS=15
VAD_ENABLED=true         # stop recording after a pause
VAD_THRESHOLD=0.015
```

### Why `TTS_SEED` defaults to 7

With no seed, Fish Speech invents a new timbre **and speaking style** per
request. Some styles insert long mid-sentence pauses, and since synthesis
costs ~3× the audio length, that padding is paid for in real waiting time.
Measured on the same sentence:

| Seed | Audio | Internal silence |
|---|---|---|
| **7** | 3.07 s | **0.14 s** |
| 123 | 2.88 s | 0.56 s |
| 1 | 2.41 s | 0.92 s |
| 42 | 3.58 s | 1.22 s |

Fixing the seed also keeps the voice stable between turns. Setting
`TTS_SEED=` (blank) restores random voices.

### Voice cloning

For a specific, consistent voice, point Fish Speech at a reference clip:

```ini
TTS_REFERENCE_AUDIO=audio/my_voice.wav   # 10-30s of clean speech
TTS_REFERENCE_TEXT=The exact transcript of that recording.
```

Both are required — Fish Speech needs the transcript to align the reference.

---

## Testing

```bash
pytest -m "not slow and not hardware"   # 72 tests, ~0.1s
pytest -m hardware                      # 3 tests, needs mic + speakers
pytest -m slow                          # 9 tests, needs weights, ~2.5min
pytest                                  # everything
```

Tests skip rather than fail when weights or hardware are missing.

The slow tests inspect waveforms rather than trusting that a file exists: a
model that loaded but emitted digital silence would still write a valid WAV,
so peak and RMS are asserted. `test_round_trip_through_asr` synthesises a
sentence and reads it back through Whisper, which is the strongest available
check that the audio is intelligible speech and not noise with the right
statistics.

---

## Troubleshooting

### MPS problems

`MPS unavailable; falling back to CPU` is only a warning — CPU is the default
and is faster here anyway. If you want MPS, set `DEVICE=mps`. If it reports
unavailable on Apple Silicon, you are probably on a Rosetta-translated
Python; `scripts/check_system.py` detects and reports that explicitly.

### Microphone permission

macOS returns **digital silence rather than an error** when permission is
denied, so this fails in a confusing way by default. FishVoice detects
all-zero audio and raises a message naming the exact settings pane.

**On the very first run the initial capture attempt usually yields nothing**
while macOS holds it pending the permission prompt. Allow access, then run the
same command again — the second attempt works.

Grant access under **System Settings → Privacy & Security → Microphone** for
your terminal (Terminal, iTerm, VS Code), then restart it. Permission attaches
to the terminal app, not to Python.

If you would rather not grant terminal access, use the Streamlit UI's browser
microphone, where the browser handles permission.

### Model download problems

```
ERROR: models/fish-speech-1.5/model.pth is only 431 MB but should be ~1276 MB
```

Truncated download. Delete `models/fish-speech-1.5` and re-run
`./scripts/download_models.sh`.

On 401/403, the repo has become gated: run `.venv/bin/hf auth login`.

### Dependency problems

```
ModuleNotFoundError: No module named 'fish_speech'
```

`vendor/fish-speech` is missing. Run `./scripts/setup.sh`.

Anything mentioning `numpy` and cp313 wheels means the venv was built with
Python 3.13. Delete `.venv` and re-run `./scripts/setup.sh`.

### Memory issues

Peak usage is about 3 GB for TTS plus 0.5 GB for ASR. If you are tight:

- `ASR_MODEL=base.en` or `tiny.en`
- Close other apps; unified memory is shared with the GPU
- Call `unload()` on a provider to release it between turns

### Slow inference

TTS is the bottleneck at ~3× realtime, so the biggest wins are in generating
*less* audio:

1. Keep replies short. The Ollama system prompt caps them at two sentences
   for exactly this reason.
2. `DEVICE=cpu` (already default) — 1.9× faster than MPS here.
3. Warm up once per process rather than reloading. `warm_up()` and the
   sidebar button do this.
4. `TTS_SEED=7` avoids the padded speaking styles.
5. Run `python scripts/benchmark.py` on *your* machine; the fastest option on
   an M4 may not be fastest on an M1 Max.

### Audio playback issues

The player tries sounddevice first, then falls back to macOS `afplay`. If
both fail, check **System Settings → Sound → Output** and the volume. Every
reply is also written to `outputs/`, so you can always play the file
directly.

---

## Replacing components

The pipeline only knows about three interfaces, so each stage swaps
independently.

### Fish Speech → another TTS

Implement `TTSProvider` from `src/tts/interface.py`:

```python
from src.tts.interface import SynthesisResult, TTSProvider

class MyTTS(TTSProvider):
    name = "my-tts"

    def is_available(self) -> tuple[bool, str]:
        return True, "ready"

    def synthesize(self, text, out_path=None) -> SynthesisResult:
        ...  # write a WAV, return SynthesisResult
```

Then inject it: `VoicePipeline(tts=MyTTS())`. Nothing in `pipeline.py`,
`cli.py` or the UI changes.

Note that replacing Fish Speech with a permissively licensed engine is also
how you remove the non-commercial restriction.

### Whisper → another ASR

Implement `ASRProvider` (`transcribe(path) -> TranscriptionResult`) and pass
`VoicePipeline(asr=MyASR())`. On Apple Silicon,
[mlx-whisper](https://github.com/ml-explore/mlx-examples) is a natural
alternative since it uses the GPU via MLX, unlike CTranslate2.

### Fallback → Ollama

```bash
brew install ollama
ollama serve            # leave running
ollama pull llama3.2:1b # ~1.3 GB
```

Then in `.env`:

```ini
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.2:1b
```

`build_llm()` probes the server on startup. If Ollama is not running it falls
back to the deterministic responder with a visible warning rather than
breaking the voice pipeline. Still fully local: the default host is
`127.0.0.1`.

Bigger models give better answers but add latency on top of an already
TTS-dominated pipeline. `llama3.2:1b` keeps turns responsive.

---

## Project layout

```
FishVoice/
├── start.sh                    one-command launcher
├── README.md  LICENSES.md  LICENSE
├── requirements.txt  pyproject.toml  .env.example
│
├── scripts/
│   ├── check_system.py         hardware report + recommendation
│   ├── setup.sh                venv, deps, pinned fish-speech clone
│   ├── download_models.sh      weights, with verification
│   └── benchmark.py            device/precision comparison
│
├── src/
│   ├── app/
│   │   ├── config.py           env-driven settings, device resolution
│   │   ├── pipeline.py         orchestration + timing (no model code)
│   │   ├── cli.py              all test modes + REPL
│   │   └── healthcheck.py      real end-to-end verification
│   ├── asr/     interface.py  whisper_engine.py
│   ├── llm/     interface.py  fallback.py  ollama_engine.py
│   ├── tts/     interface.py  fish_speech.py
│   └── audio/   recorder.py   player.py
│
├── ui/streamlit_app.py
├── tests/       test_asr.py  test_tts.py  test_pipeline.py  test_audio.py
│                fixtures/asr_sample.wav
├── models/      (gitignored — weights live here)
├── vendor/      (gitignored — fish-speech v1.5.1 cloned here)
├── outputs/     (gitignored — generated speech)
└── audio/       (gitignored — recordings)
```

---

## Model and licence information

Read [LICENSES.md](LICENSES.md) before doing anything commercial. The short
version:

| Layer | Licence | Commercial |
|---|---|---|
| FishVoice code | MIT | Yes |
| fish-speech v1.5.1 source | Apache-2.0 | Yes |
| **fish-speech-1.5 weights** | **CC-BY-NC-SA-4.0** | **No** |
| **Generated audio** | inherits NC + SA | **No** |
| Whisper weights | MIT | Yes |

Note that upstream relicensed after v1.5.1 — current `main` declares a "Fish
Audio Research License". This project pins `v1.5.1` deliberately, so Apache-2.0
applies to the vendored code. Re-read the licence if you upgrade it.

### Why fish-speech-1.5 and not something newer

Decided by inspecting upstream rather than assuming:

- **`main` / v2.0 → s2-pro**: upstream docs state a 24 GB GPU is recommended.
  Not viable on 16 GB of unified memory.
- **`s1-mini`** (3.6 GB): gated on Hugging Face, and *larger* — a 1735 MB AR
  model plus a 1871 MB DAC codec against 1276 MB + 189 MB here. On a pipeline
  already bottlenecked by autoregressive decode it would be slower, and it
  needs the v2.0 tree, which pins `torch==2.8.0` against v1.5.1's
  `torch<=2.4.1`. That is a second venv, not a config flag.
- **`fish-speech-1.2`** (1.15 GB): architecturally incompatible with the
  v1.5.1 loader — `vocab_size` 32000 with an HF BPE tokenizer and 4 codebooks,
  versus 102048/tiktoken and 8 codebooks. Running it means checking out the
  older v1.2 tree with its own pinned dependencies, to save 320 MB.
- **`fish-speech-1.5`** (1.4 GB): pairs with the v1.5.1 codebase, which
  already handles Apple Silicon (`autocast_exclude_mps`), and is the last
  release before the S1/S2 rewrite.

---

## Credits

- [Fish Speech](https://github.com/fishaudio/fish-speech) — Fish Audio
  (`arXiv:2411.01156`)
- [Whisper](https://github.com/openai/whisper) — OpenAI
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — SYSTRAN
