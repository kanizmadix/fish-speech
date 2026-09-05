# Licences

Every licence below was read from the artefact actually installed by this
project, not from memory. Verify anything important yourself before relying
on it, and treat this file as a starting point rather than legal advice.

---

## The short version

> **This project cannot be used commercially as configured.**

The Fish Speech model weights are **CC-BY-NC-SA-4.0**, which forbids
commercial use. That restriction applies to the weights and to the audio you
generate with them, regardless of how the surrounding code is licensed.

"Open source" does **not** mean "free for commercial use". Four separate
things must be checked, and they disagree with each other here:

| Layer | Example here | Licence | Commercial use |
|---|---|---|---|
| **This project's code** | `src/`, `ui/`, `scripts/` | MIT | Yes |
| **Third-party source code** | `fish-speech` v1.5.1 | Apache-2.0 | Yes |
| **Model weights** | `fish-speech-1.5` | CC-BY-NC-SA-4.0 | **No** |
| **Generated output** | the WAV files you produce | Inherits NC + SA | **No** |

Permissive *code* sitting under non-commercial *weights* still gives you a
non-commercial *system*.

---

## 1. FishVoice (this repository)

- **Licence:** MIT (see `LICENSE`)
- **Covers:** `src/`, `ui/`, `tests/`, `scripts/`, `start.sh`, docs
- **Does not cover:** anything in `models/` or `vendor/`, neither of which is
  committed to this repository

---

## 2. Fish Speech — source code

- **Project:** <https://github.com/fishaudio/fish-speech>
- **Version used:** tag `v1.5.1`, cloned into `vendor/fish-speech` by
  `scripts/setup.sh`
- **Licence:** Apache-2.0 (confirmed by reading `vendor/fish-speech/LICENSE`,
  a 169-line Apache 2.0 text)
- **Commercial use of the code:** permitted under Apache-2.0

Worth knowing: upstream **relicensed later versions**. The current `main`
(version 2.0.0) declares a *"Fish Audio Research License"* in its
`pyproject.toml`, which is not Apache-2.0. This project deliberately pins
`v1.5.1`, so the Apache-2.0 terms are what apply here. If you upgrade the
vendored source, re-read its licence first.

---

## 3. Fish Speech — model weights  ← the binding restriction

- **Model:** `fishaudio/fish-speech-1.5` on Hugging Face
- **Licence:** **CC-BY-NC-SA-4.0**, read from the model card front matter in
  `models/fish-speech-1.5/README.md` (`license: cc-by-nc-sa-4.0`)
- **Size:** 1.4 GB (`model.pth` 1276 MB + firefly-GAN vocoder 189 MB)

What CC-BY-NC-SA-4.0 requires:

- **BY** — credit Fish Audio.
- **NC — Non-Commercial.** No commercial use. Not in a paid product, not in
  an ad-supported one, not in internal tooling for a commercial operation
  without checking, not in a demo used to sell something.
- **SA — ShareAlike.** Derivatives must carry the same licence.

**This extends to the audio you generate.** Output produced by
NC-licensed weights is generally treated as carrying the NC restriction.
Do not ship generated speech in a commercial product on the assumption that
"the code was MIT".

If you need commercial rights, contact Fish Audio
(<https://fish.audio>) about licensing. Do not rely on this file for that.

### Other Fish Speech checkpoints

| Checkpoint | Size | Licence | Note |
|---|---|---|---|
| `fish-speech-1.5` | 1.4 GB | CC-BY-NC-SA-4.0 | used here |
| `fish-speech-1.2` | 1.15 GB | CC-BY-NC-SA-4.0 | needs the older v1.2 codebase |
| `s1-mini` | 3.6 GB | CC-BY-NC-SA-4.0 | gated on Hugging Face; needs a token |
| `s2-pro` | 20 GB+ | see model card | upstream docs state a 24 GB GPU |

All the small open checkpoints are non-commercial. Switching between them
does not change that.

---

## 4. Whisper ASR

Three separate components:

| Component | Licence | Verified from |
|---|---|---|
| OpenAI Whisper weights | MIT | OpenAI's original release |
| `Systran/faster-whisper-small.en` (CTranslate2 conversion, cached in `models/whisper/`) | MIT | model card |
| `faster-whisper` 1.2.1 | MIT | installed package metadata |
| `ctranslate2` 4.8.2 | MIT | installed package metadata |

**Commercial use: permitted.** ASR is not the restricted part of this
pipeline; the TTS weights are.

---

## 5. LLM layer

- **Default (`LLM_BACKEND=fallback`):** rule-based code in
  `src/llm/fallback.py`, MIT as part of this repository. No model, no weights,
  no third-party licence.
- **Optional (`LLM_BACKEND=ollama`):** Ollama itself is MIT. **The model you
  pull has its own licence**, which this project does not choose for you:
  - `llama3.2` — Llama 3.2 Community License (has acceptable-use terms and a
    monthly-active-user threshold)
  - `qwen2.5` — Apache-2.0
  - `mistral` — Apache-2.0
  - `gemma2` — Gemma Terms of Use

  Check the specific model before commercial use.

---

## 6. Python dependencies

Read from installed package metadata in `.venv`:

| Package | Version | Licence |
|---|---|---|
| torch | 2.4.1 | BSD-3-Clause |
| torchaudio | 2.4.1 | BSD-2-Clause |
| numpy | 1.26.4 | BSD-3-Clause |
| transformers | 4.49.0 | Apache-2.0 |
| tokenizers | — | Apache-2.0 |
| tiktoken | 0.14.0 | MIT |
| lightning | 2.6.5 | Apache-2.0 |
| hydra-core | 1.3.6 | MIT |
| omegaconf | — | BSD-3-Clause |
| einops | 0.8.2 | MIT |
| einx | 0.2.2 | MIT |
| vector-quantize-pytorch | 1.14.24 | MIT |
| loralib | 0.1.2 | MIT |
| pydantic | 2.9.2 | MIT |
| loguru | — | MIT |
| faster-whisper | 1.2.1 | MIT |
| ctranslate2 | 4.8.2 | MIT |
| onnxruntime | 1.29.0 | MIT |
| av | 18.1.0 | BSD-3-Clause |
| sounddevice | 0.5.6 | MIT |
| soundfile | 0.14.0 | BSD-3-Clause |
| streamlit | 1.63.0 | Apache-2.0 |
| huggingface-hub | 0.36.2 | Apache-2.0 |
| python-dotenv | — | BSD-3-Clause |
| pytest | — | MIT |

Two bundled native libraries worth naming, since they ship inside wheels
rather than being installed separately:

- **PortAudio** (inside the `sounddevice` wheel) — MIT
- **libsndfile** (inside the `soundfile` wheel) — **LGPL-2.1**. Dynamically
  linked, which is the usual LGPL-compatible arrangement, but relevant if you
  ever statically bundle or redistribute a frozen binary.

`ffmpeg`, if present on your system, is **LGPL or GPL depending on how it was
built**. This project does not require it at runtime; `scripts/` uses it only
to prepare the test fixture.

---

## 7. Test fixture

`tests/fixtures/asr_sample.wav` was generated on this machine with the macOS
`say` command. It contains synthesised speech from an Apple system voice.
It exists so ASR can be tested without the Fish Speech model present. Apple's
system voices are licensed for use on macOS; do not redistribute the fixture
as standalone audio content.

---

## Attribution

If you use this project or its output where attribution is due:

- **Fish Speech / OpenAudio** — Fish Audio,
  <https://github.com/fishaudio/fish-speech>, paper `arXiv:2411.01156`
- **Whisper** — OpenAI, <https://github.com/openai/whisper>
- **faster-whisper** — SYSTRAN, <https://github.com/SYSTRAN/faster-whisper>

---

## Summary table

| Question | Answer |
|---|---|
| Can I read, modify and learn from this code? | Yes |
| Can I run it locally for personal or research use? | Yes |
| Can I use it in a commercial product? | **No, not with these TTS weights** |
| Can I sell audio generated by it? | **No** |
| Can I remove the restriction by swapping the TTS engine? | Yes, if you replace Fish Speech with a permissively licensed TTS and its weights |
| Is the ASR half commercially usable? | Yes, Whisper weights are MIT |
