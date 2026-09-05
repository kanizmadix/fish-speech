#!/usr/bin/env python3
"""Measure Fish Speech TTS speed across device/precision combinations.

    python scripts/benchmark.py                  # cpu+float32 vs mps+float16 vs mps+bfloat16
    python scripts/benchmark.py --trials 3
    python scripts/benchmark.py --configs cpu/float32 mps/float16

Each configuration runs in a fresh subprocess so that model load time and
allocator state are not shared between them.

Why this script exists: the sensible-looking default (use the GPU) is the
wrong one for this model. Fish Speech decodes one token at a time at batch
size 1, so Metal dispatch overhead outweighs the compute. On an Apple M4 the
CPU is roughly 1.6x faster. Re-run this on your own machine before trusting
the defaults in .env.example.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TEXT = (
    "Hello! The local voice pipeline is working. "
    "I am running entirely on your Mac, with no cloud services involved."
)

DEFAULT_CONFIGS = ["cpu/float32", "mps/float16", "mps/bfloat16"]

# Runs inside the child process, one config per process.
CHILD = r"""
import json, sys
sys.path.insert(0, {root!r})
import src.app.config as C
C.settings = C._build_settings()          # rebuild from the env we were given
from src.tts.fish_speech import FishSpeechTTS

tts = FishSpeechTTS(C.settings)
rows = []
for i in range({trials}):
    r = tts.synthesize({text!r}, out_path="outputs/bench-{tag}-%d.wav" % i)
    rows.append({{
        "trial": i,
        "load_s": round(tts.load_seconds, 2),
        "infer_s": round(r.latency_s, 2),
        "audio_s": round(r.duration_s, 2),
        "rtf": round(r.realtime_factor, 2),
    }})
print("__BENCH__" + json.dumps({{
    "device": C.settings.device,
    "requested": C.settings.device_requested,
    "precision": C.settings.tts_precision,
    "rows": rows,
}}))
"""

# fish-speech logs its own throughput line via loguru; capture it for context.
TOKENS_RE = re.compile(r"Generated (\d+) tokens in ([\d.]+) seconds, ([\d.]+) tokens/sec")


def run_config(spec: str, trials: int, text: str) -> dict | None:
    device, _, precision = spec.partition("/")
    device = device or "cpu"
    precision = precision or "float32"
    tag = f"{device}-{precision}"

    env = dict(
        os.environ,
        DEVICE=device,
        TTS_PRECISION=precision,
        # Pin the seed so every config synthesises comparable content.
        TTS_SEED="1234",
    )

    code = CHILD.format(root=str(ROOT), trials=trials, text=text, tag=tag)

    print(f"\n=== {device} / {precision} " + "=" * (34 - len(tag)), flush=True)

    proc = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    blob = proc.stdout + proc.stderr

    if proc.returncode != 0:
        print(f"  FAILED (exit {proc.returncode})")
        print("  " + "\n  ".join(blob.strip().splitlines()[-15:]))
        return None

    tok_rates = [float(m.group(3)) for m in TOKENS_RE.finditer(blob)]

    payload = None
    for line in blob.splitlines():
        if line.startswith("__BENCH__"):
            payload = json.loads(line[len("__BENCH__") :])
            break

    if payload is None:
        print("  FAILED: no benchmark payload in child output")
        print("  " + "\n  ".join(blob.strip().splitlines()[-15:]))
        return None

    if payload["device"] != device:
        print(f"  note: requested {device!r} but resolved to {payload['device']!r}")

    for row in payload["rows"]:
        print(
            f"  trial {row['trial']}: load {row['load_s']:5.1f}s   "
            f"synth {row['infer_s']:6.2f}s   audio {row['audio_s']:5.2f}s   "
            f"{row['rtf']:5.2f}x realtime"
        )

    payload["tok_per_s"] = tok_rates
    if tok_rates:
        print(f"  tokens/sec: {', '.join(f'{r:.2f}' for r in tok_rates)}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=2, help="runs per config (default 2)")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="text to synthesize")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        metavar="DEVICE/PRECISION",
        help="e.g. cpu/float32 mps/float16 (default: all three)",
    )
    parser.add_argument("--json", metavar="PATH", help="also write raw results as JSON")
    args = parser.parse_args()

    if not (ROOT / ".venv" / "bin" / "python").exists():
        print("ERROR: .venv not found. Run ./scripts/setup.sh first.", file=sys.stderr)
        return 1

    print("Fish Speech TTS benchmark")
    print(f"  text   : {args.text[:64]}{'...' if len(args.text) > 64 else ''}")
    print(f"  trials : {args.trials} per config")

    results = []
    for spec in args.configs:
        payload = run_config(spec, args.trials, args.text)
        if payload:
            results.append(payload)

    if not results:
        print("\nAll configurations failed.", file=sys.stderr)
        return 1

    # ---- Summary -----------------------------------------------------------
    print("\n" + "=" * 68)
    print("SUMMARY  (lower realtime factor is better; <1.00 beats realtime)")
    print("=" * 68)
    header = f"{'config':22s} {'synth s':>9s} {'audio s':>9s} {'realtime':>10s} {'tok/s':>8s}"
    print(header)
    print("-" * len(header))

    ranked = []
    for payload in results:
        rows = payload["rows"]
        synth = statistics.mean(r["infer_s"] for r in rows)
        audio = statistics.mean(r["audio_s"] for r in rows)
        rtf = statistics.mean(r["rtf"] for r in rows)
        toks = statistics.mean(payload["tok_per_s"]) if payload["tok_per_s"] else float("nan")
        label = f"{payload['device']}/{payload['precision']}"
        ranked.append((rtf, label, synth, audio, toks))
        print(f"{label:22s} {synth:9.2f} {audio:9.2f} {rtf:9.2f}x {toks:8.2f}")

    ranked.sort()
    best = ranked[0]
    print("-" * len(header))
    print(f"\nFastest here: {best[1]}  ({best[0]:.2f}x realtime, {best[4]:.2f} tok/s)")
    device, _, precision = best[1].partition("/")
    print("\nTo use it, set these in .env:")
    print(f"    DEVICE={device}")
    print(f"    TTS_PRECISION={precision}")

    if len(ranked) > 1:
        slowest = ranked[-1]
        print(f"\nFor contrast, slowest was {slowest[1]} at {slowest[0]:.2f}x realtime "
              f"({slowest[0] / best[0]:.2f}x slower than the best).")

    if args.json:
        out = Path(args.json)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nRaw results written to {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
