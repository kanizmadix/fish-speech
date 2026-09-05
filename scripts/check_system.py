#!/usr/bin/env python3
"""Hardware and environment report for FishVoice.

Run this BEFORE installing multi-GB dependencies or downloading weights:

    python3 scripts/check_system.py

It works with the system Python (no venv, no torch required) so it can be
used to decide whether this machine can run the pipeline at all. When torch
is importable it additionally reports real MPS availability.

Exit code 0 = this machine can run the default configuration.
Exit code 1 = a hard blocker was found (details printed).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Disk budget for the default configuration, measured on a real install:
#   torch + torchaudio + deps ......... ~1.1 GB
#   fish-speech-1.5 weights ........... ~1.4 GB
#   faster-whisper small.en ........... ~0.5 GB
#   streamlit + misc .................. ~0.3 GB
REQUIRED_DISK_GB = 6.0
RECOMMENDED_RAM_GB = 16.0
MINIMUM_RAM_GB = 8.0

OK = "[\u2713]"
WARN = "[!]"
BAD = "[\u2717]"


def _sysctl(key: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect() -> dict:
    """Gather facts about this machine. Never raises."""
    info: dict = {}

    info["platform"] = platform.system()
    info["machine"] = platform.machine()
    info["python_version"] = platform.python_version()
    info["python_executable"] = sys.executable

    if info["platform"] == "Darwin":
        info["macos_version"] = platform.mac_ver()[0] or None
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        mem = _sysctl("hw.memsize")
        info["ram_gb"] = round(int(mem) / 1024**3, 1) if mem else None
        info["cpu_cores"] = os.cpu_count()
        # arm64 => Apple Silicon. Also detect Rosetta-translated processes.
        info["apple_silicon"] = info["machine"] == "arm64"
        info["rosetta"] = _sysctl("sysctl.proc_translated") == "1"
    else:
        info["macos_version"] = None
        info["cpu"] = platform.processor() or None
        info["ram_gb"] = None
        info["cpu_cores"] = os.cpu_count()
        info["apple_silicon"] = False
        info["rosetta"] = False

    usage = shutil.disk_usage(ROOT)
    info["disk_total_gb"] = round(usage.total / 1024**3, 1)
    info["disk_free_gb"] = round(usage.free / 1024**3, 1)

    # torch / MPS are optional at this stage.
    try:
        import torch  # noqa: PLC0415

        info["torch_version"] = torch.__version__
        info["mps_built"] = bool(torch.backends.mps.is_built())
        info["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception as exc:  # noqa: BLE001 - torch absence is expected here
        info["torch_version"] = None
        info["mps_built"] = None
        info["mps_available"] = None
        info["torch_error"] = type(exc).__name__

    info["ffmpeg"] = shutil.which("ffmpeg")
    info["ollama"] = shutil.which("ollama")
    info["model_dir_present"] = (ROOT / "models" / "fish-speech-1.5").is_dir()
    info["vendor_present"] = (ROOT / "vendor" / "fish-speech").is_dir()

    return info


def recommend(info: dict) -> dict:
    """Pick model settings that actually fit this machine."""
    ram = info.get("ram_gb") or 0.0
    rec: dict = {}

    # Fish Speech: only the small open checkpoints are viable on a laptop.
    # s2-pro (current upstream default) is documented as needing a 24 GB GPU.
    if ram >= MINIMUM_RAM_GB:
        rec["tts_model"] = "fish-speech-1.5"
        rec["tts_reason"] = (
            f"1.4 GB checkpoint, ~3 GB peak RSS at float16. Fits {ram:.0f} GB."
        )
    else:
        rec["tts_model"] = None
        rec["tts_reason"] = (
            f"{ram:.0f} GB RAM is below the {MINIMUM_RAM_GB:.0f} GB minimum."
        )

    # Whisper size scales with RAM; ASR runs on CPU via CTranslate2.
    if ram >= 16:
        rec["asr_model"] = "small.en"
    elif ram >= 8:
        rec["asr_model"] = "base.en"
    else:
        rec["asr_model"] = "tiny.en"

    if info.get("mps_available"):
        rec["device"] = "mps"
        rec["precision"] = "float16"
        rec["precision_reason"] = (
            "MPS has no optimised bfloat16 kernels; float16 is measurably faster."
        )
    elif info.get("mps_available") is None:
        # torch not importable yet, so we cannot probe MPS. Predict from the arch.
        if info.get("apple_silicon") and not info.get("rosetta"):
            rec["device"] = "auto (expected: mps)"
            rec["precision"] = "float16"
            rec["precision_reason"] = (
                "arm64 Mac, so MPS is expected once PyTorch is installed. "
                "Re-run this check after ./scripts/setup.sh to confirm."
            )
        else:
            rec["device"] = "auto (expected: cpu)"
            rec["precision"] = "float32"
            rec["precision_reason"] = "Non-arm64 machine; MPS will not be available."
    else:
        rec["device"] = "cpu"
        rec["precision"] = "float32"
        rec["precision_reason"] = "MPS probed and unavailable; CPU needs float32."

    # Quantisation is NOT required for this configuration.
    rec["quantization_needed"] = False
    rec["quantization_reason"] = (
        "fish-speech-1.5 is a 0.5B-class model at ~1.4 GB. It loads in float16 "
        "well inside available memory, so no quantisation is applied."
    )
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="FishVoice system check")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    info = collect()
    rec = recommend(info)

    if args.json:
        print(json.dumps({"system": info, "recommendation": rec}, indent=2))

    problems: list[str] = []
    warnings: list[str] = []

    if not args.json:
        print()
        print("=" * 62)
        print("  SYSTEM CHECK")
        print("=" * 62)
        print()
        print(f"  OS:            {info['platform']} {info['macos_version'] or ''}".rstrip())
        print(f"  Architecture:  {info['machine']}")
        print(f"  CPU:           {info['cpu'] or 'unknown'}  ({info['cpu_cores']} cores)")
        ram = f"{info['ram_gb']} GB" if info["ram_gb"] else "unknown"
        print(f"  RAM:           {ram}")
        print(f"  Python:        {info['python_version']}")
        if info["torch_version"]:
            print(f"  PyTorch:       {info['torch_version']}")
            print(f"  MPS:           {'AVAILABLE' if info['mps_available'] else 'NOT AVAILABLE'}")
        else:
            print("  PyTorch:       not installed yet (run ./scripts/setup.sh)")
            print("  MPS:           unknown until PyTorch is installed")
        print(f"  Disk:          {info['disk_free_gb']} GB free of {info['disk_total_gb']} GB")
        print(f"  ffmpeg:        {info['ffmpeg'] or 'not found'}")
        print(f"  ollama:        {info['ollama'] or 'not found (optional)'}")
        print()

    # ---- Hard blockers ----------------------------------------------------
    if info["platform"] != "Darwin":
        warnings.append(
            f"This project targets macOS; detected {info['platform']}. "
            "The pipeline may still work on CPU but is untested."
        )

    major = sys.version_info
    if major < (3, 10):
        problems.append(f"Python {info['python_version']} is too old; need >=3.10.")
    elif major >= (3, 13):
        warnings.append(
            f"Python {info['python_version']} detected. fish-speech pins "
            "numpy<=1.26.4 which has no cp313 wheel. setup.sh will build the "
            "venv with Python 3.12 instead."
        )

    if info["rosetta"]:
        problems.append(
            "This Python is running under Rosetta (x86_64 translation). MPS is "
            "unavailable in Rosetta. Reinstall an arm64-native Python."
        )

    if info["ram_gb"] and info["ram_gb"] < MINIMUM_RAM_GB:
        problems.append(
            f"{info['ram_gb']} GB RAM is below the {MINIMUM_RAM_GB:.0f} GB minimum."
        )
    elif info["ram_gb"] and info["ram_gb"] < RECOMMENDED_RAM_GB:
        warnings.append(
            f"{info['ram_gb']} GB RAM works but {RECOMMENDED_RAM_GB:.0f} GB is "
            "recommended. Consider ASR_MODEL=base.en."
        )

    if info["disk_free_gb"] < REQUIRED_DISK_GB:
        problems.append(
            f"Only {info['disk_free_gb']} GB free; the default install needs about "
            f"{REQUIRED_DISK_GB} GB. Free space or choose a smaller ASR model."
        )
    elif info["disk_free_gb"] < REQUIRED_DISK_GB * 2:
        warnings.append(
            f"{info['disk_free_gb']} GB free is workable but tight. The install "
            f"needs roughly {REQUIRED_DISK_GB} GB."
        )

    if info["apple_silicon"] and info["mps_built"] is False:
        warnings.append("PyTorch was built without MPS support; will fall back to CPU.")
    if info["torch_version"] and not info["mps_available"]:
        warnings.append("MPS unavailable; falling back to CPU. Expect slower TTS.")

    if not args.json:
        print("-" * 62)
        print("  RECOMMENDED CONFIGURATION FOR THIS MACHINE")
        print("-" * 62)
        print()
        print(f"  DEVICE={rec['device']}")
        print(f"  TTS_PRECISION={rec['precision']}")
        print(f"      {rec['precision_reason']}")
        print(f"  TTS_MODEL={rec['tts_model']}")
        print(f"      {rec['tts_reason']}")
        print(f"  ASR_MODEL={rec['asr_model']}")
        print()
        print(f"  Quantisation required: {'yes' if rec['quantization_needed'] else 'no'}")
        print(f"      {rec['quantization_reason']}")
        print()

        if warnings:
            print("-" * 62)
            print("  WARNINGS")
            print("-" * 62)
            for w in warnings:
                print(f"  {WARN} {w}")
            print()

        if problems:
            print("-" * 62)
            print("  BLOCKERS")
            print("-" * 62)
            for p in problems:
                print(f"  {BAD} {p}")
            print()
            print("  RESULT: NOT READY")
            print()
            return 1

        print(f"  RESULT: {OK} this machine can run the default configuration.")
        print()
        if not info["vendor_present"] or not info["model_dir_present"]:
            print("  Next steps:")
            if not info["vendor_present"]:
                print("    ./scripts/setup.sh            # venv + deps + fish-speech source")
            if not info["model_dir_present"]:
                print("    ./scripts/download_models.sh  # model weights")
            print()

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
