#!/usr/bin/env python3
"""Verify ResearchBench is ready for GPU fine-tuning on this machine."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENV_FILE = ROOT / ".env"
if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

REQUIRED_PATHS = [
    "configs/training/researchbench_gpu.yaml",
    "configs/data/researchbench.yaml",
    "data/researchbench/processed/train.jsonl",
    "data/researchbench/processed/val.jsonl",
    "data/researchbench/examples/eval_001_medgraphnet_sepsis_gnn.json",
    "scripts/training/train_researchbench_gpu.sh",
    "scripts/training/export_researchbench_gguf.py",
    "src/data/researchbench.py",
]

MIN_TRAIN_SAMPLES = 1
CHARS_PER_TOKEN_EST = 3.5


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "OK" if ok else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")
    return ok


def main() -> int:
    ok = True
    print("ResearchBench GPU readiness check\n")

    for rel in REQUIRED_PATHS:
        path = ROOT / rel
        ok &= check(rel, path.exists())

    # CUDA via project venv
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "n/a"
        vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            if cuda_ok
            else 0
        )
        ok &= check(
            "CUDA (venv)",
            cuda_ok,
            f"{gpu_name}, {vram_gb} GB" if cuda_ok else "enable GPU PyTorch in venv",
        )
    except ImportError:
        ok &= check("CUDA (venv)", False, "torch not installed — run install_training_deps.sh")

    try:
        from unsloth import FastLanguageModel  # noqa: F401

        check("Unsloth", True)
    except ImportError:
        ok &= check("Unsloth", False, "run bash scripts/setup/install_training_deps.sh")

    # Data counts and length vs config
    train_path = ROOT / "data/researchbench/processed/train.jsonl"
    if train_path.exists():
        train_rows = [
            json.loads(line)
            for line in train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ok &= check("train split", len(train_rows) >= MIN_TRAIN_SAMPLES, f"{len(train_rows)} samples")

    all_path = ROOT / "data/researchbench/processed/all.jsonl"
    if all_path.exists():
        rows = [
            json.loads(line)
            for line in all_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        from src.data.dataset import records_to_text

        texts = [r["text"] for r in records_to_text(rows)]
        max_chars = max(len(t) for t in texts)
        est_tokens = int(max_chars / CHARS_PER_TOKEN_EST)
        ok &= check("longest SFT sample", True, f"~{est_tokens} tokens ({max_chars} chars)")

        import yaml

        cfg = yaml.safe_load(
            (ROOT / "configs/training/researchbench_gpu.yaml").read_text(encoding="utf-8")
        )
        max_seq = cfg["model"]["max_seq_length"]
        seq_ok = est_tokens <= max_seq
        ok &= check(
            "max_seq_length headroom",
            seq_ok,
            f"config={max_seq}, est={est_tokens}"
            + ("" if seq_ok else " — lower max_seq_length or shorten examples if OOM"),
        )

    stats_path = ROOT / "data/researchbench/processed/stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        check("processed stats", True, json.dumps(stats.get("verdicts", {})))

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hf_ok = bool(hf_token and hf_token.strip())
    if not hf_ok:
        print("[WARN] HF_TOKEN not set — required to download Qwen2.5-0.5B-Instruct")
        print("       Run: bash scripts/setup/setup_hf_token.sh")
    else:
        check("HF_TOKEN", True)

    print()
    if ok and hf_ok:
        print("Ready for GPU fine-tuning:")
        print("  bash scripts/training/train_researchbench_gpu.sh")
        print("  make export-researchbench-gguf   # after training, if SKIP_GGUF=1")
        return 0
    if ok:
        print("Pipeline ready. Set HF_TOKEN then run:")
        print("  bash scripts/training/train_researchbench_gpu.sh")
        print("  make export-researchbench-gguf   # after training, if SKIP_GGUF=1")
        return 0
    print("Fix failures above before training.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
