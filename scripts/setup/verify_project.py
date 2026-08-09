#!/usr/bin/env python3
"""Verify MERIDIAN project artifacts exist (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CHECKS = [
    ("configs/training/default.yaml", "file"),
    ("configs/data/default.yaml", "file"),
    ("configs/deployment/default.yaml", "file"),
    ("src/inference/predictor.py", "file"),
    ("src/evaluation/evaluator.py", "file"),
    ("scripts/data_collection/download_data.py", "file"),
    ("scripts/evaluation/run_experiment.py", "file"),
    ("scripts/deployment/app.py", "file"),
    ("data/processed/train.jsonl", "file"),
    ("data/holdout/latex_test_holdout.jsonl", "file"),
]


def main() -> int:
    ok = True
    for rel, kind in CHECKS:
        path = ROOT / rel
        exists = path.is_file() if kind == "file" else path.exists()
        status = "OK" if exists else "MISSING"
        if not exists:
            ok = False
        print(f"[{status}] {rel}")
    if not ok:
        print("\nRun: PYTHONPATH=. python scripts/data_collection/download_data.py")
        return 1
    print("\nProject structure verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
