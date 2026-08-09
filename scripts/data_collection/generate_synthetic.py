#!/usr/bin/env python3
"""Generate synthetic error pairs from clean seed samples."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data.augmentation import generate_synthetic_dataset
from src.data.loader import DataLoader

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic training data")
    parser.add_argument("--input", default="data/raw/good_samples.jsonl")
    parser.add_argument("--output", default="data/raw/synthetic.jsonl")
    parser.add_argument("--multiplier", type=int, default=3)
    parser.add_argument(
        "--error-types",
        nargs="+",
        default=["grammar", "spelling", "latex"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(
            f"Seed file not found: {inp}. Copy good_samples.jsonl.example first."
        )

    loader = DataLoader()
    seeds = loader.load_jsonl(str(inp))
    # Seeds may use output-only format (clean text in output field)
    for s in seeds:
        if "output" not in s and "input" in s:
            s["output"] = s["input"]

    synthetic = generate_synthetic_dataset(
        seeds,
        multiplier=args.multiplier,
        error_types=args.error_types,
        base_seed=args.seed,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in synthetic:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Wrote %d synthetic samples to %s", len(synthetic), out)


if __name__ == "__main__":
    main()
