#!/usr/bin/env python3
"""Generate model predictions on a JSONL split (test, val, or holdout)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data.loader import DataLoader
from src.inference.predictor import ModelPredictor, resolve_default_model_path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate MERIDIAN predictions")
    parser.add_argument("--test-file", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="results/evaluation/predictions.jsonl")
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--base-model",
        default=None,
        help="Base model only (no adapter); e.g. sshleifer/tiny-gpt2 for local dev",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-sample", action="store_true", help="Greedy decoding")
    args = parser.parse_args()

    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(args.test_file))
    if args.num_samples:
        records = records[: args.num_samples]

    model_path = args.model_path
    if model_path is None:
        default = resolve_default_model_path()
        if default:
            model_path = str(default)
            logger.info("Using default model path: %s", model_path)

    predictor = ModelPredictor(
        model_path=model_path,
        base_model=args.base_model,
        max_new_tokens=args.max_new_tokens,
        do_sample=not args.no_sample,
    )
    out_rows = predictor.generate_batch(records)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(
                json.dumps(
                    {
                        "input": row.get("input"),
                        "output": row.get("output"),
                        "prediction": row.get("prediction"),
                        "category": row.get("category"),
                        "instruction": row.get("instruction"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info("Wrote %d predictions to %s", len(out_rows), out_path)


if __name__ == "__main__":
    main()
