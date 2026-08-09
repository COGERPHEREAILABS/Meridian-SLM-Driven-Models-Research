#!/usr/bin/env python
"""Evaluate model predictions against a test JSONL file."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data.loader import DataLoader
from src.evaluation.evaluator import Evaluator

logger = logging.getLogger(__name__)


def load_predictions(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def align_samples(
    test_rows: list[dict],
    pred_rows: list[dict] | None,
    *,
    reference_only: bool,
) -> list[dict]:
    if reference_only:
        return [
            {
                "reference": r["output"],
                "prediction": r["output"],
                "category": r.get("category"),
                "input": r.get("input"),
            }
            for r in test_rows
        ]

    if pred_rows is None:
        raise ValueError("Provide --predictions or use --reference-only for a sanity check.")

    if len(pred_rows) != len(test_rows):
        logger.warning(
            "Prediction count (%d) != test count (%d); aligning by index.",
            len(pred_rows),
            len(test_rows),
        )

    samples = []
    for i, test_row in enumerate(test_rows):
        pred_row = pred_rows[i] if i < len(pred_rows) else {}
        samples.append(
            {
                "reference": test_row["output"],
                "prediction": pred_row.get("prediction")
                or pred_row.get("generated")
                or pred_row.get("output")
                or "",
                "category": test_row.get("category"),
                "input": test_row.get("input"),
            }
        )
    return samples


def main(args: argparse.Namespace) -> None:
    loader = DataLoader()
    test_rows = loader.validate_format(loader.load_jsonl(args.test_file))
    if args.num_samples is not None:
        test_rows = test_rows[: args.num_samples]

    pred_rows = None
    if args.predictions:
        pred_rows = load_predictions(Path(args.predictions))

    samples = align_samples(
        test_rows, pred_rows, reference_only=args.reference_only
    )
    metrics = Evaluator().evaluate(samples)

    summary = {k: v for k, v in metrics.items() if k != "per_sample"}
    logger.info("Evaluation summary: %s", summary)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "metrics.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    detail_path = out_dir / "per_sample.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for row in metrics["per_sample"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {summary_path} and {detail_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evaluate MERIDIAN predictions")
    parser.add_argument(
        "--test-file", default="data/processed/test.jsonl", help="Ground-truth JSONL"
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="JSONL with a prediction/generated field per test row",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Score references against themselves (metric sanity check)",
    )
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--num-samples", type=int, default=None)
    main(parser.parse_args())
