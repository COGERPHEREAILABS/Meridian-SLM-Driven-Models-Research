#!/usr/bin/env python3
"""
Run an evaluation experiment and write metrics.json.

Experiments:
  baseline — base model without adapter
  cpu_dev  — adapter from CPU development training
  main     — production Gemma LoRA adapter
  holdout  — LaTeX holdout set (evaluation only)
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.data.loader import DataLoader
from src.evaluation.evaluator import Evaluator
from src.inference.predictor import ModelPredictor, resolve_default_model_path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS = {
    "baseline": {
        "base_model": "sshleifer/tiny-gpt2",
        "model_path": None,
        "test_file": "data/processed/test.jsonl",
    },
    "cpu_dev": {
        "base_model": "sshleifer/tiny-gpt2",
        "model_path": "results/training/cpu_dev/final_model",
        "test_file": "data/processed/test.jsonl",
    },
    "main": {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_path": "results/training/final_model",
        "test_file": "data/processed/test.jsonl",
    },
    "holdout": {
        "base_model": "sshleifer/tiny-gpt2",
        "model_path": "results/training/cpu_dev/final_model",
        "test_file": "data/holdout/latex_test_holdout.jsonl",
    },
}


def align_for_eval(records: list[dict]) -> list[dict]:
    return [
        {
            "reference": r["output"],
            "prediction": r.get("prediction", ""),
            "category": r.get("category"),
            "input": r.get("input"),
        }
        for r in records
    ]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run a MERIDIAN evaluation experiment")
    parser.add_argument(
        "run_id",
        choices=list(EXPERIMENTS.keys()),
        help="Experiment identifier",
    )
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    spec = EXPERIMENTS[args.run_id]
    out_dir = Path(args.output_dir or f"results/experiments/{args.run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_file = ROOT / spec["test_file"]
    if not test_file.exists():
        raise FileNotFoundError(
            f"Missing {test_file}. Run: python scripts/data_collection/download_data.py"
        )

    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(test_file)))
    records = records[: args.num_samples]

    pred_path = out_dir / "predictions.jsonl"
    if not args.skip_generate:
        model_path = spec.get("model_path")
        if model_path:
            mp = ROOT / model_path
            if not mp.exists():
                fallback = resolve_default_model_path()
                if fallback and args.run_id in ("main", "cpu_dev", "holdout"):
                    logger.warning("%s missing; using %s", mp, fallback)
                    model_path = str(fallback)
                elif args.run_id == "main":
                    raise FileNotFoundError(
                        "Production adapter not found. Train with "
                        "scripts/training/train.py on a GPU, or run cpu_dev first."
                    )
        predictor = ModelPredictor(
            model_path=model_path if model_path else None,
            base_model=spec.get("base_model"),
            max_new_tokens=128,
            do_sample=False,
        )
        records = predictor.generate_batch(records, show_progress=True)
        with open(pred_path, "w", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with open(pred_path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

    samples = align_for_eval(records)
    metrics = Evaluator().evaluate(samples)

    speed = 0.0
    if records and not args.skip_generate:
        try:
            predictor = ModelPredictor(
                model_path=spec.get("model_path"),
                base_model=spec.get("base_model"),
                max_new_tokens=64,
                do_sample=False,
            )
            speed = predictor.benchmark_speed(records, max_samples=min(3, len(records)))
        except Exception as exc:
            logger.warning("Speed benchmark skipped: %s", exc)

    exact = 0
    for i, s in enumerate(metrics["per_sample"]):
        if s["prediction"].strip() == samples[i]["reference"].strip():
            exact += 1

    summary = {k: v for k, v in metrics.items() if k != "per_sample"}
    summary.update(
        {
            "run_id": args.run_id,
            "exact_match_pct": round(100.0 * exact / len(samples), 2) if samples else 0.0,
            "inference_speed_tps": speed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_samples_evaluated": len(samples),
            "test_file": str(test_file),
        }
    )

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    detail_path = out_dir / "per_sample.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for row in metrics["per_sample"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(out_dir / "experiment_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    print(json.dumps(summary, indent=2))
    logger.info("Results in %s", out_dir)


if __name__ == "__main__":
    main()
