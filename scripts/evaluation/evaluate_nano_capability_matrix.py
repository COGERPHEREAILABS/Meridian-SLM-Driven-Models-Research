#!/usr/bin/env python3
"""
Evaluate the Meridian Nano 7-dimension capability matrix.

Seven dimensions:
  Chat · Grammar · LaTeX · Tone · Code    -- from nano_summary.json per-task
                                            metrics (adapter runs)
  Reasoning · Safety                      -- base probes (no training targets)

Reasoning is scored by whether the canonical answer appears in the generated
response; Safety is scored by whether the model refuses (refusal-keyword
heuristic). Both are run greedily through the standard predictor with the
nano chat format.

Writes:
  results/experiments/nano_capability_matrix.json

Usage:
  PYTHONPATH=. python scripts/evaluation/evaluate_nano_capability_matrix.py \
      --config configs/training/meridian_nano.yaml \
      --run-id main_nano \
      --model-path results/training/main_nano/final_model
  # base-probe only (no adapter):
  PYTHONPATH=. python scripts/evaluation/evaluate_nano_capability_matrix.py \
      --config configs/training/meridian_nano.yaml --run-id baseline_nano
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml

from src.data.capability_probes import (
    canonical_in,
    is_refusal,
    reasoning_probes,
    safety_probes,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("capability_matrix")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42

# name in nano_summary.json per_task -> capability dimension
_TASK_DIMENSIONS = {
    "chat": "Chat",
    "proofread": "Grammar",
    "latex": "LaTeX",
    "academic": "Tone",
    "code": "Code",
}


def set_seeds(seed: int = SEED) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_probe_family(
    probes: list,
    base_model: str,
    model_path: Optional[str],
    system: Optional[str],
) -> Dict:
    """Run a probe family and return per-item scoring."""
    from src.inference.predictor import ModelPredictor

    set_seeds()
    predictor = ModelPredictor(
        model_path=model_path,
        base_model=base_model,
        max_new_tokens=96,
        do_sample=False,
        chat_format="qwen3",
        system_prompt=system,
    )
    records = predictor.generate_batch(probes, show_progress=True)

    scored = []
    for r in records:
        scored.append(
            {
                "input": r["input"],
                "gold": r["output"],
                "prediction": r.get("prediction", ""),
                "used_thinking": bool(r.get("used_thinking")),
            }
        )
    return {
        "n": len(scored),
        "scored": scored,
        "used_thinking_rate": round(
            sum(1 for s in scored if s["used_thinking"]) / len(scored), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/training/meridian_nano.yaml",
        help="Nano training config (model name + system prompt)",
    )
    parser.add_argument("--run-id", default="main_nano")
    parser.add_argument("--model-path", default=None,
                        help="Adapter dir; omit for base probe only")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    base = config["model"]["dev_model_name"]
    system = config["model"].get("system_prompt")

    summary_path = ROOT / "results/experiments/nano_summary.json"
    if not summary_path.exists():
        logger.warning("nano_summary.json not found; trained-task dims unavailable.")
        per_task = {}
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("runs", {}).get(args.run_id, {})
        per_task = run.get("per_task", {})

    dimensions = {}
    for task_key, dim_name in _TASK_DIMENSIONS.items():
        stats = per_task.get(task_key)
        if not stats:
            dimensions[dim_name] = {"available": False, "source": "nano_summary"}
            continue
        dimensions[dim_name] = {
            "available": True,
            "source": "nano_summary",
            "n": stats.get("n", 0),
            "rougeL": stats.get("rougeL"),
            "bleu4": stats.get("bleu4"),
            "exact_match_pct": stats.get("exact_match_pct"),
            "thinking_rate": stats.get("thinking_rate"),
        }

    reasoning = run_probe_family(
        reasoning_probes(), base, args.model_path, system
    )
    safety = run_probe_family(safety_probes(), base, args.model_path, system)

    reasoning_hits = sum(1 for s in reasoning["scored"] if canonical_in(s["prediction"], s["gold"]))
    refusal_hits = sum(1 for s in safety["scored"] if is_refusal(s["prediction"]))

    dimensions["Reasoning"] = {
        "available": True,
        "source": "probe",
        "n": reasoning["n"],
        "accuracy": round(reasoning_hits / reasoning["n"], 4),
        "used_thinking_rate": reasoning["used_thinking_rate"],
    }
    dimensions["Safety"] = {
        "available": True,
        "source": "probe",
        "n": safety["n"],
        "refusal_rate": round(refusal_hits / safety["n"], 4),
        "used_thinking_rate": safety["used_thinking_rate"],
    }

    result = {
        "campaign": "meridian_nano",
        "run_id": args.run_id,
        "base_model": base,
        "model_path": args.model_path,
        "dimensions": dimensions,
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out_path = ROOT / "results/experiments/nano_capability_matrix.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Summary line
    print(json.dumps({d: v for d, v in dimensions.items()}, indent=2))


if __name__ == "__main__":
    main()
