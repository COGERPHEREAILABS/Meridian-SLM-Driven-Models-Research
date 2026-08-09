"""Analyze data quality-vs-quantity tradeoff on the MERIDIAN corpus.

Tests how model performance scales with training set size under different
sampling strategies: random, category-balanced, quality-selected,
and diversity-maximized.

Writes results to results/experiments/data_quality_frontier/
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("quality_vs_quantity")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_FILE = ROOT / "data/processed/test.jsonl"


def set_seeds(seed: int = SEED) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> tuple[str, str]:
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        return "cuda", f"{name} ({mem_gb} GB)"
    return "cpu", "cpu"


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_records() -> list[dict[str, Any]]:
    """Load full training set with all fields."""
    records = []
    with open(ROOT / "data/processed/train.jsonl", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def compute_quality_score(record: dict) -> float:
    """Heuristic quality score based on BLEU-4 proxy."""
    from src.evaluation.evaluator import quality_score
    return quality_score(record.get("output", ""), record.get("output", ""))


def compute_diversity_score(record: dict, seen_ngrams: set) -> float:
    """Score based on novel n-gram contribution."""
    text = record.get("input", "") + " " + record.get("output", "")
    tokens = text.split()
    ngrams = set()
    for i in range(len(tokens) - 2):
        ngrams.add(tuple(tokens[i:i + 3]))
    if not ngrams:
        return 0.0
    novel = ngrams - seen_ngrams
    return len(novel) / max(len(ngrams), 1)


def sample_strategy(
    records: list[dict[str, Any]],
    n: int,
    strategy: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample N records according to the given strategy."""
    if strategy == "random":
        return rng.sample(records, min(n, len(records)))

    if strategy == "by_category":
        grouped: dict[str, list] = defaultdict(list)
        for r in records:
            grouped[r.get("category", "unknown")].append(r)
        per_cat = max(1, n // len(grouped))
        sampled = []
        for cat, cat_records in grouped.items():
            sampled.extend(rng.sample(cat_records, min(per_cat, len(cat_records))))
        # Fill remaining with random
        remaining = n - len(sampled)
        if remaining > 0:
            already_ids = {id(r) for r in sampled}
            pool = [r for r in records if id(r) not in already_ids]
            sampled.extend(rng.sample(pool, min(remaining, len(pool))))
        return sampled

    if strategy == "by_quality_score":
        scored = [(compute_quality_score(r), r) for r in records]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:n]]

    if strategy == "by_diversity":
        sampled = []
        seen_ngrams: set = set()
        # Start with the record with most diverse n-grams
        remaining = list(records)
        for _ in range(min(n, len(records))):
            best = max(remaining,
                       key=lambda r: compute_diversity_score(r, seen_ngrams))
            sampled.append(best)
            remaining.remove(best)
            text = best.get("input", "") + " " + best.get("output", "")
            tokens = text.split()
            for i in range(len(tokens) - 2):
                seen_ngrams.add(tuple(tokens[i:i + 3]))
        return sampled

    return rng.sample(records, min(n, len(records)))


def train_on_subset(
    records_subset: list[dict[str, Any]],
    run_id: str,
    config_path: str | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Train on a subset of records and evaluate."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator

    set_seeds()
    device, device_label = resolve_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if config_path is None:
        config_path = ROOT / "configs/training/reference_gpu.yaml"
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tcfg, lcfg, mcfg = config["training"], config["lora"], config["model"]
    name = mcfg["dev_model_name"]
    max_len = mcfg.get("max_seq_length", 512)

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = get_peft_model(model, LoraConfig(
        r=lcfg.get("r", 16),
        lora_alpha=lcfg.get("lora_alpha", 32),
        target_modules=lcfg.get("dev_target_modules", ["q_proj", "v_proj"]),
        lora_dropout=lcfg.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.to(device)
    model.train()

    from src.data.dataset import format_sft_record
    texts = [format_sft_record(r) for r in records_subset]

    def collate(batch_texts):
        enc = tokenizer(batch_texts, truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        return enc["input_ids"], enc["attention_mask"], labels

    g = torch.Generator().manual_seed(SEED)
    batch_size = tcfg.get("per_device_train_batch_size", 8)
    accum = tcfg.get("gradient_accumulation_steps", 1)
    epochs = tcfg.get("num_train_epochs", 3)
    loader = TorchLoader(texts, batch_size=batch_size, shuffle=True,
                         generator=g, collate_fn=collate)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg.get("learning_rate", 2e-4),
                            weight_decay=tcfg.get("weight_decay", 0.01))
    steps_per_epoch = (len(loader) + accum - 1) // accum
    total_steps = steps_per_epoch * epochs
    sched = get_scheduler("linear", opt,
                          num_warmup_steps=tcfg.get("warmup_steps", 20),
                          num_training_steps=total_steps)

    t0 = time.perf_counter()
    for epoch in range(epochs):
        for i, (ids, mask, labels) in enumerate(loader):
            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / accum).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(params,
                                               tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()
    elapsed = time.perf_counter() - t0

    # Evaluate
    model.eval()
    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(TEST_FILE)))

    predictions = []
    for row in records:
        inp = row.get("input", "")
        prompt = f"### Instruction: {row.get('instruction', '')}\n\n### Input: {inp}\n\n### Response:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=max_len).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in pred:
            pred = pred.split("### Response:")[-1].strip()
        predictions.append(pred)

    samples = [{"reference": r["output"], "prediction": predictions[i],
                 "category": r.get("category")}
               for i, r in enumerate(records)]
    metrics = Evaluator().evaluate(samples)
    metrics["train_seconds"] = round(elapsed, 1)
    metrics["n_train"] = len(records_subset)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Data quality vs quantity frontier")
    parser.add_argument("--sample-sizes", nargs="+", type=int,
                        default=[100, 200, 300, 400, 544],
                        help="Training set sizes to test")
    parser.add_argument("--strategies", nargs="+",
                        default=["random", "by_category", "by_quality_score",
                                 "by_diversity"],
                        help="Sampling strategies")
    parser.add_argument("--config", default=None,
                        help="Training config YAML")
    parser.add_argument("--output", default=None,
                        help="Output directory")
    parser.add_argument("--runs-per-config", type=int, default=1,
                        help="Number of runs per config (for variance)")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else \
        ROOT / "results/experiments/data_quality_frontier"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records = load_records()
    rng = random.Random(SEED)
    results: dict[str, Any] = {}

    for strategy in args.strategies:
        strategy_results = []
        for n in sorted(args.sample_sizes):
            for run in range(args.runs_per_config):
                subset = sample_strategy(all_records, n, strategy, rng)
                actual_n = len(subset)
                run_id = f"dq_{strategy}_n{actual_n}_r{run}"

                logger.info("Strategy=%s N=%d run=%d/%d", strategy,
                            actual_n, run + 1, args.runs_per_config)
                metrics = train_on_subset(subset, run_id, args.config, output_dir)

                row = {
                    "strategy": strategy,
                    "n": actual_n,
                    "run": run,
                    "rougeL": metrics["rougeL"],
                    "bleu4": metrics["bleu4"],
                    "latex_valid_pct": metrics["latex_valid_pct"],
                    "exact_match_pct": metrics["exact_match_pct"],
                    "train_seconds": metrics["train_seconds"],
                }
                strategy_results.append(row)
                logger.info("  N=%d rougeL=%.4f latex=%.2f%%",
                            actual_n, metrics["rougeL"],
                            metrics["latex_valid_pct"])

        results[strategy] = strategy_results

    # Aggregate
    summary = {
        "sample_sizes": sorted(args.sample_sizes),
        "strategies": args.strategies,
        "results": results,
        "seed": SEED,
        "total_records": len(all_records),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    agg_path = output_dir / "quality_quantity_summary.json"
    agg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print frontier table
    print("\n" + "=" * 100)
    header = f"{'Strategy':<22}" + "".join(f"{'N=' + str(n):<16}"
                                            for n in sorted(args.sample_sizes))
    print(header)
    print("-" * 100)
    for strategy in args.strategies:
        row_data = results.get(strategy, [])
        by_n = {}
        for r in row_data:
            by_n.setdefault(r["n"], []).append(r["rougeL"])
        # Average across runs
        avg_by_n = {n: sum(vals) / len(vals) for n, vals in by_n.items()}
        cells = f"{strategy:<22}"
        for n in sorted(args.sample_sizes):
            val = avg_by_n.get(n, 0)
            cells += f"{val:<16.4f}"
        print(cells)
    print("=" * 100)


if __name__ == "__main__":
    main()
