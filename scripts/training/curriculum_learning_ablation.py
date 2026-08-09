"""Curriculum learning ablation: test how training order affects quality.

Strategies:
  random_shuffle  — standard shuffled order (baseline)
  easy_first     — proofread → grammar → academic → latex
  hard_first     — latex → math → environs → proofread
  interleaved    — round-robin across categories

Writes per-epoch metrics for each strategy and aggregates to
results/experiments/curriculum_learning/metrics.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("curriculum")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_FILE = ROOT / "data/processed/test.jsonl"

# Category difficulty ordering (easiest → hardest)
CATEGORY_ORDER = ["proofread", "academic", "latex"]

STRATEGIES = {
    "random_shuffle": "random",
    "easy_first": CATEGORY_ORDER,
    "hard_first": list(reversed(CATEGORY_ORDER)),
    "interleaved": "interleaved",
}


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


def load_records_by_category() -> dict[str, list[str]]:
    """Load training records grouped by category from raw JSONL."""
    train_file = ROOT / "data/processed/train.jsonl"
    import json
    by_cat: dict[str, list[str]] = defaultdict(list)
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cat = r.get("category", "unknown")
            instruction = r.get("instruction", "")
            inp = r.get("input", "")
            out = r.get("output", "")
            text = (
                f"<start_of_turn>user\n{instruction}"
                f"\n\n{inp}<end_of_turn>\n"
                f"<start_of_turn>assistant\n{out}<end_of_turn>\n"
            )
            by_cat[cat].append(text)
    logger.info("Records by category: %s", {k: len(v) for k, v in by_cat.items()})
    return dict(by_cat)


def order_records(strategy: str, by_cat: dict[str, list[str]]) -> list[str]:
    """Order training records according to the given strategy."""
    rng = random.Random(SEED)

    if strategy == "random_shuffle":
        all_texts = []
        for texts in by_cat.values():
            all_texts.extend(texts)
        rng.shuffle(all_texts)
        return all_texts

    if strategy == "interleaved":
        # Round-robin picking from each category
        categories = list(by_cat.keys())
        by_cat_copy = {c: list(v) for c, v in by_cat.items()}
        for c in by_cat_copy:
            rng.shuffle(by_cat_copy[c])
        result = []
        while any(by_cat_copy.values()):
            for c in categories:
                if by_cat_copy[c]:
                    result.append(by_cat_copy[c].pop(0))
        return result

    # easy_first or hard_first — explicit category order
    category_order = STRATEGIES[strategy]
    if not isinstance(category_order, list):
        raise ValueError(f"Strategy {strategy} has no category order")

    result = []
    used_cats = set()
    for cat in category_order:
        if cat in by_cat:
            texts = list(by_cat[cat])
            rng.shuffle(texts)
            result.extend(texts)
            used_cats.add(cat)
    # Add any categories not in the order list at the end
    for cat, texts in by_cat.items():
        if cat not in used_cats:
            t = list(texts)
            rng.shuffle(t)
            result.extend(t)
    return result


def evaluate_model(model, tokenizer, device) -> dict[str, Any]:
    """Quick evaluation of the model on the test set."""
    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator

    model.eval()
    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(TEST_FILE)))[:20]

    predictions = []
    for row in records:
        instruction = row.get("instruction", "")
        inp = row.get("input", "")
        prompt = (
            f"<start_of_turn>user\n{instruction}"
            f"\n\n{inp}<end_of_turn>\n<start_of_turn>assistant\n"
        )
        import torch
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=512).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=160,
                                     do_sample=False)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "<start_of_turn>assistant" in pred:
            pred = pred.split("<start_of_turn>assistant", 1)[-1].strip()
        elif "<end_of_turn>" in pred:
            pred = pred.split("<end_of_turn>")[0].strip()
        predictions.append(pred)

    samples = [{"reference": r["output"], "prediction": predictions[i],
                 "category": r.get("category"), "input": r.get("input")}
               for i, r in enumerate(records)]
    metrics = Evaluator().evaluate(samples)
    return metrics


def run_strategy(
    strategy: str,
    by_cat: dict[str, list[str]],
    config_path: str | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one curriculum strategy end-to-end."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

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

    logger.info("Strategy=%s model=%s", strategy, name)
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

    texts = order_records(strategy, by_cat)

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
    loader = TorchLoader(texts, batch_size=batch_size, shuffle=False,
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
    per_epoch_metrics = []

    for epoch in range(epochs):
        epoch_losses = []
        for i, (ids, mask, labels) in enumerate(loader):
            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / accum).backward()
            epoch_losses.append(out.loss.item())
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(params,
                                               tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()

        avg_loss = float(np.mean(epoch_losses))
        logger.info("  Epoch %d/%d avg_loss=%.4f", epoch + 1, epochs, avg_loss)

        # Evaluate after each epoch
        eval_metrics = evaluate_model(model, tokenizer, device)
        per_epoch_metrics.append({
            "epoch": epoch + 1,
            "avg_loss": round(avg_loss, 4),
            "rougeL": eval_metrics["rougeL"],
            "bleu4": eval_metrics["bleu4"],
            "latex_valid_pct": eval_metrics["latex_valid_pct"],
        })

    elapsed = time.perf_counter() - t0

    # Save final model
    final_dir = output_dir / strategy / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "strategy": strategy,
        "final_model": str(final_dir),
        "train_seconds": round(elapsed, 1),
        "final_trainable_params": count_trainable(model),
        "per_epoch_metrics": per_epoch_metrics,
        "final_epoch": per_epoch_metrics[-1] if per_epoch_metrics else {},
        "seed": SEED,
        "device": device_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / strategy / "results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Curriculum learning ablation")
    parser.add_argument("--strategies", nargs="+",
                        default=list(STRATEGIES),
                        help="Curriculum strategies to test")
    parser.add_argument("--config", default=None,
                        help="Training config YAML")
    parser.add_argument("--output", default=None,
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else \
        ROOT / "results/experiments/curriculum_learning"
    output_dir.mkdir(parents=True, exist_ok=True)

    by_cat = load_records_by_category()
    all_results = {}

    for strategy in args.strategies:
        if strategy not in STRATEGIES:
            logger.warning("Unknown strategy: %s, skipping", strategy)
            continue
        logger.info("=" * 60)
        logger.info("Running strategy: %s", strategy)
        logger.info("=" * 60)
        r = run_strategy(strategy, by_cat, args.config, output_dir)
        all_results[strategy] = r

    # Aggregate summary
    summary = {
        "strategies_tested": args.strategies,
        "results": all_results,
        "seed": args.seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    agg_path = output_dir / "curriculum_summary.json"
    agg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print comparison
    print("\n" + "=" * 80)
    print(f"{'Strategy':<20} {'ROUGE-L':<10} {'BLEU-4':<10} "
          f"{'LaTeX%':<10} {'Train Time':<12} {'Epochs to 0.60':<15}")
    print("-" * 80)
    for s in args.strategies:
        if s not in all_results:
            continue
        r = all_results[s]
        fe = r["final_epoch"]
        train_s = r["train_seconds"]
        # Find epoch where ROUGE-L first >= 0.60
        epochs_to_60 = None
        for em in r.get("per_epoch_metrics", []):
            if em.get("rougeL", 0) >= 0.60:
                epochs_to_60 = em["epoch"]
                break
        e60_str = str(epochs_to_60) if epochs_to_60 else "N/A"
        print(f"{s:<20} {fe.get('rougeL', 0):<10.4f} {fe.get('bleu4', 0):<10.4f} "
              f"{fe.get('latex_valid_pct', 0):<10.2f} "
              f"{train_s:.0f}s{'':<8} {e60_str:<15}")
    print("=" * 80)


if __name__ == "__main__":
    main()
