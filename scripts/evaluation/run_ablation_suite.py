"""Extended hyperparameter ablation suite for MERIDIAN LoRA fine-tuning.

Tests combinations of:
  - LoRA rank: 4, 8, 16, 32
  - LoRA alpha: 8, 16, 32, 64
  - Dropout: 0.0, 0.05, 0.1, 0.2
  - Epochs: 1, 2, 3, 4, 5
  - Batch size: 4, 8, 16
  - Learning rate: 1e-5, 5e-5, 1e-4, 2e-4, 5e-4

Uses factorial sampling (not full factorial, which would be 4^6 = 4096 runs).
Samples a subset with a configurable rate.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("ablation_suite")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_FILE = ROOT / "data/processed/test.jsonl"

ABLATION_GRID = {
    "lora_rank": [4, 8, 16, 32],
    "lora_alpha": [8, 16, 32, 64],
    "dropout": [0.0, 0.05, 0.1, 0.2],
    "epochs": [1, 2, 3, 4, 5],
    "batch_size": [4, 8, 16],
    "learning_rate": [1e-5, 5e-5, 1e-4, 2e-4, 5e-4],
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


def run_ablation(
    params: dict[str, Any],
    run_id: str,
    config_path: str | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one ablation configuration and evaluate."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from src.data.dataset import load_sft_dataset
    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator

    set_seeds()
    device, device_label = resolve_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if config_path is None:
        config_path = ROOT / "configs/training/reference_gpu.yaml"
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    mcfg = config["model"]
    name = mcfg["dev_model_name"]
    max_len = mcfg.get("max_seq_length", 512)
    train_file = config["data"]["train_file"]

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = get_peft_model(model, LoraConfig(
        r=params["lora_rank"],
        lora_alpha=params["lora_alpha"],
        target_modules=["q_proj", "v_proj"],
        lora_dropout=params["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.to(device)
    model.train()

    ds = load_sft_dataset(str(ROOT / train_file))
    texts = [r["text"] for r in ds]

    def collate(batch_texts):
        enc = tokenizer(batch_texts, truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        return enc["input_ids"], enc["attention_mask"], labels

    g = torch.Generator().manual_seed(SEED)
    loader = TorchLoader(texts, batch_size=params["batch_size"], shuffle=True,
                         generator=g, collate_fn=collate)
    accum = config["training"].get("gradient_accumulation_steps", 1)
    epochs = params["epochs"]

    opt_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(opt_params, lr=params["learning_rate"],
                            weight_decay=config["training"].get("weight_decay", 0.01))
    steps_per_epoch = (len(loader) + accum - 1) // accum
    total_steps = steps_per_epoch * epochs
    sched = get_scheduler("linear", opt,
                          num_warmup_steps=config["training"].get("warmup_steps", 20),
                          num_training_steps=total_steps)

    t0 = time.perf_counter()
    final_loss = 0.0
    for epoch in range(epochs):
        for i, (ids, mask, labels) in enumerate(loader):
            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / accum).backward()
            final_loss = out.loss.item()
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    opt_params, config["training"].get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()
    elapsed = time.perf_counter() - t0

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Evaluate
    model.eval()
    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(TEST_FILE)))[:10]

    predictions = []
    for row in records:
        instruction = row.get("instruction", "")
        inp = row.get("input", "")
        prompt = (
            f"<start_of_turn>user\n{instruction}"
            f"\n\n{inp}<end_of_turn>\n<start_of_turn>assistant\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=max_len).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "<start_of_turn>assistant" in pred:
            pred = pred.split("<start_of_turn>assistant", 1)[-1].strip()
        elif "<end_of_turn>" in pred:
            pred = pred.split("<end_of_turn>")[0].strip()
        predictions.append(pred)

    samples = [{"reference": r["output"], "prediction": predictions[i],
                 "category": r.get("category")}
               for i, r in enumerate(records)]
    metrics = Evaluator().evaluate(samples)

    result = {
        "params": params,
        "run_id": run_id,
        "rougeL": metrics["rougeL"],
        "bleu4": metrics["bleu4"],
        "latex_valid_pct": metrics["latex_valid_pct"],
        "exact_match_pct": metrics["exact_match_pct"],
        "train_seconds": round(elapsed, 1),
        "final_loss": round(final_loss, 4),
        "trainable_params": trainable_params,
        "seed": SEED,
        "device": device_label,
    }
    logger.info("Ablation %s: rougeL=%.4f params=%s", run_id, metrics["rougeL"], params)
    return result


def sample_grid(sample_rate: float, full_factorial: bool = False) -> list[dict]:
    """Sample configurations from the ablation grid."""
    all_keys = list(ABLATION_GRID.keys())
    all_combos = list(itertools.product(*(ABLATION_GRID[k] for k in all_keys)))

    if full_factorial:
        combos = all_combos
    else:
        n_samples = max(1, int(len(all_combos) * sample_rate))
        rng = random.Random(SEED)
        combos = rng.sample(all_combos, min(n_samples, len(all_combos)))

    return [dict(zip(all_keys, combo)) for combo in combos]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter ablation suite")
    parser.add_argument("--sample-rate", type=float, default=0.1,
                        help="Fraction of full factorial to sample (default: 0.1)")
    parser.add_argument("--full-factorial", action="store_true",
                        help="Run all combinations (may be very slow)")
    parser.add_argument("--config", default=None,
                        help="Training config YAML")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory")
    parser.add_argument("--lora-ranks", nargs="+", type=int, default=None,
                        help="Override LoRA ranks to test")
    parser.add_argument("--lora-alphas", nargs="+", type=int, default=None,
                        help="Override LoRA alphas to test")
    parser.add_argument("--epochs", nargs="+", type=int, default=None,
                        help="Override epochs to test")
    parser.add_argument("--learning-rates", nargs="+", type=float, default=None,
                        help="Override learning rates to test")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else \
        ROOT / "results/experiments/ablation_suite"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Override grid if specified
    if args.lora_ranks:
        ABLATION_GRID["lora_rank"] = args.lora_ranks
    if args.lora_alphas:
        ABLATION_GRID["lora_alpha"] = args.lora_alphas
    if args.epochs:
        ABLATION_GRID["epochs"] = args.epochs
    if args.learning_rates:
        ABLATION_GRID["learning_rate"] = args.learning_rates

    param_combos = sample_grid(args.sample_rate, args.full_factorial)
    logger.info("Running %d ablation configurations", len(param_combos))

    results: list[dict] = []
    for i, params in enumerate(param_combos):
        run_id = f"ablation_{i:04d}"
        logger.info("[%d/%d] %s", i + 1, len(param_combos), params)
        r = run_ablation(params, run_id, args.config, output_dir)
        results.append(r)

        # Save incremental results
        (output_dir / "ablation_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")
        logger.info("  -> rougeL=%.4f", r["rougeL"])

    # Aggregated results
    summary = {
        "n_configs": len(results),
        "sample_rate": args.sample_rate,
        "full_factorial": args.full_factorial,
        "grid_spec": ABLATION_GRID,
        "results": results,
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "ablation_suite_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # Find best configs
    by_rouge = sorted(results, key=lambda x: x["rougeL"], reverse=True)
    print("\n" + "=" * 80)
    print("TOP 10 CONFIGURATIONS BY ROUGE-L")
    print("=" * 80)
    print(f"{'Rank':<6} {'ROUGE-L':<10} {'Params':<40} {'Time':<8}")
    print("-" * 80)
    for i, r in enumerate(by_rouge[:10]):
        p = r["params"]
        params_str = (f"r={p['lora_rank']} α={p['lora_alpha']} "
                      f"drop={p['dropout']} ep={p['epochs']} "
                      f"bs={p['batch_size']} lr={p['learning_rate']}")
        print(f"{i + 1:<6} {r['rougeL']:<10.4f} {params_str:<40} "
              f"{r['train_seconds']:<8.0f}s")
    print("=" * 80)

    # Default vs best
    default = next((r for r in results if
                    r["params"]["lora_rank"] == 16 and
                    r["params"]["lora_alpha"] == 32 and
                    r["params"]["dropout"] == 0.05 and
                    r["params"]["epochs"] == 3 and
                    r["params"]["batch_size"] == 8 and
                    abs(r["params"]["learning_rate"] - 2e-4) < 1e-6), None)
    if default:
        print(f"\nDefault config: rougeL={default['rougeL']:.4f}")
        print(f"Best config:    rougeL={by_rouge[0]['rougeL']:.4f}")
        print(f"Improvement:    +{by_rouge[0]['rougeL'] - default['rougeL']:.4f}")


if __name__ == "__main__":
    main()
