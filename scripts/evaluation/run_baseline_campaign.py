"""Train and evaluate other models on the same MERIDIAN protocol.

Compares SmolLM2-135M against:
  - Qwen2.5-0.5B (planned 2B-scale comparison)

All use the identical LoRA config (r=16, alpha=32, 3 epochs) and
the same training corpus, seed 42, greedy decoding.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("baseline_campaign")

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


def train_and_evaluate(
    model_name: str,
    run_id: str,
    config_path: str | None = None,
) -> dict:
    """Train a LoRA adapter on the MERIDIAN corpus and evaluate on test set."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from src.data.dataset import load_sft_dataset
    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator
    from src.inference.predictor import ModelPredictor

    set_seeds()
    device, device_label = resolve_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if config_path is None:
        config_path = ROOT / "configs/training/reference_gpu.yaml"
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tcfg = config["training"]
    lcfg = config["lora"]
    train_file = config["data"]["train_file"]
    max_len = config["model"].get("max_seq_length", 768)
    out_dir = ROOT / f"results/training/{run_id}"

    logger.info("Loading base model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    target_modules = lcfg.get("dev_target_modules", ["q_proj", "v_proj"])
    try:
        model = get_peft_model(model, LoraConfig(
            r=lcfg.get("r", 16),
            lora_alpha=lcfg.get("lora_alpha", 32),
            target_modules=target_modules,
            lora_dropout=lcfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
        ))
    except Exception as e:
        logger.warning("target_modules %s failed: %s — trying default", target_modules, e)
        model = get_peft_model(model, LoraConfig(
            r=lcfg.get("r", 16),
            lora_alpha=lcfg.get("lora_alpha", 32),
            lora_dropout=lcfg.get("lora_dropout", 0.05),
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
    batch_size = tcfg.get("per_device_train_batch_size", 4)
    accum = tcfg.get("gradient_accumulation_steps", 2)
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
                torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()
    elapsed = time.perf_counter() - t0

    final_dir = out_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    trainable = count_trainable(model)

    train_summary = {
        "run_id": run_id,
        "base_model": model_name,
        "final_model": str(final_dir),
        "train_seconds": round(elapsed, 1),
        "final_train_loss": round(final_loss, 4),
        "trainable_params": trainable,
        "seed": SEED,
        "device": device_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "train_result.json").write_text(
        json.dumps(train_summary, indent=2), encoding="utf-8")
    logger.info("Trained %s in %.1fs (%d params)", run_id, elapsed, trainable)

    # Evaluate
    exp_dir = ROOT / f"results/experiments/{run_id}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(TEST_FILE)))

    predictor = ModelPredictor(
        model_path=str(final_dir),
        base_model=model_name,
        max_new_tokens=160,
        do_sample=False,
    )
    records = predictor.generate_batch(records, show_progress=True)

    with open(exp_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    samples = [{"reference": r["output"], "prediction": r.get("prediction", ""),
                 "category": r.get("category"), "input": r.get("input")}
               for r in records]
    metrics = Evaluator().evaluate(samples)
    speed = predictor.benchmark_speed(records, max_samples=3)

    summary = {k: v for k, v in metrics.items() if k != "per_sample"}
    summary.update({
        "run_id": run_id,
        "base_model": model_name,
        "model_path": str(final_dir),
        "inference_speed_tps": speed,
        "generation_seconds": round(elapsed, 1),
        "seed": SEED,
        "device": device_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_samples_evaluated": len(samples),
        "test_file": str(TEST_FILE),
        "vram_gb": None,
    })
    # Try to get VRAM
    import torch
    if torch.cuda.is_available():
        summary["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    (exp_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    with open(exp_dir / "per_sample.jsonl", "w", encoding="utf-8") as f:
        for row in metrics["per_sample"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("=== %s === rougeL=%.4f latex=%.2f%% speed=%.1f t/s",
                run_id, summary["rougeL"], summary["latex_valid_pct"], speed)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline model comparison")
    parser.add_argument("--config", default=None,
                        help="Training config YAML")
    parser.add_argument("--models", nargs="+", default=[
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ], help="Model names to train and evaluate")
    args = parser.parse_args()

    results = {}
    for model_name in args.models:
        safe_name = model_name.split("/")[-1].lower().replace("-", "_")
        run_id = f"{safe_name}_ref"
        logger.info("=" * 60)
        logger.info("Training %s -> %s", model_name, run_id)
        logger.info("=" * 60)
        results[run_id] = train_and_evaluate(model_name, run_id, args.config)

    # Write a summary table
    summary_path = ROOT / "results/experiments/baseline_models_summary.json"
    summary_path.write_text(
        json.dumps({"runs": results, "seed": SEED,
                     "timestamp": datetime.now(timezone.utc).isoformat()},
                    indent=2),
        encoding="utf-8")
    logger.info("Summary written to %s", summary_path)

    # Print comparison table
    print("\n" + "=" * 70)
    print(f"{'Model':<30} {'ROUGE-L':<10} {'LaTeX%':<10} {'Speed':<10} {'VRAM':<10}")
    print("-" * 70)
    for rid, r in results.items():
        name = rid.replace("_ref", "")
        print(f"{name:<30} {r.get('rougeL', 0):<10.4f} "
              f"{r.get('latex_valid_pct', 0):<10.2f} "
              f"{r.get('inference_speed_tps', 0):<10.1f} "
              f"{r.get('vram_gb', 'N/A')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
