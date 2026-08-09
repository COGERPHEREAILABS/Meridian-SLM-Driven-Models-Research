"""Training harness that logs metrics after every epoch.

Used by curriculum learning, data efficiency, and hyperparameter ablations
that need per-epoch resolution rather than only final-loss logging.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("epoch_trainer")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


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
        logger.info("Using GPU: %s (%.1f GB VRAM)", name, mem_gb)
        return "cuda", f"{name} ({mem_gb} GB)"
    logger.warning("CUDA not available — falling back to CPU")
    return "cpu", "cpu"


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_with_epoch_metrics(
    run_id: str,
    overrides: dict,
    train_file: str | None = None,
    config_path: str | None = None,
    measure_per_epoch: bool = True,
) -> dict:
    """Train a LoRA variant and return per-epoch metrics."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from src.data.dataset import load_sft_dataset

    set_seeds()
    device, device_label = resolve_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if config_path is None:
        config_path = ROOT / "configs/training/reference_gpu.yaml"
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        config.setdefault(section, {})[key] = value
    tcfg, lcfg, mcfg = config["training"], config["lora"], config["model"]
    out_dir = ROOT / f"results/training/{run_id}"
    if train_file is None:
        train_file = config["data"]["train_file"]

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
    epoch_metrics: list[dict[str, Any]] = []
    final_loss = 0.0

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        epoch_losses = []
        for i, (ids, mask, labels) in enumerate(loader):
            ids = ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / accum).backward()
            epoch_losses.append(out.loss.item())
            final_loss = out.loss.item()
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()

        epoch_time = time.perf_counter() - epoch_start
        avg_loss = float(np.mean(epoch_losses))
        em = {
            "epoch": epoch + 1,
            "avg_loss": round(avg_loss, 4),
            "final_loss": round(final_loss, 4),
            "epoch_seconds": round(epoch_time, 1),
            "lr": round(sched.get_last_lr()[0], 8) if sched.get_last_lr() else 0,
        }
        epoch_metrics.append(em)
        logger.info("%s epoch %d/%d avg_loss=%.4f time=%.1fs",
                    run_id, epoch + 1, epochs, avg_loss, epoch_time)

    elapsed = time.perf_counter() - t0

    final_dir = out_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "run_id": run_id,
        "final_model": str(final_dir),
        "train_seconds": round(elapsed, 1),
        "final_train_loss": round(final_loss, 4),
        "n_epochs": epochs,
        "epoch_metrics": epoch_metrics,
        "trainable_params": count_trainable(model),
        "seed": SEED,
        "overrides": overrides,
        "train_file": str(train_file),
        "n_train_rows": len(texts),
        "device": device_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "train_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Trained %s in %.1fs (%d params, final loss %.4f)",
                run_id, elapsed, summary["trainable_params"], final_loss)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train with per-epoch metrics")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    overrides = {}
    for o in args.override:
        k, v = o.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        overrides[k] = v

    train_with_epoch_metrics(
        run_id=args.run_id,
        overrides=overrides,
        train_file=args.train_file,
        config_path=args.config,
    )
