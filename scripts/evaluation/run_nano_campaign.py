#!/usr/bin/env python3
"""
Run the MERIDIAN-AC-NANO campaign (Qwen3-0.6B-Instruct LoRA).

Executes the registered nano protocol on the meridian_nano corpus:

  baseline_nano   zero-shot Qwen/Qwen3-0.6B-Instruct       -> test.jsonl
  main_nano       LoRA r=32/alpha=64, 3 epochs, nano train -> test.jsonl

Thinking mode is enabled at inference; thinking blocks are stripped before
scoring. `thinking_rate` reports the fraction of generations that used the
thinking path. Per-task metrics are recorded for every category.

Writes:
  results/experiments/nano_summary.json  (master campaign summary)

Usage:
  PYTHONPATH=. python scripts/evaluation/run_nano_campaign.py \
      --config configs/training/meridian_nano.yaml
  PYTHONPATH=. python scripts/evaluation/run_nano_campaign.py --only main_nano
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml

from src.data.dataset import load_sft_dataset
from src.data.instructions import instruction_for_category
from src.data.prompt_format import build_user_prompt, select_chat_format

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("nano_campaign")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
CONFIG_PATH: Optional[Path] = None


def set_seeds(seed: int = SEED) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(CONFIG_PATH)
    return cfg


def resolve_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        logger.info("Using GPU: %s (%.1f GB VRAM)", name, mem_gb)
        return "cuda", f"{name} ({mem_gb} GB)"
    logger.warning("CUDA not available — nano campaign requires a GPU.")
    return "cpu", "cpu"


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_variant(run_id: str, overrides: dict, train_file: Optional[str] = None) -> dict:
    """Train one nano LoRA variant with raw HF/peft (system python)."""
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    set_seeds()
    device, device_label = resolve_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    config = copy.deepcopy(load_config())
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        config.setdefault(section, {})[key] = value
    tcfg, lcfg, mcfg = config["training"], config["lora"], config["model"]
    out_dir = ROOT / f"results/training/{run_id}"
    if train_file is None:
        train_file = config["data"]["train_file"]

    name = mcfg["dev_model_name"]
    max_len = mcfg.get("max_seq_length", 2048)
    chat_format = mcfg.get("chat_format", "qwen3")
    system = mcfg.get("system_prompt")

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lcfg.get("r", 32),
            lora_alpha=lcfg.get("lora_alpha", 64),
            target_modules=lcfg.get("target_modules", ["q_proj", "v_proj"]),
            lora_dropout=lcfg.get("lora_dropout", 0.05),
            bias=lcfg.get("bias", "none"),
            task_type="CAUSAL_LM",
        ),
    )
    model.to(device)
    model.train()

    ds = load_sft_dataset(str(ROOT / train_file), chat_format=chat_format, system=system)
    texts = [r["text"] for r in ds]

    def collate(batch_texts):
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        return enc["input_ids"], enc["attention_mask"], labels

    g = torch.Generator().manual_seed(SEED)
    batch_size = tcfg.get("per_device_train_batch_size", 1)
    accum = tcfg.get("gradient_accumulation_steps", 8)
    epochs = tcfg.get("num_train_epochs", 3)
    loader = TorchLoader(
        texts,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=tcfg.get("learning_rate", 2e-4),
        weight_decay=tcfg.get("weight_decay", 0.01),
    )
    steps_per_epoch = (len(loader) + accum - 1) // accum
    total_steps = steps_per_epoch * epochs
    sched = get_scheduler(
        "linear",
        opt,
        num_warmup_steps=tcfg.get("warmup_steps", 50),
        num_training_steps=total_steps,
    )

    t0 = time.perf_counter()
    final_loss, opt_step = 0.0, 0
    for epoch in range(epochs):
        for i, (ids, mask, labels) in enumerate(loader):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / accum).backward()
            final_loss = out.loss.item()
            if (i + 1) % accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_step += 1
                if opt_step % 10 == 0:
                    logger.info(
                        "%s epoch %d step %d/%d loss %.4f",
                        run_id, epoch + 1, opt_step, total_steps, final_loss,
                    )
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
        "optimizer_steps": opt_step,
        "trainable_params": count_trainable(model),
        "seed": SEED,
        "overrides": overrides,
        "train_file": str(train_file),
        "n_train_rows": len(texts),
        "device": device_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "train_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Trained %s in %.1fs (%d trainable params, final loss %.4f)",
        run_id, elapsed, summary["trainable_params"], final_loss,
    )
    return summary


def _align_for_eval(records: List[dict]) -> List[dict]:
    from src.data.prompt_format import split_sft

    aligned = []
    for r in records:
        if "messages" in r:
            _, target = split_sft(r, chat_format="qwen3")
            reference = target
        else:
            reference = r.get("output", "")
        aligned.append(
            {
                "reference": reference,
                "prediction": r.get("prediction", ""),
                "category": r.get("category"),
                "task": r.get("task"),
                "input": r.get("input"),
            }
        )
    return aligned


def per_task_metrics(per_sample: List[dict]) -> dict:
    by_task: Dict[str, List[dict]] = defaultdict(list)
    for s in per_sample:
        by_task[s.get("task") or s.get("category") or "other"].append(s)
    out = {}
    for task, rows in sorted(by_task.items()):
        n = len(rows)
        out[task] = {
            "n": n,
            "rougeL": round(sum(r["rougeL"] for r in rows) / n, 4),
            "bleu4": round(sum(r["bleu4"] for r in rows) / n, 4),
            "exact_match_pct": round(
                100.0 * sum(1 for r in rows if r["exact_match"]) / n, 2
            ),
            "thinking_rate": round(
                sum(1 for r in rows if r.get("used_thinking")) / n, 4
            ),
        }
    return out


def evaluate_run(
    run_id: str,
    base_model: str,
    model_path: Optional[str],
    test_file: Path,
    system: Optional[str] = None,
) -> dict:
    """Generate predictions and score one nano run."""
    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator
    from src.inference.predictor import ModelPredictor

    set_seeds()
    device, device_label = resolve_device()
    out_dir = ROOT / f"results/experiments/{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(test_file)))

    predictor = ModelPredictor(
        model_path=model_path,
        base_model=base_model,
        max_new_tokens=256,
        do_sample=False,
        chat_format="qwen3",
        system_prompt=system,
    )
    t0 = time.perf_counter()
    records = predictor.generate_batch(records, show_progress=True)
    gen_seconds = time.perf_counter() - t0

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    samples = _align_for_eval(records)
    metrics = Evaluator({"chat_format": "qwen3"}).evaluate(samples)
    speed = predictor.benchmark_speed(records, max_samples=3)

    thinking_rate = round(
        sum(1 for r in records if r.get("used_thinking")) / len(records), 4
    )

    summary = {k: v for k, v in metrics.items() if k != "per_sample"}
    summary.update(
        {
            "run_id": run_id,
            "base_model": base_model,
            "model_path": model_path,
            "inference_speed_tps": speed,
            "generation_seconds": round(gen_seconds, 1),
            "thinking_rate": thinking_rate,
            "per_task": per_task_metrics(metrics["per_sample"]),
            "seed": SEED,
            "device": device_label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_samples_evaluated": len(samples),
            "test_file": str(test_file),
        }
    )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "per_sample.jsonl", "w", encoding="utf-8") as f:
        for row in metrics["per_sample"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "experiment_spec.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "model_path": model_path,
                "test_file": str(test_file),
                "seed": SEED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "=== %s === rougeL=%.4f bleu4=%.4f thinking=%.2f",
        run_id, summary["rougeL"], summary["bleu4"], thinking_rate,
    )
    return summary


def main() -> None:
    global CONFIG_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="Run a single campaign stage")
    parser.add_argument(
        "--config",
        default="configs/training/meridian_nano.yaml",
        help="Training config YAML",
    )
    args = parser.parse_args()

    CONFIG_PATH = ROOT / args.config
    logger.info("Nano campaign config: %s", CONFIG_PATH)
    config = load_config()
    base = config["model"]["dev_model_name"]
    system = config["model"].get("system_prompt")
    test_file = ROOT / config["data"]["test_file"]
    results: Dict[str, dict] = {}

    def want(stage: str) -> bool:
        return args.only is None or args.only == stage

    if want("baseline_nano"):
        results["baseline_nano"] = evaluate_run(
            "baseline_nano", base, None, test_file, system=system
        )

    if want("main_nano"):
        train_variant("main_nano", {})
        results["main_nano"] = evaluate_run(
            "main_nano", base, "results/training/main_nano/final_model",
            test_file, system=system,
        )

    if want("epoch_1_nano"):
        train_variant("epoch_1_nano", {"training.num_train_epochs": 1})
        results["epoch_1_nano"] = evaluate_run(
            "epoch_1_nano", base, "results/training/epoch_1_nano/final_model",
            test_file, system=system,
        )

    if want("lora_r16_nano"):
        train_variant(
            "lora_r16_nano",
            {"lora.r": 16, "lora.lora_alpha": 32},
        )
        results["lora_r16_nano"] = evaluate_run(
            "lora_r16_nano", base, "results/training/lora_r16_nano/final_model",
            test_file, system=system,
        )

    summary_path = ROOT / "results/experiments/nano_summary.json"
    existing = {}
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", {})
    existing.update(results)

    verdicts = {}
    if "baseline_nano" in existing and "main_nano" in existing:
        verdicts["H1_nano"] = {
            "criterion": "ROUGE-L(main_nano) > ROUGE-L(baseline_nano)",
            "main_rougeL": existing["main_nano"]["rougeL"],
            "baseline_rougeL": existing["baseline_nano"]["rougeL"],
            "pass": existing["main_nano"]["rougeL"] > existing["baseline_nano"]["rougeL"],
        }
    if "main_nano" in existing:
        chat_m = existing["main_nano"].get("per_task", {}).get("chat")
        if chat_m:
            verdicts["chat_capability"] = {
                "criterion": "chat task exact-match + ROUGE-L reported",
                "chat_rougeL": chat_m["rougeL"],
                "chat_exact_pct": chat_m["exact_match_pct"],
                "chat_n": chat_m["n"],
            }
        restraint_m = existing["main_nano"].get("per_task", {}).get("restraint")
        if restraint_m:
            verdicts["restraint_capability"] = {
                "criterion": "no-over-edit exact match",
                "restraint_exact_pct": restraint_m["exact_match_pct"],
                "restraint_n": restraint_m["n"],
            }

    summary_path.write_text(
        json.dumps(
            {
                "campaign": "meridian_nano",
                "config": str(CONFIG_PATH),
                "base_model": base,
                "seed": SEED,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "runs": existing,
                "hypothesis_verdicts": verdicts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"runs": list(existing), "verdicts": verdicts}, indent=2))


if __name__ == "__main__":
    main()
