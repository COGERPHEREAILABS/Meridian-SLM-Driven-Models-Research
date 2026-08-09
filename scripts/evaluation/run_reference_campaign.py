#!/usr/bin/env python3
"""
Run the complete MERIDIAN 0.1 reference campaign.

Uses GPU when available (configs/training/reference_gpu.yaml) or CPU fallback
(reference_cpu.yaml). Executes the full registered protocol:

  baseline_ref   zero-shot reference model, test.jsonl
  main_ref       LoRA r=16, 3 epochs, full train set        -> test.jsonl
  holdout_ref    main_ref adapter                            -> 25-row LaTeX holdout
  no_latex_ref   ablation: train without category==latex     -> test.jsonl (H2)
  lora_r8_ref    ablation: LoRA r=8, alpha 16                 -> test.jsonl
  epoch_1_ref    ablation: single epoch                        -> test.jsonl
  h3_sources     manual-only vs synthetic-only at equal N

Production Gemma fine-tune (separate from this campaign):
  PYTHONPATH=. python scripts/training/train.py --config configs/training/gpu_local.yaml

Usage:
  PYTHONPATH=. python scripts/evaluation/run_reference_campaign.py
  PYTHONPATH=. python scripts/evaluation/run_reference_campaign.py --config configs/training/reference_gpu.yaml
  PYTHONPATH=. python scripts/evaluation/run_reference_campaign.py --only h3_sources
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("campaign")

ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = ROOT / "data/processed/test.jsonl"
HOLDOUT_FILE = ROOT / "data/holdout/latex_test_holdout.jsonl"
SEED = 42
CONFIG_PATH: Path | None = None


def default_config_path() -> Path:
    """Prefer GPU config when CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_cfg = ROOT / "configs/training/reference_gpu.yaml"
            if gpu_cfg.exists():
                return gpu_cfg
    except ImportError:
        pass
    return ROOT / "configs/training/reference_cpu.yaml"


def resolve_device() -> tuple[str, str]:
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        logger.info("Using GPU: %s (%.1f GB VRAM)", name, mem_gb)
        return "cuda", f"{name} ({mem_gb} GB)"
    logger.warning("CUDA not available — falling back to CPU (slow). "
                   "Run: bash scripts/setup/install_training_deps.sh")
    return "cpu", "cpu"


def set_seeds(seed: int = SEED) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    else:
        torch.set_num_threads(int(os.environ.get("CAMPAIGN_THREADS", "8")))


def load_config() -> dict:
    path = CONFIG_PATH or default_config_path()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_variant(run_id: str, overrides: dict, train_file: str | None = None) -> dict:
    """Train one LoRA variant (GPU when available, else CPU)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader as TorchLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

    from src.data.dataset import load_sft_dataset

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
    final_loss, opt_step = 0.0, 0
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
                opt.step(); sched.step(); opt.zero_grad()
                opt_step += 1
                if opt_step % 10 == 0:
                    logger.info("%s epoch %d step %d/%d loss %.4f",
                                run_id, epoch + 1, opt_step, total_steps, final_loss)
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
    (out_dir / "train_result.json").write_text(json.dumps(summary, indent=2),
                                               encoding="utf-8")
    logger.info("Trained %s in %.1fs (%d trainable params, final loss %.4f)",
                run_id, elapsed, summary["trainable_params"], final_loss)
    return summary


def evaluate_run(run_id: str, base_model: str, model_path: str | None,
                 test_file: Path, num_samples: int | None = None) -> dict:
    """Generate predictions and score one run; mirrors run_experiment.py output."""
    from src.data.loader import DataLoader
    from src.evaluation.evaluator import Evaluator
    from src.inference.predictor import ModelPredictor

    set_seeds()
    device, device_label = resolve_device()
    out_dir = ROOT / f"results/experiments/{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(test_file)))
    if num_samples:
        records = records[:num_samples]

    predictor = ModelPredictor(
        model_path=model_path,
        base_model=base_model,
        max_new_tokens=160,
        do_sample=False,
    )
    t0 = time.perf_counter()
    records = predictor.generate_batch(records, show_progress=True)
    gen_seconds = time.perf_counter() - t0

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    samples = [
        {
            "reference": r["output"],
            "prediction": r.get("prediction", ""),
            "category": r.get("category"),
            "input": r.get("input"),
        }
        for r in records
    ]
    metrics = Evaluator().evaluate(samples)
    speed = predictor.benchmark_speed(records, max_samples=3)

    summary = {k: v for k, v in metrics.items() if k != "per_sample"}
    summary.update(
        {
            "run_id": run_id,
            "base_model": base_model,
            "model_path": model_path,
            "inference_speed_tps": speed,
            "generation_seconds": round(gen_seconds, 1),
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
        json.dumps({"base_model": base_model, "model_path": model_path,
                    "test_file": str(test_file), "seed": SEED}, indent=2),
        encoding="utf-8",
    )
    logger.info("=== %s === rougeL=%.4f bleu4=%.4f latex=%.2f%% exact=%.2f%%",
                run_id, summary["rougeL"], summary["bleu4"],
                summary["latex_valid_pct"], summary["exact_match_pct"])
    return summary


def build_no_latex_trainfile() -> str:
    """Write a train file with category==latex rows removed."""
    src = ROOT / "data/processed/train.jsonl"
    dst = ROOT / "data/processed/train_no_latex.jsonl"
    kept = 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if row.get("category") != "latex":
                fout.write(line)
                kept += 1
    logger.info("no_latex train file: %d rows -> %s", kept, dst)
    return str(dst)


def build_source_trainfiles() -> tuple[str, str]:
    """H3' source ablation: manual-only vs synthetic-only at equal N (seed 42)."""
    src = ROOT / "data/processed/train.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    manual = [r for r in rows if r.get("source") == "manual"]
    synthetic = [r for r in rows if r.get("source") == "synthetic"]
    n = min(len(manual), len(synthetic))
    rng = random.Random(SEED)
    manual_n = rng.sample(manual, n)
    synthetic_n = rng.sample(synthetic, n)
    paths = []
    for name, subset in [("manual_only", manual_n), ("synthetic_only", synthetic_n)]:
        dst = ROOT / f"data/processed/train_{name}.jsonl"
        with open(dst, "w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info("%s train file: %d rows -> %s", name, len(subset), dst)
        paths.append(str(dst))
    return paths[0], paths[1]


def main() -> None:
    global CONFIG_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="Run a single campaign stage")
    parser.add_argument(
        "--config",
        default=None,
        help="Training config YAML (default: reference_gpu.yaml if CUDA, else reference_cpu.yaml)",
    )
    args = parser.parse_args()

    CONFIG_PATH = Path(args.config) if args.config else default_config_path()
    logger.info("Campaign config: %s", CONFIG_PATH)

    config = load_config()
    base = config["model"]["dev_model_name"]
    campaign_name = "reference_gpu" if "reference_gpu" in str(CONFIG_PATH) else "reference_cpu"
    results: dict[str, dict] = {}

    def want(stage: str) -> bool:
        return args.only is None or args.only == stage

    # 1. Zero-shot baseline
    if want("baseline_ref"):
        results["baseline_ref"] = evaluate_run("baseline_ref", base, None, TEST_FILE)

    # 2. Main reference model
    if want("main_ref"):
        train_variant("main_ref", {})
        results["main_ref"] = evaluate_run(
            "main_ref", base, "results/training/main_ref/final_model", TEST_FILE)

    # 3. LaTeX holdout with the main adapter
    if want("holdout_ref"):
        results["holdout_ref"] = evaluate_run(
            "holdout_ref", base, "results/training/main_ref/final_model", HOLDOUT_FILE)

    # 4. Ablation: no latex training data (H2)
    if want("no_latex_ref"):
        nl_file = build_no_latex_trainfile()
        train_variant("no_latex_ref", {}, train_file=nl_file)
        results["no_latex_ref"] = evaluate_run(
            "no_latex_ref", base, "results/training/no_latex_ref/final_model", TEST_FILE)

    # 5. Ablation: LoRA rank 8
    if want("lora_r8_ref"):
        train_variant("lora_r8_ref", {"lora.r": 8, "lora.lora_alpha": 16})
        results["lora_r8_ref"] = evaluate_run(
            "lora_r8_ref", base, "results/training/lora_r8_ref/final_model", TEST_FILE)

    # 6. Ablation: single epoch
    if want("epoch_1_ref"):
        train_variant("epoch_1_ref", {"training.num_train_epochs": 1})
        results["epoch_1_ref"] = evaluate_run(
            "epoch_1_ref", base, "results/training/epoch_1_ref/final_model", TEST_FILE)

    # 7. H3' source ablation: manual-only vs synthetic-only at equal N
    if want("h3_sources"):
        manual_file, synthetic_file = build_source_trainfiles()
        train_variant("manual_only_ref", {}, train_file=manual_file)
        results["manual_only_ref"] = evaluate_run(
            "manual_only_ref", base,
            "results/training/manual_only_ref/final_model", TEST_FILE)
        train_variant("synthetic_only_ref", {}, train_file=synthetic_file)
        results["synthetic_only_ref"] = evaluate_run(
            "synthetic_only_ref", base,
            "results/training/synthetic_only_ref/final_model", TEST_FILE)

    # Campaign summary + hypothesis verdicts
    summary_path = ROOT / "results/experiments/campaign_summary.json"
    existing = {}
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", {})
    existing.update(results)

    verdicts = {}
    if "baseline_ref" in existing and "main_ref" in existing:
        verdicts["H1"] = {
            "criterion": "ROUGE-L(main) > ROUGE-L(baseline)",
            "main_rougeL": existing["main_ref"]["rougeL"],
            "baseline_rougeL": existing["baseline_ref"]["rougeL"],
            "pass": existing["main_ref"]["rougeL"] > existing["baseline_ref"]["rougeL"],
        }
    if "main_ref" in existing and "no_latex_ref" in existing:
        m4_main = existing["main_ref"]["latex_valid_pct_latex_subset"]
        m4_nl = existing["no_latex_ref"]["latex_valid_pct_latex_subset"]
        verdicts["H2"] = {
            "criterion": "M5(main) >= 1.10 x M5(no_latex)",
            "main_M5": m4_main,
            "no_latex_M5": m4_nl,
            "pass": (m4_nl == 0 and m4_main > 0) or (m4_nl > 0 and m4_main >= 1.10 * m4_nl),
        }
    if "manual_only_ref" in existing and "synthetic_only_ref" in existing:
        verdicts["H3prime"] = {
            "criterion": "source composition effect at equal N (manual vs synthetic); "
                         "registered arXiv arm untestable: 0 arXiv rows in train split",
            "manual_rougeL": existing["manual_only_ref"]["rougeL"],
            "synthetic_rougeL": existing["synthetic_only_ref"]["rougeL"],
            "higher": "manual" if existing["manual_only_ref"]["rougeL"]
                      >= existing["synthetic_only_ref"]["rougeL"] else "synthetic",
        }

    summary_path.write_text(
        json.dumps({"campaign": campaign_name, "config": str(CONFIG_PATH),
                    "base_model": base, "seed": SEED,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "runs": existing, "hypothesis_verdicts": verdicts}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"runs": list(existing), "verdicts": verdicts}, indent=2))


if __name__ == "__main__":
    main()
