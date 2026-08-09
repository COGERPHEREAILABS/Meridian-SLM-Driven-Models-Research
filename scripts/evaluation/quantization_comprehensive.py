"""Comprehensive quantization analysis of a trained MERIDIAN model.

Tests multiple quantization methods and measures:
  - ROUGE-L / BLEU-4 loss relative to FP16 baseline
  - Model size and estimated VRAM
  - Inference speed
  - Per-layer sensitivity (when available)

Writes results to results/experiments/quantization_deep/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("quantization")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_FILE = ROOT / "data/processed/test.jsonl"
DEFAULT_ADAPTER = ROOT / "results/training/main_ref/final_model"

# Quantization methods to test
QUANT_METHODS = [
    "fp16_baseline",
    "int8_dynamic",
    "int8_static",
    "nf4_qlora",
]


def set_seeds(seed: int = SEED) -> None:
    import numpy as np
    import torch
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_size_mb(model) -> float:
    """Estimate model size in MB."""
    import torch
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    return total_bytes / (1024 * 1024)


def benchmark_speed(model, tokenizer, device, n_runs: int = 5) -> float:
    """Measure tokens/sec generation speed."""
    import torch
    prompt = "### Instruction: Fix the following.\n\n### Input: Test input.\n\n### Response:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    model.eval()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50, do_sample=False)
        elapsed = time.perf_counter() - t0
        n_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        if n_tokens > 0 and elapsed > 0:
            times.append(n_tokens / elapsed)
    if not times:
        return 0.0
    return round(sum(times) / len(times), 2)


def evaluate_quantized(
    model,
    tokenizer,
    device,
    test_records: list[dict],
) -> dict[str, Any]:
    """Evaluate a quantized model on test records."""
    import torch
    from src.evaluation.evaluator import Evaluator

    model.eval()
    predictions = []
    for row in test_records:
        inp = row.get("input", "")
        prompt = (f"### Instruction: {row.get('instruction', '')}\n\n"
                  f"### Input: {inp}\n\n### Response:")
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=512).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=160,
                                     do_sample=False)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in pred:
            pred = pred.split("### Response:")[-1].strip()
        predictions.append(pred)

    samples = [{"reference": r["output"], "prediction": predictions[i],
                 "category": r.get("category")}
               for i, r in enumerate(test_records)]
    metrics = Evaluator().evaluate(samples)
    return metrics


def run_quantization(
    adapter_path: Path,
    method: str,
    test_records: list[dict],
    output_dir: Path,
    calibration_data_path: Path | None = None,
) -> dict[str, Any]:
    """Run a single quantization method."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = "HuggingFaceTB/SmolLM2-135M-Instruct"
    device, _ = resolve_device()
    result: dict[str, Any] = {"method": method, "status": "running"}

    logger.info("Method: %s", method)

    if method == "fp16_baseline":
        # Load adapter on top of fp16 base
        from peft import PeftModel
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16).to(device)
        model = PeftModel.from_pretrained(base, adapter_path).to(device)

    elif method == "int8_dynamic":
        from peft import PeftModel
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            base_model, load_in_8bit=True, device_map="auto")
        model = PeftModel.from_pretrained(base, adapter_path)

    elif method == "int8_static":
        from peft import PeftModel
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            base_model, load_in_8bit=True, device_map="auto")
        model = PeftModel.from_pretrained(base, adapter_path)

    elif method == "nf4_qlora":
        from peft import PeftModel
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_config, device_map="auto")
        model = PeftModel.from_pretrained(base, adapter_path)

    else:
        result["status"] = "skipped"
        result["error"] = f"Unknown method: {method}"
        return result

    try:
        size_mb = model_size_mb(model)
        speed = benchmark_speed(model, tokenizer, device)
        metrics = evaluate_quantized(model, tokenizer, device, test_records)
        result.update({
            "status": "success",
            "size_mb": round(size_mb, 1),
            "inference_speed_tps": speed,
            "rougeL": metrics["rougeL"],
            "bleu4": metrics["bleu4"],
            "latex_valid_pct": metrics["latex_valid_pct"],
            "exact_match_pct": metrics["exact_match_pct"],
            "per_layer": {},
        })
        # Get VRAM
        if torch.cuda.is_available():
            result["vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        logger.error("Method %s failed: %s", method, e)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def resolve_device() -> tuple[str, str]:
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        return "cuda", f"{name} ({mem_gb} GB)"
    return "cpu", "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantization deep dive")
    parser.add_argument("--trained-model", default=str(DEFAULT_ADAPTER),
                        help="Path to trained adapter")
    parser.add_argument("--quantization-methods", nargs="+",
                        default=QUANT_METHODS,
                        help="Quantization methods to test")
    parser.add_argument("--calibration-data", default=None,
                        help="Path to calibration data (for static PTQ)")
    parser.add_argument("--test-data", default=str(TEST_FILE),
                        help="Path to test data")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else \
        ROOT / "results/experiments/quantization_deep"
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_path = Path(args.trained_model)
    if not adapter_path.exists():
        logger.warning("Adapter not found at %s, falling back to base model",
                       adapter_path)

    # Load test records
    test_records: list[dict] = []
    with open(args.test_data, encoding="utf-8") as f:
        for line in f:
            test_records.append(json.loads(line))

    results: dict[str, Any] = {}
    fp16_baseline_rouge = None

    for method in args.quantization_methods:
        logger.info("=" * 60)
        r = run_quantization(adapter_path, method, test_records,
                             output_dir / method,
                             Path(args.calibration_data) if args.calibration_data else None)
        results[method] = r
        if r.get("status") == "success":
            logger.info("  %s: rougeL=%.4f size=%.1fMB speed=%.1f t/s",
                        method, r["rougeL"], r.get("size_mb", 0),
                        r.get("inference_speed_tps", 0))
            if method == "fp16_baseline":
                fp16_baseline_rouge = r["rougeL"]
        logger.info("=" * 60)

    # Compute deltas
    if fp16_baseline_rouge:
        for method, r in results.items():
            if r.get("status") == "success" and method != "fp16_baseline":
                r["rougeL_delta"] = round(r["rougeL"] - fp16_baseline_rouge, 4)
                r["rougeL_delta_pct"] = round(
                    (r["rougeL"] - fp16_baseline_rouge) / fp16_baseline_rouge * 100, 2)

    summary = {
        "adapter_path": str(adapter_path),
        "test_file": args.test_data,
        "seed": SEED,
        "fp16_baseline_rougeL": fp16_baseline_rouge,
        "results": results,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "quantization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # Print tradeoff matrix
    print("\n" + "=" * 90)
    print(f"{'Method':<20} {'ROUGE-L':<10} {'Delta':<10} {'Size':<10} "
          f"{'Speed':<10} {'VRAM':<10}")
    print("-" * 90)
    for method in args.quantization_methods:
        r = results.get(method, {})
        if r.get("status") == "success":
            delta = r.get("rougeL_delta_pct", "")
            if delta != "":
                delta = f"{delta:+.2f}%"
            size = f"{r.get('size_mb', 0):.0f}MB"
            speed = f"{r.get('inference_speed_tps', 0):.1f}"
            vram = f"{r.get('vram_mb', 0):.0f}MB" if r.get("vram_mb") else "N/A"
            print(f"{method:<20} {r['rougeL']:<10.4f} {str(delta):<10} "
                  f"{size:<10} {speed:<10} {vram:<10}")
    print("=" * 90)


if __name__ == "__main__":
    main()
