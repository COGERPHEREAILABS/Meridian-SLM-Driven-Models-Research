"""Run a focused data quality vs quantity experiment (3 strategies × 3 sizes × 1 epoch)."""
from __future__ import annotations
import json, random, time, sys, os
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader as TorchLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_FILE = ROOT / "data/processed/test.jsonl"
OUT_DIR = ROOT / "results/experiments/data_quality_frontier"
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def load_records():
    records = []
    with open(ROOT / "data/processed/train.jsonl") as f:
        for line in f: records.append(json.loads(line))
    return records

def format_prompt(instruction, input_text, output_text):
    return f"<start_of_turn>user\n{instruction}\n\n{input_text}<end_of_turn>\n<start_of_turn>assistant\n{output_text}<end_of_turn>"

STRATEGIES = ["random", "by_category", "by_quality_score"]
SAMPLE_SIZES = [90, 180, 360]
ALL_RECORDS = load_records()

def sample_subset(records, n, strategy, rng):
    if strategy == "random":
        return rng.sample(records, min(n, len(records)))
    if strategy == "by_category":
        groups = defaultdict(list)
        for r in records: groups[r.get("category", "unknown")].append(r)
        per_cat = max(1, n // len(groups))
        sampled = []
        for cat, cat_records in groups.items():
            sampled.extend(rng.sample(cat_records, min(per_cat, len(cat_records))))
        remaining = n - len(sampled)
        if remaining > 0:
            already = {id(r) for r in sampled}
            pool = [r for r in records if id(r) not in already]
            sampled.extend(rng.sample(pool, min(remaining, len(pool))))
        return sampled
    if strategy == "by_quality_score":
        def quality(r):
            t = r.get("input", "") + r.get("output", "")
            return len(t.split()) / max(len(t), 1)
        scored = sorted(records, key=quality, reverse=True)
        return scored[:min(n, len(scored))]
    return rng.sample(records, min(n, len(records)))

def train_and_eval(subset, run_id):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", torch_dtype=dtype)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    model.to(device)
    model.train()
    texts = [format_prompt(r.get("instruction",""), r["input"], r["output"]) for r in subset]
    def collate(batch):
        enc = tokenizer(batch, truncation=True, max_length=512, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone(); labels[enc["attention_mask"]==0] = -100
        return enc["input_ids"], enc["attention_mask"], labels
    loader = TorchLoader(texts, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(SEED), collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    t0 = time.perf_counter()
    for ids, mask, labels in loader:
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        out.loss.backward(); opt.step(); opt.zero_grad()
    train_time = time.perf_counter() - t0
    model.eval()
    # Evaluate on full test set
    test_records = []
    with open(TEST_FILE) as f:
        for line in f: test_records.append(json.loads(line))
    preds = []
    for r in test_records:
        prompt = format_prompt(r.get("instruction",""), r["input"], "")
        prompt = prompt.rsplit("<start_of_turn>assistant\n", 1)[0] + "<start_of_turn>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        if "<start_of_turn>assistant" in pred:
            pred = pred.split("<start_of_turn>assistant", 1)[-1].strip()
        preds.append(pred)
    from src.evaluation.evaluator import Evaluator
    samples = [{"reference": r["output"], "prediction": preds[i]} for i, r in enumerate(test_records)]
    metrics = Evaluator().evaluate(samples)
    return {"rougeL": metrics["rougeL"], "bleu4": metrics["bleu4"],
            "latex_valid_pct": metrics["latex_valid_pct"], "exact_match_pct": metrics["exact_match_pct"],
            "train_seconds": round(train_time, 1), "n_train": len(subset)}

results = {}
for strategy in STRATEGIES:
    print(f"\n=== Strategy: {strategy} ===")
    strat_results = []
    for n in SAMPLE_SIZES:
        rng = random.Random(SEED)
        subset = sample_subset(ALL_RECORDS, n, strategy, rng)
        actual_n = len(subset)
        run_id = f"dq_{strategy}_n{actual_n}"
        print(f"  N={actual_n}...", end=" ", flush=True)
        try:
            m = train_and_eval(subset, run_id)
            row = {"strategy": strategy, "n": actual_n, "run": 0,
                   "rougeL": m["rougeL"], "bleu4": m["bleu4"],
                   "latex_valid_pct": m["latex_valid_pct"],
                   "exact_match_pct": m["exact_match_pct"],
                   "train_seconds": m["train_seconds"]}
            strat_results.append(row)
            print(f"ROUGE-L={m['rougeL']:.4f} LaTeX={m['latex_valid_pct']:.1f}% train={m['train_seconds']:.0f}s")
        except Exception as e:
            print(f"FAILED: {e}")
    results[strategy] = strat_results

summary = {"sample_sizes": SAMPLE_SIZES, "strategies": STRATEGIES, "results": results,
           "seed": SEED, "total_records": len(ALL_RECORDS), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}
(OUT_DIR / "quality_quantity_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nSummary written to {OUT_DIR/'quality_quantity_summary.json'}")
print(f"\n{'='*80}")
header = f"{'Strategy':<22}" + "".join(f"{'N='+str(n):<16}" for n in SAMPLE_SIZES)
print(header); print("-"*80)
for strategy in STRATEGIES:
    row_data = results.get(strategy, [])
    by_n = {}
    for r in row_data: by_n.setdefault(r["n"], []).append(r["rougeL"])
    cells = f"{strategy:<22}"
    for n in SAMPLE_SIZES:
        vals = by_n.get(n, [0])
        cells += f"{sum(vals)/len(vals):<16.4f}"
    print(cells)
print("="*80)
