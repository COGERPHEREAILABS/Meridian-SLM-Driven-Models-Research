#!/usr/bin/env python3
"""Generate dataset QA report from processed train/val/test splits."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
HOLDOUT = ROOT / "data" / "holdout" / "latex_test_holdout.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def length_stats(rows: list[dict]) -> dict:
    inp_lens = [len(r.get("input", "")) for r in rows]
    out_lens = [len(r.get("output", "")) for r in rows]
    return {
        "input_min": min(inp_lens) if inp_lens else 0,
        "input_max": max(inp_lens) if inp_lens else 0,
        "input_mean": round(sum(inp_lens) / len(inp_lens), 1) if inp_lens else 0,
        "output_min": min(out_lens) if out_lens else 0,
        "output_max": max(out_lens) if out_lens else 0,
        "output_mean": round(sum(out_lens) / len(out_lens), 1) if out_lens else 0,
    }


def check_duplicates_across_splits(train, val, test) -> dict:
    keys = set()
    dup = 0
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        for r in rows:
            k = (r.get("input"), r.get("output"))
            if k in keys:
                dup += 1
            keys.add(k)
    return {"cross_split_duplicates": dup, "unique_pairs_total": len(keys)}


def check_holdout_leakage(train, val, test) -> dict:
    if not HOLDOUT.exists():
        return {"holdout_checked": False}
    holdout = load_jsonl(HOLDOUT)
    holdout_out = {r["output"].strip() for r in holdout}
    leaked = 0
    for rows in (train, val, test):
        for r in rows:
            if r.get("output", "").strip() in holdout_out:
                leaked += 1
    return {"holdout_outputs_in_splits": leaked, "holdout_ok": leaked == 0}


def main() -> None:
    train = load_jsonl(PROCESSED / "train.jsonl")
    val = load_jsonl(PROCESSED / "val.jsonl")
    test = load_jsonl(PROCESSED / "test.jsonl")
    stats = json.loads((PROCESSED / "stats.json").read_text(encoding="utf-8"))

    cats_train = Counter(r.get("category") for r in train)
    cats_test = Counter(r.get("category") for r in test)
    latex_train = 100 * cats_train.get("latex", 0) / len(train) if train else 0
    latex_test = 100 * cats_test.get("latex", 0) / len(test) if test else 0

    qa = {
        "date": str(date.today()),
        "splits": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
        "stats_json": stats,
        "category_train": dict(cats_train),
        "category_test": dict(cats_test),
        "latex_percent": {"train": latex_train, "test": latex_test, "delta": abs(latex_train - latex_test)},
        "length_train": length_stats(train),
        "duplicates": check_duplicates_across_splits(train, val, test),
        "holdout": check_holdout_leakage(train, val, test),
        "identical_io_train": sum(
            1 for r in train if r.get("input", "").strip() == r.get("output", "").strip()
        ),
    }

    report_path = ROOT / "docs" / "research" / "dataset_qa_report.md"
    lines = [
        "# Dataset QA report",
        "",
        f"**Date:** {qa['date']}",
        "",
        "## Split counts",
        "",
        f"| Split | Rows |",
        f"|-------|------|",
        f"| train | {qa['splits']['train']} |",
        f"| val | {qa['splits']['val']} |",
        f"| test | {qa['splits']['test']} |",
        "",
        "## LaTeX % by split",
        "",
        f"| Split | LaTeX % |",
        f"|-------|---------|",
        f"| train | {latex_train:.2f}% |",
        f"| val | {stats.get('latex_percent', {}).get('val', 'n/a')}% |",
        f"| test | {latex_test:.2f}% |",
        f"| Δ train vs test | {qa['latex_percent']['delta']:.2f}% |",
        "",
        "**Target:** LaTeX ≥25% in train; Δ train/test ≤5%.",
        "",
        "## Category distribution (train)",
        "",
        "```json",
        json.dumps(qa["category_train"], indent=2),
        "```",
        "",
        "## Length stats (train)",
        "",
        "```json",
        json.dumps(qa["length_train"], indent=2),
        "```",
        "",
        "## QA gates",
        "",
        f"| Gate | Result |",
        f"|------|--------|",
        f"| Cross-split duplicates | {qa['duplicates']['cross_split_duplicates']} |",
        f"| Identical input=output (train) | {qa['identical_io_train']} |",
        f"| Holdout leakage | {qa['holdout']} |",
        "",
        "## stats.json",
        "",
        "```json",
        json.dumps(stats, indent=2),
        "```",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    qa_json = PROCESSED / "qa_summary.json"
    qa_json.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    # Version snapshot
    version_dir = PROCESSED / f"v1_{date.today().strftime('%Y%m%d')}"
    version_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "stats.json"):
        shutil.copy2(PROCESSED / name, version_dir / name)
    print(f"QA report: {report_path}")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
