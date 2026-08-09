#!/usr/bin/env python3
"""Build the Meridian-AC-Nano corpus.

Combines the existing Meridian 0.1 pairs (reused verbatim) with new
deterministic template data and augmentation-based expansion, then produces a
task-stratified train/val/test split.

Corpus layout (``data/processed/meridian_nano``)::

    train.jsonl / val.jsonl / test.jsonl   -- task-tagged JSONL records
    all.jsonl                              -- every record before splitting
    corpus_stats.json                      -- per-task split counts

Usage:
    PYTHONPATH=. python scripts/data_collection/build_nano_corpus.py
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from src.data.augmentation import generate_synthetic_dataset
from src.data.loader import DataLoader
from src.data.nano_templates import all_new_task_records
from src.data.processor import DatasetProcessor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("build_nano_corpus")

ROOT = Path(__file__).resolve().parents[2]

# Existing Meridian 0.1 rows are reused and expanded toward these totals.
TARGETS = {
    "proofread": 250,
    "latex": 350,
    "academic": 150,
}

# Error types used to expand each reuse category.
CATEGORY_ERROR_TYPES = {
    "proofread": ["spelling", "grammar"],
    "latex": ["latex"],
    "academic": ["grammar"],
}


def load_existing(path: Path) -> List[Dict]:
    loader = DataLoader()
    records = loader.validate_format(loader.load_jsonl(str(path)))
    for r in records:
        r["task"] = r.get("category", "proofread")
        r.setdefault("source", "meridian0.1")
    logger.info("Loaded %d existing Meridian 0.1 pairs from %s", len(records), path)
    return records


def expand_category(
    existing: List[Dict], category: str, target: int, base_seed: int
) -> List[Dict]:
    """Generate synthetic variants until a category reaches its target size."""
    subset = [r for r in existing if r.get("category") == category]
    current = len(subset)
    if current >= target:
        return subset
    need = target - current
    if not subset:
        logger.warning("No existing %s rows to expand; skipping target", category)
        return subset
    multiplier = need // len(subset) + 2
    extra = generate_synthetic_dataset(
        subset,
        multiplier=multiplier,
        error_types=CATEGORY_ERROR_TYPES[category],
        base_seed=base_seed,
    )
    for r in extra:
        r["task"] = category
        r["source"] = "augmented"
    return subset + extra[:need]


def deduplicate(records: List[Dict]) -> List[Dict]:
    seen = set()
    unique = []
    for r in records:
        if "messages" in r:
            key = (r.get("task"), json.dumps(r["messages"], sort_keys=True))
        else:
            key = (r.get("task"), r.get("input"), r.get("output"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    return unique


def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("Wrote %d records to %s", len(records), path)


def per_task_counts(records: List[Dict]) -> Dict[str, int]:
    return dict(Counter(r.get("task", "unknown") for r in records))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "data/processed/all.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT / "data/processed/meridian_nano"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.glob("*.jsonl")) and not args.overwrite:
        raise SystemExit(
            f"{out_dir} already contains data. Pass --overwrite to regenerate."
        )

    existing = load_existing(Path(args.input))
    new_records = all_new_task_records()
    logger.info("Generated %d template records", len(new_records))

    expanded: List[Dict] = []
    for category, target in TARGETS.items():
        expanded.extend(expand_category(existing, category, target, args.seed))
    reused = [r for r in existing if r.get("category") not in TARGETS]
    logger.info("Expanded reuse categories: %s", per_task_counts(expanded))

    combined = reused + expanded + new_records
    combined = DataLoader().validate_format(combined)
    combined = deduplicate(combined)
    logger.info("Combined corpus (post-dedup): %d records", len(combined))

    processor = DatasetProcessor(seed=args.seed)
    train, val, test = processor.split_data(
        combined, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, stratify=True
    )

    write_jsonl(combined, out_dir / "all.jsonl")
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")

    stats = {
        "total": len(combined),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "per_task": {
            "all": per_task_counts(combined),
            "train": per_task_counts(train),
            "val": per_task_counts(val),
            "test": per_task_counts(test),
        },
        "per_source": dict(Counter(r.get("source", "unknown") for r in combined)),
        "seed": args.seed,
    }
    with open(out_dir / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Corpus stats: %s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
