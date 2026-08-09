#!/usr/bin/env python3
"""Process ResearchBench raw JSONL into train/val/test splits."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

from src.data.loader import DataLoader
from src.data.processor import DatasetProcessor

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Process ResearchBench SFT data")
    parser.add_argument("--config", default="configs/data/researchbench.yaml")
    args = parser.parse_args()

    config_path = ROOT / args.config
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    proc_cfg = cfg.get("processing", {})
    split_cfg = cfg.get("splitting", {})
    paths = cfg.get("paths", {})

    input_file = ROOT / paths.get("raw_file", "data/researchbench/raw/researchbench.jsonl")
    output_dir = ROOT / paths.get("output_dir", "data/researchbench/processed")

    loader = DataLoader(max_length=proc_cfg.get("max_length", 16384))
    processor = DatasetProcessor(
        min_length=proc_cfg.get("min_length", 100),
        max_length=proc_cfg.get("max_length", 16384),
        deduplicate=proc_cfg.get("deduplication", True),
        validate_format=proc_cfg.get("validate_format", True),
        seed=split_cfg.get("seed", 42),
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Missing {input_file}. Run scripts/data_collection/build_researchbench_sft.py first."
        )

    raw = loader.load_jsonl(str(input_file))
    for item in raw:
        item.setdefault("source", "researchbench")
        item.setdefault("category", "researchbench")

    processed = processor.process(raw)
    if not processed:
        raise ValueError("No valid ResearchBench samples after processing.")

    train, val, test = processor.split_data(
        processed,
        train_ratio=split_cfg.get("train_ratio", 0.6),
        val_ratio=split_cfg.get("val_ratio", 0.2),
        test_ratio=split_cfg.get("test_ratio", 0.2),
        stratify=split_cfg.get("stratify", False),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    processor.write_jsonl(processed, output_dir / "all.jsonl")
    processor.write_jsonl(train, output_dir / "train.jsonl")
    processor.write_jsonl(val, output_dir / "val.jsonl")
    processor.write_jsonl(test, output_dir / "test.jsonl")

    stats = {
        "raw": len(raw),
        "processed": len(processed),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "verdicts": {},
    }
    for split_name, split_data in (
        ("train", train),
        ("val", val),
        ("test", test),
    ):
        verdicts: dict[str, int] = {}
        for row in split_data:
            verdict = row.get("final_verdict", "unknown")
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
        stats["verdicts"][split_name] = verdicts

    with open(output_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("ResearchBench processing complete: %s", stats)


if __name__ == "__main__":
    main()
