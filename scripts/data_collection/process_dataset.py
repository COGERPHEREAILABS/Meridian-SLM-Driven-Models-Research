#!/usr/bin/env python3
"""Merge raw JSONL files, validate, and write train/val/test splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.data.processor import DatasetProcessor

logger = logging.getLogger(__name__)


def load_config(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Process raw data into train/val/test")
    parser.add_argument("--config", default="configs/data/default.yaml")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-split", type=float, default=None)
    parser.add_argument("--val-split", type=float, default=None)
    parser.add_argument("--test-split", type=float, default=None)
    parser.add_argument("--no-stratify", action="store_true")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    proc_cfg = cfg.get("processing", {})
    split_cfg = cfg.get("splitting", {})
    out_cfg = cfg.get("output", {})

    input_dir = Path(args.input_dir or "data/raw")
    output_dir = Path(args.output_dir or out_cfg.get("output_dir", "data/processed"))

    processor = DatasetProcessor(
        min_length=proc_cfg.get("min_length", 10),
        max_length=proc_cfg.get("max_length", 1024),
        deduplicate=proc_cfg.get("deduplication", True),
        validate_format=proc_cfg.get("validate_format", True),
        seed=42,
    )

    stats = processor.run_pipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        train_ratio=args.train_split or split_cfg.get("train_ratio", 0.8),
        val_ratio=args.val_split or split_cfg.get("val_ratio", 0.1),
        test_ratio=args.test_split or split_cfg.get("test_ratio", 0.1),
        stratify=not args.no_stratify and split_cfg.get("stratify", True),
    )
    logger.info("Pipeline complete: %s", stats)


if __name__ == "__main__":
    main()
