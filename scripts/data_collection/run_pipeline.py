#!/usr/bin/env python3
"""Run the full data collection pipeline (config-driven)."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def run(cmd: list[str]) -> None:
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run all data collection steps")
    parser.add_argument("--config", default="configs/data/default.yaml")
    parser.add_argument("--skip-arxiv", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--arxiv-count", type=int, default=None)
    args = parser.parse_args()

    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    py = sys.executable
    sources = cfg.get("data_sources", {})

    manual = sources.get("manual", {})
    if manual.get("enabled") and Path(ROOT / manual.get("input_file", "")).exists():
        run(
            [
                py,
                "scripts/data_collection/prepare_manual_data.py",
                "--input",
                manual["input_file"],
                "--output",
                manual.get("output_file", "data/raw/manual.jsonl"),
            ]
        )
    else:
        logger.info("Skipping manual (disabled or input missing)")

    arxiv = sources.get("arxiv", {})
    if arxiv.get("enabled") and not args.skip_arxiv:
        count = args.arxiv_count or arxiv.get("count", 100)
        run(
            [
                py,
                "scripts/data_collection/arxiv_collector.py",
                "--output",
                arxiv.get("output_file", "data/raw/arxiv.jsonl"),
                "--count",
                str(count),
                "--category",
                arxiv.get("category", "cs.AI"),
            ]
        )

    syn = sources.get("synthetic", {})
    if syn.get("enabled") and not args.skip_synthetic:
        seed_path = ROOT / syn.get("input_file", "data/raw/good_samples.jsonl")
        if seed_path.exists():
            run(
                [
                    py,
                    "scripts/data_collection/generate_synthetic.py",
                    "--input",
                    str(syn["input_file"]),
                    "--output",
                    syn.get("output_file", "data/raw/synthetic.jsonl"),
                    "--multiplier",
                    str(syn.get("multiplier", 3)),
                ]
            )
        else:
            logger.warning("Synthetic skipped: seed file missing at %s", seed_path)

    run(
        [
            py,
            "scripts/data_collection/process_dataset.py",
            "--config",
            args.config,
        ]
    )
    logger.info("Data pipeline finished. See data/processed/ and stats.json")


if __name__ == "__main__":
    main()
