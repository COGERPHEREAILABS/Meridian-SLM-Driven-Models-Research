#!/usr/bin/env python3
"""
Bootstrap MERIDIAN training data without manual steps.

Runs offline-friendly collection (seeds, manual CSV, synthetic, LaTeX extras)
then merges into data/processed/. Skips arXiv unless --with-arxiv.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def run_script(relative: str, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(ROOT / relative)] + (extra or [])
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Download / build MERIDIAN datasets")
    parser.add_argument(
        "--with-arxiv",
        action="store_true",
        help="Fetch arXiv abstracts (needs network)",
    )
    parser.add_argument("--arxiv-count", type=int, default=40)
    parser.add_argument("--skip-process", action="store_true")
    args = parser.parse_args()

    run_script("scripts/data_collection/build_seed_corpus.py")
    run_script(
        "scripts/data_collection/prepare_manual_data.py",
        [
            "--input",
            "data/raw/manual.csv",
            "--output",
            "data/raw/manual.jsonl",
        ],
    )
    run_script("scripts/data_collection/build_latex_corpus.py")
    run_script(
        "scripts/data_collection/prepare_manual_data.py",
        [
            "--input",
            "data/raw/manual.csv",
            "--output",
            "data/raw/manual.jsonl",
        ],
    )

    seed = ROOT / "data/raw/good_samples.jsonl"
    if seed.exists():
        run_script(
            "scripts/data_collection/generate_synthetic.py",
            [
                "--input",
                "data/raw/good_samples.jsonl",
                "--output",
                "data/raw/synthetic.jsonl",
                "--multiplier",
                "3",
            ],
        )
        run_script(
            "scripts/data_collection/generate_synthetic.py",
            [
                "--input",
                "data/raw/good_samples.jsonl",
                "--output",
                "data/raw/synthetic_latex.jsonl",
                "--multiplier",
                "4",
                "--error-types",
                "latex",
            ],
        )

    if args.with_arxiv:
        run_script(
            "scripts/data_collection/arxiv_collector.py",
            [
                "--output",
                "data/raw/arxiv.jsonl",
                "--count",
                str(args.arxiv_count),
                "--category",
                "cs.AI",
            ],
        )

    run_script("scripts/data_collection/build_data_manifest.py")

    if not args.skip_process:
        run_script(
            "scripts/data_collection/process_dataset.py",
            ["--config", "configs/data/default.yaml"],
        )
        run_script("scripts/data_collection/generate_qa_report.py")

    logger.info("Data bootstrap complete. See data/raw/ and data/processed/")


if __name__ == "__main__":
    main()
