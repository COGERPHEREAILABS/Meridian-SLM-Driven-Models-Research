#!/usr/bin/env python3
"""Build ResearchBench SFT JSONL from gold evaluation examples."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data.researchbench import build_sft_records

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build ResearchBench SFT JSONL")
    parser.add_argument(
        "--examples-dir",
        default=str(ROOT / "data/researchbench/examples"),
        help="Directory containing eval_*.json gold files",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "data/researchbench/raw/researchbench.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    examples_dir = Path(args.examples_dir)
    output_path = Path(args.output)
    records = build_sft_records(examples_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Wrote %d SFT records to %s", len(records), output_path)
    for record in records:
        logger.info(
            "  %s | verdict=%s | input=%d chars | output=%d chars",
            record.get("example_id"),
            record.get("final_verdict"),
            len(record["input"]),
            len(record["output"]),
        )


if __name__ == "__main__":
    main()
