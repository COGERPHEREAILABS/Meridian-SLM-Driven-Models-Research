#!/usr/bin/env python3
"""Fetch arXiv abstracts and build proofreading training pairs."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from src.data.augmentation import degrade_text

logger = logging.getLogger(__name__)

DEFAULT_INSTRUCTION = (
    "Proofread and improve this academic text for grammar, clarity, and formal tone."
)


def fetch_arxiv_samples(
    count: int,
    category: str,
    delay_seconds: float = 3.0,
) -> list[dict]:
    """Query arXiv and return instruction/input/output dicts."""
    import arxiv

    query = f"cat:{category}"
    search = arxiv.Search(
        query=query,
        max_results=count,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    client = arxiv.Client()
    samples = []
    for idx, paper in enumerate(client.results(search)):
        if len(samples) >= count:
            break
        abstract = (paper.summary or "").strip().replace("\n", " ")
        if len(abstract) < 50:
            continue
        flawed = degrade_text(abstract, seed=idx + 42)
        samples.append(
            {
                "instruction": DEFAULT_INSTRUCTION,
                "input": flawed,
                "output": abstract,
                "category": "academic",
                "source": "arxiv",
                "metadata": {
                    "arxiv_id": paper.entry_id,
                    "title": paper.title,
                    "category": category,
                },
            }
        )
        if len(samples) % 25 == 0:
            logger.info("Collected %d / %d", len(samples), count)
        if delay_seconds > 0:
            time.sleep(delay_seconds)
    return samples


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Collect arXiv proofreading pairs")
    parser.add_argument("--output", default="data/raw/arxiv.jsonl")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--category", default="cs.AI")
    parser.add_argument("--delay", type=float, default=3.0, help="Seconds between API calls")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching up to %d papers from arXiv [%s]", args.count, args.category)
    samples = fetch_arxiv_samples(args.count, args.category, args.delay)

    with open(out, "w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Wrote %d samples to %s", len(samples), out)


if __name__ == "__main__":
    main()
