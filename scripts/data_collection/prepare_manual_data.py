#!/usr/bin/env python3
"""Convert manual CSV/JSONL into standard training JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

REQUIRED = ("instruction", "input", "output")


def load_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row")
        missing = [c for c in REQUIRED if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}. Need {REQUIRED}")
        for row in reader:
            item = {k: (row.get(k) or "").strip() for k in REQUIRED}
            if row.get("category"):
                item["category"] = row["category"].strip()
            else:
                item["category"] = "manual"
            item["source"] = "manual"
            if item["input"] and item["output"]:
                rows.append(item)
    return rows


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare manual training data")
    parser.add_argument("--input", required=True, help="manual.csv or manual.jsonl")
    parser.add_argument("--output", default="data/raw/manual.jsonl")
    args = parser.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {inp}")

    if inp.suffix.lower() == ".csv":
        rows = load_csv(inp)
    elif inp.suffix.lower() == ".jsonl":
        rows = load_jsonl(inp)
    else:
        raise ValueError("Input must be .csv or .jsonl")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Wrote %d manual samples to %s", len(rows), out)


if __name__ == "__main__":
    main()
