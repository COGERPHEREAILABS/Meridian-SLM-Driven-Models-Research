#!/usr/bin/env python3
"""Summarize raw JSONL/CSV sources into data/raw/data_manifest.json."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def count_jsonl(path: Path) -> tuple[int, Counter]:
    cat = Counter()
    n = 0
    if not path.exists():
        return 0, cat
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            row = json.loads(line)
            cat[row.get("category", "unknown")] += 1
    return n, cat


def main() -> None:
    files = {
        "manual.jsonl": RAW / "manual.jsonl",
        "arxiv.jsonl": RAW / "arxiv.jsonl",
        "synthetic.jsonl": RAW / "synthetic.jsonl",
        "synthetic_latex.jsonl": RAW / "synthetic_latex.jsonl",
    }

    manifest = {
        "generated_by": "build_data_manifest.py",
        "sources": {},
        "totals": {"rows": 0, "by_category": {}},
    }
    total_cat = Counter()

    for name, path in files.items():
        n, cats = count_jsonl(path)
        manifest["sources"][name] = {
            "path": str(path.relative_to(ROOT)),
            "rows": n,
            "by_category": dict(cats),
            "exists": path.exists(),
        }
        manifest["totals"]["rows"] += n
        total_cat.update(cats)

    manifest["totals"]["by_category"] = dict(total_cat)
    if manifest["totals"]["rows"]:
        latex_n = total_cat.get("latex", 0)
        manifest["totals"]["latex_percent"] = round(100 * latex_n / manifest["totals"]["rows"], 2)

    out = RAW / "data_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
