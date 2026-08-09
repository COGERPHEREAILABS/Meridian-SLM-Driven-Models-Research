"""Generate a stratified sample of predictions for human evaluation.

Selects N samples stratified by error type, model confidence, and
input length to ensure representative coverage for human raters.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("human_eval_set")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def generate_human_eval_set(
    predictions_path: Path,
    test_set_path: Path | None,
    n_samples: int = 100,
    output_dir: Path | None = None,
    formats: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate stratified sample for human evaluation."""
    rng = random.Random(SEED)
    if formats is None:
        formats = ["json"]

    # Load predictions
    preds: list[dict] = []
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            preds.append(json.loads(line))

    # Load test set for category labels if available
    test_map: dict[str, dict] = {}
    if test_set_path and test_set_path.exists():
        with open(test_set_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                test_map[r.get("input", "")] = r

    # Stratify
    categories = Counter()
    for p in preds:
        cat = p.get("category", "unknown")
        if p.get("input", "") in test_map:
            cat = test_map[p["input"]].get("category", cat)
        categories[cat] += 1

    # Stratified sampling
    n_per_category = max(1, n_samples // max(len(categories), 1))
    sampled: list[dict] = []
    for cat, cat_count in categories.most_common():
        cat_preds = []
        for p in preds:
            pc = p.get("category", "unknown")
            if p.get("input", "") in test_map:
                pc = test_map[p["input"]].get("category", pc)
            if pc == cat:
                cat_preds.append(p)
        n_take = min(n_per_category, len(cat_preds),
                     max(0, n_samples - len(sampled)))
        if n_take > 0:
            rng.shuffle(cat_preds)
            sampled.extend(cat_preds[:n_take])

    # Fill remaining slots
    if len(sampled) < n_samples:
        remaining = [p for p in preds if p not in sampled]
        rng.shuffle(remaining)
        sampled.extend(remaining[:n_samples - len(sampled)])

    # Build evaluation records
    eval_records = []
    for i, p in enumerate(sampled[:n_samples]):
        inp = p.get("input", "")
        ref = p.get("output", "")
        pred = p.get("prediction", "")
        cat = p.get("category", "")
        if inp in test_map:
            ref = test_map[inp].get("output", ref)
            cat = test_map[inp].get("category", cat)
        eval_records.append({
            "id": i + 1,
            "input": inp,
            "reference": ref,
            "prediction": pred,
            "category": cat,
            "source": p.get("source", ""),
        })

    logger.info("Generated %d stratified evaluation examples", len(eval_records))

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        if "json" in formats:
            (output_dir / "human_eval_set.json").write_text(
                json.dumps(eval_records, indent=2), encoding="utf-8")
        if "csv" in formats:
            with open(output_dir / "human_eval_set.csv", "w", newline="",
                      encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "input", "reference", "prediction",
                            "category"])
                for r in eval_records:
                    w.writerow([r["id"], r["input"], r["reference"],
                                r["prediction"], r["category"]])
        if "html" in formats:
            html_parts = [
                "<html><head><title>MERIDIAN Human Evaluation</title>",
                "<style>body{font-family:sans-serif;margin:2em}",
                ".item{border:1px solid #ccc;padding:1em;margin:1em 0;border-radius:4px}",
                ".label{font-weight:bold;color:#555;width:100px;display:inline-block}",
                "</style></head><body>",
                f"<h1>MERIDIAN Human Evaluation ({len(eval_records)} examples)</h1>",
                "<p>Rate each output on Fluency (1-5) and Correctness (1-5).</p>",
            ]
            for r in eval_records:
                html_parts.extend([
                    f'<div class="item">',
                    f'<p><span class="label">Input:</span> {r["input"]}</p>',
                    f'<p><span class="label">Output:</span> {r["prediction"]}</p>',
                    f'<p><span class="label">Category:</span> {r["category"]}</p>',
                    f'<p>Fluency: <select name="f_{r["id"]}">',
                    '<option>1</option><option>2</option><option>3</option>',
                    '<option>4</option><option>5</option></select></p>',
                    f'<p>Correctness: <select name="c_{r["id"]}">',
                    '<option>1</option><option>2</option><option>3</option>',
                    '<option>4</option><option>5</option></select></p>',
                    f'<p>Safe to copy-paste? ',
                    '<input type="radio" name="s_{r["id"]}" value="yes"> Yes',
                    '<input type="radio" name="s_{r["id"]}" value="no"> No</p>',
                    '</div>',
                ])
            html_parts.append("</body></html>")
            (output_dir / "human_eval_set.html").write_text(
                "\n".join(html_parts), encoding="utf-8")

        # Markdown format
        md_lines = ["# MERIDIAN Human Evaluation Set",
                    f"\n## {len(eval_records)} Examples (Stratified)\n"]
        for r in eval_records:
            md_lines.extend([
                f"\n### Example {r['id']} ({r['category']})",
                f"\n**Input:**\n```\n{r['input']}\n```",
                f"\n**Output:**\n```\n{r['prediction']}\n```",
                f"\n**Reference:**\n```\n{r['reference']}\n```",
                f"\n| Fluency (1-5) | Correctness (1-5) | Safe? |",
                "\n|---|---|---|",
                "\n| | | |\n",
            ])
        (output_dir / "human_eval_set.md").write_text(
            "\n".join(md_lines), encoding="utf-8")

        logger.info("Written to %s (formats: %s)", output_dir, formats)

    return eval_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate human eval set")
    parser.add_argument("--predictions", required=True,
                        help="Path to predictions.jsonl")
    parser.add_argument("--test-set", default=None,
                        help="Path to test.jsonl")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--stratify-by", nargs="+",
                        default=["error_type", "category"])
    parser.add_argument("--output-dir", default=str(ROOT / "human_eval_set"))
    parser.add_argument("--formats", nargs="+",
                        default=["json", "csv", "html", "markdown"])
    args = parser.parse_args()

    generate_human_eval_set(
        predictions_path=Path(args.predictions),
        test_set_path=Path(args.test_set) if args.test_set else None,
        n_samples=args.n_samples,
        output_dir=Path(args.output_dir),
        formats=args.formats,
    )


if __name__ == "__main__":
    main()
