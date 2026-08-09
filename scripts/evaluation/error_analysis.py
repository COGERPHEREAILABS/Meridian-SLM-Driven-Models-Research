"""Comprehensive error analysis of model predictions.

Categorizes all test predictions across error type, severity,
and model behavior dimensions. Generates qualitative examples.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("error_analysis")

ROOT = Path(__file__).resolve().parents[2]
SEED = 42

LATEX_CMDS = re.compile(r"\\([a-zA-Z]+)")
MATH_DELIMS = re.compile(r"\$+|\\\[|\\\]|\\\(|\\\)")
ENVIRONMENTS = re.compile(r"\\begin\{(\w+)\}|\\end\{(\w+)\}")


def analyze_error_type(input_text: str, reference: str, prediction: str) -> str:
    """Classify error type."""
    if input_text == reference:
        return "no_error"
    if not prediction.strip():
        return "empty_output"

    input_latex = set(LATEX_CMDS.findall(input_text.lower()))
    ref_latex = set(LATEX_CMDS.findall(reference.lower()))
    pred_latex = set(LATEX_CMDS.findall(prediction.lower()))

    # Command typo fixed (e.g. \secton -> \section)
    if input_latex - ref_latex and ref_latex - pred_latex:
        return "latex_command_typo"

    # Brace changes
    in_braces = (input_text.count("{"), input_text.count("}"))
    ref_braces = (reference.count("{"), reference.count("}"))
    if in_braces != ref_braces and input_text != prediction:
        return "latex_brace"

    # Math delimiter issues
    input_math = len(MATH_DELIMS.findall(input_text))
    ref_math = len(MATH_DELIMS.findall(reference))
    if input_math != ref_math and input_math > 0:
        return "latex_math"

    # Environment issues
    input_envs = set(ENVIRONMENTS.findall(input_text.lower()))
    ref_envs = set(ENVIRONMENTS.findall(reference.lower()))
    if input_envs != ref_envs:
        return "latex_environment"

    # Spelling (single word changes)
    input_words = set(input_text.lower().split())
    ref_words = set(reference.lower().split())
    pred_words = set(prediction.lower().split())
    if len(input_words ^ ref_words) <= 3 and len(input_words ^ pred_words) <= 3:
        return "spelling"

    # Grammar (structural changes)
    if len(input_text.split()) != len(prediction.split()):
        return "grammar"

    return "academic_tone"


def analyze_severity(input_text: str, reference: str, prediction: str) -> str:
    """Rate severity by overlap."""
    if input_text == reference or not prediction.strip():
        return "none" if input_text == reference else "critical"
    ref_words = set(reference.split())
    pred_words = set(prediction.split())
    if not ref_words:
        return "critical"
    overlap = len(ref_words & pred_words) / len(ref_words)
    if overlap < 0.3:
        return "critical"
    if overlap < 0.6:
        return "major"
    if overlap < 0.85:
        return "minor"
    return "trivial"


def analyze_behavior(input_text: str, reference: str, prediction: str) -> str:
    """Classify model behavior."""
    if not prediction.strip():
        return "empty"
    if prediction == reference:
        return "correct"
    ref_words = set(reference.split())
    pred_words = set(prediction.split())
    input_words = set(input_text.split())
    new_in_pred = pred_words - ref_words - input_words
    removed_from_ref = ref_words - pred_words
    added_fraction = len(new_in_pred) / max(len(pred_words), 1)
    removed_fraction = len(removed_from_ref - input_words) / max(len(ref_words), 1)
    if added_fraction > 0.3:
        return "hallucination"
    if removed_fraction > 0.2:
        return "overcorrect"
    if prediction == input_text:
        return "undercorrect"
    return "correct"


def run_analysis(
    predictions_path: Path,
    test_set_path: Path | None = None,
    output_dir: Path | None = None,
    generate_qualitative: bool = True,
) -> dict[str, Any]:
    """Run full error analysis."""
    preds: list[dict] = []
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            preds.append(json.loads(line))

    test_map: dict[str, dict] = {}
    if test_set_path and test_set_path.exists():
        with open(test_set_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                test_map[r.get("input", "")] = r

    results = []
    for p in preds:
        inp = p.get("input", "")
        ref = p.get("output", "")
        pred = p.get("prediction", "")
        cat = p.get("category", "")
        # Enrich from test set
        if inp in test_map:
            ref = test_map[inp].get("output", ref)
        error_type = analyze_error_type(inp, ref, pred)
        severity = analyze_severity(inp, ref, pred)
        behavior = analyze_behavior(inp, ref, pred)
        results.append({
            "input": inp,
            "reference": ref,
            "prediction": pred,
            "category": cat,
            "error_type": error_type,
            "severity": severity,
            "behavior": behavior,
            "input_len": len(inp),
            "pred_len": len(pred),
        })

    # Aggregate stats
    by_type = Counter(r["error_type"] for r in results)
    by_severity = Counter(r["severity"] for r in results)
    by_behavior = Counter(r["behavior"] for r in results)
    by_type_correct = defaultdict(list)
    for r in results:
        by_type_correct[r["error_type"]].append(r["behavior"] == "correct")

    type_stats = {}
    for t, correct_list in by_type_correct.items():
        total = len(correct_list)
        correct_n = sum(correct_list)
        type_stats[t] = {
            "count": total,
            "correct": correct_n,
            "precision": round(correct_n / total, 3) if total else 0,
        }

    # Qualitative examples
    examples = []
    if generate_qualitative:
        # Best correct example per type
        for r in results:
            if r["behavior"] == "correct" and len(examples) < 10:
                examples.append({
                    "type": r["error_type"],
                    "input": r["input"][:150],
                    "reference": r["reference"][:150],
                    "prediction": r["prediction"][:150],
                    "behavior": "correct",
                })
        # Worst failure examples
        failures = [r for r in results if r["behavior"] in
                    ("hallucination", "overcorrect", "undercorrect")]
        for r in failures[:10]:
            examples.append({
                "type": r["error_type"],
                "input": r["input"][:150],
                "reference": r["reference"][:150],
                "prediction": r["prediction"][:150],
                "behavior": r["behavior"],
            })

    analysis = {
        "n_samples": len(results),
        "error_type_summary": dict(by_type.most_common()),
        "severity_summary": dict(by_severity.most_common()),
        "behavior_summary": dict(by_behavior.most_common()),
        "type_precision": type_stats,
        "qualitative_examples": examples,
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "analysis_summary.json").write_text(
            json.dumps(analysis, indent=2), encoding="utf-8")
        # Detailed per-sample
        (output_dir / "detailed_results.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in results),
            encoding="utf-8")
        logger.info("Analysis written to %s", output_dir)

    # Print summary
    print("\n=== ERROR TYPE BREAKDOWN ===")
    print(f"{'Type':<25} {'Count':<8} {'Correct':<8} {'Precision':<10}")
    print("-" * 55)
    for t, s in sorted(type_stats.items(), key=lambda x: x[1]["precision"]):
        print(f"{t:<25} {s['count']:<8} {s['correct']:<8} {s['precision']:<10.3f}")

    print(f"\n=== SEVERITY ===")
    for s, c in by_severity.most_common():
        print(f"  {s}: {c}")

    print(f"\n=== BEHAVIOR ===")
    for b, c in by_behavior.most_common():
        print(f"  {b}: {c}")

    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis")
    parser.add_argument("--predictions", required=True,
                        help="Path to predictions.jsonl")
    parser.add_argument("--test-set", default=None,
                        help="Path to test.jsonl for enrichment")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory")
    parser.add_argument("--generate-qualitative-examples",
                        action="store_true", default=True,
                        help="Include qualitative examples")
    args = parser.parse_args()

    run_analysis(
        predictions_path=Path(args.predictions),
        test_set_path=Path(args.test_set) if args.test_set else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        generate_qualitative=args.generate_qualitative_examples,
    )


if __name__ == "__main__":
    main()
