"""Extract structured prediction details from per_sample.jsonl.

Produces a DataFrame-ready JSON with error categorization, quality scores,
and model behavior labels for downstream error analysis and visualization.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("extract_details")

ROOT = Path(__file__).resolve().parents[2]

LATEX_COMMANDS = re.compile(r"\\([a-zA-Z]+)")
BRACES = re.compile(r"[{}]")
MATH_DELIMS = re.compile(r"\$+|\\\[|\\\]|\\\(|\\\)")
ENVIRONMENTS = re.compile(r"\\begin\{(\w+)\}|\\end\{(\w+)\}")


def categorize_error_type(input_text: str, reference: str, prediction: str) -> str:
    """Classify the dominant error type based on what changed."""
    if input_text == reference:
        return "no_error"

    pred_latex_cmds = set(LATEX_COMMANDS.findall(prediction))
    ref_latex_cmds = set(LATEX_COMMANDS.findall(reference))
    input_latex_cmds = set(LATEX_COMMANDS.findall(input_text))

    # check for command typos fixed (e.g. \secton -> \section)
    new_cmds = pred_latex_cmds - ref_latex_cmds
    if new_cmds & input_latex_cmds:
        return "latex_command_typo"

    # check for brace balance changes
    def brace_diff(text: str) -> int:
        opens = text.count("{")
        closes = text.count("}")
        return opens - closes

    if brace_diff(prediction) != brace_diff(reference):
        return "latex_brace"

    # check for math delimiter changes
    if MATH_DELIMS.findall(input_text) and not MATH_DELIMS.findall(prediction):
        return "latex_math_deletion"

    # check for environment changes
    pred_envs = set(ENVIRONMENTS.findall(prediction))
    ref_envs = set(ENVIRONMENTS.findall(reference))
    if pred_envs != ref_envs:
        return "latex_environment"

    # spelling check (simple heuristic: single-word changes)
    input_words = set(input_text.lower().split())
    pred_words = set(prediction.lower().split())
    ref_words = set(reference.lower().split())
    changed = (input_words - ref_words) & pred_words
    if changed and all(len(w) <= 15 for w in changed):
        return "spelling"

    # grammar / subject-verb
    if len(input_text.split()) != len(prediction.split()):
        return "grammar"

    return "academic_tone"


def categorize_severity(input_text: str, reference: str, prediction: str) -> str:
    """Rate error severity based on edit distance ratio."""
    if input_text == reference:
        return "none"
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


def classify_model_behavior(input_text: str, reference: str,
                            prediction: str) -> str:
    """Classify model output: correct, overcorrect, undercorrect, hallucination."""
    if prediction == reference:
        return "correct"
    if prediction == input_text:
        return "undercorrect"

    ref_tokens = set(reference.split())
    pred_tokens = set(prediction.split())
    input_tokens = set(input_text.split())

    new_in_pred = pred_tokens - ref_tokens - input_tokens
    removed_from_ref = ref_tokens - pred_tokens

    if len(new_in_pred) > 0.3 * len(pred_tokens):
        return "hallucination"
    if len(removed_from_ref - input_tokens) > 0.2 * len(ref_tokens):
        return "overcorrect"
    return "correct"


def extract_details(
    predictions_path: Path,
    test_set_path: Path | None = None,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract structured details from predictions and optional test set."""
    predictions: list[dict[str, Any]] = []
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            predictions.append(json.loads(line))

    test_records: dict[str, dict] = {}
    if test_set_path and test_set_path.exists():
        with open(test_set_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                inp = rec.get("input", "")
                test_records[inp] = rec

    results: list[dict[str, Any]] = []
    for pred in predictions:
        input_text = pred.get("input", "")
        reference = pred.get("output", "")
        prediction = pred.get("prediction", "")

        # enrich with test set fields if available
        if input_text in test_records:
            ref = test_records[input_text]
            reference = ref.get("output", reference)

        error_type = categorize_error_type(input_text, reference, prediction)
        severity = categorize_severity(input_text, reference, prediction)
        behavior = classify_model_behavior(input_text, reference, prediction)

        results.append({
            "input": input_text,
            "reference": reference,
            "prediction": prediction,
            "category": pred.get("category", ""),
            "source": pred.get("source", ""),
            "error_type": error_type,
            "error_severity": severity,
            "model_behavior": behavior,
            "input_length": len(input_text),
            "prediction_length": len(prediction),
            "reference_length": len(reference),
            "length_ratio": round(len(prediction) / max(len(reference), 1), 3),
        })

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Extracted details for %d predictions -> %s",
                len(results), output_path or "stdout")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract prediction details")
    parser.add_argument("--predictions", required=True,
                        help="Path to predictions.jsonl")
    parser.add_argument("--test-set", default=None,
                        help="Path to test.jsonl for enrichment")
    parser.add_argument("--output", default=None,
                        help="Output path for details.jsonl")
    args = parser.parse_args()

    extract_details(
        predictions_path=Path(args.predictions),
        test_set_path=Path(args.test_set) if args.test_set else None,
        output_path=Path(args.output) if args.output else None,
    )
