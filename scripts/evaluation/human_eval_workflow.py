"""Human evaluation workflow for MERIDIAN predictions.

Processes ratings from multiple judges and computes:
  - Mean scores per condition
  - Inter-rater agreement (Cohen's κ / Fleiss' κ)
  - Correlation to automated metrics (ROUGE-L)
  - Safety statistics
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("human_eval_workflow")

ROOT = Path(__file__).resolve().parents[2]


def compute_fleiss_kappa(ratings: list[list[int]], n_categories: int) -> float:
    """Compute Fleiss' κ for multi-rater agreement."""
    n_subjects = len(ratings)
    if n_subjects == 0:
        return 0.0
    n_raters = len(ratings[0])
    if n_raters <= 1:
        return 0.0

    # Agreement per subject
    p_i = []
    for subject_ratings in ratings:
        counts = [0] * n_categories
        for r in subject_ratings:
            if 0 <= r < n_categories:
                counts[r] += 1
        n = sum(counts)
        if n <= 1:
            p_i.append(0.0)
        else:
            s = sum(c * (c - 1) for c in counts)
            p_i.append(s / (n * (n - 1)))

    p_bar = sum(p_i) / n_subjects

    # Expected agreement by chance
    category_counts = [0] * n_categories
    for subject_ratings in ratings:
        for r in subject_ratings:
            if 0 <= r < n_categories:
                category_counts[r] += 1
    total_ratings = sum(category_counts)
    if total_ratings == 0:
        return 0.0
    p_e = sum((c / total_ratings) ** 2 for c in category_counts)

    if p_e >= 1.0:
        return 1.0 if abs(p_bar - p_e) < 1e-10 else 0.0
    return (p_bar - p_e) / (1 - p_e)


def compute_spearman_correlation(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation coefficient."""
    n = len(x)
    if n < 3 or len(y) != n:
        return 0.0
    x_ranked = sorted([(v, i) for i, v in enumerate(x)])
    y_ranked = sorted([(v, i) for i, v in enumerate(y)])
    x_ranks = [0] * n
    y_ranks = [0] * n
    for rank, (_, idx) in enumerate(x_ranked):
        x_ranks[idx] = rank
    for rank, (_, idx) in enumerate(y_ranked):
        y_ranks[idx] = rank
    d_sq = sum((x_ranks[i] - y_ranks[i]) ** 2 for i in range(n))
    return 1 - (6 * d_sq) / (n * (n * n - 1))


def analyze_human_eval(
    responses_path: Path,
    predictions_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Analyze human evaluation responses."""
    with open(responses_path, encoding="utf-8") as f:
        responses = json.load(f)

    # Expected format: list of {"id": int, "judge": str, "fluency": int,
    # "correctness": int, "safe": bool, "category": str}
    if isinstance(responses, dict):
        responses = responses.get("responses", responses)

    by_condition: dict[str, list[dict]] = defaultdict(list)
    for r in responses:
        cond = r.get("condition", r.get("category", "unknown"))
        by_condition[cond].append(r)

    # Load predictions for correlation
    pred_map: dict[int, dict] = {}
    if predictions_path and predictions_path.exists():
        with open(predictions_path, encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                pred_map[p.get("id", 0)] = p

    results: dict[str, Any] = {
        "n_responses": len(responses),
        "n_judges": len(set(r.get("judge", "") for r in responses)),
        "n_examples": len(set(r.get("id", 0) for r in responses)),
        "conditions": {},
        "overall": {},
        "agreement": {},
    }

    all_fluency: list[int] = []
    all_correctness: list[int] = []
    all_safe: list[bool] = []

    for cond, cond_responses in sorted(by_condition.items()):
        fluency_scores = [r.get("fluency", 0) for r in cond_responses]
        correctness_scores = [r.get("correctness", 0) for r in cond_responses]
        safe_flags = [r.get("safe", False) for r in cond_responses]

        all_fluency.extend(fluency_scores)
        all_correctness.extend(correctness_scores)
        all_safe.extend(safe_flags)

        results["conditions"][cond] = {
            "n": len(cond_responses),
            "fluency_mean": round(sum(fluency_scores) / max(len(fluency_scores), 1), 2),
            "fluency_std": round(
                (sum((f - sum(fluency_scores) / max(len(fluency_scores), 1)) ** 2
                     for f in fluency_scores) / max(len(fluency_scores), 1)) ** 0.5, 2)
                if fluency_scores else 0,
            "correctness_mean": round(
                sum(correctness_scores) / max(len(correctness_scores), 1), 2),
            "safety_pct": round(100 * sum(safe_flags) / max(len(safe_flags), 1), 1)
            if safe_flags else 0,
        }

    # Overall stats
    results["overall"] = {
        "fluency_mean": round(sum(all_fluency) / max(len(all_fluency), 1), 2),
        "correctness_mean": round(
            sum(all_correctness) / max(len(all_correctness), 1), 2),
        "fluency_std": round(
            (sum((f - sum(all_fluency) / max(len(all_fluency), 1)) ** 2
                 for f in all_fluency) / max(len(all_fluency), 1)) ** 0.5, 2)
            if all_fluency else 0,
        "safety_pct": round(100 * sum(all_safe) / max(len(all_safe), 1), 1)
        if all_safe else 0,
    }

    # Inter-rater agreement (group by example id)
    by_example: dict[int, list[int]] = defaultdict(list)
    for r in responses:
        by_example[r.get("id", 0)].append(r.get("fluency", 3))

    example_ratings = list(by_example.values())
    if example_ratings:
        max_rating = max(
            max(er) for er in example_ratings if er) if example_ratings else 5
        results["agreement"]["fleiss_kappa"] = round(
            compute_fleiss_kappa(example_ratings, max(max_rating, 5)), 3)

    # Correlation to ROUGE-L (if predictions available)
    if pred_map:
        pairs = []
        for r in responses:
            pid = r.get("id", 0)
            if pid in pred_map:
                pred = pred_map[pid]
                rouge = pred.get("rougeL", pred.get("rouge_l", 0))
                pairs.append((rouge, r.get("fluency", 3)))
        if pairs:
            x = [p[0] for p in pairs]
            y = [p[1] for p in pairs]
            results["correlation_to_rouge"] = round(
                compute_spearman_correlation(x, y), 3)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "human_eval_analysis.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Analysis written to %s", output_dir)

    # Print summary
    print("\n=== HUMAN EVALUATION RESULTS ===")
    print(f"Responses: {results['n_responses']}, "
          f"Judges: {results['n_judges']}, "
          f"Examples: {results['n_examples']}")
    print(f"\nOverall:")
    o = results["overall"]
    print(f"  Fluency: {o['fluency_mean']} ± {o['fluency_std']}")
    print(f"  Correctness: {o['correctness_mean']}")
    print(f"  Safety: {o['safety_pct']}%")

    if "agreement" in results:
        a = results["agreement"]
        print(f"\nFleiss' κ: {a.get('fleiss_kappa', 'N/A')}")
    if "correlation_to_rouge" in results:
        print(f"Spearman ρ (ROUGE-L vs Fluency): "
              f"{results['correlation_to_rouge']}")

    print(f"\nBreakdown by condition:")
    for cond, stats in sorted(results.get("conditions", {}).items()):
        print(f"  {cond}: N={stats['n']}, "
              f"Fluency={stats['fluency_mean']}, "
              f"Correctness={stats['correctness_mean']}, "
              f"Safety={stats['safety_pct']}%")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Human evaluation workflow")
    parser.add_argument("--responses", required=True,
                        help="Path to responses JSON")
    parser.add_argument("--predictions", default=None,
                        help="Path to predictions.jsonl for correlation")
    parser.add_argument("--output-dir", default=str(ROOT / "results/human_eval"))
    args = parser.parse_args()

    analyze_human_eval(
        responses_path=Path(args.responses),
        predictions_path=Path(args.predictions) if args.predictions else None,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
