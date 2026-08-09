"""Evaluation metrics for MERIDIAN proofreading and LaTeX recovery."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rouge_score import rouge_scorer

from src.utils.latex_check import latex_validity_score


def extract_assistant_response(generated: str, chat_format: str = "gemma") -> str:
    """Pull assistant turn from generated output; fall back to full text.

    ``chat_format`` selects the marker set: ``gemma`` (default, Meridian 0.1)
    or ``qwen3``/``chatml`` (thinking blocks stripped before scoring).
    """
    from src.data.prompt_format import extract_assistant_response as _extract

    return _extract(generated, chat_format)


def quality_score(reference: str, prediction: str) -> float:
    """Quality heuristic combining BLEU-4 proxy and length ratio.

    Returns a score in [0, 1] where higher = better quality.
    Used for data-quality vs data-quantity frontier analysis.
    """
    ref_tokens = reference.split()
    pred_tokens = prediction.split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_ngrams = {tuple(ref_tokens[i : i + 4]) for i in range(len(ref_tokens) - 3)}
    if not ref_ngrams:
        return float(prediction.strip() == reference.strip())
    pred_ngrams = [tuple(pred_tokens[i : i + 4]) for i in range(len(pred_tokens) - 3)]
    if not pred_ngrams:
        return 0.0
    overlap = sum(1 for ng in pred_ngrams if ng in ref_ngrams)
    precision = overlap / len(pred_ngrams)
    recall = overlap / len(ref_ngrams)
    if precision + recall == 0:
        return 0.0
    bleu_f1 = 2 * precision * recall / (precision + recall)
    length_ratio = min(len(prediction) / max(len(reference), 1), 1.0)
    return round(0.7 * bleu_f1 + 0.3 * length_ratio, 4)


class Evaluator:
    """Compute ROUGE, BLEU proxy, and LaTeX validity on model outputs."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.chat_format = self.config.get("chat_format", "gemma")
        self._scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def _bleu4_proxy(self, reference: str, prediction: str) -> float:
        """Simple 4-gram overlap F1 (no external BLEU deps)."""
        ref_tokens = reference.split()
        pred_tokens = prediction.split()
        if not pred_tokens or not ref_tokens:
            return 0.0
        ref_ngrams = {tuple(ref_tokens[i : i + 4]) for i in range(len(ref_tokens) - 3)}
        if not ref_ngrams:
            return float(prediction.strip() == reference.strip())
        pred_ngrams = [tuple(pred_tokens[i : i + 4]) for i in range(len(pred_tokens) - 3)]
        if not pred_ngrams:
            return 0.0
        overlap = sum(1 for ng in pred_ngrams if ng in ref_ngrams)
        precision = overlap / len(pred_ngrams)
        recall = overlap / len(ref_ngrams)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def score_pair(
        self,
        reference: str,
        prediction: str,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        pred = extract_assistant_response(prediction, self.chat_format)
        ref = reference.strip()
        rouge = self._scorer.score(ref, pred)
        latex_valid, latex_failures = latex_validity_score(pred)
        return {
            "rouge1": rouge["rouge1"].fmeasure,
            "rouge2": rouge["rouge2"].fmeasure,
            "rougeL": rouge["rougeL"].fmeasure,
            "bleu4": self._bleu4_proxy(ref, pred),
            "quality_score": quality_score(ref, pred),
            "latex_valid": latex_valid,
            "latex_failures": latex_failures,
            "exact_match": pred.strip() == ref.strip(),
            "category": category or "",
            "prediction": pred,
        }

    def evaluate(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate list of dicts with keys: reference (or output), prediction, optional category.
        """
        if not samples:
            raise ValueError("No samples to evaluate.")

        per_sample: List[Dict[str, Any]] = []
        for row in samples:
            ref = row.get("reference") or row.get("output") or ""
            pred = row.get("prediction") or row.get("generated") or ""
            cat = row.get("category")
            per_sample.append(self.score_pair(ref, pred, cat))

        def _mean(key: str) -> float:
            return round(sum(s[key] for s in per_sample) / len(per_sample), 4)

        def _subset_mean(key: str, cat: str) -> Optional[float]:
            subset = [s for s in per_sample if s.get("category") == cat]
            if not subset:
                return None
            return round(sum(s[key] for s in subset) / len(subset), 4)

        def _latex_rate(rows: List[Dict[str, Any]]) -> float:
            if not rows:
                return 0.0
            return round(100.0 * sum(1 for s in rows if s["latex_valid"]) / len(rows), 2)

        latex_rows = [s for s in per_sample if s.get("category") == "latex"]
        exact_n = sum(1 for s in per_sample if s.get("exact_match"))

        return {
            "n_samples": len(per_sample),
            "rouge1": _mean("rouge1"),
            "rouge2": _mean("rouge2"),
            "rougeL": _mean("rougeL"),
            "bleu4": _mean("bleu4"),
            "quality_score": _mean("quality_score"),
            "latex_valid_pct": _latex_rate(per_sample),
            "latex_valid_pct_latex_subset": _latex_rate(latex_rows),
            "exact_match_pct": round(100.0 * exact_n / len(per_sample), 2),
            "n_latex": len(latex_rows),
            "per_sample": per_sample,
        }
