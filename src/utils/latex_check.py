"""LaTeX structure checks for training pairs and model outputs."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# Commands that indicate broken typos when matched
_BROKEN_COMMAND_PATTERNS = [
    r"\\secton\{",
    r"\\subsecton\{",
    r"\\begn\{",
    r"\\ned\{",
    r"\\begin\{equation\}(?!\})",
    r"\\end\{equation\}(?!\})",
]

_VALID_COMMAND_FRAGMENTS = (
    r"\section{",
    r"\subsection{",
    r"\begin{",
    r"\end{",
    r"\cite{",
    r"\ref{",
    r"\label{",
    r"\item",
)


def count_unescaped(text: str, char: str) -> int:
    """Count char not preceded by backslash (rough heuristic for LaTeX text)."""
    n = 0
    i = 0
    while i < len(text):
        if text[i] == char and (i == 0 or text[i - 1] != "\\"):
            n += 1
        i += 1
    return n


def braces_balanced(text: str) -> bool:
    return text.count("{") == text.count("}")


def math_delimiters_balanced(text: str) -> bool:
    """Even number of $ delimiters (inline math)."""
    return text.count("$") % 2 == 0


def has_broken_commands(text: str) -> bool:
    for pat in _BROKEN_COMMAND_PATTERNS:
        if re.search(pat, text):
            return True
    return False


def latex_validity_score(text: str) -> Tuple[bool, List[str]]:
    """
    Return (is_valid, list_of_failure_reasons).
    Used for evaluation metric M4 in METRICS_MATRIX.md.
    """
    failures: List[str] = []
    if not text or not text.strip():
        failures.append("empty")
    if not braces_balanced(text):
        failures.append("unbalanced_braces")
    if not math_delimiters_balanced(text):
        failures.append("unbalanced_math_delimiters")
    if has_broken_commands(text):
        failures.append("broken_command")
    return (len(failures) == 0, failures)


def validate_latex_pair(input_text: str, output_text: str) -> Dict[str, Any]:
    """
    Validate a proofreading pair for LaTeX training quality.
    Output should be structurally sound; input may be flawed.
    """
    out_valid, out_failures = latex_validity_score(output_text)
    inp_valid, inp_failures = latex_validity_score(input_text)
    return {
        "output_valid": out_valid,
        "output_failures": out_failures,
        "input_valid": inp_valid,
        "input_failures": inp_failures,
        "input_differs_from_output": input_text.strip() != output_text.strip(),
        "pair_ok": out_valid and input_text.strip() != output_text.strip(),
    }


def category_latex_fraction(records: List[Dict[str, Any]]) -> float:
    """Fraction of records with category == latex."""
    if not records:
        return 0.0
    n = sum(1 for r in records if r.get("category") == "latex")
    return round(100.0 * n / len(records), 2)
