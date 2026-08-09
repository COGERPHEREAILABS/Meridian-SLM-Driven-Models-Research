"""Synthetic error injection for proofreading / LaTeX training pairs."""

from __future__ import annotations

import random
import re
from typing import Iterable, List, Optional, Sequence

DEFAULT_ERROR_TYPES = ("spelling", "grammar", "latex")

# Common typo patterns for academic text
_SPELLING_SUBS = [
    ("the", "teh"),
    ("methodology", "metodology"),
    ("analysis", "anaysis"),
    ("research", "reserach"),
    ("different", "diferent"),
    ("their", "thier"),
    ("which", "wich"),
    ("because", "becuase"),
    ("environment", "enviroment"),
    ("algorithm", "algoritm"),
]

_GRAMMAR_PATTERNS = [
    (r"\bare\b", "is", 0.3),
    (r"\bis\b", "are", 0.3),
    (r"\bwas\b", "were", 0.2),
    (r"\bhave\b", "has", 0.2),
    (r"\ba\b", "", 0.15),
    (r"\ban\b", "a", 0.2),
]

_LATEX_SUBS = [
    (r"\\section\{", r"\\section{"),
    (r"\\section\{", r"\\secton{"),
    (r"\\begin\{", r"\\begn{"),
    (r"\\end\{", r"\\ned{"),
    (r"\$([^$]+)\$", r"$\1"),  # placeholder — handled below
    (r"\{", "{"),
    (r"\}", "}"),
]


def _maybe(rng: random.Random, probability: float) -> bool:
    return rng.random() < probability


def apply_spelling_errors(text: str, rng: random.Random, intensity: float = 0.15) -> str:
    """Introduce common misspellings."""
    result = text
    for correct, wrong in _SPELLING_SUBS:
        if correct in result.lower() and _maybe(rng, intensity):
            pattern = re.compile(re.escape(correct), re.IGNORECASE)
            result = pattern.sub(wrong, result, count=1)
    # Random character drop in long words
    words = result.split()
    out = []
    for w in words:
        if len(w) > 6 and _maybe(rng, intensity * 0.5):
            i = rng.randint(1, len(w) - 2)
            w = w[:i] + w[i + 1 :]
        out.append(w)
    return " ".join(out)


def apply_grammar_errors(text: str, rng: random.Random, intensity: float = 0.2) -> str:
    """Apply simple grammar perturbations."""
    result = text
    for pattern, repl, prob in _GRAMMAR_PATTERNS:
        if _maybe(rng, prob * intensity):
            result = re.sub(pattern, repl, result, count=1)
    return result


def apply_latex_errors(text: str, rng: random.Random, intensity: float = 0.25) -> str:
    """Break LaTeX commands, environments, math delimiters, and references."""
    result = text

    command_typos = [
        (r"\section{", r"\secton{"),
        (r"\subsection{", r"\subsecton{"),
        (r"\subsubsection{", r"\subsubsecton{"),
        (r"\begin{equation}", r"\begin{equation"),
        (r"\end{equation}", r"\end{equation"),
        (r"\begin{align}", r"\begin{align"),
        (r"\end{align}", r"\end{align"),
        (r"\begin{itemize}", r"\begin{itemize"),
        (r"\end{itemize}", r"\end{itemize"),
        (r"\cite{", r"\cite{"),
        (r"\ref{", r"\ref{"),
        (r"\label{", r"\label{"),
        (r"\bibitem{", r"\bibitem{"),
        (r"\emph{", r"\emph{"),
        (r"\textbf{", r"\textbf{"),
    ]
    for src, dst in command_typos:
        if src in result and _maybe(rng, intensity):
            result = result.replace(src, dst, 1)

    if r"\item" in result and _maybe(rng, intensity * 0.6):
        result = result.replace(r"\item", r"\itemx", 1)

    # Drop closing brace on environments
    if r"\begin{" in result and _maybe(rng, intensity * 0.5):
        result = re.sub(r"\\end\{([a-zA-Z*]+)\}", r"\\end{\1", result, count=1)

    # Math: remove one $ or break subscript
    if "$" in result and _maybe(rng, intensity):
        result = result.replace("$", "", 1)
    if _maybe(rng, intensity * 0.7):
        result = re.sub(r"(\w)\^(\{[^}]+\}|\w)", r"\1\2", result, count=1)
    if _maybe(rng, intensity * 0.5):
        result = re.sub(r"(\w)_(\{[^}]+\}|\w)", r"\1\2", result, count=1)

    # Brace imbalance
    if _maybe(rng, intensity * 0.5):
        result = result.replace("{", "", 1)
    if _maybe(rng, intensity * 0.4):
        result = result.replace("}", "", 1)

    return result


def degrade_text(
    text: str,
    error_types: Sequence[str] = DEFAULT_ERROR_TYPES,
    seed: Optional[int] = None,
    intensity: float = 1.0,
) -> str:
    """Apply one or more error types to produce a flawed input string."""
    rng = random.Random(seed)
    result = text
    for err in error_types:
        if err == "spelling":
            result = apply_spelling_errors(result, rng, 0.15 * intensity)
        elif err == "grammar":
            result = apply_grammar_errors(result, rng, 0.2 * intensity)
        elif err == "latex":
            result = apply_latex_errors(result, rng, 0.25 * intensity)
    return result


def build_synthetic_pair(
    sample: dict,
    error_types: Sequence[str] = DEFAULT_ERROR_TYPES,
    seed: Optional[int] = None,
    instruction: Optional[str] = None,
) -> dict:
    """Create instruction/input/output from a clean sample (output = clean text)."""
    from src.data.instructions import instruction_for_category, normalize_record_instructions

    clean = sample.get("output") or sample.get("input", "")
    category = sample.get("category", "proofread")
    instr = instruction or instruction_for_category(category, sample.get("instruction"))
    flawed = degrade_text(clean, error_types=error_types, seed=seed, intensity=1.5)
    if flawed == clean:
        flawed = degrade_text(clean, error_types=error_types, seed=(seed or 0) + 1, intensity=2.0)
    if flawed == clean and clean:
        # Guarantee a diff for very short strings
        flawed = clean[:-1] + (clean[-1] * 2) if len(clean) > 1 else clean + "x"
    row = {
        "instruction": instr,
        "input": flawed,
        "output": clean,
        "category": category,
        "source": sample.get("source", "synthetic"),
    }
    return normalize_record_instructions(row)


def generate_synthetic_dataset(
    samples: Iterable[dict],
    multiplier: int = 3,
    error_types: Sequence[str] = DEFAULT_ERROR_TYPES,
    base_seed: int = 42,
) -> List[dict]:
    """Generate multiple corrupted variants per clean sample."""
    results: List[dict] = []
    for idx, sample in enumerate(samples):
        for m in range(multiplier):
            seed = base_seed + idx * 1000 + m
            results.append(build_synthetic_pair(sample, error_types=error_types, seed=seed))
    return results
