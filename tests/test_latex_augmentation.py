"""Tests for LaTeX augmentation and validation."""

from src.data.augmentation import apply_latex_errors, build_synthetic_pair, degrade_text
from src.data.instructions import CATEGORY_INSTRUCTIONS, instruction_for_category
from src.utils.latex_check import (
    braces_balanced,
    latex_validity_score,
    validate_latex_pair,
)


def test_latex_instruction_template():
    instr = instruction_for_category("latex")
    assert "LaTeX" in instr
    assert instr == CATEGORY_INSTRUCTIONS["latex"]


def test_apply_latex_errors_changes_latex_snippet():
    clean = r"\section{Introduction}\n\begin{equation}\nE = mc^2\n\end{equation}"
    rng_seed = 99
    import random

    flawed = apply_latex_errors(clean, random.Random(rng_seed), intensity=1.0)
    assert flawed != clean or "\\secton" in flawed or flawed.count("{") != clean.count("{")


def test_degrade_latex_only():
    clean = r"\section{Methods} $\alpha + \beta$"
    flawed = degrade_text(clean, error_types=["latex"], seed=7, intensity=2.0)
    assert flawed != clean


def test_build_synthetic_latex_pair_instruction():
    sample = {
        "output": r"\section{Results}",
        "category": "latex",
    }
    pair = build_synthetic_pair(sample, error_types=["latex"], seed=1)
    assert pair["category"] == "latex"
    assert "LaTeX" in pair["instruction"]
    assert pair["input"] != pair["output"]


def test_validate_latex_pair_good_output():
    result = validate_latex_pair(
        r"\secton{Intro}",
        r"\section{Introduction}",
    )
    assert result["input_differs_from_output"]
    assert result["output_valid"] is True


def test_latex_validity_detects_unbalanced_braces():
    ok, failures = latex_validity_score(r"\section{Intro")
    assert ok is False
    assert "unbalanced_braces" in failures


def test_braces_balanced():
    assert braces_balanced(r"{a}{b}")
    assert not braces_balanced(r"{a}{b")
