"""Tests for evaluation metrics."""

from src.evaluation.evaluator import Evaluator, extract_assistant_response


def test_extract_assistant_response():
    text = (
        "<start_of_turn>user\nFix this<end_of_turn>\n"
        "<start_of_turn>assistant\nFixed text<end_of_turn>"
    )
    assert extract_assistant_response(text) == "Fixed text"


def test_extract_assistant_response_qwen3_strips_thinking():
    text = (
        "<|im_start|>assistant\n<|startofthinking|>\nThink<|endofthinking|>\n"
        "<|startofresponse|>\nFixed text<|endofresponse|><|im_end|>"
    )
    assert extract_assistant_response(text, "qwen3") == "Fixed text"


def test_evaluator_perfect_match():
    samples = [
        {
            "reference": r"\section{Intro}",
            "prediction": r"\section{Intro}",
            "category": "latex",
        }
    ]
    out = Evaluator().evaluate(samples)
    assert out["rougeL"] == 1.0
    assert out["latex_valid_pct"] == 100.0
    assert out["n_latex"] == 1


def test_evaluator_latex_subset():
    samples = [
        {"reference": "a", "prediction": "a", "category": "proofread"},
        {
            "reference": r"\section{x}",
            "prediction": r"\secton{x}",
            "category": "latex",
        },
    ]
    out = Evaluator().evaluate(samples)
    assert out["n_latex"] == 1
    assert out["latex_valid_pct_latex_subset"] == 0.0
