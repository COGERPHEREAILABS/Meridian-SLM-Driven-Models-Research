"""Tests for synthetic augmentation."""

from src.data.augmentation import build_synthetic_pair, degrade_text, generate_synthetic_dataset


def test_degrade_changes_text():
    clean = "The methodology is different from prior research."
    flawed = degrade_text(clean, seed=1)
    assert flawed != clean


def test_build_synthetic_pair_fields():
    sample = {"output": "Hello world.", "category": "proofread"}
    pair = build_synthetic_pair(sample, seed=42)
    assert pair["output"] == "Hello world."
    assert pair["input"] != pair["output"]
    assert "instruction" in pair


def test_generate_multiplier():
    seeds = [{"output": "Sample text for testing.", "category": "proofread"}]
    out = generate_synthetic_dataset(seeds, multiplier=2, base_seed=0)
    assert len(out) == 2
