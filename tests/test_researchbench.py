"""Tests for ResearchBench gold → SFT conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.researchbench import (
    RESEARCHBENCH_INSTRUCTION,
    assemble_input,
    build_sft_records,
    validate_labels,
)

EXAMPLES_DIR = Path("data/researchbench/examples")


def test_assemble_input_includes_all_sections():
    example_path = EXAMPLES_DIR / "eval_001_medgraphnet_sepsis_gnn.json"
    with open(example_path, encoding="utf-8") as f:
        example = json.load(f)
    text = assemble_input(example["inputs"])
    for heading in (
        "PAPER TEXT",
        "ABSTRACT",
        "METHODS",
        "EXECUTION LOGS",
    ):
        assert heading in text


def test_validate_labels_rejects_bad_verdict():
    with pytest.raises(ValueError, match="final_verdict"):
        validate_labels(
            {
                "claims": [{"claim_id": "C1"}],
                "claim_support": 2,
                "reproducibility": 2,
                "artifact_quality": 2,
                "expert_verification": 2,
                "citation_impact": 2,
                "overall_trust": 50,
                "final_verdict": "unknown",
                "badges": [],
                "reasons": "x",
                "missing_items": [],
                "red_flags": [],
            }
        )


def test_gold_example_to_sft_record_fields():
    examples = build_sft_records(EXAMPLES_DIR)
    assert len(examples) >= 5
    record = examples[0]
    assert record["instruction"] == RESEARCHBENCH_INSTRUCTION
    assert record["category"] == "researchbench"
    assert "input" in record and "output" in record
    labels = json.loads(record["output"])
    assert "final_verdict" in labels
    assert "claims" in labels


def test_all_examples_have_unique_ids():
    examples = build_sft_records(EXAMPLES_DIR)
    ids = [r["example_id"] for r in examples]
    assert len(ids) == len(set(ids))
