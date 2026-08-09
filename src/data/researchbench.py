"""ResearchBench gold-example → SFT record conversion and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RESEARCHBENCH_INSTRUCTION = (
    "You are ResearchBench, a conservative research-trust evaluator. "
    "Given paper text, abstract, methods, results, code repository notes, "
    "dataset notes, a replication report, professor review notes, citation "
    "metadata, artifact hash metadata, and execution logs: (1) extract main "
    "claims, (2) judge whether each claim is supported, (3) score "
    "reproducibility, artifact quality, and verification strength, "
    "(4) identify red flags, (5) assign badges, (6) provide a final trust "
    "verdict. Be conservative. Do not reward citations alone. Do not mark a "
    "paper as trusted unless the evidence is strong. Respond with valid JSON "
    "only, matching the label schema."
)

REQUIRED_INPUT_FIELDS = (
    "paper_text",
    "abstract",
    "methods",
    "results",
    "code_repository_notes",
    "dataset_notes",
    "replication_report",
    "professor_review_notes",
    "citation_metadata",
    "artifact_hash_metadata",
    "execution_logs",
)

REQUIRED_LABEL_FIELDS = (
    "claims",
    "claim_support",
    "reproducibility",
    "artifact_quality",
    "expert_verification",
    "citation_impact",
    "overall_trust",
    "final_verdict",
    "badges",
    "reasons",
    "missing_items",
    "red_flags",
)

VALID_VERDICTS = frozenset({"trusted", "moderate", "weak", "unreliable"})

INPUT_SECTIONS = (
    ("paper_text", "PAPER TEXT"),
    ("abstract", "ABSTRACT"),
    ("methods", "METHODS"),
    ("results", "RESULTS"),
    ("code_repository_notes", "CODE REPOSITORY NOTES"),
    ("dataset_notes", "DATASET NOTES"),
    ("replication_report", "REPLICATION REPORT"),
    ("professor_review_notes", "PROFESSOR REVIEW NOTES"),
    ("citation_metadata", "CITATION METADATA"),
    ("artifact_hash_metadata", "ARTIFACT HASH METADATA"),
    ("execution_logs", "EXECUTION LOGS"),
)


def _format_section_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value).strip()


def assemble_input(inputs: dict[str, Any]) -> str:
    """Render all evidence fields into a single model input block."""
    parts: list[str] = []
    for key, heading in INPUT_SECTIONS:
        if key not in inputs:
            raise ValueError(f"Missing required input field: {key}")
        parts.append(f"=== {heading} ===\n{_format_section_value(inputs[key])}")
    return "\n\n".join(parts)


def validate_labels(labels: dict[str, Any]) -> None:
    """Ensure gold labels match the ResearchBench schema."""
    missing = [f for f in REQUIRED_LABEL_FIELDS if f not in labels]
    if missing:
        raise ValueError(f"Missing label fields: {missing}")

    if labels["final_verdict"] not in VALID_VERDICTS:
        raise ValueError(f"Invalid final_verdict: {labels['final_verdict']}")

    for field in (
        "claim_support",
        "reproducibility",
        "artifact_quality",
        "expert_verification",
        "citation_impact",
    ):
        score = labels[field]
        if not isinstance(score, int) or not 0 <= score <= 5:
            raise ValueError(f"{field} must be an integer 0-5, got {score!r}")

    trust = labels["overall_trust"]
    if not isinstance(trust, int) or not 0 <= trust <= 100:
        raise ValueError(f"overall_trust must be an integer 0-100, got {trust!r}")

    if not isinstance(labels["claims"], list) or not labels["claims"]:
        raise ValueError("claims must be a non-empty list")

    for field in ("badges", "missing_items", "red_flags"):
        if not isinstance(labels[field], list):
            raise ValueError(f"{field} must be a list")


def gold_example_to_sft_record(example: dict[str, Any]) -> dict[str, Any]:
    """Convert a gold JSON example into an instruction/input/output SFT row."""
    if "inputs" not in example or "labels" not in example:
        raise ValueError("Gold example must contain inputs and labels")

    for field in REQUIRED_INPUT_FIELDS:
        if field not in example["inputs"]:
            raise ValueError(f"Missing inputs.{field} in {example.get('id', '?')}")

    validate_labels(example["labels"])
    input_text = assemble_input(example["inputs"])
    output_text = json.dumps(example["labels"], ensure_ascii=False, indent=2)

    return {
        "instruction": RESEARCHBENCH_INSTRUCTION,
        "input": input_text,
        "output": output_text,
        "category": "researchbench",
        "source": "researchbench",
        "example_id": example.get("id"),
        "paper_id": example.get("paper_id"),
        "title": example.get("title"),
        "final_verdict": example["labels"]["final_verdict"],
    }


def load_gold_examples(examples_dir: Path) -> list[dict[str, Any]]:
    """Load and sort all gold JSON files from examples_dir."""
    paths = sorted(examples_dir.glob("eval_*.json"))
    if not paths:
        raise FileNotFoundError(f"No eval_*.json files in {examples_dir}")

    examples: list[dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            example = json.load(f)
        examples.append(example)
    return examples


def build_sft_records(examples_dir: Path) -> list[dict[str, Any]]:
    """Load gold examples and return validated SFT records."""
    records: list[dict[str, Any]] = []
    for example in load_gold_examples(examples_dir):
        records.append(gold_example_to_sft_record(example))
    return records
