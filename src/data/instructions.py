"""Category-specific instruction templates for SFT."""

from __future__ import annotations

CATEGORY_INSTRUCTIONS = {
    "proofread": (
        "Proofread and correct the following academic text for grammar, " "spelling, and clarity."
    ),
    "latex": ("Fix LaTeX syntax, math delimiters, braces, and command errors " "in the following."),
    "academic": (
        "Improve the academic style, tone, and clarity of the following text "
        "while preserving meaning."
    ),
    "code": (
        "Fix the following code so it runs correctly: syntax, indentation, " "and logic errors."
    ),
    "chat": "Respond helpfully and conversationally to the following message.",
    "identity": "Answer the question about your identity.",
    "restraint": (
        "Review the following text. If it is already correct, return it "
        "unchanged. Do not introduce changes."
    ),
    "instruction": "Follow the multi-step instruction below and apply every requested change.",
    "manual": ("Proofread and correct the following text for grammar, clarity, and formatting."),
    "researchbench": (
        "You are ResearchBench, a conservative research-trust evaluator. "
        "Given paper text, abstract, methods, results, code repository notes, "
        "dataset notes, a replication report, professor review notes, citation "
        "metadata, artifact hash metadata, and execution logs: extract main "
        "claims, judge support, score reproducibility and artifact quality, "
        "identify red flags, assign badges, and provide a final trust verdict. "
        "Be conservative. Respond with valid JSON only."
    ),
}

DEFAULT_INSTRUCTION = CATEGORY_INSTRUCTIONS["proofread"]


def instruction_for_category(category: str, fallback: str | None = None) -> str:
    """Return the canonical instruction for a task category."""
    cat = (category or "proofread").lower()
    if cat in CATEGORY_INSTRUCTIONS:
        return CATEGORY_INSTRUCTIONS[cat]
    if fallback and fallback.strip():
        return fallback.strip()
    return DEFAULT_INSTRUCTION


def normalize_record_instructions(record: dict) -> dict:
    """Ensure instruction matches category when generic or missing."""
    if "messages" in record:
        return record
    category = record.get("category", "proofread")
    current = (record.get("instruction") or "").strip()
    generic_markers = (
        "Proofread and correct the following text",
        "Proofread and correct the following.",
    )
    if category == "researchbench" and not current:
        record = {**record, "instruction": CATEGORY_INSTRUCTIONS["researchbench"]}
    elif not current or any(m in current for m in generic_markers):
        record = {**record, "instruction": CATEGORY_INSTRUCTIONS.get(category, DEFAULT_INSTRUCTION)}
    elif category == "latex" and "LaTeX" not in current and "latex" not in current.lower():
        record = {**record, "instruction": CATEGORY_INSTRUCTIONS["latex"]}
    return record
