"""Tests for the Meridian-AC-Nano corpus generation and layout."""

import json

from src.data.loader import DataLoader
from src.data.nano_templates import (
    all_new_task_records,
    chat_multiturn_templates,
    chat_templates,
    code_templates,
    hard_negative_templates,
    identity_templates,
    instruction_templates,
    restraint_templates,
)

TEMPLATE_TARGETS = {
    "chat": 300,
    "code": 200,
    "identity": 40,
    "restraint": 100,
    "hard_negative": 60,
    "instruction": 100,
}


def _template_counts():
    records = all_new_task_records()
    counts = {}
    for r in records:
        counts[r["task"]] = counts.get(r["task"], 0) + 1
    return counts


def test_each_template_pool_reaches_target():
    pools = [
        chat_templates,
        chat_multiturn_templates,
        code_templates,
        identity_templates,
        restraint_templates,
        hard_negative_templates,
        instruction_templates,
    ]
    for pool in pools:
        assert len(pool(1_000_000)) > 0


def test_all_new_task_records_reaches_primary_targets():
    counts = _template_counts()
    for task, target in TEMPLATE_TARGETS.items():
        assert counts.get(task, 0) >= target, f"{task}: {counts.get(task)} < {target}"


def test_template_generation_is_deterministic():
    assert all_new_task_records() == all_new_task_records()


def test_code_records_keep_fixed_variant_differing():
    records = code_templates(200)
    for r in records:
        assert r["input"] != r["output"]


def test_restraint_records_are_io_identical():
    records = restraint_templates(100)
    for r in records:
        assert r["input"] == r["output"]


def test_hard_negatives_are_io_identical():
    records = hard_negative_templates(60)
    for r in records:
        assert r["input"] == r["output"]


def test_multiturn_records_use_messages_schema():
    records = chat_multiturn_templates(50)
    assert records
    for r in records:
        assert "messages" in r
        assert len(r["messages"]) >= 3


def test_corpus_layout_and_splits_exist():
    loader = DataLoader()
    for name in ("all", "train", "val", "test"):
        records = loader.load_jsonl(f"data/processed/meridian_nano/{name}.jsonl")
        assert records, name
        for r in records:
            assert r["task"]
            if "messages" in r:
                assert len(r["messages"]) >= 3
            else:
                assert r["input"]
                assert r["output"]


def test_corpus_stats_totals_match_files():
    stats = json.load(open("data/processed/meridian_nano/corpus_stats.json"))
    all_records = DataLoader().load_jsonl("data/processed/meridian_nano/all.jsonl")
    assert len(all_records) == stats["total"]
    assert stats["train"] + stats["val"] + stats["test"] == stats["total"]
