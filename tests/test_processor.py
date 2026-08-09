"""Tests for dataset processor."""

import json
import tempfile
from pathlib import Path

from src.data.processor import DatasetProcessor


def test_process_and_split():
    proc = DatasetProcessor(min_length=5, max_length=5000, seed=42)
    data = [
        {
            "instruction": "Fix",
            "input": "bad text here",
            "output": "good text here",
            "category": "a",
        },
        {
            "instruction": "Fix",
            "input": "another bad",
            "output": "another good",
            "category": "b",
        },
        {
            "instruction": "Fix",
            "input": "third bad",
            "output": "third good",
            "category": "a",
        },
    ] * 5

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        out = Path(tmp) / "processed"
        raw.mkdir()
        with open(raw / "test.jsonl", "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")

        stats = proc.run_pipeline(raw, out, stratify=True)
        assert stats["train"] > 0
        assert (out / "train.jsonl").exists()
        assert (out / "stats.json").exists()
