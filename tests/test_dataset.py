"""Tests for SFT dataset formatting."""

from src.data.dataset import records_to_text
from src.data.loader import format_prompt


def test_format_prompt_structure():
    text = format_prompt("Fix grammar", "bad sentance", "bad sentence")
    assert "user" in text
    assert "assistant" in text
    assert "bad sentance" in text


def test_records_to_text():
    rows = records_to_text([{"instruction": "Fix", "input": "a", "output": "b"}])
    assert len(rows) == 1
    assert "text" in rows[0]
    assert len(rows[0]["text"]) > 10
