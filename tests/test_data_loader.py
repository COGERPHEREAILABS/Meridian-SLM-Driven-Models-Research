"""Tests for data loader module"""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.loader import DataLoader


@pytest.fixture
def sample_data():
    """Create sample training data"""
    return [
        {
            "instruction": "Fix this",
            "input": "text with error",
            "output": "text without error",
        }
    ]


@pytest.fixture
def temp_jsonl_file(sample_data):
    """Create temporary JSONL file"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for item in sample_data:
            f.write(json.dumps(item) + "\n")
        temp_path = f.name
    yield temp_path
    Path(temp_path).unlink()


def test_load_jsonl(temp_jsonl_file, sample_data):
    """Test JSONL loading"""
    loader = DataLoader()
    data = loader.load_jsonl(temp_jsonl_file)
    assert len(data) == len(sample_data)
    assert data[0]["input"] == "text with error"


def test_validate_format(sample_data):
    """Test format validation"""
    loader = DataLoader()
    valid = loader.validate_format(sample_data)
    assert len(valid) == len(sample_data)


def test_deduplicate(sample_data):
    """Test deduplication"""
    loader = DataLoader()
    data = sample_data + sample_data
    unique = loader.deduplicate(data)
    assert len(unique) == len(sample_data)


def test_split_data(sample_data):
    """Test data splitting"""
    loader = DataLoader()
    data = sample_data * 100
    train, val, test = loader.split_data(data, 0.8, 0.1, 0.1)
    assert len(train) + len(val) + len(test) == len(data)
