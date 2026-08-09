"""Data loading and preprocessing module"""

import json
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and preprocess training data"""

    def __init__(self, max_length: int = 1024):
        self.max_length = max_length

    def load_jsonl(self, file_path: str) -> List[Dict]:
        """Load JSONL file"""
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
        logger.info("Loaded %d samples from %s", len(data), file_path)
        return data

    def validate_format(self, data: List[Dict]) -> List[Dict]:
        """Validate data format and remove invalid entries.

        Records may use the classic ``instruction``/``input``/``output`` schema
        or a ``messages`` list of ``{role, content}`` turns (multi-turn chat).
        """
        from src.data.instructions import normalize_record_instructions

        valid_data = []
        required_fields = ["instruction", "input", "output"]

        for idx, item in enumerate(data):
            if "messages" in item:
                if isinstance(item["messages"], list) and item["messages"]:
                    valid_data.append(item)
                else:
                    logger.warning("Skipping invalid item %d: empty messages", idx)
            elif all(field in item for field in required_fields):
                valid_data.append(normalize_record_instructions(item))
            else:
                logger.warning("Skipping invalid item %d: missing fields", idx)

        logger.info("Valid samples: %d/%d", len(valid_data), len(data))
        return valid_data

    def deduplicate(self, data: List[Dict]) -> List[Dict]:
        """Remove duplicate entries"""
        seen = set()
        unique_data = []

        for item in data:
            key = (item.get("input"), item.get("output"))
            if key not in seen:
                seen.add(key)
                unique_data.append(item)

        logger.info("After dedup: %d/%d samples", len(unique_data), len(data))
        return unique_data

    def split_data(
        self,
        data: List[Dict],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Split data into train/val/test"""
        total = len(data)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)

        train = data[:train_size]
        val = data[train_size : train_size + val_size]
        test = data[train_size + val_size :]

        logger.info("Train: %d, Val: %d, Test: %d", len(train), len(val), len(test))
        return train, val, test


def format_prompt(
    instruction: str,
    input_text: str,
    output_text: str,
    chat_format: str = "gemma",
    system: str | None = None,
) -> str:
    """Format an instruction-following prompt for the model's chat template."""
    from src.data.prompt_format import format_prompt as _format_prompt

    return _format_prompt(instruction, input_text, output_text, chat_format, system)
