"""Build Hugging Face datasets from processed JSONL."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.instructions import instruction_for_category
from src.data.loader import DataLoader
from src.data.prompt_format import build_messages_prompt, format_prompt

logger = logging.getLogger(__name__)


def records_to_text(
    records: List[Dict[str, Any]],
    chat_format: str = "gemma",
    system: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Convert JSONL records to a single 'text' field for SFT.

    ``messages``-based records (multi-turn chat) are rendered with every turn;
    classic records use the single user/assistant format.
    """
    rows = []
    for r in records:
        if "messages" in r:
            text = build_messages_prompt(r["messages"], chat_format=chat_format, system=system)
        else:
            instr = instruction_for_category(r.get("category", "proofread"), r.get("instruction"))
            text = format_prompt(
                instr, r["input"], r["output"], chat_format=chat_format, system=system
            )
        rows.append({"text": text})
    return rows


def load_sft_dataset(
    file_path: str,
    max_samples: Optional[int] = None,
    chat_format: str = "gemma",
    system: Optional[str] = None,
):
    """Load JSONL and return a Hugging Face Dataset with a `text` column."""
    from datasets import Dataset

    loader = DataLoader()
    records = loader.load_jsonl(file_path)
    records = loader.validate_format(records)
    if max_samples is not None:
        records = records[:max_samples]
    rows = records_to_text(records, chat_format=chat_format, system=system)
    logger.info("Built dataset with %d rows from %s", len(rows), file_path)
    return Dataset.from_list(rows)


def load_train_val_datasets(
    data_config: Dict[str, Any],
    chat_format: str = "gemma",
    system: Optional[str] = None,
) -> tuple:
    """Load train and optional validation datasets from config `data` section."""
    train_path = data_config.get("train_file", "data/processed/train.jsonl")
    val_path = data_config.get("val_file")
    max_samples = data_config.get("max_samples")

    if not Path(train_path).exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}. Run the data pipeline first."
        )

    train_ds = load_sft_dataset(
        train_path, max_samples=max_samples, chat_format=chat_format, system=system
    )
    val_ds = None
    if val_path and Path(val_path).exists():
        val_ds = load_sft_dataset(
            val_path, max_samples=max_samples, chat_format=chat_format, system=system
        )
    return train_ds, val_ds
