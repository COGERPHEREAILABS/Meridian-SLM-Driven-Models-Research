"""Merge, validate, and split raw JSONL into train/val/test."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.data.loader import DataLoader
from src.utils.latex_check import category_latex_fraction

logger = logging.getLogger(__name__)


class DatasetProcessor:
    """End-to-end processing from raw JSONL files to processed splits."""

    def __init__(
        self,
        min_length: int = 10,
        max_length: int = 1024,
        deduplicate: bool = True,
        validate_format: bool = True,
        seed: int = 42,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.deduplicate = deduplicate
        self.validate_format = validate_format
        self.seed = seed
        self._loader = DataLoader(max_length=max_length)

    def load_jsonl_files(self, input_dir: Path) -> List[Dict[str, Any]]:
        """Load all *.jsonl from a directory (excluding example files)."""
        data: List[Dict[str, Any]] = []
        if not input_dir.exists():
            logger.warning("Input directory does not exist: %s", input_dir)
            return data

        skip_names = {
            "latex_holdout.jsonl",
            "good_samples.jsonl",
            "latex_test_holdout.jsonl",
        }
        for path in sorted(input_dir.glob("*.jsonl")):
            if path.name.endswith(".example.jsonl") or path.name in skip_names:
                continue
            chunk = self._loader.load_jsonl(str(path))
            for item in chunk:
                item.setdefault("source", path.stem)
            data.extend(chunk)
            logger.info("Merged %d rows from %s", len(chunk), path.name)
        return data

    def filter_identical_io(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop rows where input equals output (no correction signal)."""
        kept = []
        for item in data:
            if str(item.get("input", "")).strip() != str(item.get("output", "")).strip():
                kept.append(item)
        dropped = len(data) - len(kept)
        if dropped:
            logger.info("Dropped %d identical input/output pairs", dropped)
        return kept

    def filter_by_length(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop samples where input or output is too short/long."""
        kept = []
        for item in data:
            inp = str(item.get("input", ""))
            out = str(item.get("output", ""))
            if (
                self.min_length <= len(inp) <= self.max_length
                and self.min_length <= len(out) <= self.max_length
            ):
                kept.append(item)
        logger.info("Length filter: %d/%d kept", len(kept), len(data))
        return kept

    def process(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate, deduplicate, and length-filter."""
        if self.validate_format:
            data = self._loader.validate_format(data)
        if self.deduplicate:
            data = self._loader.deduplicate(data)
        data = self.filter_identical_io(data)
        data = self.filter_by_length(data)
        return data

    def split_data(
        self,
        data: List[Dict[str, Any]],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        stratify: bool = True,
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Shuffle and split; optional stratification by category."""
        import random

        rng = random.Random(self.seed)
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

        if stratify and any("category" in d for d in data):
            return self._stratified_split(data, train_ratio, val_ratio, test_ratio, rng)
        shuffled = data.copy()
        rng.shuffle(shuffled)
        return self._loader.split_data(shuffled, train_ratio, val_ratio, test_ratio)

    def _stratified_split(
        self,
        data: List[Dict[str, Any]],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        rng,
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        by_cat: Dict[str, List[Dict]] = defaultdict(list)
        for item in data:
            by_cat[item.get("category", "default")].append(item)

        train, val, test = [], [], []
        for items in by_cat.values():
            rng.shuffle(items)
            n = len(items)
            t_end = int(n * train_ratio)
            v_end = t_end + int(n * val_ratio)
            train.extend(items[:t_end])
            val.extend(items[t_end:v_end])
            test.extend(items[v_end:])
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        logger.info(
            "Stratified split — train: %d, val: %d, test: %d", len(train), len(val), len(test)
        )
        return train, val, test

    @staticmethod
    def write_jsonl(data: List[Dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info("Wrote %d samples to %s", len(data), path)

    def run_pipeline(
        self,
        input_dir: Path,
        output_dir: Path,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        stratify: bool = True,
    ) -> Dict[str, int]:
        """Load raw → process → split → write train/val/test.jsonl."""
        raw = self.load_jsonl_files(input_dir)
        if not raw:
            raise FileNotFoundError(
                f"No JSONL data found in {input_dir}. Run collection scripts first."
            )
        processed = self.process(raw)
        if not processed:
            raise ValueError("No valid samples after processing.")

        train, val, test = self.split_data(
            processed, train_ratio, val_ratio, test_ratio, stratify=stratify
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        self.write_jsonl(processed, output_dir / "all.jsonl")
        self.write_jsonl(train, output_dir / "train.jsonl")
        self.write_jsonl(val, output_dir / "val.jsonl")
        self.write_jsonl(test, output_dir / "test.jsonl")

        stats = {
            "raw": len(raw),
            "processed": len(processed),
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "latex_percent": {
                "processed": category_latex_fraction(processed),
                "train": category_latex_fraction(train),
                "val": category_latex_fraction(val),
                "test": category_latex_fraction(test),
            },
        }
        logger.info(
            "LaTeX %% in train split: %s",
            stats["latex_percent"]["train"],
        )
        with open(output_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        return stats
