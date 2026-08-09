"""Tests for training config loading (no GPU / Unsloth required)."""

from pathlib import Path

import yaml

from src.training.trainer import Trainer


def test_training_config_loads():
    path = Path("configs/training/default.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "model" in cfg
    assert "data" in cfg
    trainer = Trainer(cfg)
    assert trainer.config["model"]["name"]
