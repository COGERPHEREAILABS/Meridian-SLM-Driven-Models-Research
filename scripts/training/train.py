#!/usr/bin/env python3
"""Fine-tune Gemma with LoRA using YAML configuration."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import yaml

from src.training.trainer import Trainer

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="MERIDIAN 0.1 fine-tuning")
    parser.add_argument("--config", default="configs/training/default.yaml",
                        help="YAML config (use configs/training/gpu_local.yaml on 6 GB GPU)")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument(
        "--cpu-dev",
        action="store_true",
        help=(
            "Run a short CPU training job with a tiny model to verify the pipeline. "
            "Production training uses Qwen2.5-0.5B on a CUDA GPU."
        ),
    )
    args = parser.parse_args()

    config_path = ROOT / args.config
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.use_wandb:
        config.setdefault("logging", {})["use_wandb"] = True
        os.environ.setdefault(
            "WANDB_PROJECT",
            config["logging"].get("project_name", "meridian0-1"),
        )

    if args.cpu_dev:
        config["cpu_dev"] = True
        config.setdefault("model", {})["dev_model_name"] = "sshleifer/tiny-gpt2"
        mcfg = config.setdefault("model", {})
        mcfg["max_seq_length"] = min(mcfg.get("max_seq_length", 1024), 1024)
        config.setdefault("lora", {})["dev_target_modules"] = ["c_attn"]
        config.setdefault("data", {})["max_samples"] = 4
        config.setdefault("training", {})["num_train_epochs"] = 1
        config["training"]["per_device_train_batch_size"] = 1
        config["training"]["warmup_steps"] = 0
        config["training"]["output_dir"] = "./results/training/cpu_dev"
        config["training"]["optim"] = "adamw_torch"

    trainer = Trainer(config)
    final_path = trainer.train()
    logger.info("Training complete. Model at: %s", final_path)


if __name__ == "__main__":
    main()
