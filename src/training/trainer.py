"""LoRA fine-tuning with Unsloth and TRL SFTTrainer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


class Trainer:
    """Config-driven supervised fine-tuning for MERIDIAN."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._use_cpu_dev = bool(config.get("cpu_dev", False))

    def _load_model_peft_cpu(self):
        """Development training on CPU using a small Hugging Face model."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        mcfg = self.config["model"]
        name = mcfg.get("dev_model_name", "sshleifer/tiny-gpt2")
        logger.warning(
            "CPU development mode: using %s. For production, train with "
            "SmolLM2-135M or Qwen3-0.6B on a CUDA GPU.",
            name,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=torch.float32,
        )
        lcfg = self.config["lora"]
        peft_config = LoraConfig(
            r=lcfg.get("r", 8),
            lora_alpha=lcfg.get("lora_alpha", 16),
            target_modules=lcfg.get("dev_target_modules", ["c_attn"]),
            lora_dropout=lcfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, peft_config)
        return self.model, self.tokenizer

    def _load_model(self):
        import os

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU detected. Unsloth fine-tuning requires an NVIDIA GPU. "
                "Use scripts/training/train.py --cpu-dev for a local pipeline check, "
                "or train on Colab/cloud with configs/training/default.yaml."
            )
        os.environ.setdefault("UNSLOTH_ALLOW_CPU", "0")
        from unsloth import FastLanguageModel

        mcfg = self.config["model"]
        name = mcfg["name"]
        max_seq = mcfg.get("max_seq_length", 1024)
        load_4bit = mcfg.get("load_in_4bit", True)

        logger.info("Loading model %s (4bit=%s)", name, load_4bit)
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=name,
            max_seq_length=max_seq,
            dtype=torch.float16,
            load_in_4bit=load_4bit,
        )
        return self.model, self.tokenizer

    def _apply_lora(self):
        from unsloth import FastLanguageModel

        lcfg = self.config["lora"]
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lcfg.get("r", 16),
            lora_alpha=lcfg.get("lora_alpha", 32),
            target_modules=lcfg.get("target_modules", ["q_proj", "v_proj"]),
            lora_dropout=lcfg.get("lora_dropout", 0.05),
            bias=lcfg.get("bias", "none"),
            use_gradient_checkpointing="unsloth",
            random_state=self.config.get("reproducibility", {}).get("seed", 42),
        )
        return self.model

    def _build_trainer(self, train_dataset, eval_dataset=None):
        import torch
        from trl import SFTConfig, SFTTrainer

        tcfg = self.config["training"]
        mcfg = self.config["model"]
        max_len = mcfg.get("max_seq_length", 1024)

        optim = tcfg.get("optim", "paged_adamw_8bit")
        if self._use_cpu_dev:
            optim = "adamw_torch"

        training_args = SFTConfig(
            output_dir=tcfg.get("output_dir", "./results/training"),
            num_train_epochs=tcfg.get("num_train_epochs", 3),
            per_device_train_batch_size=tcfg.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=tcfg.get("per_device_eval_batch_size", 8),
            gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 2),
            learning_rate=tcfg.get("learning_rate", 2e-4),
            weight_decay=tcfg.get("weight_decay", 0.01),
            max_grad_norm=tcfg.get("max_grad_norm", 1.0),
            warmup_steps=tcfg.get("warmup_steps", 100),
            logging_steps=tcfg.get("logging_steps", 50),
            eval_steps=tcfg.get("eval_steps", 500) if eval_dataset else None,
            save_steps=tcfg.get("save_steps", 500),
            save_total_limit=tcfg.get("save_total_limit", 3),
            optim=optim,
            eval_strategy="steps" if eval_dataset else "no",
            fp16=torch.cuda.is_available() and not self._use_cpu_dev,
            use_cpu=self._use_cpu_dev,
            seed=self.config.get("reproducibility", {}).get("seed", 42),
            report_to=["wandb"] if self.config.get("logging", {}).get("use_wandb") else [],
            dataset_text_field="text",
            max_length=max_len,
        )

        return SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
        )

    def train(self) -> Path:
        """Run training and save adapter weights to final_model/."""
        from src.data.dataset import load_train_val_datasets

        if self._use_cpu_dev:
            self._load_model_peft_cpu()
        else:
            self._load_model()
            self._apply_lora()

        train_ds, val_ds = load_train_val_datasets(self.config.get("data", {}))
        if len(train_ds) == 0:
            raise ValueError("Training dataset is empty.")

        hf_trainer = self._build_trainer(train_ds, val_ds)
        logger.info("Starting training on %d samples", len(train_ds))
        hf_trainer.train()

        out_dir = Path(self.config["training"].get("output_dir", "./results/training"))
        final_dir = out_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(str(final_dir))
        self.tokenizer.save_pretrained(str(final_dir))
        logger.info("Saved model to %s", final_dir)
        return final_dir
