"""Model loading and initialization"""

import logging
from typing import Tuple

import torch
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def load_model(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    max_seq_length: int = 768,
    load_in_4bit: bool = True,
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    """Load model and tokenizer with Unsloth optimization."""

    from unsloth import FastLanguageModel

    logger.info("Loading model: %s", model_name)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.float16,
        load_in_4bit=load_in_4bit,
    )

    logger.info("Model loaded. Device: %s", next(model.parameters()).device)
    return model, tokenizer


def setup_lora(
    model: torch.nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    target_modules: list = None,
    lora_dropout: float = 0.05,
) -> torch.nn.Module:
    """Setup LoRA for efficient fine-tuning."""

    from unsloth import FastLanguageModel

    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    logger.info("Setting up LoRA with rank=%d, alpha=%d", r, lora_alpha)

    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    return model
