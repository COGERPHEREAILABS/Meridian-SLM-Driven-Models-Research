"""Load adapters and generate proofreading / LaTeX corrections."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.prompt_format import extract_assistant_response as extract_response
from src.data.prompt_format import (
    has_thinking_blocks,
    select_chat_format,
)

logger = logging.getLogger(__name__)


def build_user_prompt(
    instruction: str,
    input_text: str,
    chat_format: str = "gemma",
    system: str | None = None,
) -> str:
    """Prompt through assistant turn opener (generation continues from here)."""
    from src.data.prompt_format import build_user_prompt as _build

    return _build(instruction, input_text, chat_format=chat_format, system=system)


class ModelPredictor:
    """Generate corrections from a local checkpoint or base HF model."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        device: str = "auto",
        chat_format: str = "auto",
        system_prompt: Optional[str] = None,
    ):
        self.model_path = Path(model_path) if model_path else None
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.device = device
        self.chat_format = chat_format
        self.system_prompt = system_prompt
        self.model = None
        self.tokenizer = None
        self._loaded = False
        self._dev_model = False

    def load(self) -> None:
        if self._loaded:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.model_path and self.model_path.exists():
            adapter_config = self.model_path / "adapter_config.json"
            if adapter_config.exists():
                from peft import PeftModel

                cfg = __import__("json").loads(adapter_config.read_text(encoding="utf-8"))
                base = self.base_model or cfg.get("base_model_name_or_path")
                if not base:
                    base = "sshleifer/tiny-gpt2"
                logger.info("Loading base %s + adapter %s", base, self.model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
                base_model = AutoModelForCausalLM.from_pretrained(
                    base,
                    torch_dtype=torch.float32 if not torch.cuda.is_available() else torch.float16,
                )
                self.model = PeftModel.from_pretrained(base_model, str(self.model_path))
                self._dev_model = "tiny-gpt2" in base
            else:
                logger.info("Loading full model from %s", self.model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path),
                    torch_dtype=torch.float32 if not torch.cuda.is_available() else torch.float16,
                )
        elif self.base_model:
            logger.info("Loading base model only (E0-style): %s", self.base_model)
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.float32 if not torch.cuda.is_available() else torch.float16,
            )
            self._dev_model = "tiny-gpt2" in self.base_model
        else:
            raise FileNotFoundError(
                "No model_path or base_model. Train with train.py or pass --model-path."
            )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.chat_format == "auto":
            self.chat_format = select_chat_format(self.base_model or str(self.model_path))

        if self.device == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = self.device
        self.model.to(dev)
        self.model.eval()
        self._device = dev
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def correct_record(self, record: Dict[str, Any]) -> str:
        """Generate corrected text for one JSONL record."""
        pred, _ = self.correct_record_meta(record)
        return pred

    def correct_record_meta(self, record: Dict[str, Any]) -> tuple[str, dict]:
        """Generate a correction and return ``(prediction, meta)``.

        ``meta`` contains ``used_thinking`` (Qwen3 thinking markers present in
        the raw generation) and ``raw_generation``.
        """
        self.load()
        import torch

        from src.data.prompt_format import split_sft

        prompt, _ = split_sft(
            record,
            chat_format=self.chat_format,
            system=self.system_prompt,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self._device)

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            gen_kwargs.update(
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
            )
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)

        decoded = self.tokenizer.decode(out[0], skip_special_tokens=False)
        clean = extract_response(decoded, self.chat_format)
        meta = {"used_thinking": has_thinking_blocks(decoded), "raw_generation": decoded}
        return clean, meta

    def generate_batch(
        self,
        records: List[Dict[str, Any]],
        *,
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return records with `prediction` field added."""
        iterator = records
        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(records, desc="Generating")
            except ImportError:
                pass

        results = []
        for row in iterator:
            pred, meta = self.correct_record_meta(row)
            results.append({**row, "prediction": pred, "used_thinking": meta["used_thinking"]})
        return results

    def benchmark_speed(
        self,
        records: List[Dict[str, Any]],
        *,
        max_samples: int = 5,
    ) -> float:
        """Return approximate tokens per second on a short subset."""
        self.load()
        subset = records[:max_samples]
        if not subset:
            return 0.0

        total_tokens = 0
        start = time.perf_counter()
        for row in subset:
            pred = self.correct_record(row)
            total_tokens += len(pred.split())
        elapsed = time.perf_counter() - start
        if elapsed <= 0:
            return 0.0
        return round(total_tokens / elapsed, 2)


def resolve_default_model_path() -> Optional[Path]:
    """Return the first available trained adapter on disk."""
    candidates = [
        Path("results/training/final_model"),
        Path("results/training/cpu_dev/final_model"),
        Path("models/final/meridian_adapter"),
    ]
    for path in candidates:
        if path.exists() and (
            (path / "config.json").exists() or (path / "adapter_config.json").exists()
        ):
            return path
    return None
