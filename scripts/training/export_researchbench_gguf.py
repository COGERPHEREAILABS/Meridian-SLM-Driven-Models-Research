#!/usr/bin/env python3
"""Export a trained ResearchBench LoRA adapter to GGUF (llama.cpp / Ollama)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ADAPTER = ROOT / "results/training/researchbench/final_model"
DEFAULT_OUTPUT = ROOT / "results/training/researchbench/gguf"
DEFAULT_CONFIG = ROOT / "configs/training/researchbench_gpu.yaml"


def _load_env() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _resolve_base_model(adapter_dir: Path) -> str:
    adapter_cfg = adapter_dir / "adapter_config.json"
    if adapter_cfg.exists():
        data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base = data.get("base_model_name_or_path")
        if base:
            return base
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("model", {}).get("name", "Qwen/Qwen2.5-0.5B-Instruct")


def export_gguf(
    adapter_dir: Path,
    output_dir: Path,
    quantization_method: str = "q4_k_m",
    max_seq_length: int = 4096,
    maximum_memory_usage: float = 0.5,
) -> list[str]:
    """Load Unsloth adapter and write GGUF artifact(s). Returns output file paths."""
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for GGUF export. Run on the training machine with venv activated."
        )

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter not found: {adapter_dir}\n"
            "Train first: bash scripts/training/train_researchbench_gpu.sh"
        )

    base_model = _resolve_base_model(adapter_dir)
    logger.info("Loading adapter %s (base: %s)", adapter_dir, base_model)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    if not hasattr(model, "save_pretrained_gguf"):
        raise RuntimeError(
            "Unsloth model missing save_pretrained_gguf. "
            "Update: pip install --upgrade unsloth unsloth-zoo"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Exporting GGUF to %s (quant=%s, max_mem=%.2f)",
        output_dir,
        quantization_method,
        maximum_memory_usage,
    )

    model.save_pretrained_gguf(
        str(output_dir),
        tokenizer,
        quantization_method=quantization_method,
        maximum_memory_usage=maximum_memory_usage,
    )

    gguf_files = sorted(output_dir.glob("*.gguf"))
    if not gguf_files:
        gguf_files = sorted(output_dir.rglob("*.gguf"))

    if not gguf_files:
        raise RuntimeError(
            f"GGUF export finished but no .gguf files found under {output_dir}"
        )

    paths = [str(p) for p in gguf_files]
    for path in paths:
        size_mb = Path(path).stat().st_size / (1024 * 1024)
        logger.info("Wrote %s (%.1f MB)", path, size_mb)
    return paths


def _set_default_config(path: Path) -> None:
    global DEFAULT_CONFIG
    DEFAULT_CONFIG = path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _load_env()

    parser = argparse.ArgumentParser(description="Export ResearchBench adapter to GGUF")
    parser.add_argument(
        "--adapter",
        default=str(DEFAULT_ADAPTER),
        help="Path to trained LoRA adapter (final_model/)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output directory for GGUF files",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Training config for base model + max_seq_length defaults",
    )
    parser.add_argument(
        "--quant",
        default="q4_k_m",
        help="GGUF quantization (q4_k_m, q8_0, f16, fast_quantized, etc.)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Override max_seq_length from config",
    )
    parser.add_argument(
        "--max-memory",
        type=float,
        default=0.5,
        help="GPU memory fraction for export (lower if OOM on 6GB)",
    )
    args = parser.parse_args()

    _set_default_config(Path(args.config))

    max_seq = args.max_seq_length
    if max_seq is None:
        with open(DEFAULT_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        max_seq = cfg.get("model", {}).get("max_seq_length", 4096)

    paths = export_gguf(
        adapter_dir=Path(args.adapter),
        output_dir=Path(args.output),
        quantization_method=args.quant,
        max_seq_length=max_seq,
        maximum_memory_usage=args.max_memory,
    )

    manifest = {
        "adapter": str(args.adapter),
        "output_dir": str(args.output),
        "quantization": args.quant,
        "gguf_files": paths,
    }
    manifest_path = Path(args.output) / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Manifest: %s", manifest_path)
    print("\nGGUF export complete:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
