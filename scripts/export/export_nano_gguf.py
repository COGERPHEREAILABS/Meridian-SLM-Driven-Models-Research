#!/usr/bin/env python3
"""Export a trained Meridian Nano LoRA adapter to GGUF (llama.cpp / Ollama).

NOTE (critical): ``unsloth.save_pretrained_gguf`` writes a corrupted tokenizer
into the GGUF (embeds the Qwen3-0.6B-Instruct vocab incl. thinking tokens and
marks ``<|im_start|>``/``<|im_end|>`` as NORMAL instead of CONTROL). The
resulting model generates degraded text (e.g. "prindexnt(x)"). This script
therefore performs the merge only; the final GGUF MUST be produced with the
canonical llama.cpp converter + quantizer:

  git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama-cpp
  PYTHONPATH=/tmp/llama-cpp/gguf-py python /tmp/llama-cpp/convert_hf_to_gguf.py \
      results/training/main_nano/merged --outfile /tmp/nano.F16.gguf --outtype f16
  /tmp/llama-cpp/build/bin/llama-quantize /tmp/nano.F16.gguf \
      results/training/main_nano/merged_gguf/merged.Q8_0.gguf Q8_0

Then serve with the Modelfile in models/meridian_nano_gguf/Modelfile
(repeat_penalty MUST be 1.0; 1.3 corrupts generation).

Runs under the unsloth venv (never the system python):
  bash bootstrap_venv.sh  # once
  source venv/bin/activate
  PYTHONPATH=. python scripts/export/export_nano_gguf.py \
      --adapter results/training/main_nano/final_model \
      --output results/training/main_nano/gguf
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ADAPTER = ROOT / "results/training/main_nano/final_model"
DEFAULT_OUTPUT = ROOT / "results/training/main_nano/gguf"
DEFAULT_CONFIG = ROOT / "configs/training/meridian_nano.yaml"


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
    return cfg.get("model", {}).get("name", "Qwen/Qwen3-0.6B-Instruct")


def export_gguf(
    adapter_dir: Path,
    output_dir: Path,
    quantization_method: str = "q4_k_m",
    max_seq_length: int = 2048,
    maximum_memory_usage: float = 0.5,
) -> list[str]:
    """Load Unsloth adapter and write GGUF artifact(s). Returns output file paths."""
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for GGUF export. Run in the unsloth venv on the " "training machine."
        )

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter not found: {adapter_dir}\n"
            "Train first: "
            "PYTHONPATH=. python scripts/evaluation/run_nano_campaign.py --only main_nano"
        )

    base_model = _resolve_base_model(adapter_dir)
    logger.info("Loading adapter %s (base: %s)", adapter_dir, base_model)

    # Merge the raw-PEFT adapter into the base checkpoint first. Passing the
    # raw adapter dir straight to FastLanguageModel.from_pretrained does NOT
    # reliably merge the LoRA (observed: GGUF contained the unadapted base and
    # generated degenerate output). Merging with PeftModel first guarantees the
    # adapter weights are baked into the exported GGUF.
    from peft import PeftModel

    merged_dir = adapter_dir.parent / "merged"
    if not (merged_dir / "model.safetensors").exists():
        logger.info("Merging adapter into base (PeftModel.merge_and_unload) -> %s", merged_dir)
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(base_model)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.float16
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
        model.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        logger.info("Merged model saved to %s", merged_dir)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(merged_dir),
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
        for sibling in output_dir.parent.glob("*_gguf"):
            gguf_files = sorted(sibling.rglob("*.gguf"))
            if gguf_files:
                break

    if not gguf_files:
        raise RuntimeError(f"GGUF export finished but no .gguf files found under {output_dir}")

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

    parser = argparse.ArgumentParser(description="Export Meridian Nano adapter to GGUF")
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
        max_seq = cfg.get("model", {}).get("max_seq_length", 2048)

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
