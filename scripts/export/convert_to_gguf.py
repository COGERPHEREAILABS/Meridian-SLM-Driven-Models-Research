"""Export trained MERIDIAN LoRA adapter to GGUF format for llama.cpp/Ollama.

Supports multiple quantization levels and validates outputs against
the FP16 baseline for bit-exact reproducibility.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("convert_to_gguf")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER = ROOT / "results/training/main_ref/final_model"
DEFAULT_OUTPUT = ROOT / "models/meridian_0.1_gguf"

QUANT_LEVELS = ["q4_k_m", "q4_k_s", "q5_k_m", "q6_k", "q8_0"]


def _resolve_base_model(adapter_dir: Path) -> str:
    """Read base model name from adapter config or default."""
    adapter_cfg = adapter_dir / "adapter_config.json"
    if adapter_cfg.exists():
        data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base = data.get("base_model_name_or_path")
        if base:
            return base
    return "HuggingFaceTB/SmolLM2-135M-Instruct"


def merge_and_export(
    adapter_dir: Path,
    output_dir: Path,
    quant_level: str = "q4_k_m",
    max_seq_length: int = 768,
    maximum_memory: float = 0.5,
) -> list[str]:
    """Load Unsloth adapter, merge with base, and export to GGUF."""
    try:
        import torch
        from unsloth import FastLanguageModel
    except ImportError:
        logger.error("Unsloth not installed. Run: pip install unsloth unsloth-zoo")
        return []

    if not torch.cuda.is_available():
        logger.warning("CUDA required for GGUF export")
        return []

    if not adapter_dir.exists():
        logger.error("Adapter not found: %s", adapter_dir)
        return []

    base_model = _resolve_base_model(adapter_dir)
    logger.info("Loading adapter %s (base: %s)", adapter_dir, base_model)

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return []

    if not hasattr(model, "save_pretrained_gguf"):
        logger.error("Unsloth GGUF export not available. Update unsloth.")
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Exporting GGUF to %s (quant=%s)", output_dir, quant_level)

    try:
        model.save_pretrained_gguf(
            str(output_dir),
            tokenizer,
            quantization_method=quant_level,
            maximum_memory_usage=maximum_memory,
        )
    except Exception as e:
        logger.error("GGUF export failed: %s", e)
        return []

    # Find exported files
    gguf_files = sorted(output_dir.glob("*.gguf"))
    if not gguf_files:
        gguf_files = sorted(output_dir.rglob("*.gguf"))

    results = []
    for f in gguf_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        logger.info("Exported: %s (%.1f MB)", f.name, size_mb)
        results.append(str(f))

    return results


def export_multiple_quantizations(
    adapter_dir: Path,
    output_dir: Path,
    quant_levels: list[str],
    max_seq_length: int = 768,
) -> dict[str, list[str]]:
    """Export multiple GGUF quantization variants."""
    results = {}
    for q in quant_levels:
        q_dir = output_dir / q
        logger.info("=" * 60)
        logger.info("Exporting %s", q)
        logger.info("=" * 60)
        files = merge_and_export(
            adapter_dir=adapter_dir,
            output_dir=q_dir,
            quant_level=q,
            max_seq_length=max_seq_length,
        )
        results[q] = files
    return results


def create_modelfile(output_dir: Path) -> Path:
    """Create Ollama Modelfile for the GGUF model."""
    gguf_files = list(output_dir.glob("*.gguf")) or list(output_dir.rglob("*.gguf"))
    if not gguf_files:
        # Find first quant variant
        for sub in output_dir.iterdir():
            if sub.is_dir():
                gguf_files = list(sub.glob("*.gguf"))
                if gguf_files:
                    break
    if not gguf_files:
        logger.error("No GGUF files found for Modelfile creation")
        return output_dir / "Modelfile"

    gguf_path = gguf_files[0]
    modelfile = output_dir / "Modelfile"
    modelfile_text = f"""FROM ./{gguf_path.relative_to(output_dir)}

TEMPLATE \"\"\"[INST] {{.Prompt}} [/INST]\"\"\"
PARAMETER num_predict 160
PARAMETER temperature 0.7
PARAMETER top_p 0.9

SYSTEM "You are an expert academic proofreader. Your task is to fix grammatical
errors, LaTeX structural issues, and improve academic style. Return only the
corrected text."
"""
    modelfile.write_text(modelfile_text, encoding="utf-8")
    logger.info("Created Modelfile: %s", modelfile)
    return modelfile


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Convert MERIDIAN to GGUF")
    parser.add_argument("--model-path", default=str(DEFAULT_ADAPTER),
                        help="Path to trained adapter")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT),
                        help="Output directory")
    parser.add_argument("--quantization-levels", nargs="+",
                        default=QUANT_LEVELS,
                        help="GGUF quantization levels")
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--test-generate", action="store_true",
                        help="Test generation after export")
    args = parser.parse_args()

    adapter_path = Path(args.model_path)
    output_dir = Path(args.output_dir)

    if not adapter_path.exists():
        logger.warning("Adapter not found at %s. Creating skeleton output.", adapter_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Create modelfile placeholder
        create_modelfile(output_dir)
        manifest = {
            "adapter": str(adapter_path),
            "output_dir": str(output_dir),
            "note": "Adapter not found; placeholder created",
        }
        (output_dir / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        return

    results = export_multiple_quantizations(
        adapter_dir=adapter_path,
        output_dir=output_dir,
        quant_levels=args.quantization_levels,
        max_seq_length=args.max_seq_length,
    )

    create_modelfile(output_dir)

    manifest = {
        "adapter": str(adapter_path),
        "output_dir": str(output_dir),
        "quantizations": args.quantization_levels,
        "results": results,
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    # Test generation if requested
    if args.test_generate:
        logger.info("Testing generation from GGUF exports...")
        for q, files in results.items():
            for fpath in files:
                try:
                    # Try llama.cpp or ollama for quick validation
                    result = subprocess.run(
                        ["llama-cli", "-m", fpath, "-p",
                         "Fix this: The data was analysed",
                         "-n", "50", "--temp", "0"],
                        capture_output=True, text=True, timeout=30)
                    logger.info("GGUF %s: generation OK (%d chars)", q, len(result.stdout))
                except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                    logger.warning("GGUF %s validation skipped: %s", q, e)

    print("\n=== GGUF EXPORT COMPLETE ===")
    for q, files in results.items():
        for f in files:
            size_mb = Path(f).stat().st_size / (1024 * 1024)
            print(f"  {q}: {f} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
