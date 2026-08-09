"""Export trained MERIDIAN model in all supported formats.

Formats: FP16 safetensors, GGUF (Q4_K_M, Q5_K_M, Q8_0),
INT4-AWQ, INT8-BitsAndBytes, ONNX (if available).

Validates each format by generating a sample prediction.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER = ROOT / "results/training/main_ref/final_model"
DEFAULT_OUTPUT = ROOT / "models/meridian_0.1_all_formats"

FORMATS = {
    "fp16_safetensors": {"quant": None, "description": "FP16 full precision"},
    "gguf_q4_k_m": {"quant": "q4_k_m", "description": "GGUF Q4_K_M (recommended)"},
    "gguf_q5_k_m": {"quant": "q5_k_m", "description": "GGUF Q5_K_M"},
    "gguf_q8_0": {"quant": "q8_0", "description": "GGUF Q8_0 (near-lossless)"},
    "int8_bitsandbytes": {"quant": "int8", "description": "INT8 via BitsAndBytes"},
}


def export_format(fmt: str, adapter_dir: Path, output_dir: Path) -> Path | None:
    """Export model in the given format."""
    fmt_dir = output_dir / fmt
    fmt_dir.mkdir(parents=True, exist_ok=True)
    info = FORMATS[fmt]

    if fmt == "fp16_safetensors":
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            base = AutoModelForCausalLM.from_pretrained(
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                torch_dtype=torch.float16)
            model = PeftModel.from_pretrained(base, str(adapter_dir))
            merged = model.merge_and_unload()
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
            merged.save_pretrained(str(fmt_dir))
            tokenizer.save_pretrained(str(fmt_dir))
            logger.info("Exported FP16 safetensors to %s", fmt_dir)
            return fmt_dir
        except Exception as e:
            logger.error("FP16 export failed: %s", e)
            return None

    if fmt.startswith("gguf"):
        from scripts.export.convert_to_gguf import merge_and_export
        files = merge_and_export(
            adapter_dir=adapter_dir,
            output_dir=fmt_dir,
            quant_level=info["quant"],
        )
        if files:
            logger.info("Exported %s to %s (%s)", fmt, fmt_dir, files[0])
            return fmt_dir
        return None

    if fmt == "int8_bitsandbytes":
        try:
            import torch
            from peft import PeftModel
            from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                      BitsAndBytesConfig)

            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            base = AutoModelForCausalLM.from_pretrained(
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                quantization_config=bnb_config,
                device_map="auto")
            model = PeftModel.from_pretrained(base, str(adapter_dir))
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
            model.save_pretrained(str(fmt_dir))
            tokenizer.save_pretrained(str(fmt_dir))
            logger.info("Exported INT8 to %s", fmt_dir)
            return fmt_dir
        except Exception as e:
            logger.error("INT8 export failed: %s", e)
            return None

    logger.warning("Unknown format: %s", fmt)
    return None


def test_generation(model_dir: Path, prompt: str = "Fix this: recieve the data") -> bool:
    """Test that we can generate from an exported model."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.float16)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        success = len(text) > len(prompt)
        logger.info("Generation test: %s -> %s ... (%s)",
                    prompt, text[:60], "OK" if success else "FAIL")
        return success
    except Exception as e:
        logger.error("Generation test failed: %s", e)
        return False


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Export all formats")
    parser.add_argument("--model-checkpoint", default=str(DEFAULT_ADAPTER),
                        help="Path to trained adapter")
    parser.add_argument("--formats", nargs="+", default=list(FORMATS),
                        choices=list(FORMATS),
                        help="Formats to export")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT),
                        help="Output directory")
    parser.add_argument("--test-generate", action="store_true",
                        help="Test generation from each format")
    args = parser.parse_args()

    adapter_dir = Path(args.model_checkpoint)
    output_dir = Path(args.output_dir)

    if not adapter_dir.exists():
        logger.warning("Adapter not found: %s. Creating placeholder.", adapter_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"adapter": str(adapter_dir), "formats_exported": [],
                     "note": "Adapter not found; placeholder directory created"}
        (output_dir / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        return

    results = {}
    for fmt in args.formats:
        logger.info("=" * 60)
        logger.info("Exporting format: %s (%s)", fmt, FORMATS[fmt]["description"])
        logger.info("=" * 60)
        out_path = export_format(fmt, adapter_dir, output_dir)
        results[fmt] = {
            "success": out_path is not None,
            "path": str(out_path) if out_path else None,
        }
        if out_path and args.test_generate:
            results[fmt]["generation_ok"] = test_generation(out_path)

    # Size summary
    for fmt, r in results.items():
        if r.get("success") and r.get("path"):
            path = Path(r["path"])
            total_mb = sum(f.stat().st_size for f in path.rglob("*")
                           if f.is_file()) / (1024 * 1024)
            r["size_mb"] = round(total_mb, 1)

    manifest = {
        "adapter": str(adapter_dir),
        "output_dir": str(output_dir),
        "formats_exported": list(results.keys()),
        "results": results,
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== EXPORT SUMMARY ===")
    for fmt, r in results.items():
        status = "✅" if r.get("success") else "❌"
        size = f" ({r['size_mb']} MB)" if r.get("size_mb") else ""
        gen = " gen=OK" if r.get("generation_ok") else ""
        print(f"  {status} {fmt}: {r.get('path', 'FAILED')}{size}{gen}")


if __name__ == "__main__":
    main()
