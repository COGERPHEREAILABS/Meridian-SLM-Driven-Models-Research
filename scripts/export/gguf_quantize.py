"""Quantize a FP16 GGUF model to Q4_K, Q5_K, Q8_0 using gguf library."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("gguf_quantize")

# Add llama.cpp's gguf-py to path
LLAMA_CPP_DIR = Path("/tmp/llama-cpp/llama.cpp-master")
sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402
from gguf.quants import quantize  # noqa: E402


def quantize_gguf(
    input_path: Path,
    output_path: Path,
    quant_type: GGMLQuantizationType,
) -> None:
    """Quantize a GGUF file from FP16 to the target type."""
    logger.info("Loading %s", input_path)
    reader = GGUFReader(str(input_path))

    writer = GGUFWriter(str(output_path), "meridian-0.1")

    # Copy metadata (non-tensor headers)
    for key in reader.fields:
        field = reader.fields[key]
        val = field.value
        if isinstance(val, list):
            writer.add_array(key, val)
        elif isinstance(val, (int, float, bool, str)):
            writer.add_key_value(key, val)
        elif isinstance(val, bytes):
            writer.add_key_value(key, val)
        else:
            logger.warning("Skipping metadata %s (type=%s)", key, type(val).__name__)

    # Copy tokenizer
    if reader.tokenizer_list is not None:
        writer.add_tokenizer_from_reader(reader)

    # Quantize and copy tensors
    n_quantized = 0
    n_skipped = 0
    for tensor in reader.tensors:
        name = tensor.name
        data = tensor.data

        # Skip non-weight tensors (keep as FP16)
        if any(skip in name for skip in ["norm", "rotary"]):
            writer.add_tensor(name, data, GGMLQuantizationType.F16)
            n_skipped += 1
            continue

        # Quantize
        logger.info("Quantizing %s (%s, shape=%s)", name, tensor.dtype.name, tensor.shape)
        qdata = quantize(data, quant_type)
        writer.add_tensor(name, qdata, quant_type)
        n_quantized += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    input_size = input_path.stat().st_size / (1024 * 1024)
    output_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Done: %s -> %s (%.0f MB -> %.0f MB, %.0f%%), %d quantized, %d skipped",
        input_path.name, output_path.name, input_size, output_size,
        100 * output_size / input_size, n_quantized, n_skipped,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize GGUF model")
    parser.add_argument("--input", default="models/meridian_0.1_fp16_merged/meridian-0.1.fp16.gguf")
    parser.add_argument("--output-dir", default="models/meridian_0.1_gguf")
    parser.add_argument("--quant-types", nargs="+",
                        default=["Q4_K", "Q5_K", "Q8_0"],
                        help="Quantization types to produce")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    type_map = {
        "Q4_K": GGMLQuantizationType.Q4_K,
        "Q5_K": GGMLQuantizationType.Q5_K,
        "Q8_0": GGMLQuantizationType.Q8_0,
    }

    results = {}
    for qt_name in args.quant_types:
        qt = type_map.get(qt_name)
        if qt is None:
            logger.error("Unknown quant type: %s", qt_name)
            continue

        out_path = output_dir / f"meridian-0.1.{qt_name.lower()}.gguf"
        logger.info("=" * 60)
        logger.info("Quantizing to %s -> %s", qt_name, out_path)
        logger.info("=" * 60)
        try:
            quantize_gguf(input_path, out_path, qt)
            size_mb = out_path.stat().st_size / (1024 * 1024)
            results[qt_name] = {"path": str(out_path), "size_mb": round(size_mb, 1)}
        except Exception as e:
            logger.error("Quantization failed for %s: %s", qt_name, e)
            import traceback
            traceback.print_exc()
            results[qt_name] = {"error": str(e)}

    print("\n=== QUANTIZATION SUMMARY ===")
    for name, r in results.items():
        if "error" in r:
            print(f"  ❌ {name}: {r['error']}")
        else:
            print(f"  ✅ {name}: {r['path']} ({r['size_mb']} MB)")

    manifest = output_dir / "export_manifest.json"
    manifest.write_text(json.dumps({
        "input": str(input_path),
        "output_dir": str(output_dir),
        "results": results,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
