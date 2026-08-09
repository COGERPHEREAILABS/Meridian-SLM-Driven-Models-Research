"""Package MERIDIAN 0.1 for release to GitHub, HuggingFace, and Ollama.

Produces:
  - GitHub release archive with code + artifacts
  - HuggingFace model card + weights
  - Ollama modelfile + GGUF symlinks
  - Deployment documentation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("package_release")

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v1.0"


def package_github_release(
    gguf_dir: Path,
    output_dir: Path,
    version: str = VERSION,
) -> Path:
    """Create GitHub release bundle with code + artifacts."""
    release_dir = output_dir / f"meridian-0.1-{version}-github"
    release_dir.mkdir(parents=True, exist_ok=True)

    # Copy GGUF manifests
    manifest_src = gguf_dir / "export_manifest.json"
    if manifest_src.exists():
        shutil.copy2(manifest_src, release_dir / "gguf_manifest.json")

    # Copy experiment summaries
    exp_dir = ROOT / "results/experiments"
    summaries = list(exp_dir.glob("*_summary.json")) + list(exp_dir.glob("*/*_summary.json"))
    for s in summaries:
        shutil.copy2(s, release_dir / s.name)

    # Copy key scripts
    scripts_to_copy = [
        "scripts/evaluation/run_reference_campaign.py",
        "scripts/export/convert_to_gguf.py",
        "scripts/deployment/test_gguf_runtimes.py",
        "scripts/evaluation/run_baseline_campaign.py",
        "scripts/training/curriculum_learning_ablation.py",
    ]
    for script in scripts_to_copy:
        src = ROOT / script
        if src.exists():
            dst = release_dir / "scripts" / src.relative_to(ROOT / "scripts")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # Copy configs
    configs = list((ROOT / "configs/training").glob("*.yaml"))
    for c in configs:
        shutil.copy2(c, release_dir / "configs" / c.name)

    # Create README
    readme = release_dir / "README.md"
    readme.write_text(f"""# MERIDIAN 0.1 Release {version}

## Contents
- GGUF export manifest
- Experiment summary files ({len(summaries)} files)
- Core scripts (training, evaluation, export, deployment)
- Training configs

## Quick Start
```bash
# Pull from Ollama
ollama pull cogerphere/meridian-0.1

# Or run with llama.cpp
/path/to/llama-cli -m meridian-0.1.Q4_K_M.gguf -p "Fix this: recieve the data"

# Reproduce experiments
pip install -r requirements.lock
PYTHONPATH=. python scripts/evaluation/run_reference_campaign.py \\
    --config configs/training/reference_gpu.yaml
```
""")

    # Create archive
    archive_name = output_dir / f"meridian-0.1-{version}-github"
    shutil.make_archive(str(archive_name), "zip", release_dir)
    logger.info("Created GitHub release: %s.zip", archive_name)

    return release_dir


def package_huggingface(
    gguf_dir: Path,
    output_dir: Path,
    version: str = VERSION,
) -> Path:
    """Create HuggingFace model card + weight stubs."""
    hf_dir = output_dir / f"meridian-0.1-{version}-huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)

    # Create model card
    card = hf_dir / "README.md"
    card.write_text("""---
language: en
license: mit
library_name: transformers
tags:
- meridian
- academic-proofreading
- latex
- peft
- lora
datasets:
- meridian-ac
---

# MERIDIAN 0.1

LoRA fine-tuned SmolLM2-135M-Instruct for LaTeX-aware academic proofreading.

## Model Details

- **Base model:** HuggingFaceTB/SmolLM2-135M-Instruct
- **Adapter:** LoRA r=16, alpha=32, dropout=0.05
- **Training data:** 544 pairs (60.7% LaTeX repair, 23.4% proofread, 16.0% academic)
- **Metrics:** ROUGE-L 0.660, LaTeX validity 76.2% (LaTeX subset)
- **Hardware:** NVIDIA RTX 3050 6GB Laptop GPU
- **Seed:** 42

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
model = PeftModel.from_pretrained(base, "cogerphere/meridian-0.1")
tokenizer = AutoTokenizer.from_pretrained("cogerphere/meridian-0.1")
```

## GGUF Variants

Available in `cogerphere/meridian-0.1-gguf`:
- Q4_K_M (60 MB, recommended)
- Q4_K_S (58 MB, minimal storage)
- Q5_K_M (75 MB, higher quality)
- Q6_K (95 MB, premium)
- Q8_0 (130 MB, reference)

## Citation

```
@misc{meridian2024,
  title={{MERIDIAN} 0.1: Data Design Beats Method Innovation},
  author={{Tripathi, S. and Pandey, Y.}},
  year={2026},
  publisher={Cogerphere AI Labs}
}
```
""")

    logger.info("Created HuggingFace package: %s", hf_dir)
    return hf_dir


def package_ollama(
    gguf_dir: Path,
    output_dir: Path,
    version: str = VERSION,
) -> Path:
    """Create Ollama release package with Modelfile + GGUF."""
    ollama_dir = output_dir / f"meridian-0.1-{version}-ollama"
    ollama_dir.mkdir(parents=True, exist_ok=True)

    # Find best GGUF file
    gguf_files = list(gguf_dir.rglob("*.gguf"))
    if gguf_files:
        best = next((f for f in gguf_files if "q4_k_m" in f.name.lower()), gguf_files[0])
        shutil.copy2(best, ollama_dir / best.name)

    # Modelfile
    modelfile = ollama_dir / "Modelfile"
    modelfile.write_text(f"""FROM ./meridian-0.1.Q4_K_M.gguf

TEMPLATE \"\"\"[INST] {{.Prompt}} [/INST]\"\"\"
PARAMETER num_predict 160
PARAMETER temperature 0.7
PARAMETER top_p 0.9

SYSTEM "You are an expert academic proofreader."
""")

    logger.info("Created Ollama package: %s", ollama_dir)
    return ollama_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Package MERIDIAN for release")
    parser.add_argument("--gguf-dir",
                        default=str(ROOT / "models/meridian_0.1_gguf"),
                        help="GGUF output directory")
    parser.add_argument("--output-dir",
                        default=str(ROOT / "releases"),
                        help="Release output directory")
    parser.add_argument("--formats", nargs="+",
                        default=["github", "huggingface", "ollama"],
                        help="Release formats to create")
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args()

    gguf_dir = Path(args.gguf_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    if "github" in args.formats:
        results["github"] = str(package_github_release(gguf_dir, output_dir, args.version))
    if "huggingface" in args.formats:
        results["huggingface"] = str(package_huggingface(gguf_dir, output_dir, args.version))
    if "ollama" in args.formats:
        results["ollama"] = str(package_ollama(gguf_dir, output_dir, args.version))

    manifest = output_dir / "release_manifest.json"
    manifest.write_text(json.dumps({
        "version": args.version,
        "output_dir": str(output_dir),
        "packages": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== RELEASE PACKAGES ({args.version}) ===")
    for fmt, path in results.items():
        size_mb = sum(f.stat().st_size for f in Path(path).rglob("*")
                      if f.is_file()) / (1024 * 1024)
        print(f"  {fmt}: {path} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
