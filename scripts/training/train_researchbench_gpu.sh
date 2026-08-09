#!/usr/bin/env bash
# Build ResearchBench data and fine-tune on local NVIDIA GPU (RTX 3050 6GB).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ ! -x venv/bin/python3 ]]; then
  echo "ERROR: venv missing. Run: bash scripts/setup/bootstrap_venv.sh"
  exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "==> GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available in venv'; print('CUDA OK:', torch.cuda.get_device_name(0))"

echo "==> Building ResearchBench SFT data..."
python3 scripts/data_collection/build_researchbench_sft.py
python3 scripts/data_collection/process_researchbench.py

echo "==> Verifying GPU training readiness..."
python3 scripts/setup/verify_researchbench_gpu.py

echo "==> Starting GPU fine-tune (Qwen2.5-0.5B + LoRA)..."
python3 scripts/training/train.py --config configs/training/researchbench_gpu.yaml

if [[ "${SKIP_GGUF:-0}" != "1" ]]; then
  echo "==> Exporting GGUF (llama.cpp / Ollama)..."
  python3 scripts/training/export_researchbench_gguf.py
fi

echo ""
echo "Done."
echo "  HF adapter: results/training/researchbench/final_model/"
echo "  GGUF files: results/training/researchbench/gguf/"
