#!/usr/bin/env bash
# Install PyTorch + Unsloth + project requirements (Python 3.12 safe).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ ! -x venv/bin/python3 ]]; then
  echo "ERROR: venv missing. Run: bash scripts/setup/bootstrap_venv.sh"
  exit 1
fi

PY=venv/bin/python3
PIP=venv/bin/pip

echo "==> Upgrading pip / setuptools / wheel..."
"$PIP" install -U "pip>=24" "setuptools>=69,<82" wheel

HAS_CUDA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  HAS_CUDA=1
  echo "==> NVIDIA GPU detected ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1))"
elif "$PY" -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  HAS_CUDA=1
fi

if [[ "$HAS_CUDA" -eq 0 ]]; then
  echo "==> CPU-only host — installing PyTorch CPU wheels (unsloth needs torch>=2.4,<2.11)..."
  "$PIP" install "torch>=2.4,<2.11" torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu
else
  echo "==> Installing CUDA PyTorch (cu124) then Unsloth..."
  "$PIP" install "torch>=2.4,<2.11" torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124
  "$PIP" install "unsloth>=2025.6.0"
  HAS_CUDA=2
fi

"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [[ "$HAS_CUDA" -eq 0 ]]; then
  echo "==> Installing Unsloth without re-resolving torch..."
  "$PIP" install --no-deps "unsloth>=2025.6.0" "unsloth_zoo>=2026.5.3"
  "$PIP" install \
    "transformers>=4.51.3,<=5.5.0" \
    "datasets>=3.4.1,<4.4.0" \
    "peft>=0.18.0" \
    "trl>=0.18.2,<=0.24.0" \
    "accelerate>=0.34.1" \
    sentencepiece hf_transfer diffusers
fi

if "$PY" -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
  echo "==> CUDA detected — installing bitsandbytes..."
  "$PIP" install "bitsandbytes>=0.43.0"
else
  echo "==> Skipping bitsandbytes (CPU-only host)."
fi

echo "==> Installing remaining requirements (skips duplicate ML pins)..."
"$PIP" install -r requirements.txt

echo "==> Re-pinning datasets/trl for unsloth_zoo..."
"$PIP" install "datasets>=3.4.1,<4.4.0" "trl>=0.18.2,<=0.24.0"

echo "==> Verifying imports..."
if "$PY" -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
  "$PY" -c "from unsloth import FastLanguageModel; import transformers, trl, peft; print('OK: unsloth + training stack (GPU)')"
else
  UNSLOTH_ALLOW_CPU=1 "$PY" -c "from unsloth import FastLanguageModel; print('OK: unsloth import (CPU test mode — training still needs a GPU)')"
fi

echo ""
echo "Done. Activate: source \"$ROOT/venv/bin/activate\""
echo "Train: PYTHONPATH=. python scripts/training/train.py --config configs/training/default.yaml"
