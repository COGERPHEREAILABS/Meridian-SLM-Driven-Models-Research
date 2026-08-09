#!/usr/bin/env bash
# Bootstrap venv WITHOUT python3.12-venv (uses --without-pip + get-pip.py)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "==> Project root: $ROOT"

if [[ -d venv/bin ]]; then
  echo "==> Removing broken/partial venv..."
  rm -rf venv
fi

echo "==> Creating venv (--without-pip)..."
python3 -m venv --without-pip venv

echo "==> Installing pip into venv..."
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip-meridian.py
venv/bin/python3 /tmp/get-pip-meridian.py

echo "==> Installing core packages..."
venv/bin/pip install -U pip wheel
venv/bin/pip install huggingface_hub pyyaml pandas numpy scikit-learn pytest tqdm requests python-dotenv

echo "==> Running tests..."
PYTHONPATH=. venv/bin/python3 -m pytest tests/ -q

echo ""
echo "==> Done. Activate with:"
echo "    source \"$ROOT/venv/bin/activate\""
echo ""
echo "Hugging Face login (after setting HF_TOKEN in .env):"
echo "    venv/bin/python3 scripts/setup/hf_login_from_env.py"
