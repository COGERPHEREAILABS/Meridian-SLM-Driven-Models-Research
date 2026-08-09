#!/usr/bin/env bash
# One-time Hugging Face setup: open browser pages, save HF_TOKEN to .env, verify login.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="$ROOT/.env"

echo "==> MERIDIAN Hugging Face setup"
echo "    Project: $ROOT"
echo ""
echo "You must do these in the browser (logged into Hugging Face):"
echo "  1. Create token (Read): https://huggingface.co/settings/tokens/new?tokenType=read"
echo "  (If using gated base models like Qwen2.5, accept their license on Hugging Face.)"
echo ""

if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "https://huggingface.co/settings/tokens/new?tokenType=read" 2>/dev/null || true
  echo "(Opened the token creation page in your browser.)"
fi

echo ""
read -rsp "Paste your HF token (hf_...), then Enter: " TOKEN
echo ""

if [[ -z "${TOKEN:-}" ]]; then
  echo "ERROR: empty token" >&2
  exit 1
fi
if [[ "$TOKEN" != hf_* ]]; then
  echo "WARNING: token should start with hf_" >&2
fi

# Update or create HF_TOKEN line in .env
if [[ -f "$ENV_FILE" ]]; then
  if grep -q '^HF_TOKEN=' "$ENV_FILE"; then
    sed -i "s|^HF_TOKEN=.*|HF_TOKEN=$TOKEN|" "$ENV_FILE"
  else
    echo "HF_TOKEN=$TOKEN" >> "$ENV_FILE"
  fi
else
  cp "$ROOT/.env.example" "$ENV_FILE"
  sed -i "s|^HF_TOKEN=.*|HF_TOKEN=$TOKEN|" "$ENV_FILE"
fi
chmod 600 "$ENV_FILE" 2>/dev/null || true

echo "==> Saved HF_TOKEN to .env (chmod 600)"
echo "==> Verifying login..."
if [[ -x "$ROOT/venv/bin/python3" ]]; then
  "$ROOT/venv/bin/python3" "$ROOT/scripts/setup/hf_login_from_env.py"
else
  python3 "$ROOT/scripts/setup/hf_login_from_env.py"
fi

echo ""
echo "==> Verifying Hugging Face token (optional model access check)..."
PY="${ROOT}/venv/bin/python3"
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" <<'PY'
import os
from pathlib import Path

# load .env
for line in Path(".env").read_text().splitlines():
    if line.strip().startswith("HF_TOKEN="):
        os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()

from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN"))
try:
    api.whoami()
    print("OK: HF token valid")
except Exception as e:
    print("WARN:", e)
    print("  -> If pushing to the Hub or using gated base models, verify your token.")
PY

echo ""
echo "Done. Next:"
echo "  • No local GPU: use a GPU Colab notebook"
echo "  • With GPU: cd ~/meridian/MERIDIAN0.1_Model && bash scripts/setup/install_training_deps.sh"
