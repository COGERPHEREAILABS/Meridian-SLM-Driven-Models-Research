#!/usr/bin/env bash
# Unzip meridian_final_model.zip from Colab into results/training/final_model/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ZIP="${1:-$HOME/Downloads/meridian_final_model.zip}"
DEST="results/training/final_model"

if [[ ! -f "$ZIP" ]]; then
  echo "Zip not found: $ZIP"
  echo "Usage: bash scripts/training/import_colab_model.sh [/path/to/meridian_final_model.zip]"
  exit 1
fi

mkdir -p "$DEST"
unzip -o "$ZIP" -d "$DEST"
echo "Imported adapter to $ROOT/$DEST"
ls -lh "$DEST"
