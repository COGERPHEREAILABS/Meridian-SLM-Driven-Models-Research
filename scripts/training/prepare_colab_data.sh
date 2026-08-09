#!/usr/bin/env bash
# Zip processed JSONL for upload to Google Colab.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT="${1:-meridian_colab_data.zip}"
zip -j "$OUT" \
  data/processed/train.jsonl \
  data/processed/val.jsonl \
  data/processed/test.jsonl
echo "Created: $ROOT/$OUT"
echo "Upload this zip in Colab (Cell: Load MERIDIAN data)."
