#!/usr/bin/env bash
# MERIDIAN-AC-NANO — full pipeline orchestration.
#
#   corpus      -> build the meridian_nano corpus (deterministic)
#   campaign    -> train baseline/main/ablation + eval -> nano_summary.json
#   matrix      -> 7D capability matrix (needs nano_summary.json + adapter)
#   gguf        -> export main adapter to GGUF (unsloth venv)
#   tables      -> regenerate paper LaTeX tables (Phase 6)
#
# Usage:
#   bash meridian_nano_campaign.sh corpus
#   bash meridian_nano_campaign.sh campaign      # requires HF_TOKEN for Qwen3
#   bash meridian_nano_campaign.sh matrix
#   bash meridian_nano_campaign.sh gguf          # requires unsloth venv + CUDA
#   bash meridian_nano_campaign.sh all           # corpus + campaign + matrix
#   bash meridian_nano_campaign.sh --only main_nano
set -euo pipefail

CONFIG="${CONFIG:-configs/training/meridian_nano.yaml}"
STAGE="${1:-all}"
shift || true

export PYTHONPATH="."

case "$STAGE" in
  corpus)
    echo "==> Building nano corpus"
    python scripts/data_collection/build_nano_corpus.py --overwrite
    ;;
  campaign)
    echo "==> Running nano campaign"
    python scripts/evaluation/run_nano_campaign.py --config "$CONFIG" "$@"
    ;;
  matrix)
    echo "==> Evaluating 7D capability matrix"
    RUN_ID="${RUN_ID:-main_nano}"
    ADAPTER="results/training/${RUN_ID}/final_model"
    if [ ! -d "$ADAPTER" ]; then
      echo "Adapter not found: $ADAPTER (running base-probe only)"
      ADAPTER=""
    fi
    python scripts/evaluation/evaluate_nano_capability_matrix.py \
      --config "$CONFIG" --run-id "$RUN_ID" ${ADAPTER:+--model-path "$ADAPTER"}
    ;;
  gguf)
    echo "==> Exporting GGUF (unsloth venv + CUDA required)"
    source venv/bin/activate
    python scripts/export/export_nano_gguf.py --config "$CONFIG" "$@"
    ;;
  tables)
    echo "==> Regenerating nano paper tables"
    python paper/src/make_nano_tables.py
    ;;
  all)
    "$0" corpus
    "$0" campaign "$@"
    "$0" matrix
    ;;
  *)
    echo "Unknown stage: $STAGE"
    echo "Usage: $0 {corpus|campaign|matrix|gguf|tables|all}"
    exit 1
    ;;
esac
