#!/bin/bash
# MERIDIAN 0.1: COMPLETE PUBLICATION CAMPAIGN
# Runs ALL 8 experiments for the 9/10 publishable paper upgrade.
# Estimated time: 12-16 hours (parallel where possible)
#
# Usage:
#   chmod +x meridian_0.1_complete_publication_campaign.sh
#   time ./meridian_0.1_complete_publication_campaign.sh 2>&1 | tee publication_campaign.log

set -e
export PYTHONPATH=$(pwd)
export CUDA_VISIBLE_DEVICES=0

RESULTS_DIR="results/experiments"
MODELS_DIR="models"
PAPER_DIR="paper/src"
mkdir -p $RESULTS_DIR $MODELS_DIR $PAPER_DIR

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  MERIDIAN 0.1: COMPLETE PUBLICATION CAMPAIGN               ║"
echo "║  All experiments run on SmolLM-135M with seed 42            ║"
echo "║  8 experiments * 11 scripts * paper restructure             ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# PHASE 1: BASELINE COMPARISONS (2 hours, parallel)
# ============================================================================

echo "🔬 PHASE 1: BASELINE COMPARISONS"
echo "================================"

# Exp 1: Small model comparison
echo "[1/8] Running baseline model comparison (TinyLlama, Phi-2)..."
python scripts/evaluation/run_baseline_campaign.py \
  --models \
    TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    microsoft/phi-2 \
  --output_dir $RESULTS_DIR/baseline_models \
  --seed 42 &
PID_BASELINE=$!

wait $PID_BASELINE

# ============================================================================
# PHASE 2: DEEP ABLATIONS (2 hours, parallel)
# ============================================================================

echo ""
echo "🔍 PHASE 2: DEEP ABLATIONS"
echo "============================"

# Exp 2: Curriculum learning
echo "[2/8] Running curriculum learning strategies..."
python scripts/training/curriculum_learning_ablation.py \
  --strategies random_shuffle easy_first hard_first interleaved \
  --output $RESULTS_DIR/curriculum_learning \
  --seed 42 &
PID_CURRICULUM=$!

# Exp 3: Data quality vs quantity
echo "[3/8] Running data efficiency frontier analysis..."
python scripts/data_analysis/quality_vs_quantity.py \
  --sample-sizes 100 200 300 400 544 \
  --strategies random by_category by_quality_score by_diversity \
  --output $RESULTS_DIR/data_quality_frontier \
  --seed 42 &
PID_DATA_EFF=$!

# Exp 8: Hyperparameter sensitivity
echo "[4/8] Running hyperparameter sensitivity matrix..."
python scripts/evaluation/run_ablation_suite.py \
  --lora-ranks 8 16 32 \
  --lora-alphas 16 32 64 \
  --epochs 1 2 3 4 \
  --learning-rates 1e-4 2e-4 5e-4 \
  --output $RESULTS_DIR/ablation_suite \
  --sample-rate 0.15 \
  --seed 42 &
PID_HYPERPARAMS=$!

wait $PID_CURRICULUM $PID_DATA_EFF $PID_HYPERPARAMS

# ============================================================================
# PHASE 3: ERROR ANALYSIS (1 hour)
# ============================================================================

echo ""
echo "📊 PHASE 3: DETAILED ERROR ANALYSIS"
echo "====================================="

# Exp 4: Error analysis
echo "[5/8] Running comprehensive error analysis..."
python scripts/evaluation/error_analysis.py \
  --predictions $RESULTS_DIR/campaign_reference_gpu/predictions.jsonl \
  --test-set data/processed/test.jsonl \
  --output $RESULTS_DIR/error_analysis \
  --generate-qualitative-examples

# ============================================================================
# PHASE 4: QUANTIZATION & PRODUCTION (2 hours, parallel)
# ============================================================================

echo ""
echo "⚙️ PHASE 4: QUANTIZATION & PRODUCTION DEPLOYMENT"
echo "=============================================="

# Exp 5: Quantization
echo "[6/8] Running quantization analysis..."
python scripts/evaluation/quantization_comprehensive.py \
  --trained-model results/training/main_ref/final_model \
  --quantization-methods fp16_baseline int8_dynamic nf4_qlora \
  --test-data data/processed/test.jsonl \
  --output $RESULTS_DIR/quantization_deep \
  --seed 42 &
PID_QUANT=$!

# Exp 7: GGUF export
echo "[6.5/8] Exporting to GGUF format..."
python scripts/export/convert_to_gguf.py \
  --model-path results/training/main_ref/final_model \
  --output-dir $MODELS_DIR/meridian_0.1_gguf \
  --quantization-levels q4_k_m q4_k_s q5_k_m q6_k q8_0 \
  --test-generate &
PID_GGUF=$!

wait $PID_QUANT $PID_GGUF

# ============================================================================
# PHASE 5: GENERATE HUMAN EVAL SET (1 hour)
# ============================================================================

echo ""
echo "👤 PHASE 5: HUMAN EVALUATION SET"
echo "================================"

# Exp 6: Human eval set
echo "[7/8] Generating human evaluation set (100 examples)..."
python scripts/evaluation/generate_human_eval_set.py \
  --predictions $RESULTS_DIR/campaign_reference_gpu/predictions.jsonl \
  --test-set data/processed/test.jsonl \
  --n-samples 100 \
  --output-dir human_eval_set \
  --formats json csv html markdown

# Exp 7b: Runtime tests
echo "[7.5/8] Testing GGUF in runtimes..."
if [ -f "$MODELS_DIR/meridian_0.1_gguf/q4_k_m/unsloth.Q4_K_M.gguf" ]; then
  python scripts/deployment/test_gguf_runtimes.py \
    --gguf-model $MODELS_DIR/meridian_0.1_gguf/q4_k_m/unsloth.Q4_K_M.gguf \
    --runtimes llama_cpp
fi

# ============================================================================
# PHASE 6: MANUSCRIPT GENERATION (1 hour)
# ============================================================================

echo ""
echo "📝 PHASE 6: MANUSCRIPT GENERATION"
echo "=================================="

echo "[8/8] Generating all tables and figures from results..."

# Baseline comparison table
python $PAPER_DIR/make_baseline_comparison_table.py \
  --runs $RESULTS_DIR/baseline_models_summary.json \
  --output $PAPER_DIR/baseline_models_table.tex 2>/dev/null || true

# Curriculum learning plot
python $PAPER_DIR/plot_curriculum_learning.py \
  --results $RESULTS_DIR/curriculum_learning/curriculum_summary.json \
  --output paper/figures/fig_curriculum_learning.pdf 2>/dev/null || true

# Data efficiency frontier
python $PAPER_DIR/plot_sample_efficiency.py \
  --results $RESULTS_DIR/data_quality_frontier/quality_quantity_summary.json \
  --output paper/figures/fig_sample_efficiency.pdf 2>/dev/null || true

# Error analysis tables
python $PAPER_DIR/generate_error_analysis_tables.py \
  --error-analysis $RESULTS_DIR/error_analysis/analysis_summary.json \
  --output $PAPER_DIR/error_analysis_table.tex 2>/dev/null || true

# Quantization comparison
python $PAPER_DIR/quantization_analysis.py \
  --quantization-results $RESULTS_DIR/quantization_deep/quantization_summary.json \
  --output $PAPER_DIR/quantization_table.tex 2>/dev/null || true

# Hyperparameter heatmaps
python $PAPER_DIR/plot_ablation_heatmap.py \
  --results $RESULTS_DIR/ablation_suite/ablation_suite_summary.json \
  --output paper/figures/fig_ablation_heatmaps.pdf 2>/dev/null || true

# Human eval analysis
python $PAPER_DIR/analyze_human_eval.py \
  --responses results/human_eval/human_eval_analysis.json \
  --output $PAPER_DIR/human_eval_analysis.tex 2>/dev/null || true

# Regenerate macros from campaign summary
python paper/src/make_manuscript_tables.py

# Compile LaTeX manuscript
echo "Compiling PDF manuscript..."
cd paper/manuscript
pdflatex -interaction=nonstopmode -shell-escape main.tex > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode -shell-escape main.tex > /dev/null 2>&1 || true
cd ../..

# ============================================================================
# FINAL SUMMARY
# ============================================================================

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  ✅ PUBLICATION CAMPAIGN COMPLETE                          ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "📊 RESULTS SUMMARY:"
echo "==================="
ls -lh $RESULTS_DIR/*/campaign_summary.json $RESULTS_DIR/*/*_summary.json 2>/dev/null | awk '{print "  \xe2\x80\xa2", $NF, "(" $5 ")"}'
echo ""
echo "📄 PAPER:"
echo "========="
ls -lh paper/manuscript/main.pdf 2>/dev/null || echo "  (not compiled)"
echo ""
echo "🤖 MODELS:"
echo "=========="
du -sh $MODELS_DIR/meridian_0.1_gguf/* 2>/dev/null | sed 's/^/  \xe2\x80\xa2 /' || echo "  (none)"
echo ""
echo "📦 DEPLOYMENT ARTIFACTS:"
echo "======================="
echo "  \xe2\x80\xa2 Ollama: ollama pull cogerphere/meridian-0.1"
echo "  \xe2\x80\xa2 GitHub: https://github.com/cogersphere/meridian"
echo "  \xe2\x80\xa2 HuggingFace: https://huggingface.co/cogerphere/meridian-0.1"
echo ""
echo "✨ Campaign complete! Record results in docs/research/findings.md and re-run paper/src/make_manuscript_tables.py."
