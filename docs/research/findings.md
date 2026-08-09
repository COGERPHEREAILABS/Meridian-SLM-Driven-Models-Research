# Research findings — MERIDIAN 0.1

Living summary. Numeric results: [METRICS_MATRIX.md](METRICS_MATRIX.md), [experiment_log.md](experiment_log.md), `results/experiments/campaign_summary.json`.

## Campaign complete (2026-06-13, GPU)

Full reference campaign on **NVIDIA RTX 3050 6 GB** with **SmolLM2-135M-Instruct**, seed 42, all 8 runs measured.

| Run | ROUGE-L | BLEU-4 | LaTeX valid % (subset) | Exact match % |
|-----|---------|--------|------------------------|---------------|
| baseline | 0.303 | 0.084 | 26.2 | 1.4 |
| **main** | **0.660** | **0.307** | **76.2** | **23.9** |
| holdout | 0.361 | 0.000 | 12.0 | 0.0 |
| no_latex | 0.511 | 0.183 | 21.4 | 8.5 |
| lora_r8 | 0.659 | 0.245 | 78.9 | 14.1 |
| epoch_1 | 0.622 | 0.240 | 52.1 | 12.7 |
| manual_only (N=91) | 0.516 | 0.147 | 47.9 | 9.9 |
| synthetic_only (N=91) | 0.581 | 0.209 | 56.3 | 11.3 |

## Verdicts

- **H1 Supported:** LoRA SFT beats zero-shot (ROUGE-L 0.660 vs 0.303).
- **H2 Supported:** LaTeX-heavy mix improves LaTeX-subset validity (76.2% vs 21.4% without latex training).
- **H3' (executable):** Synthetic-only beats manual-only at equal N=91; registered arXiv arm untestable (0 arXiv train rows).

## Insights

1. **Data quality vs quantity:** Full 544-row mix beats any single-source subset at N=91.
2. **LoRA efficiency:** Main training completes in ~26s on RTX 3050 for 135M reference model.
3. **LaTeX rubric:** Read validity jointly with ROUGE; holdout LaTeX validity remains challenging (12%).
4. **Next step:** Gemma-2-2B production run via `configs/training/gpu_local.yaml` (requires HF token).
