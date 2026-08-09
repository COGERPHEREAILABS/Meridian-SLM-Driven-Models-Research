# MERIDIAN 0.1 — Project overview

**MERIDIAN 0.1** fine-tunes **SmolLM2-135M-Instruct** (and extends to **Qwen3-0.6B** as Meridian-AC-Nano) with LoRA for academic proofreading, LaTeX repair, and style improvement. The repository provides a reproducible path from curated JSONL data through training, evaluation, and a Flask API.

## Problem

Researchers and students need reliable correction of English prose and **valid LaTeX** in theses and papers. General-purpose LLMs are not tuned for structured LaTeX recovery. MERIDIAN adapts Gemma efficiently using mixed manual, arXiv-derived, and synthetic instruction data.

## Tasks

| Category | Purpose |
|----------|---------|
| `proofread` | Grammar, spelling, clarity |
| `latex` | Commands, math delimiters, braces |
| `academic` | Tone and clarity (abstract-style text) |

## Pipeline

```
Data collection → Processing & QA → LoRA SFT → Evaluation → Deployment
```

| Stage | Entry point |
|-------|-------------|
| Data | `scripts/data_collection/download_data.py` |
| Train | `scripts/training/train.py` |
| Eval | `scripts/evaluation/run_experiment.py` |
| API | `scripts/deployment/app.py` |

## Repository layout

| Path | Role |
|------|------|
| `src/data/` | Loading, augmentation, splits, prompts |
| `src/models/` | Unsloth model and LoRA setup |
| `src/training/` | TRL `SFTTrainer` wrapper |
| `src/evaluation/` | ROUGE, BLEU proxy, LaTeX validity |
| `src/inference/` | Generation for eval and API |
| `configs/` | Training, data, deployment YAML |
| `docs/research/` | Design notes and metrics matrix |

## Metrics (targets)

| Metric | Target |
|--------|--------|
| ROUGE-L | > 0.60 |
| BLEU-4 | > 0.30 |
| LaTeX validity | > 90% |
| Inference | > 30 tokens/s (deployment hardware) |

**Metrics tables:** [METRICS_MATRIX.md](research/METRICS_MATRIX.md)

## Requirements

- Python 3.10+
- CUDA 11.8+ for production training
- Hugging Face account with Gemma-2 access

## License

MIT — see [LICENSE](../LICENSE). Gemma weights are subject to Google's Hugging Face license terms.
