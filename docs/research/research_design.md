# Research design — MERIDIAN 0.1

**Date:** 2026-05-20  
**Status:** Approved for implementation

---

## 1. Research questions

| ID | Question |
|----|----------|
| **RQ1** | Does LoRA supervised fine-tuning of **Gemma-2-2B** improve proofreading quality on academic English (ROUGE-L, BLEU) versus the **base model** under the same prompts? |
| **RQ2** | Does a training mix with **≥25% LaTeX-category** pairs improve **LaTeX validity** and qualitative structure recovery versus a **proofread-only** training mix (same total size)? |
| **RQ3** | How does **data source composition** (manual vs arXiv vs synthetic) affect downstream metrics when total sample count is held approximately constant? |

---

## 2. Hypotheses

| ID | Hypothesis | Test |
|----|------------|------|
| **H1** | SFT on ≥2,000 balanced instruction pairs improves **ROUGE-L** vs zero-shot Gemma-2-2B. | Compare `baseline` vs `main` on `test.jsonl` |
| **H2** | LaTeX-heavy training (≥25% `category: latex`) improves **LaTeX validity** by ≥10% relative to no-LaTeX training. | Compare `main` vs `no_latex` on LaTeX test subset |
| **H3** | **Manual + synthetic** mix outperforms **arXiv-only** at equal N. | Planned source ablations |

---

## 3. Tasks and categories

| Task key | `category` value | Description |
|----------|------------------|-------------|
| Proofread | `proofread` | Grammar, spelling, clarity |
| LaTeX fix | `latex` | Commands, math, braces, environments |
| Academic | `academic` | Abstract/thesis-style fluency |

**Stratified splits:** enabled in `configs/data/default.yaml` (`stratify: true`).

---

## 4. Base model and baselines

| Role | Model / condition |
|------|-----------------|
| **Base** | `google/gemma-2-2b` (4-bit at train time) |
| **MERIDIAN** | Base + LoRA adapter after SFT (`main`) |
| **Baseline** | Base model, fixed prompt template, no adapter (`baseline`) |
| **Optional** | Few-shot prompts with 3 in-context examples |

**LoRA defaults:** `r=16`, `lora_alpha=32`, `target_modules: [q_proj, v_proj]`.

---

## 5. Experiment plan

| Run ID | Name | Data / config | Purpose |
|--------|------|---------------|---------|
| **baseline** | Zero-shot baseline | No training | RQ1 reference |
| **main** | MERIDIAN production | Full mix, `default.yaml` | Primary system |
| **no_latex** | No-LaTeX ablation | Train excluding `category == latex` | RQ2 / H2 |
| **lora_r8** | LoRA r=8 | `lora.r: 8` | Capacity ablation |
| **epoch_1** | Single epoch | `num_train_epochs: 1` | Overfitting check |

**Output layout:** `results/experiments/<run_id>/` — config copy, logs, metrics.

Log each run in [experiment_log.md](experiment_log.md).

---

## 6. Metrics (Table 1 for paper)

| Metric | Target | Notes |
|--------|--------|-------|
| ROUGE-L | > 0.60 | Primary overlap metric |
| BLEU-4 | > 0.30 | Secondary |
| LaTeX validity | > 90% | Custom: braces, `$`, common commands |
| Exact match | Report only | Expected low |
| Inference speed | > 30 tok/s | Same hardware as deployment test |
| Human preference | Optional | Side-by-side vs baseline |

---

## 7. Ethics and data governance

| Topic | Policy |
|-------|--------|
| **Hugging Face / Gemma** | Accept license; no redistribution of base weights beyond HF terms. |
| **arXiv** | Use API for **metadata/abstracts**; respect rate limits; cite arXiv in `source` field. |
| **Manual data** | Only self-authored or permitted text; **no PII**; no pasted copyrighted full papers. |
| **Synthetic** | Derived from permitted clean snippets; document augmentation rules. |
| **Secrets** | `HF_TOKEN`, `WANDB_API_KEY` only in `.env` (gitignored). |

---

*Proceed with data collection per [docs/data/PIPELINE.md](../data/PIPELINE.md) and training per [docs/training/TRAINING.md](../training/TRAINING.md).*
