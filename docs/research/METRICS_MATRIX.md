# MERIDIAN 0.1 — Metrics & matrices (master reference)

**Purpose:** Targets, experiment tracking, dataset statistics, LaTeX rubric, and paper tables for MERIDIAN 0.1.  
**Update:** Fill result columns after each `run_experiment.py` run.

**Related:** [research_design.md](research_design.md) · [findings.md](findings.md)

---

## 0. Milestone completion → matrix updates

Tracks what each project milestone delivered and which sections below were filled or updated.

| Milestone | Name | Status | Completed | Sections updated in this file |
|-----------|------|--------|-----------|------------------------------|
| **M0** | Foundation | ✅ Done | 2026-05-20 | §2, §14, §15 |
| **M1** | Research design | ✅ Done | 2026-05-20 | §3, §4, §5 (targets), §6 (defs), §11, §13 |
| **M2** | Data collection | ✅ Done | 2026-06-04 | §8a, §9, §15 |
| **M3** | LaTeX pipeline | ✅ Done | 2026-05-20 | §7, §8a (holdout), §9 |
| **M4** | Processing & QA | ✅ Done | 2026-06-04 | §8b (544/66/71), §6 `main` data count, §10b |
| **M5** | Fine-tuning | ✅ Done | 2026-06-05 | Colab `final_model` imported; §2, §6, §10b updated |
| **M6** | Evaluation | 🟡 Partial | 2026-06-05 | `baseline` + `cpu_dev` + `holdout` executed; `main` running (2026-06-12) |
| **M7** | Deployment | 🟡 Code ready | 2026-06-04 | §12 scaffold; Measured column empty |
| **M8** | Research paper | ⬜ | — | §13 Tables 1 & 4, Fig. 8–10 |
| **M9** | Release review | ⬜ | — | §2 HF/production paths when shipped |

**Current data (2026-06-04):** raw **1014** → processed **681** → train **544** / val **66** / test **71**; LaTeX train **60.66%**. Source: `data/processed/stats.json`, `dataset_qa_report.md`.

---

## 1. Repository readiness

| Component | Status | Notes |
|-----------|--------|-------|
| Data pipeline | Ready | `download_data.py`, processed splits under `data/processed/` |
| Training | Ready | `train.py`; production run needs CUDA + HF token |
| Evaluation | Ready | `run_experiment.py` (`baseline`, `cpu_dev`, `main`, `holdout`) |
| API | Ready | `scripts/deployment/app.py` |
| Published metrics | Pending | Run experiments after training |

---

## 2. Environment & setup matrix

| Item | Target | Your value | Status |
|------|--------|------------|--------|
| Python | 3.10+ | 3.12.3 | ✅ |
| Virtualenv | `venv/` active | `venv/` via bootstrap script | ✅ |
| Unit tests | 18/18 pass | 18/18 pass | ✅ |
| `huggingface_hub` | Installed in venv | Installed | ✅ |
| HF login | Token valid | Shivanshitri (2026-06-12) | ✅ |
| Gemma-2 license | Accepted on HF | `google/gemma-2-2b` access OK | ✅ |
| PyTorch (CPU) | Installed | ✅ in venv | ✅ |
| PyTorch + CUDA | CUDA on train GPU | **No local GPU** | ❌ Colab/cloud |
| transformers / trl / peft | Pinned stack | transformers + **trl 0.24** + peft 0.19 | ✅ |
| unsloth + unsloth_zoo | For E1 on GPU | unsloth ✅ | GPU host |
| CPU dev `final_model/` | Local pipeline check | `results/training/cpu_dev/final_model/` | ✅ |
| Production `final_model/` | Gemma LoRA after train | `results/training/final_model/` (from Colab) | ✅ |
| Disk free | > 50 GB | ~159 GB | ✅ |

---

## 3. Research questions → metrics mapping

| RQ | Question | Primary metrics | Secondary | Experiment runs |
|----|----------|-----------------|-----------|-----------------|
| **RQ1** | SFT vs base Gemma proofreading? | ROUGE-L, BLEU-4 | Exact match, human pref. | `baseline` vs `main` |
| **RQ2** | LaTeX training mix helps LaTeX recovery? | LaTeX validity % | Qualitative LaTeX examples | `main` vs `no_latex` ablation |
| **RQ3** | Data source mix effect? | ROUGE-L by source slice | Train size vs metric | `main`, source ablations |

---

## 4. Hypotheses → acceptance criteria

| ID | Hypothesis | Metric | Threshold | Compare runs | Result |
|----|------------|--------|-----------|--------------|--------|
| **H1** | ≥2k pairs improve over zero-shot | ROUGE-L | main > baseline | baseline, main | |
| **H2** | ≥25% LaTeX train improves LaTeX validity | LaTeX validity % | main ≥ no_latex + 10% relative | main, no_latex | |
| **H3** | Manual+synthetic > arXiv-only at equal N | ROUGE-L | Higher on test | TBD | |

---

## 5. Target metrics matrix (paper Table 1)

| Metric ID | Name | Definition | Target | baseline | main | no_latex | lora_r8 | epoch_1 |
|-----------|------|------------|--------|----------|------|----------|---------|---------|
| M1 | ROUGE-1 | Unigram F1 vs reference | report | **0.00** | | | | |
| M2 | ROUGE-L | Longest common subsequence F1 | **> 0.60** | **0.00** | | | | |
| M3 | BLEU-4 | 4-gram precision | **> 0.30** | **0.00** | | | | |
| M4 | LaTeX validity | Custom structural checks (§7) | **> 90%** | **100.0%** | | | | |
| M5 | LaTeX validity (latex subset) | M4 on `category=latex` only | **> 90%** | **100.0%** | | | | |
| M6 | Exact match | `pred == reference` | report | **0.00%** | | | | |
| M7 | Inference speed | tokens / second | **> 30** | **464.42** | | | | |
| M8 | Train loss (final) | SFT cross-entropy | decrease | — | | | | `cpu_dev` sanity: 10.7 |
| M9 | Human preference | % preferred vs baseline | optional | | | | | |

*Fill columns from `results/experiments/<run_id>/metrics.json`.*

---

## 6. Experiment run matrix

| Run ID | Description | Config / command | Data | LoRA r | Epochs | Output path |
|--------|-------------|------------------|------|--------|--------|-------------|
| **baseline** | Base model, no adapter | `run_experiment.py baseline` | test.jsonl | — | 0 | `results/experiments/baseline/` |
| **cpu_dev** | CPU dev adapter (tiny GPT-2) | `train.py --cpu-dev` | test.jsonl | 16 | 1 | `results/training/cpu_dev/final_model/` |
| **main** | MERIDIAN production (Gemma LoRA) | `train.py` or Colab notebook | train **544** | 16 | 3 | `results/training/final_model/` |
| **holdout** | LaTeX holdout eval only | `run_experiment.py holdout` | holdout 25 | — | — | `results/experiments/holdout/` |
| **no_latex** | Ablation: train without `latex` | custom data filter | full | 16 | 3 | `results/experiments/no_latex/` |
| **lora_r8** | Ablation: LoRA rank 8 | `lora.r: 8` | full | 8 | 3 | `results/experiments/lora_r8/` |
| **epoch_1** | Ablation: single epoch | `num_train_epochs: 1` | full | 16 | 1 | `results/experiments/epoch_1/` |

---

## 7. LaTeX validity rubric matrix

Used for **M4** and **M5**. A prediction is “valid” if **all** checked rules pass (configurable in evaluator).

| Rule ID | Check | Pass condition | Weight |
|---------|-------|----------------|--------|
| L1 | Brace balance | `{` count == `}` count | required |
| L2 | Math delimiters | Even number of unescaped `$` | required |
| L3 | Section command | No `\secton`, `\subsecton` typos | required |
| L4 | begin/end pairs | `\begin{X}` has `\end{X}` (basic) | recommended |
| L5 | Empty output | output length > 0 | required |
| L6 | Catastrophic deletion | output len ≥ 50% input len | recommended |

| Error type (training) | In `augmentation.py` | In manual data | Evaluated |
|----------------------|----------------------|----------------|-----------|
| Command typo | ✅ | ✅ | L3 |
| Environment broken | partial | ✅ | L4 |
| Math delimiter | partial | ✅ | L2 |
| Brace imbalance | partial | ✅ | L1 |
| Subscript in math | manual | ✅ | qualitative |
| cite/ref | manual | ⏳ extend | qualitative |

---

## 8. Dataset statistics matrix

### 8a. Raw data

| File | Total | proofread | latex | academic | Source tag |
|------|-------|-----------|-------|----------|------------|
| `manual.jsonl` | 160 | 45 | **90** | 25 | manual |
| `arxiv.jsonl` | 40 | 0 | 0 | 40 | arxiv |
| `synthetic.jsonl` | 321 | 108 | 138 | 75 | synthetic |
| `synthetic_latex.jsonl` | 488 | 144 | **244** | 100 | synthetic |
| `holdout/latex_test_holdout.jsonl` | 25 | 0 | **25** | 0 | holdout (eval only) |
| **Raw combined** | **1009** | 297 | **472** | 240 | — |
| **LaTeX % (raw)** | — | — | **46.78%** | — | target ≥25% ✅ |

*From `data/raw/data_manifest.json` · 2026-05-20*

### 8b. Processed splits

| Split | Total rows | proofread | latex | academic | Pass? |
|-------|------------|-----------|-------|----------|-------|
| train.jsonl | **544** | 127 | **330** | 87 | ✅ |
| val.jsonl | **66** | — | — | — | ✅ |
| test.jsonl | **71** | 17 | **42** | 12 | ✅ |
| LaTeX % of train | — | — | **60.66%** | — | ✅ ≥25% |

*Regenerated 2026-06-04 via `download_data.py` — see `data/processed/stats.json`.*

| Quality gate | Threshold | Actual | Pass? |
|--------------|-----------|--------|-------|
| Min samples train | ≥ 500 (pilot) | **544** | ✅ |
| LaTeX share train | ≥ 25% | **60.66%** | ✅ |
| LaTeX Δ train vs test | ≤ 5% | **1.51%** | ✅ |
| Cross-split duplicates | 0 | **0** | ✅ |
| Identical input=output (train) | 0 | **0** | ✅ |
| Holdout leakage | 0 | **0** | ✅ |
| Max seq length | ≤ 1024 | see `dataset_qa_report.md` | ✅ |

---

## 9. Data collection targets

| Source | Target pairs | LaTeX-focused | Script | Output file |
|--------|--------------|---------------|--------|-------------|
| Manual | 300–500 | Yes | `prepare_manual_data.py` | `data/raw/manual.jsonl` |
| arXiv | 500–800 | Partial | `arxiv_collector.py` | `data/raw/arxiv.jsonl` |
| Synthetic | 1500–2000 | Yes | `generate_synthetic.py` | `data/raw/synthetic.jsonl` |
| Seed corpus | ≥ 100 lines | LaTeX ≥ 40 | `build_seed_corpus.py` | `good_samples.jsonl` |
| LaTeX synthetic | optional | Yes | `generate_synthetic.py` | `synthetic_latex.jsonl` |

---

## 10. Training hyperparameter matrix

From `configs/training/default.yaml` — change only one axis per ablation when possible.

| Parameter | Default | lora_r8 | epoch_1 | Notes |
|-----------|---------|---------|---------|-------|
| `model.name` | `google/gemma-2-2b` | — | — | HF license required |
| `load_in_4bit` | true | — | — | Saves VRAM |
| `max_seq_length` | 1024 | — | — | |
| `lora.r` | 16 | **8** | 16 | lora_r8 ablation |
| `lora.lora_alpha` | 32 | 16 if r=8 | 32 | scale with r |
| `num_train_epochs` | 3 | 3 | **1** | epoch_1 ablation |
| `per_device_train_batch_size` | 4 | — | — | Lower if OOM |
| `learning_rate` | 2e-4 | — | — | |
| `gradient_accumulation_steps` | 2 | — | — | effective batch 8 |

---

## 10b. Model weights & LoRA matrices (what gets trained)

| Component | main (production) | cpu_dev (local check) | Where stored |
|-----------|-------------------|----------------------|--------------|
| **Base weights** | `google/gemma-2-2b` (~2B params, frozen) | `sshleifer/tiny-gpt2` (frozen) | HF Hub cache after download |
| **Quantization** | 4-bit load (`load_in_4bit: true`) | full float32 | `configs/training/default.yaml` |
| **LoRA type** | Low-rank adapters (PEFT) | Same | `adapter_config.json` |
| **Rank `r`** | **16** | 16 (`cpu_dev` uses same keys) | `lora.r` |
| **LoRA alpha** | **32** (scaling ≈ alpha/r) | 32 | `lora.lora_alpha` |
| **LoRA dropout** | 0.05 | 0.05 | `lora.lora_dropout` |
| **Target modules** | `q_proj`, `v_proj` (attention) | `c_attn` (GPT-2) | `lora.target_modules` |
| **Trainable matrices** | For each target layer: **A** ∈ ℝ^(d×r), **B** ∈ ℝ^(r×d); update ΔW = B·A | Same structure, tiny d | `adapter_model.safetensors` |
| **Saved artifact** | Adapter + tokenizer | Adapter + tokenizer | `results/training/final_model/` or `cpu_dev/final_model/` |

**Intuition:** Gemma’s billions of parameters stay fixed; only small LoRA **A/B** matrices in `q_proj` and `v_proj` learn from your **544** training pairs.

**Dataset → training text:** Each JSONL row becomes one SFT string via `src/data/loader.py` (`format_prompt`) + category instruction from `src/data/instructions.py`.

---

## 11. Category × instruction matrix (prompt design)

| category | Instruction template (example) |
|----------|--------------------------------|
| `proofread` | Fix grammar, spelling, and clarity in the following academic text. |
| `latex` | Fix LaTeX syntax, math delimiters, and brace errors in the following. |
| `academic` | Improve academic style and clarity while preserving meaning. |

---

## 12. API / deployment metrics

| Endpoint | Metric | Target | Measured |
|----------|--------|--------|----------|
| `GET /health` | uptime | 99% demo | |
| `POST /proofread` | p50 latency | < 2 s short text | |
| `POST /proofread` | error rate | < 1% | |
| LaTeX task | same as M4 on output | > 90% | |

---

## 13. Paper tables checklist

| Table | Title | Source section |
|-------|-------|----------------|
| Table 1 | Target vs achieved metrics | §5 |
| Table 2 | LaTeX error taxonomy | §7 |
| Table 3 | Dataset statistics | §8 |
| Table 4 | Ablation results (baseline, main, ablations) | §6 |
| Table 5 | RQ → metric mapping | §3 |

| Figure | Title | Status |
|--------|-------|--------|
| Fig. 1 | System pipeline | ✅ See architecture doc |
| Fig. 2 | Task taxonomy | ✅ |
| Fig. 8 | Training loss | Pending training run |
| Fig. 10 | Results bar chart | Pending evaluation runs |

---

## 14. Risk & mitigation matrix

| Risk | Impact | Mitigation |
|------|--------|------------|
| No local GPU | Cannot train | Colab / cloud GPU |
| Path with spaces | pip/torch failures | Use `SETUP_FIX.md`; clone to `~/meridian` |
| dpkg broken | apt fails | `sudo dpkg --configure -a` |
| HF token missing | No model download | ✅ Resolved 2026-06-12 (`Shivanshitri`) |
| Missing eval runs | No paper metrics | Run `run_experiment.py` after training |
| LaTeX eval too weak | Overstated claims | Use §7 rubric + human review |

---

## 15. Quick update log

| Date | Update |
|------|--------|
| 2026-05-20 | Initial matrix; milestones M0–M1; venv; tests 18/18 |
| 2026-05-20 | M2–M3: raw corpus, LaTeX rubric, holdout 25 |
| 2026-05-20 | M4: processed splits; QA gates |
| 2026-06-04 | Data refresh: train **544**; scripts renamed (`build_seed_corpus`, etc.); experiments `baseline`/`main`/`cpu_dev` |
| 2026-06-04 | M5 `cpu_dev` run complete: adapter saved at `results/training/cpu_dev/final_model/`; sanity loss ~10.7 |
| 2026-06-05 | M6 partial execution: `baseline` and `cpu_dev` full-test eval runs complete (`n=71`) and metrics saved |
| 2026-06-05 | M5 complete: imported Colab model zip to `results/training/final_model/` |
| 2026-06-05 | M6 update: `holdout` run complete (`n=25`); `main` run blocked by missing `HF_TOKEN` / Gemma gated access |
| 2026-06-12 | M7 verification: `verify_project.py` passed and `tests/test_deployment.py` passed (2/2); production latency/error metrics still pending main-model auth run |
| 2026-06-12 | HF auth complete: `HF_TOKEN` + Gemma-2 access verified; `run_experiment.py main` started (n=71, CPU) |
| | |

---

*Copy metric values from `findings.md` when runs complete.*
