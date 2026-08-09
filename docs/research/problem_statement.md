# Problem statement — MERIDIAN 0.1

**Date:** 2026-05-20

---

## Context

Students and researchers write theses, papers, and reports using **LaTeX** and formal academic English. Errors fall into three overlapping classes:

1. **Language:** grammar, spelling, word choice, agreement.  
2. **Structure (LaTeX):** broken commands, environments, citations, math delimiters, unbalanced braces.  
3. **Academic style:** abstract tone, clarity, consistency (common in arXiv-style text).

Large language models such as **Gemma-2** provide strong general fluency but are not specialized on the user’s correction patterns or on **recovering valid LaTeX** from corrupted input. Full model fine-tuning is expensive; practitioners need a **reproducible, budget-aware pipeline** from curated data to a deployable proofreading adapter.

---

## Problem

How can we **efficiently adapt** `google/gemma-2-2b`—using **LoRA supervised fine-tuning** and a **mixed dataset** (manual, arXiv-derived, synthetic)—so that the resulting system **MERIDIAN 0.1** reliably maps flawed academic/LaTeX input to high-quality corrected output, and how do we **measure** gains especially on **LaTeX validity** compared to the base model?

---

## Scope

**In scope**

- Instruction-formatted JSONL datasets (`instruction`, `input`, `output`, `category`, `source`).
- Training with Unsloth + TRL `SFTTrainer`, 4-bit loading, LoRA adapters.
- Categories: `proofread`, `latex`, `academic`.
- Automated metrics: ROUGE-L, BLEU-4, LaTeX validity; optional human evaluation.
- Ablation: training with vs without LaTeX-heavy subsets.

**Out of scope (v1.0)**

- Full-document PDF/Overleaf integration.
- Semantic verification of mathematical correctness.
- Multilingual support beyond English academic text.
- Training Gemma from scratch.

---

## Success criteria

| Criterion | Measure |
|-----------|---------|
| Improved correction quality | ROUGE-L on held-out test > base Gemma |
| LaTeX structure recovery | LaTeX validity rate > 90% on LaTeX test subset |
| Practical training | Completes on single consumer/cloud GPU with LoRA |
| Reproducibility | YAML configs + documented data pipeline |
| Research deliverable | Paper-quality figures, RQs answered with ablations |

---

## Stakeholders / use cases

- **Primary:** Researcher/student polishing thesis chapters and LaTeX snippets.  
- **Secondary:** Course project / workshop paper demonstrating efficient domain adaptation.

---

*See [research_design.md](research_design.md) for research questions, hypotheses, and experiment plan.*
