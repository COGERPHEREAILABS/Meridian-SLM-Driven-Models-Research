# Literature review — MERIDIAN 0.1

**Author / project:** MERIDIAN 0.1 — Gemma-2 LoRA fine-tuning for academic proofreading and LaTeX correction  
**Date:** 2026-05-20  
**Sources reviewed:** 12 (minimum met)

---

## 1. Research gap (summary)

General-purpose LLMs (including Gemma) can proofread plain English but often **fail on LaTeX structure**: unbalanced braces, broken commands (`\secton`), corrupted math delimiters, and thesis-specific style. Full fine-tuning of multi-billion-parameter models is costly; **parameter-efficient fine-tuning (LoRA)** on instruction-formatted pairs is a practical path for a focused academic/LaTeX assistant.

**MERIDIAN 0.1** addresses: *efficient specialization of Gemma-2-2B via Unsloth + LoRA on a mixed dataset (manual, arXiv, synthetic) with explicit LaTeX-aware augmentation and evaluation.*

---

## 2. Source table

| # | Topic | Reference | Relevance to MERIDIAN |
|---|--------|-----------|------------------------|
| 1 | Gemma family | Google. *Gemma: Open Models Based on Gemini Research and Technology* (2024). [arXiv:2403.08295](https://arxiv.org/abs/2403.08295) | Base model choice; open weights; instruction capability |
| 2 | Gemma 2 | Google. *Gemma 2: Improving Open Language Models at a Practical Size* (2024). [arXiv:2408.00118](https://arxiv.org/abs/2408.00118) | **Default base:** `google/gemma-2-2b` |
| 3 | LoRA | Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models* (2021). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Core fine-tuning method (`r`, `alpha`, target modules) |
| 4 | QLoRA | Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs* (2023). [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | 4-bit loading + adapter training |
| 5 | PEFT | Hugging Face PEFT library docs | Implementation of LoRA adapters |
| 6 | Instruction tuning | Wei et al. *Finetuned Language Models Are Zero-Shot Learners (FLAN)* (2022). [arXiv:2109.01652](https://arxiv.org/abs/2109.01652) | Instruction/input/output SFT format |
| 7 | Alpaca-style SFT | Taori et al. *Stanford Alpaca* (2023). GitHub / report | Chat-style `user`/`assistant` prompt template |
| 8 | TRL SFTTrainer | Hugging Face TRL documentation | Training loop used in `src/training/trainer.py` |
| 9 | Unsloth | Unsloth AI docs & GitHub | Faster training, memory savings for Gemma |
| 10 | GEC / proofreading | Napoles et al. *JFLEG* (2017); Bryant et al. *BEA-2019 shared task* | Metrics mindset (fluency, grammaticality); error correction benchmarks |
| 11 | Synthetic noise for GEC | Common practice: back-translation / noise injection | Justifies `augmentation.py` spelling/grammar/LaTeX degradation |
| 12 | LaTeX / scientific text | Knuth, *TeXbook*; Overleaf documentation; arXiv API terms | LaTeX error taxonomy; legal use of arXiv **metadata/abstracts** only |

---

## 3. Takeaways by theme

### 3.1 Models (Gemma-2-2B)

- Strong quality at **2B** scale for resource-constrained research.
- Requires Hugging Face license acceptance; not train-from-scratch in this project.

### 3.2 Efficient fine-tuning (LoRA + 4-bit)

- Train only adapter weights → small checkpoint, faster iteration.
- MERIDIAN config: `r=16`, `lora_alpha=32`, targets `q_proj`, `v_proj`.

### 3.3 Data for proofreading / LaTeX

- **Quality and task balance** matter more than raw scale (aligned with project README research notes).
- Three-source design: **manual** (high quality, LaTeX-heavy), **arXiv** (academic style), **synthetic** (scalable noise including LaTeX).

### 3.4 Evaluation

- **ROUGE / BLEU** for overlap with reference corrections.
- **LaTeX validity** (custom): brace balance, command well-formedness — not standard in GEC leaderboards but necessary for RQ2.

---

## 4. Positioning vs prior work

| Approach | Limitation | MERIDIAN contribution |
|----------|------------|------------------------|
| Zero-shot Gemma | Weak on consistent LaTeX structure | Supervised pairs with LaTeX category |
| Rule-based LaTeX linters | No semantic rewrites | Neural correction of phrasing + syntax |
| Full fine-tune | GPU/memory cost | LoRA + Unsloth + 4-bit |
| Generic GEC datasets | Little LaTeX | Dedicated LaTeX augmentation + manual rows |

---

## 5. Open questions (fed into research design)

See `research_design.md` for formal **RQ1–RQ3** and **H1–H3**.

---

## 6. Bibliography (BibTeX-ready short form)

```bibtex
@article{gemmateam2024gemma,
  title={Gemma: Open Models Based on Gemini Research and Technology},
  year={2024},
  eprint={2403.08295},
  archivePrefix={arXiv}
}
@article{hu2021lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and others},
  year={2021},
  eprint={2106.09685},
  archivePrefix={arXiv}
}
@article{dettmers2023qlora,
  title={QLoRA: Efficient Finetuning of Quantized LLMs},
  year={2023},
  eprint={2305.14314},
  archivePrefix={arXiv}
}
```

*(Expand in `paper/references.bib` for the final paper.)*
