# LaTeX corpora and data strategy

## External corpora surveyed

| Source | Usable for training? | Notes |
|--------|----------------------|-------|
| Overleaf / ShareLaTeX snippets | Limited | No bulk public corpus; use your own exports |
| arXiv LaTeX source (.tex) | Restricted | API gives **abstracts only** in MERIDIAN pipeline; full TeX needs separate download policy |
| TeX StackExchange | Possible (future) | Q&A pairs; license check required |
| Proofread corpora (JFLEG, etc.) | English only | Little LaTeX |

## Primary strategy (MERIDIAN 0.1)

1. **Manual curation** — highest quality LaTeX pairs (`manual.csv`, ≥80 LaTeX rows).
2. **Synthetic augmentation** — `apply_latex_errors()` + `good_samples.jsonl` seeds.
3. **arXiv abstracts** — academic category; grammar degradation, not native LaTeX.

## Limitations (for paper Discussion)

- Model optimizes **syntax-level** LaTeX recovery, not semantic math correctness.
- Short snippets ≠ full thesis document context.
- Synthetic errors may not cover all real author mistakes.
