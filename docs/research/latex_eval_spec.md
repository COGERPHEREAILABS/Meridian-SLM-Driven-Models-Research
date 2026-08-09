# LaTeX evaluation specification

Defines metrics **M4** and **M5** in [METRICS_MATRIX.md](METRICS_MATRIX.md). Implemented in `src/utils/latex_check.py` and `src/evaluation/evaluator.py`.

## Validity rules

A model output is **valid** when all required checks pass:

| Rule | Check |
|------|-------|
| L1 | Balanced `{` and `}` |
| L2 | Even count of `$` delimiters (inline math) |
| L3 | No known broken commands (e.g. `\secton`) |
| L4 | Basic `\begin{X}` / `\end{X}` pairing (recommended) |
| L5 | Non-empty output |
| L6 | Output length ≥ 50% of input length (recommended) |

## Holdout set

`data/holdout/latex_test_holdout.jsonl` — 25 LaTeX pairs used for evaluation only.  
**Not** merged into `data/raw/` for training.

## Reporting

- **M4:** validity rate over all test predictions  
- **M5:** validity rate where `category == latex`  
- **holdout run:** `python scripts/evaluation/run_experiment.py holdout`
