# paper/ — MERIDIAN research paper track

**Authors:** Shivanshi Tripathi (AI Researcher, Cogerphere AI Labs) · Yuvraj Pandey (AI Researcher, Cogerphere AI Labs)

| File | Purpose |
|---|---|
| [manuscript/main.pdf](manuscript/main.pdf) | Compiled paper (rebuild with `pdflatex`). |
| [manuscript/main.tex](manuscript/main.tex) | LaTeX source (8-section industry format). |
| [manuscript/results_data.tex](manuscript/results_data.tex) | Auto-generated metrics macros (do not edit by hand). |
| [src/make_manuscript_tables.py](src/make_manuscript_tables.py) | Regenerates macros + fig5 from `campaign_summary.json`. |
| [src/make_figures.py](src/make_figures.py) | Figures 1–4, 6 (architecture, taxonomy, dataset, params, roadmap). |

**Rebuild after a new campaign run:**
```bash
PYTHONPATH=. venv/bin/python scripts/evaluation/run_reference_campaign.py \
  --config configs/training/reference_gpu.yaml
python3 paper/src/make_manuscript_tables.py
python3 paper/src/make_figures.py
cd paper/manuscript && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
cp main.pdf ../MERIDIAN_0.1_Research_Paper.pdf
```
