"""Generate LaTeX macros + results figure from measured campaign metrics.

Reads results/experiments/campaign_summary.json (written by
scripts/evaluation/run_reference_campaign.py) plus optional per-experiment
metrics files, and emits:

  paper/manuscript/results_data.tex   -- \newcommand macros for every number
  paper/figures/fig5_results.png      -- measured results bar chart

Run after the campaign completes; the manuscript \input's the macro file,
so no result number is ever hand-copied.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SUMMARY = os.path.join(ROOT, "results", "experiments", "campaign_summary.json")
OUT_TEX = os.path.join(ROOT, "paper", "manuscript", "results_data.tex")
OUT_FIG = os.path.join(ROOT, "paper", "figures", "fig5_results.png")

# Core campaign runs (always required)
RUNS = ["baseline_ref", "main_ref", "holdout_ref", "no_latex_ref", "lora_r8_ref",
        "epoch_1_ref", "manual_only_ref", "synthetic_only_ref"]
NAMES = {
    "baseline_ref": "Baseline",
    "main_ref": "Main",
    "holdout_ref": "Holdout",
    "no_latex_ref": "NoLatex",
    "lora_r8_ref": "LoraREight",
    "epoch_1_ref": "EpochOne",
    "manual_only_ref": "ManualOnly",
    "synthetic_only_ref": "SyntheticOnly",
}


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def fmt_train_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}\\,s"
    return f"{seconds/60:.1f}\\,min"


def load_run_metrics(run_dir: str) -> dict | None:
    """Load metrics.json from an individual experiment dir."""
    path = os.path.join(ROOT, "results", "experiments", run_dir, "metrics.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def load_train_result(run_id: str) -> dict | None:
    path = os.path.join(ROOT, "results", "training", run_id, "train_result.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    with open(SUMMARY, encoding="utf-8") as f:
        data = json.load(f)
    runs = data["runs"]
    verdicts = data.get("hypothesis_verdicts", {})

    lines = ["% AUTO-GENERATED from campaign_summary.json -- do not edit by hand\n"]

    # ---- core campaign runs ----
    for rid in RUNS:
        if rid not in runs:
            raise SystemExit(f"missing run: {rid} -- campaign incomplete")
        r = runs[rid]
        n = NAMES[rid]
        lines.append(macro(f"{n}RougeOne", f"{r['rouge1']:.3f}"))
        lines.append(macro(f"{n}RougeL", f"{r['rougeL']:.3f}"))
        lines.append(macro(f"{n}BleuFour", f"{r['bleu4']:.3f}"))
        lines.append(macro(f"{n}LatexValid", f"{r['latex_valid_pct']:.1f}"))
        lines.append(macro(f"{n}LatexValidSub", f"{r['latex_valid_pct_latex_subset']:.1f}"))
        lines.append(macro(f"{n}ExactMatch", f"{r['exact_match_pct']:.1f}"))
        lines.append(macro(f"{n}Speed", f"{r['inference_speed_tps']:.1f}"))
        lines.append(macro(f"{n}NSamples", r["n_samples_evaluated"]))

    # training metadata for core runs
    for rid in ["main_ref", "no_latex_ref", "lora_r8_ref", "epoch_1_ref",
                "manual_only_ref", "synthetic_only_ref"]:
        tr = load_train_result(rid)
        if tr:
            n = NAMES[rid]
            lines.append(macro(f"{n}TrainMin", fmt_train_time(tr["train_seconds"])))
            lines.append(macro(f"{n}TrainParams", f"{tr['trainable_params']/1e6:.2f}"))

    # ---- hypothesis verdicts ----
    h1 = verdicts.get("H1", {})
    h2 = verdicts.get("H2", {})
    h3 = verdicts.get("H3prime", {})
    lines.append(macro("HOneVerdict", "Supported" if h1.get("pass") else "Not supported"))
    lines.append(macro("HTwoVerdict", "Supported" if h2.get("pass") else "Not supported"))
    if h3:
        winner = h3.get("higher", "n/a")
        lines.append(macro("HThreePrimeWinner", winner))
        lines.append(macro("ManualOnlyRougeLShort", f"{h3.get('manual_rougeL', 0):.3f}"))
        lines.append(macro("SyntheticOnlyRougeLShort", f"{h3.get('synthetic_rougeL', 0):.3f}"))
    lines.append(macro("CampaignName", data.get("campaign", "reference_gpu").replace("_", "\\_")))
    lines.append(macro("CampaignBaseModel", data.get("base_model", "SmolLM2-135M-Instruct")))

    # relative improvement of main over baseline ROUGE-L
    b, m = runs["baseline_ref"]["rougeL"], runs["main_ref"]["rougeL"]
    delta = m - b
    lines.append(macro("MainVsBaselineDelta", f"{delta:+.3f}"))
    factor = (m / b) if b > 0 else float("inf")
    lines.append(macro("MainVsBaselineFactor",
                       f"{factor:.1f}$\\times$" if b > 0 else "$\\infty$"))

    # ---- new experiment: baseline model comparison ----
    baseline_models = ["phi2_ref", "tinyllama_ref", "smollm_main_ref"]
    for bm_id in baseline_models:
        bm = load_run_metrics(bm_id)
        if bm:
            pf = bm_id.replace("_ref", "").capitalize()
            lines.append(macro(f"{pf}RougeL", f"{bm['rougeL']:.3f}"))
            lines.append(macro(f"{pf}LatexValid", f"{bm['latex_valid_pct']:.1f}"))

    # ---- new experiment: curriculum learning ----
    cl = load_run_metrics("curriculum_learning")
    if cl:
        lines.append(macro("CurriculumEasyFirstRougeL", f"{cl.get('easy_first_rougeL', 0):.3f}"))
        lines.append(macro("CurriculumHardFirstRougeL", f"{cl.get('hard_first_rougeL', 0):.3f}"))
        lines.append(macro("CurriculumInterleavedRougeL", f"{cl.get('interleaved_rougeL', 0):.3f}"))

    # ---- new experiment: data quality frontier ----
    dq = load_run_metrics("data_quality_frontier")
    if dq:
        lines.append(macro("QualitySelected200RougeL", f"{dq.get('quality_selected_200', 0):.3f}"))

    # ---- new experiment: quantization ----
    qz = load_run_metrics("quantization_deep")
    if qz:
        lines.append(macro("Int4GptqRougeL", f"{qz.get('int4_gptq_rougeL', 0):.3f}"))
        lines.append(macro("Int4GgufRougeL", f"{qz.get('int4_gguf_rougeL', 0):.3f}"))

    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print("wrote", OUT_TEX)

    # ---- measured results figure -------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 200})
    INK, GREY, GREEN, BLUE, AMBER, PURPLE, RED = (
        "#1a1a2e", "#6b7280", "#059669", "#2563eb", "#d97706", "#7c3aed", "#dc2626")

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    bar_runs = ["baseline_ref", "main_ref", "no_latex_ref", "lora_r8_ref", "epoch_1_ref"]
    labels = [l.replace("\\_", "_") for l in
              ["baseline", "main", "no\\_latex", "lora\\_r8", "epoch\\_1"]]
    colors = [GREY, GREEN, AMBER, BLUE, PURPLE]

    panels = [
        ("ROUGE-L", "rougeL", 1.0),
        ("BLEU-4 (proxy)", "bleu4", 1.0),
        ("LaTeX validity % (latex subset)", "latex_valid_pct_latex_subset", 100.0),
    ]
    for ax, (title, key, top) in zip(axes, panels):
        vals = [runs[r][key] for r in bar_runs]
        bars = ax.bar(labels, vals, color=colors)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + top * 0.02,
                    f"{v:.3f}" if top == 1.0 else f"{v:.0f}",
                    ha="center", fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, max(max(vals) * 1.25, top * 0.12))
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Measured results, {data.get('campaign', 'reference_gpu')} campaign "
        f"(SmolLM2-135M-Instruct, seed 42, n={runs['main_ref']['n_samples_evaluated']}, GPU)",
        fontsize=10, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
