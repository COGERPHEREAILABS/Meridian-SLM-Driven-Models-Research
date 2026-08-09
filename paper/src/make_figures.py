"""Generate publication figures for the MERIDIAN 0.1 paper PDF."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#444444",
        "figure.dpi": 200,
    }
)

INK = "#1a1a2e"
BLUE = "#2563eb"
LBLUE = "#dbeafe"
GREEN = "#059669"
LGREEN = "#d1fae5"
AMBER = "#d97706"
LAMBER = "#fef3c7"
PURPLE = "#7c3aed"
LPURPLE = "#ede9fe"
RED = "#dc2626"
GREY = "#6b7280"
LGREY = "#f3f4f6"


def box(ax, x, y, w, h, text, fc, ec, fs=8.5, weight="normal"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012",
        fc=fc, ec=ec, lw=1.2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=INK, weight=weight, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color=GREY):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=14, lw=1.4, color=color)
    ax.add_patch(a)


# ---------------------------------------------------------------- Figure 1
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    # sources
    box(ax, 2, 36, 16, 9, "arXiv abstracts\n(API metadata)", LBLUE, BLUE)
    box(ax, 2, 22, 16, 9, "Manual curation\n(self-authored)", LBLUE, BLUE)
    box(ax, 2, 8, 16, 9, "Synthetic corruption\n(augmentation.py)", LBLUE, BLUE)

    box(ax, 25, 20, 17, 13, "Processing & QA\nmerge · dedupe\nstratify · 6 gates", LGREY, GREY, weight="bold")
    box(ax, 48, 27, 18, 13, "LoRA SFT\nSmolLM2-135M (frozen)\nLoRA r=16 on q,v proj", LGREEN, GREEN, weight="bold")
    box(ax, 48, 7, 18, 11, "Splits\ntrain 544 / val 66 / test 71\nholdout 25 (LaTeX)", LAMBER, AMBER)
    box(ax, 72, 27, 12.5, 13, "Adapter\n~3.2M params\nsafetensors", LPURPLE, PURPLE)
    box(ax, 72, 7, 12.5, 11, "Evaluation\nROUGE · BLEU-4\nLaTeX rubric L1-L6", LPURPLE, PURPLE)
    box(ax, 88.5, 17, 10, 13, "Flask API\n:5000\nDocker", "#fee2e2", RED)

    for ys in (40.5, 26.5, 12.5):
        arrow(ax, 18.3, ys, 24.7, 26.5)
    arrow(ax, 42.3, 28.5, 47.7, 32)        # QA -> train
    arrow(ax, 42.3, 23.5, 47.7, 13.5)      # QA -> splits
    arrow(ax, 66.3, 33.5, 71.7, 33.5)      # SFT -> adapter
    arrow(ax, 78.2, 26.8, 78.2, 18.3)      # adapter -> eval
    arrow(ax, 66.3, 12.5, 71.7, 12.5)      # splits -> eval
    arrow(ax, 84.8, 33.5, 91, 30.2)        # adapter -> api
    ax.set_title("MERIDIAN 0.1 end-to-end pipeline: data collection through deployment",
                 fontsize=10.5, color=INK, pad=10)
    fig.savefig(os.path.join(OUT, "fig1_pipeline.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def fig2_taxonomy():
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    box(ax, 38, 33, 24, 7, "Academic text errors", LGREY, INK, weight="bold", fs=9.5)
    box(ax, 4, 19, 24, 7, "Language\n(category: proofread)", LBLUE, BLUE, weight="bold")
    box(ax, 38, 19, 24, 7, "LaTeX structure\n(category: latex)", LGREEN, GREEN, weight="bold")
    box(ax, 72, 19, 24, 7, "Academic style\n(category: academic)", LAMBER, AMBER, weight="bold")

    box(ax, 1, 4, 30, 9, "spelling · grammar / agreement\nword choice", "#ffffff", BLUE)
    box(ax, 34.5, 4, 31, 9, "command typos (\\secton) · braces\nmath delimiters · begin/end · cite/ref", "#ffffff", GREEN)
    box(ax, 69, 4, 30, 9, "tone · clarity\nconsistency (thesis / arXiv)", "#ffffff", AMBER)

    arrow(ax, 47, 32.7, 18, 26.5); arrow(ax, 50, 32.7, 50, 26.5); arrow(ax, 53, 32.7, 82, 26.5)
    arrow(ax, 16, 18.7, 16, 13.4); arrow(ax, 50, 18.7, 50, 13.4); arrow(ax, 84, 18.7, 84, 13.4)
    ax.set_title("Task and error taxonomy with training-data category mapping",
                 fontsize=10.5, color=INK, pad=8)
    fig.savefig(os.path.join(OUT, "fig2_taxonomy.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def fig3_dataset():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))

    # left: raw inventory by source
    files = ["manual", "arXiv", "synthetic", "synthetic_latex", "holdout"]
    totals = [160, 40, 321, 488, 25]
    latex = [90, 0, 138, 244, 25]
    colors = [BLUE, AMBER, GREY, PURPLE, RED]
    bars = ax1.bar(files, totals, color=colors, alpha=0.35, label="total rows")
    ax1.bar(files, latex, color=colors, label="latex-category rows")
    for b, t in zip(bars, totals):
        ax1.text(b.get_x() + b.get_width() / 2, t + 8, str(t), ha="center", fontsize=8)
    ax1.set_title("Raw corpus by source (n = 1,034 incl. holdout)", fontsize=9.5)
    ax1.set_ylabel("instruction pairs")
    ax1.tick_params(axis="x", rotation=18)
    ax1.legend(fontsize=7.5, frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    # right: train composition
    sizes = [330, 127, 87]
    labels = ["latex\n330 (60.7%)", "proofread\n127 (23.3%)", "academic\n87 (16.0%)"]
    ax2.pie(sizes, labels=labels, colors=[GREEN, BLUE, AMBER],
            startangle=90, textprops={"fontsize": 8.5},
            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax2.set_title("Training split composition (n = 544)", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_dataset.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4
def fig4_params():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    rows = [
        ("Full fine-tune\nSmolLM2-135M", 134_766_400, GREY),
        ("LoRA r=16 (q,v)\nMERIDIAN 0.1", 3_194_880, GREEN),
        ("LoRA r=8 (q,v)\nplanned ablation", 1_597_440, LGREEN.replace("#", "#")),
    ]
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [GREY, GREEN, AMBER]
    bars = ax.barh(names, vals, color=cols, height=0.55)
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    for b, v in zip(bars, vals):
        ax.text(v * 1.25, b.get_y() + b.get_height() / 2,
                f"{v/1e6:,.1f}M" if v < 1e9 else f"{v/1e9:.2f}B",
                va="center", fontsize=9, color=INK, weight="bold")
    ax.set_xlim(5e5, 2e10)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Trainable-parameter budget: 0.12% of the base model is updated", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_params.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 5
def fig5_results():
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    metrics = [
        ("ROUGE-L", 0.0, 0.60, 1.0),
        ("BLEU-4 (proxy)", 0.0, 0.30, 1.0),
        ("LaTeX validity (%)", 100.0, 90.0, 100.0),
    ]
    for ax, (name, base, target, top) in zip(axes, metrics):
        bars = ax.bar(["baseline\n[M]", "main\n[pending]"], [base, 0],
                      color=[GREY, "#ffffff"], edgecolor=[GREY, PURPLE],
                      linewidth=1.5)
        # dashed placeholder box for the pending run
        ph_h = top * 0.8
        ax.add_patch(plt.Rectangle((0.7, 0), 0.6, ph_h, fill=False,
                                   edgecolor=PURPLE, lw=1.4, ls="--"))
        ax.axhline(target, color=RED, lw=1.4, ls="--")
        ax.text(1.45, target, f" target {target:g}", color=RED, fontsize=8,
                va="center", ha="left")
        ax.text(1, top * 0.4, "?", ha="center", fontsize=20, color=PURPLE, weight="bold")
        ax.set_title(name, fontsize=9.5)
        ax.set_ylim(0, top * 1.15)
        ax.set_xlim(-0.6, 2.4)
        ax.spines[["top", "right"]].set_visible(False)
        if base > 0:
            ax.text(0, base * 0.92, f"{base:g}", ha="center", va="top",
                    fontsize=8.5, color="white", weight="bold")
    fig.suptitle("Measured zero-shot baseline vs. pre-registered targets "
                 "(production run pending; baseline LaTeX 100% is a rubric blind spot, see Sec. 5.2)",
                 fontsize=9.5, y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_results.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 6
def fig6_roadmap():
    fig, ax = plt.subplots(figsize=(9.0, 2.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
    stages = [
        (2, "v0.1 (this report)\npipeline complete\nbaseline measured", LGREEN, GREEN),
        (28, "v1.0\nmain eval + H1/H2 verdicts\nrelease tag", LBLUE, BLUE),
        (54, "v1.1\nablations: no_latex,\nlora_r8, epoch_1 · 2k+ pairs", LAMBER, AMBER),
        (80, "v2.x\nmulti-model · feedback loop\ndocument-level · compile check", LPURPLE, PURPLE),
    ]
    for x, label, fc, ec in stages:
        box(ax, x, 5, 19, 13, label, fc, ec, fs=8)
    for x in (21.3, 47.3, 73.3):
        arrow(ax, x, 11.5, x + 6.4, 11.5, color=INK)
    ax.set_title("MERIDIAN release roadmap", fontsize=10.5, color=INK, pad=8)
    fig.savefig(os.path.join(OUT, "fig6_roadmap.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_pipeline()
    fig2_taxonomy()
    fig3_dataset()
    fig4_params()
    fig5_results()
    fig6_roadmap()
    print("figures written to", os.path.abspath(OUT))
