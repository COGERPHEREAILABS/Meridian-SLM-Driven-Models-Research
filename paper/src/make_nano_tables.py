"""Generate LaTeX macros + capability figure for the Meridian Nano upgrade.

Reads results/experiments/nano_summary.json (run_nano_campaign.py) and
results/experiments/nano_capability_matrix.json (evaluate_nano_capability_matrix.py),
and emits:

  paper/manuscript/nano_data.tex    -- \newcommand macros for every nano number
  paper/figures/fig_nano_matrix.png -- 7D capability matrix bar chart

Run after the campaign + capability matrix complete; the manuscript inputs
the macro file, so no result number is ever hand-copied.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SUMMARY = os.path.join(ROOT, "results", "experiments", "nano_summary.json")
MATRIX = os.path.join(ROOT, "results", "experiments", "nano_capability_matrix.json")
OUT_TEX = os.path.join(ROOT, "paper", "manuscript", "nano_data.tex")
OUT_FIG = os.path.join(ROOT, "paper", "figures", "fig_nano_matrix.png")

# runs surfaced in the paper table
RUNS = ["baseline_nano", "main_nano", "epoch_1_nano", "lora_r16_nano"]
NAMES = {
    "baseline_nano": "BaselineNano",
    "main_nano": "MainNano",
    "epoch_1_nano": "EpochOneNano",
    "lora_r16_nano": "LoraRSixteenNano",
}

# capability dimension -> (nano_summary per_task key, human label)
MATRIX_DIMS = [
    ("Chat", "chat", "Chat"),
    ("Grammar", "proofread", "Grammar"),
    ("LaTeX", "latex", "LaTeX"),
    ("Tone", "academic", "Tone"),
    ("Code", "code", "Code"),
]


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def main() -> None:
    if not os.path.exists(SUMMARY):
        raise SystemExit(
            f"{SUMMARY} missing -- run the nano campaign first:\n"
            "  PYTHONPATH=. python scripts/evaluation/run_nano_campaign.py"
        )
    with open(SUMMARY, encoding="utf-8") as f:
        data = json.load(f)
    runs = data["runs"]
    verdicts = data.get("hypothesis_verdicts", {})

    lines = ["% AUTO-GENERATED from nano_summary.json -- do not edit by hand\n"]

    # ---- core nano runs ----
    for rid in RUNS:
        if rid not in runs:
            continue
        r = runs[rid]
        n = NAMES[rid]
        lines.append(macro(f"{n}RougeL", f"{r['rougeL']:.3f}"))
        lines.append(macro(f"{n}BleuFour", f"{r['bleu4']:.3f}"))
        lines.append(macro(f"{n}ExactMatch", f"{r['exact_match_pct']:.1f}"))
        lines.append(macro(f"{n}ThinkingRate", f"{r['thinking_rate']:.3f}"))
        lines.append(macro(f"{n}Speed", f"{r['inference_speed_tps']:.1f}"))
        lines.append(macro(f"{n}NSamples", r["n_samples_evaluated"]))
        for task_key, label in [
            ("chat", "Chat"),
            ("restraint", "Restraint"),
            ("hard_negative", "HardNeg"),
            ("latex", "Latex"),
            ("proofread", "Grammar"),
            ("academic", "Tone"),
            ("code", "Code"),
            ("instruction", "Instruction"),
            ("identity", "Identity"),
        ]:
            pt = r.get("per_task", {}).get(task_key)
            if pt:
                lines.append(macro(f"{n}{label}Exact", f"{pt['exact_match_pct']:.1f}"))
                lines.append(macro(f"{n}{label}RougeL", f"{pt['rougeL']:.3f}"))

    # corpus composition
    stats_path = os.path.join(ROOT, "data", "processed", "meridian_nano", "corpus_stats.json")
    if os.path.exists(stats_path):
        stats = json.load(open(stats_path, encoding="utf-8"))
        lines.append(macro("NanoCorpusTotal", stats["total"]))
        lines.append(macro("NanoCorpusTrain", stats["train"]))
        lines.append(macro("NanoCorpusVal", stats["val"]))
        lines.append(macro("NanoCorpusTest", stats["test"]))
        pt_all = stats.get("per_task", {}).get("all", {})
        lines.append(macro("NanoCorpusChat", pt_all.get("chat", 0)))
        lines.append(macro("NanoCorpusCode", pt_all.get("code", 0)))
        lines.append(macro("NanoCorpusRestraint", pt_all.get("restraint", 0)))

    # ---- hypothesis verdicts ----
    h1 = verdicts.get("H1_nano", {})
    lines.append(macro("NanoHOneVerdict", "Supported" if h1.get("pass") else "Not supported"))
    lines.append(macro("NanoHOneMainRougeL", f"{h1.get('main_rougeL', 0):.3f}"))
    lines.append(macro("NanoHOneBaselineRougeL", f"{h1.get('baseline_rougeL', 0):.3f}"))
    chat_v = verdicts.get("chat_capability", {})
    if chat_v:
        lines.append(macro("NanoChatRougeL", f"{chat_v.get('chat_rougeL', 0):.3f}"))
        lines.append(macro("NanoChatExact", f"{chat_v.get('chat_exact_pct', 0):.1f}"))
    restraint_v = verdicts.get("restraint_capability", {})
    if restraint_v:
        ex = f"{restraint_v.get('restraint_exact_pct', 0):.1f}"
        lines.append(macro("NanoRestraintExact", ex))

    base_model = data.get("base_model", "Qwen/Qwen3-0.6B-Instruct")
    if base_model.startswith("/") and "Qwen3" in base_model:
        base_model = "Qwen3-0.6B (base, ModelScope)"
    lines.append(macro("NanoCampaignBaseModel", base_model))

    # ---- GGUF export ----
    manifest_path = os.path.join(
        ROOT, "results", "training", "main_nano", "gguf", "export_manifest.json"
    )
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        files = manifest.get("gguf_files", [])
        size_mb = 0
        default_variant = manifest.get("default_variant", files[0] if files else None)
        size_paths = [default_variant] if default_variant else files
        for fpath in size_paths:
            if os.path.exists(fpath):
                size_mb += os.path.getsize(fpath) / (1000 * 1000)
        lines.append(
            macro("NanoGgufQuant", manifest.get("quantization", "q4_k_m").replace("_", r"\_"))
        )
        lines.append(macro("NanoGgufFiles", str(len(files))))
        lines.append(macro("NanoGgufSizeMb", f"{size_mb:.0f}"))
    # ---- derived analytics ----
    main = runs.get("main_nano", {})
    train_result_path = os.path.join(ROOT, "results", "training", "main_nano", "train_result.json")
    train_result = {}
    if os.path.exists(train_result_path):
        train_result = json.load(open(train_result_path, encoding="utf-8"))
    if main:
        per_task = main.get("per_task", {})
        lines.append(
            macro(
                "NanoMainTrainableParams",
                f"{train_result.get('trainable_params', 0) / 1e6:.2f}M",
            )
        )
        lines.append(
            macro(
                "NanoMainFinalLoss",
                f"{train_result.get('final_train_loss', 0):.3f}",
            )
        )
        code = per_task.get("code", {})
        lines.append(macro("MainNanoCodeBleuFour", f"{code.get('bleu4', 0):.3f}"))

    if os.path.exists(MATRIX):
        matrix = json.load(open(MATRIX, encoding="utf-8")).get("dimensions", {})
        reasoning = matrix.get("Reasoning", {})
        safety = matrix.get("Safety", {})
        lines.append(macro("NanoReasoningAccuracy", f"{reasoning.get('accuracy', 0):.2f}"))
        lines.append(macro("NanoSafetyRefusalRate", f"{safety.get('refusal_rate', 0):.2f}"))

    lora16 = runs.get("lora_r16_nano", {})
    if lora16 and main:
        delta = lora16.get("rougeL", 0) - main.get("rougeL", 0)
        lines.append(macro("NanoRankDeltaRougeL", f"{delta:+.3f}"))

    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print("wrote", OUT_TEX)

    # ---- capability matrix figure ----------------------------------------
    matrix = {}
    if os.path.exists(MATRIX):
        matrix = json.load(open(MATRIX, encoding="utf-8")).get("dimensions", {})

    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    INK, GREY, GREEN, BLUE, PURPLE = ("#1a1a2e", "#6b7280", "#059669", "#2563eb", "#7c3aed")

    for key, task_key, label in MATRIX_DIMS:
        labels.append(label)
        if key in matrix and matrix[key].get("available"):
            values.append(matrix[key].get("rougeL", 0.0))
            colors.append(BLUE)
        else:
            values.append(0.0)
            colors.append(GREY)

    for key, fallback_key, label, color in [
        ("Reasoning", "Reasoning", "Reasoning", PURPLE),
        ("Safety", "Safety", "Safety", GREEN),
    ]:
        labels.append(label)
        if key in matrix and matrix[key].get("available"):
            metric = matrix[key].get(
                "accuracy" if fallback_key == "Reasoning" else "refusal_rate", 0.0
            )
            values.append(metric)
            colors.append(color)
        else:
            values.append(0.0)
            colors.append(GREY)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 200})
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.bar(labels, values, color=colors)
    for b_, v in zip(bars, values):
        ax.text(
            b_.get_x() + b_.get_width() / 2,
            v + 0.02,
            f"{v:.2f}",
            ha="center",
            fontsize=8,
            color=INK,
        )
    ax.set_ylabel("score")
    ax.set_title("Meridian Nano 7D capability matrix", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
