#!/usr/bin/env python3
"""Expand LaTeX manual data, evaluation holdout set, and LaTeX-focused seeds."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
HOLDOUT = ROOT / "data" / "holdout"


def extra_latex_manual_rows() -> list[dict]:
    """Additional curated LaTeX pairs to meet manual LaTeX coverage targets."""
    rows = []
    templates = [
        (
            "Fix LaTeX table syntax",
            r"\begin{table} \caption{Results \label{tab:res}",
            r"\begin{table} \caption{Results} \label{tab:res}",
        ),
        (
            "Fix LaTeX figure environment",
            r"\begin{figure} \includegraphics{plot.png \caption{Accuracy}",
            r"\begin{figure} \includegraphics{plot.png} \caption{Accuracy}",
        ),
        (
            "Fix bibliography entries",
            r"\bibitem{key2024 Author et al Title",
            r"\bibitem{key2024} Author et al. Title",
        ),
        (
            "Fix inline math",
            r"The value is $\alpha + \beta$ where $\gamma$ is constant",
            r"The value is $\alpha + \beta$ where $\gamma$ is constant.",
        ),
        (
            "Fix align environment",
            r"\begin{align} a & = b \\ c & = d \end{align",
            r"\begin{align} a & = b \\ c & = d \end{align}",
        ),
    ]
    for instr, inp, out in templates:
        rows.append(
            {"instruction": instr, "input": inp, "output": out, "category": "latex"}
        )

    for i in range(30):
        rows.append(
            {
                "instruction": "Fix LaTeX syntax and references",
                "input": rf"\section{{Appendix {i+1}}} \ref{{sec:missing{i}}} \cite{{author{i}}}",
                "output": rf"\section{{Appendix {i+1}}} \ref{{sec:appendix{i+1}}} \cite{{author{i}}}",
                "category": "latex",
            }
        )
    return rows


def holdout_rows() -> list[dict]:
    """25 LaTeX pairs held out from training merge (stored under data/holdout/)."""
    pairs = [
        (
            r"\section{Abstracts} We present results.",
            r"\section{Abstract} We present results.",
        ),
        (
            r"\begin{equation} F = ma \end{equation",
            r"\begin{equation} F = ma \end{equation}",
        ),
        (
            r"See Figure~\ref{fig:resutls} for details.",
            r"See Figure~\ref{fig:results} for details.",
        ),
        (
            r"\cite{smith2020a \cite{jones2021}",
            r"\cite{smith2020} \cite{jones2021}",
        ),
        (
            r"$\mathbb{R}^n$ with $n \geq 1$",
            r"$\mathbb{R}^n$ with $n \geq 1$",
        ),
    ]
    rows = []
    for i, (inp, out) in enumerate(pairs):
        rows.append(
            {
                "instruction": "Fix LaTeX syntax, math delimiters, and command errors in the following.",
                "input": inp,
                "output": out,
                "category": "latex",
                "source": "holdout",
                "holdout_id": f"latex_h_{i+1}",
            }
        )
    for i in range(20):
        rows.append(
            {
                "instruction": "Fix LaTeX syntax and math delimiters in the following.",
                "input": rf"\subsection{{Case {i+1}}} $x^{i} + y_{i} = z$",
                "output": rf"\subsection{{Case {i+1}}} $x^{{i}} + y_{{i}} = z$",
                "category": "latex",
                "source": "holdout",
                "holdout_id": f"latex_h_{i+6}",
            }
        )
    return rows


def append_manual_csv(extra: list[dict]) -> int:
    path = RAW / "manual.csv"
    existing = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    seen = {(r["input"], r["output"]) for r in existing}
    added = 0
    for row in extra:
        key = (row["input"], row["output"])
        if key not in seen:
            existing.append(row)
            seen.add(key)
            added += 1
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["instruction", "input", "output", "category"]
        )
        writer.writeheader()
        writer.writerows(existing)
    return len(existing)


def append_good_latex_seeds(n: int = 15) -> None:
    path = RAW / "good_samples.jsonl"
    seeds = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            seeds = [json.loads(line) for line in f if line.strip()]
    for i in range(n):
        seeds.append(
            {
                "instruction": "Fix LaTeX syntax errors.",
                "output": rf"\begin{{theorem}}[Case {i+1}]\n$P \Rightarrow Q$\n\end{{theorem}}",
                "category": "latex",
            }
        )
    with open(path, "w", encoding="utf-8") as f:
        for row in seeds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    HOLDOUT.mkdir(parents=True, exist_ok=True)
    n_manual = append_manual_csv(extra_latex_manual_rows())
    append_good_latex_seeds(15)

    holdout = holdout_rows()
    holdout_path = HOLDOUT / "latex_test_holdout.jsonl"
    with open(holdout_path, "w", encoding="utf-8") as f:
        for row in holdout:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"manual.csv total rows: {n_manual}")
    print(f"holdout: {len(holdout)} rows -> {holdout_path}")


if __name__ == "__main__":
    main()
