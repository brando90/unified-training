#!/usr/bin/env python3
"""Plot Experiment 19 learning-curve means and paired gaps."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRACTIONS = ("000", "025", "050", "075", "100")
X = (0, 25, 50, 75, 100)
SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)


def main():
    payload = json.loads((HERE / "lc_summaries.json").read_text())
    analysis = json.loads((HERE / "analysis.json").read_text())
    by = {(r["arm"], r["seed"], r["fraction"]): 100.0 * r["acc"] for r in payload["rows"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))

    ax = axes[0]
    for arm, color, label in (
        ("interleaved", "#4C78A8", "interleaved"),
        ("stage_sorted", "#F58518", "staged"),
    ):
        means = [statistics.fmean(by[(arm, s, f)] for s in SEEDS) for f in FRACTIONS]
        sds = [statistics.stdev(by[(arm, s, f)] for s in SEEDS) for f in FRACTIONS]
        ax.errorbar(X, means, yerr=sds, marker="o", color=color, label=label, capsize=3)
        for seed in SEEDS:
            ax.plot(X, [by[(arm, seed, f)] for f in FRACTIONS], color=color, alpha=0.25, lw=0.8)
    ax.axvline(68.6, color="0.4", ls="--", lw=0.9, label="staged RL starts")
    ax.set_xlabel("Scheduled microbatches completed (%)")
    ax.set_ylabel("GSM8K accuracy on 256-item subset (%)")
    ax.set_title("Arm means ± sample SD, n=6 seeds")
    ax.set_xticks(X)
    ax.grid(True)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    means, los, his = [], [], []
    for frac in FRACTIONS:
        row = analysis["contrasts"][frac]
        means.append(row["mean"])
        los.append(row["mean"] - row["lo"])
        his.append(row["hi"] - row["mean"])
        ax.scatter([int(frac)] * 6, row["diffs"], color="0.45", s=18, zorder=3)
    ax.errorbar(X, means, yerr=[los, his], marker="o", color="#54A24B", capsize=3, label="mean ± 95% t")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvline(68.6, color="0.4", ls="--", lw=0.9)
    ax.set_xlabel("Scheduled microbatches completed (%)")
    ax.set_ylabel("Staged − interleaved GSM8K (percentage points)")
    ax.set_title("Paired gaps, six seeds, 256 questions")
    ax.set_xticks(X)
    ax.grid(True)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_exp = HERE / "figs"
    out_exp.mkdir(exist_ok=True)
    paper_figs = ROOT / "paper" / "figs"
    paper_figs.mkdir(exist_ok=True)
    for dest in (out_exp / "fig3_exp19.pdf", paper_figs / "fig3_exp19.pdf"):
        fig.savefig(dest)
        print(dest)


if __name__ == "__main__":
    main()
