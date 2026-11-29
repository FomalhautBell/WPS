#!/usr/bin/env python3
"""Plot the primary macro precision-at-target-recall trade-off.

This uses exactly the summary statistic previously reported: first calculate
precision at the requested recall separately for every held-out RNAi condition,
then macro-average conditions with >=5 positives.  It must not be confused with
a PR curve formed by pooling all (condition, readout) pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = {
    "go_knn_matched_profile_subset": ("GO KNN (matched $C_q$ subset)", "#0072B2", "o"),
    "response_column_profile_knn": ("$C_q$-profile KNN", "#D55E00", "s"),
}
TARGETS = np.array([0.80, 0.90, 0.95, 0.99])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    summary = summary.loc[
        summary["aggregation"].eq("macro_condition_bootstrap_npos_ge5")
        & summary["metric"].str.startswith("precision_at_recall_")
    ].copy()
    if summary.empty:
        raise ValueError("Macro precision-at-recall summary rows were not found.")
    summary["target_recall"] = summary["metric"].str.extract(r"([0-9]+\.[0-9]+)$").astype(float)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.15, 3.70))
    for model, (label, color, marker) in MODELS.items():
        sub = summary.loc[summary["model"].eq(model)].sort_values("target_recall")
        if not np.array_equal(sub["target_recall"].to_numpy(), TARGETS):
            raise ValueError(f"Unexpected target-recall grid for {model}")
        y = sub["value"].to_numpy()
        lower = sub["ci95_low"].to_numpy()
        upper = sub["ci95_high"].to_numpy()
        ax.errorbar(
            TARGETS, y, yerr=np.vstack((y - lower, upper - y)),
            color=color, marker=marker, markersize=5.6, capsize=3,
            elinewidth=1.15, linewidth=2.05, label=label, zorder=3,
        )
        value_at_90 = y[np.where(TARGETS == 0.90)[0][0]]
        ax.annotate(
            f"{value_at_90:.1%}", xy=(0.90, value_at_90),
            xytext=(5, 7 if model.startswith("go_") else -15),
            textcoords="offset points", fontsize=8.4, color=color,
        )

    ax.axvline(0.90, color="#9A9A9A", linestyle=":", linewidth=0.9, zorder=1)
    ax.set_xlim(0.79, 1.00)
    ax.set_ylim(0.00, 0.13)
    ax.set_xticks(TARGETS)
    ax.set_xlabel("Target recall")
    ax.set_ylabel("Macro precision at target recall")
    ax.grid(True, color="#D0D0D0", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2,
              columnspacing=1.5, handletextpad=0.55)
    fig.suptitle("Primary high-recall precision–recall trade-off", y=0.985,
                 fontsize=11, fontweight="bold")
    fig.text(
        0.5, 0.905,
        "Macro over held-out RNAi conditions with ≥5 positives; error bars are 95% condition-bootstrap CIs.",
        ha="center", va="center", fontsize=7.9, color="#4A4A4A",
    )
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.27, top=0.82)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "fig_macro_precision_at_target_recall"
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
