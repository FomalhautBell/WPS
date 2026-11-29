#!/usr/bin/env python3
"""Plot cross-validated PR curves for the Cq-profile and GO KNN comparison.

The input is the fixed-recall-grid curve table produced by the evaluation
protocol.  Every curve is from one held-out outer fold; the lines below are
their mean and the shaded region is the central 90% fold-to-fold interval.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_STYLE = {
    "go_knn_matched_profile_subset": {
        "label": "GO KNN (matched $C_q$ subset)",
        "color": "#0072B2",  # Okabe–Ito blue
        "zorder": 3,
    },
    "response_column_profile_knn": {
        "label": "$C_q$-profile KNN",
        "color": "#D55E00",  # Okabe–Ito vermillion
        "zorder": 4,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def curve_summary(records: pd.DataFrame, model: str) -> pd.DataFrame:
    """Mean and central fold-to-fold interval at every fixed recall point."""
    curve = records.loc[records["model"] == model].copy()
    if curve.empty:
        raise ValueError(f"No PR records found for {model}")
    grouped = curve.groupby("recall", sort=True)["precision"]
    return grouped.agg(
        mean="mean",
        lower=lambda x: x.quantile(0.05),
        upper=lambda x: x.quantile(0.95),
    ).reset_index()


def draw_curve(ax: plt.Axes, summary: pd.DataFrame, model: str) -> None:
    style = MODEL_STYLE[model]
    # Precision=1 at recall=0 is the conventional, degenerate PR endpoint.
    # It conveys no ranking information and would compress the relevant range.
    data = summary.loc[summary["recall"] > 0]
    ax.fill_between(
        data["recall"], data["lower"], data["upper"],
        color=style["color"], alpha=0.15, linewidth=0, zorder=style["zorder"] - 1,
    )
    ax.plot(
        data["recall"], data["mean"], color=style["color"],
        label=style["label"], zorder=style["zorder"],
    )


def configure_axis(ax: plt.Axes, *, zoom: bool, chance_precision: float) -> None:
    ax.axhline(
        chance_precision, color="#7A7A7A", linestyle="--", linewidth=1.0,
        label=f"Test-pair prevalence ({chance_precision:.2%})", zorder=1,
    )
    if zoom:
        ax.set_xlim(0.80, 1.00)
        ax.set_ylim(0.010, 0.032)
        ax.set_title("High-recall region", pad=7)
        ax.axvline(0.90, color="#9A9A9A", linestyle=":", linewidth=0.9, zorder=1)
        ax.axvline(0.95, color="#9A9A9A", linestyle=":", linewidth=0.9, zorder=1)
        ax.text(0.901, 0.0308, "0.90", fontsize=8, color="#686868", va="top")
        ax.text(0.951, 0.0308, "0.95", fontsize=8, color="#686868", va="top")
    else:
        ax.set_xlim(0.00, 1.00)
        ax.set_ylim(0.00, 0.18)
        ax.set_title("Full recall range", pad=7)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, color="#D0D0D0", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def main() -> None:
    args = parse_args()
    records = pd.read_csv(args.pr_records)
    expected = set(MODEL_STYLE)
    found = set(records["model"].unique())
    missing = expected - found
    if missing:
        raise ValueError(f"Missing model(s) in PR records: {sorted(missing)}")

    summaries = {model: curve_summary(records, model) for model in MODEL_STYLE}
    # At recall=1 every pair has been selected, so precision equals prevalence.
    chance_precision = float(
        np.mean([summary.loc[summary["recall"] == 1.0, "mean"].iloc[0]
                 for summary in summaries.values()])
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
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

    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.30), constrained_layout=True)
    for ax, zoom in zip(axes, (False, True)):
        for model, summary in summaries.items():
            draw_curve(ax, summary, model)
        configure_axis(ax, zoom=zoom, chance_precision=chance_precision)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.10), columnspacing=1.25, handlelength=2.3)
    fig.suptitle("Fold-pooled PR curves across held-out pairs (descriptive; not macro P@R)",
                 y=1.16, fontsize=11, fontweight="bold")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "fig_cq_profile_vs_go_knn_pr"
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
