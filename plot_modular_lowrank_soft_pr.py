#!/usr/bin/env python3
"""Publication-ready exact-OOF soft-label PR figures for modular low-rank models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FINAL = ("knn_bilateral", "ridge", "mlp_svd_profile", "gnn_svd_profile")
DISPLAY = {
    "knn_one_sided": "DAG KNN (one-sided)",
    "knn_bilateral": "DAG bilateral kernel",
    "ridge": "DAG Ridge",
    "mlp_base": "DeepSets (DAG)",
    "mlp_svd_profile": "DeepSets + SVD/profile",
    "gnn_base": "DAG GNN (multi-step)",
    "gnn_svd_profile": "DAG GNN + SVD/profile",
    "marginal": "Readout marginal",
}
STYLE = {
    "knn_one_sided": ("#009E73", "--", 1.6),
    "knn_bilateral": ("#009E73", "-", 2.1),
    "ridge": ("#CC79A7", "-.", 1.9),
    "mlp_base": ("#0072B2", "--", 1.5),
    "mlp_svd_profile": ("#0072B2", "-", 2.1),
    "gnn_base": ("#D55E00", "--", 1.5),
    "gnn_svd_profile": ("#D55E00", "-", 2.1),
    "marginal": ("#666666", ":", 1.3),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", type=Path, default=Path("results/modular_lowrank_soft_lfdr_v1"))
    return p.parse_args()


def read_curve(path: Path, model: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    needed = {"soft_recall", "soft_precision"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"{path} lacks {needed}")
    frame = frame.sort_values("soft_recall", kind="stable").reset_index(drop=True)
    # PR curves conventionally begin at the empty selection: recall=0 and
    # precision=1.  The stored ranking curve begins at the first selected pair,
    # so insert that endpoint explicitly rather than visually truncating it.
    endpoint = pd.DataFrame({
        "selected_pairs": [0], "soft_recall": [0.0], "soft_precision": [1.0],
        "score_threshold": [np.inf],
    })
    if len(frame) and float(frame.loc[0, "soft_recall"]) == 0.0:
        frame.loc[0, "soft_precision"] = 1.0
    else:
        frame = pd.concat((endpoint, frame), ignore_index=True)
    return frame.assign(model=model)


def format_axes(ax: plt.Axes, *, early: bool) -> None:
    ax.set_xlabel("Soft recall")
    ax.set_ylabel("Soft precision")
    ax.set_xlim(0, 0.05 if early else 1.0)
    # Do not crop the precision=1 PR endpoint in the magnified panel.
    ax.set_ylim(0, 1.0)
    ax.grid(color="#D9D9D9", lw=0.45, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.result_dir / "oof_exact_metrics.csv").set_index("model")
    curves = pd.concat(
        [read_curve(args.result_dir / f"oof_soft_pr_{model}.csv", model) for model in DISPLAY],
        ignore_index=True,
    )
    curves.to_csv(args.result_dir / "oof_soft_pr_curves_plot_data.csv", index=False)
    prevalence = float(metrics.loc["knn_bilateral", "soft_mass"] / metrics.loc["knn_bilateral", "n_pairs"] * metrics.loc["knn_bilateral", "n_conditions_all_included"])
    # `soft_mass` is macro mean per condition; the expression above recovers
    # total soft mass / total pairs without reading all OOF targets again.

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.1,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.55))
    for axis, early in zip(axes, (False, True), strict=True):
        for model in FINAL:
            curve = curves[curves.model == model]
            color, linestyle, width = STYLE[model]
            ap = metrics.loc[model, "pooled_soft_ap"]
            axis.plot(curve.soft_recall, curve.soft_precision, color=color, ls=linestyle, lw=width,
                      label=f"{DISPLAY[model]} ({ap:.3f})")
        axis.axhline(prevalence, color="#777777", ls=":", lw=1.0,
                     label=f"Soft-label prevalence ({prevalence:.3f})")
        format_axes(axis, early=early)
    axes[0].set_title("A  Full OOF precision--recall", loc="left", fontweight="bold")
    axes[1].set_title("B  Very-early recall (0--0.05)", loc="left", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.16, top=0.64, wspace=0.27)
    fig.suptitle("Exact grouped-OOF soft-label PR curves", y=0.985, fontsize=10, fontweight="bold")
    save(fig, args.result_dir / "oof_soft_pr_final_four_models")
    plt.close(fig)

    panels = (
        ("knn_one_sided", "knn_bilateral", "KNN: condition vs bilateral kernel"),
        ("ridge", "marginal", "Ridge: DAG representation vs marginal"),
        ("mlp_base", "mlp_svd_profile", "DeepSets: DAG vs SVD/profile"),
        ("gnn_base", "gnn_svd_profile", "GNN: multi-step DAG vs SVD/profile"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.45, 6.15), sharex=True, sharey=True)
    for label, ax, (base, enhanced, title) in zip("ABCD", axes.ravel(), panels, strict=True):
        for model in (base, enhanced):
            curve = curves[curves.model == model]
            color, linestyle, width = STYLE[model]
            ap = metrics.loc[model, "pooled_soft_ap"]
            ax.plot(curve.soft_recall, curve.soft_precision, color=color, ls=linestyle, lw=width,
                    label=f"{DISPLAY[model]} ({ap:.3f})")
        ax.axhline(prevalence, color="#777777", ls=":", lw=0.9)
        format_axes(ax, early=False)
        ax.set_title(f"{label}  {title}", loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="upper right", handlelength=2.6)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.095, top=0.95, hspace=0.34, wspace=0.25)
    save(fig, args.result_dir / "oof_soft_pr_architecture_ablation")
    plt.close(fig)

    ceiling = json.loads((args.result_dir / "test_retest_ceiling.json").read_text())
    report = {
        "n_conditions": int(metrics.loc["knn_bilateral", "n_conditions_all_included"]),
        "n_pairs": int(metrics.loc["knn_bilateral", "n_pairs"]),
        "soft_label_prevalence": prevalence,
        "final_model_pooled_soft_ap": {m: float(metrics.loc[m, "pooled_soft_ap"]) for m in FINAL},
        "test_retest_ceiling_pooled_soft_ap": ceiling["oracle_test_retest"]["pooled_soft_ap"],
        "test_retest_ceiling_macro_soft_ap": ceiling["oracle_test_retest"]["soft_ap"],
        "figure_note": "Curves are exact grouped-OOF soft-label PR curves; test-retest is a separate duplicate-column oracle ceiling, not a PR curve on the full OOF population.",
    }
    (args.result_dir / "oof_soft_pr_figure_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
