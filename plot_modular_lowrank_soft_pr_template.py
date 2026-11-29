#!/usr/bin/env python3
"""Render modular low-rank PR curves in the established DeepSets figure style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_soft_lfdr_dag_deepsets as core


MODELS = ("knn_bilateral", "ridge", "mlp_svd_profile", "gnn_svd_profile")
DISPLAY = {
    "knn_bilateral": "DAG bilateral kernel",
    "ridge": "DAG Ridge",
    "mlp_svd_profile": "DeepSets + SVD/profile",
    "gnn_svd_profile": "DAG GNN + SVD/profile",
}
COLORS = {
    "knn_bilateral": "#009E73",
    "ridge": "#CC79A7",
    "mlp_svd_profile": "#0072B2",
    "gnn_svd_profile": "#D55E00",
}

# The first non-zero soft mass occurs at ~1e-5 recall after a long leading
# zero-label plateau.  At figure resolution that segment lies on the y-axis.
# Keep it in exported curve tables/AP calculations, but decimate it for display.
DISPLAY_RECALL_FLOOR = 0.002


def display_curve(curve: pd.DataFrame) -> pd.DataFrame:
    """Return a visually resolvable curve anchored at the PR convention (0, 1)."""
    endpoint = curve.iloc[[0]]
    visible = curve[curve.soft_recall >= DISPLAY_RECALL_FLOOR]
    return pd.concat((endpoint, visible), ignore_index=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", type=Path, default=Path("results/modular_lowrank_soft_lfdr_v1"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    return p.parse_args()


def soft_pr(y: np.ndarray, score: np.ndarray, name: str) -> tuple[pd.DataFrame, float]:
    flat_y = y.astype(np.float64, copy=False).ravel()
    flat_score = score.astype(np.float32, copy=False).ravel()
    order = np.argsort(-flat_score, kind="stable")
    sorted_y = flat_y[order]
    cumulative = np.cumsum(sorted_y)
    ranks = np.arange(1, len(order) + 1, dtype=np.float64)
    total = float(cumulative[-1])
    recall = cumulative / total
    precision = cumulative / ranks
    ap = float(np.sum(precision * sorted_y) / total)
    recall_indices = np.searchsorted(recall, np.linspace(0, 1, 5001), side="left").clip(0, len(order) - 1)
    early_indices = np.geomspace(1, len(order), 1500).astype(np.int64) - 1
    indices = np.unique(np.concatenate(([0], recall_indices, early_indices, [len(order) - 1])))
    # Zero-recall observations arise when the highest-ranked pairs have Y=0.
    # Plotting them after the conventional (0, 1) endpoint creates a misleading
    # vertical segment at x=0.  Keep exactly one zero-recall point: (0, 1).
    indices = indices[recall[indices] > 0.0]
    observed = pd.DataFrame({
        "model": name,
        "selected_pairs": ranks[indices].astype(np.int64),
        "soft_recall": recall[indices],
        "soft_precision": precision[indices],
        "score_threshold": flat_score[order[indices]],
    })
    # Explicit PR-curve empty-selection endpoint required by convention.
    endpoint = pd.DataFrame({
        "model": [name], "selected_pairs": [0], "soft_recall": [0.0],
        "soft_precision": [1.0], "score_threshold": [np.inf],
    })
    return pd.concat((endpoint, observed), ignore_index=True), ap


def load_oof(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rows_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    scores_parts: dict[str, list[np.ndarray]] = {model: [] for model in (*MODELS, "marginal")}
    for fold in args.folds:
        saved = np.load(args.result_dir / f"repeat_{args.repeat}" / f"fold_{fold}" / "scores.npz")
        rows = saved["test_rows"].astype(np.int64)
        n_readouts = saved["marginal"].shape[1]
        y_path = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets" / f"r{args.repeat}_f{fold}_outer_test.float32.bin"
        y = np.asarray(core.load_soft_cache(y_path, len(rows), n_readouts))
        rows_parts.append(rows); y_parts.append(y)
        for model in scores_parts:
            scores_parts[model].append(saved[model].astype(np.float32))
    rows = np.concatenate(rows_parts)
    order = np.argsort(rows)
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("Duplicate OOF experiment rows.")
    return rows[order], np.concatenate(y_parts)[order], {m: np.concatenate(v)[order] for m, v in scores_parts.items()}


def render(model: str, model_curve: pd.DataFrame, marginal_curve: pd.DataFrame, model_ap: float,
           marginal_ap: float, metrics: pd.DataFrame, prevalence: float, out_dir: Path) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    color, orange, grey = COLORS[model], "#E69F00", "#777777"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    for ax in axes:
        shown_model = display_curve(model_curve)
        shown_marginal = display_curve(marginal_curve)
        ax.plot(shown_model.soft_recall, shown_model.soft_precision, color=color, lw=1.8,
                label=f"{DISPLAY[model]} (soft AP={model_ap:.3f})")
        ax.plot(shown_marginal.soft_recall, shown_marginal.soft_precision, color=orange, lw=1.5,
                ls="--", label=f"Readout marginal (soft AP={marginal_ap:.3f})")
        ax.axhline(prevalence, color=grey, lw=1.0, ls=":", label=f"Random ranking (mean Y={prevalence:.3f})")
        ax.set_xlabel("Soft recall"); ax.set_ylabel("Soft precision")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="both", color="#D9D9D9", lw=0.45, alpha=0.55)
    axes[0].set_title("A  Full exact OOF curve", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 0.20)
    axes[1].set_title("B  Early-recall operating region", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper right")
    item = metrics.loc[model]
    marginal = metrics.loc["marginal"]
    axes[1].text(
        0.98, 0.96,
        f"Macro soft AP: {item.soft_ap:.3f} vs {marginal.soft_ap:.3f}\n"
        f"Soft R@100: {item.soft_recall_at_100:.3f} vs {marginal.soft_recall_at_100:.3f}\n"
        f"n={int(item.n_conditions_all_included):,} conditions",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "boxstyle": "round,pad=0.3", "alpha": 0.92},
    )
    fig.suptitle("Soft-label precision–recall for DE prediction", fontsize=10, fontweight="bold")
    base = out_dir / f"oof_soft_pr_{model}_vs_marginal"
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_combined(curves: dict[str, pd.DataFrame], aps: dict[str, float], metrics: pd.DataFrame,
                    prevalence: float, out_dir: Path) -> None:
    """Four-model comparison in the established `all_models` two-panel layout."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    line_styles = {"knn_bilateral": "-", "ridge": "-.", "mlp_svd_profile": "-", "gnn_svd_profile": (0, (5, 2))}
    line_widths = {"knn_bilateral": 2.0, "ridge": 1.7, "mlp_svd_profile": 1.8, "gnn_svd_profile": 1.8}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.75), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.14, top=0.66, wspace=0.20)
    for ax in axes:
        for model in MODELS:
            curve = display_curve(curves[model])
            ax.plot(curve.soft_recall, curve.soft_precision, color=COLORS[model],
                    ls=line_styles[model], lw=line_widths[model],
                    label=f"{DISPLAY[model]} ({aps[model]:.3f})")
        ax.axhline(prevalence, color="#777777", ls=":", lw=1.0, label=f"Random ({prevalence:.3f})")
        ax.set_xlabel("Soft recall"); ax.set_ylabel("Soft precision")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(color="#D9D9D9", lw=0.45, alpha=0.55)
    axes[0].set_title("A  Full exact OOF curves", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 0.20)
    axes[1].set_title("B  Early-recall operating region", loc="left", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=3, frameon=False)
    axes[1].text(
        0.98, 0.96,
        f"Macro soft AP: {metrics.loc['knn_bilateral', 'soft_ap']:.3f} / "
        f"{metrics.loc['ridge', 'soft_ap']:.3f} / "
        f"{metrics.loc['mlp_svd_profile', 'soft_ap']:.3f} / "
        f"{metrics.loc['gnn_svd_profile', 'soft_ap']:.3f}\n"
        f"n={int(metrics.loc['knn_bilateral', 'n_conditions_all_included']):,} conditions",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.3,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "boxstyle": "round,pad=0.3", "alpha": 0.92},
    )
    fig.suptitle("Soft-label precision–recall for DE prediction", y=0.985, fontsize=10, fontweight="bold")
    base = out_dir / "oof_soft_pr_final_four_models_templated"
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows, y, scores = load_oof(args)
    metrics = pd.read_csv(args.result_dir / "oof_exact_metrics.csv").set_index("model")
    prevalence = float(y.mean())
    marginal_curve, marginal_ap = soft_pr(y, scores["marginal"], "marginal")
    report: dict[str, object] = {"n_pairs": int(y.size), "mean_y": prevalence, "models": {}}
    for model in MODELS:
        curve, ap = soft_pr(y, scores[model], model)
        pd.concat((curve, marginal_curve), ignore_index=True).to_csv(
            args.result_dir / f"oof_soft_pr_curves_{model}_vs_marginal.csv", index=False,
        )
        render(model, curve, marginal_curve, ap, marginal_ap, metrics, prevalence, args.result_dir)
        report["models"][model] = {"pooled_soft_ap": ap, "macro_soft_ap": float(metrics.loc[model, "soft_ap"])}
    render_combined(
        {model: soft_pr(y, scores[model], model)[0] for model in MODELS},
        {model: float(report["models"][model]["pooled_soft_ap"]) for model in MODELS},
        metrics, prevalence, args.result_dir,
    )
    (args.result_dir / "oof_soft_pr_template_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
