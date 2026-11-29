#!/usr/bin/env python3
"""Publication-quality exact OOF soft-PR comparison for all fixed models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = ("dag_knn", "mlp_deepsets", "dag_ridge", "dag_gnn", "marginal")
DISPLAY = {
    "dag_knn": "DAG–KNN",
    "mlp_deepsets": "MLP–DeepSets",
    "dag_ridge": "DAG–Ridge",
    "dag_gnn": "DAG–GNN",
    "marginal": "Readout marginal",
}
STYLE = {
    "dag_knn": ("#009E73", "-", 2.0),
    "mlp_deepsets": ("#0072B2", "-", 1.8),
    "dag_ridge": ("#CC79A7", "-.", 1.6),
    "dag_gnn": ("#D55E00", (0, (5, 2)), 1.6),
    "marginal": ("#E69F00", "--", 1.5),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", type=Path, default=Path("results/soft_lfdr_four_models_fixed_v1"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    return p.parse_args()


def sampled_soft_pr(y: np.ndarray, score: np.ndarray, model: str) -> tuple[pd.DataFrame, float]:
    target = y.astype(np.float64, copy=False).ravel()
    prediction = score.astype(np.float32, copy=False).ravel()
    order = np.argsort(-prediction, kind="stable")
    sorted_y = target[order]
    cumulative = np.cumsum(sorted_y)
    ranks = np.arange(1, len(order) + 1, dtype=np.float64)
    total = float(cumulative[-1])
    recall = cumulative / total
    precision = cumulative / ranks
    ap = float(np.sum(precision * sorted_y) / total)
    recall_indices = np.searchsorted(recall, np.linspace(0, 1, 6001), side="left").clip(0, len(order) - 1)
    early_indices = np.geomspace(1, len(order), 2000).astype(np.int64) - 1
    chosen = np.unique(np.concatenate(([0], recall_indices, early_indices, [len(order) - 1])))
    return pd.DataFrame({
        "model": model,
        "selected_pairs": ranks[chosen].astype(np.int64),
        "soft_recall": recall[chosen],
        "soft_precision": precision[chosen],
        "score_threshold": prediction[order[chosen]],
    }), ap


def load_oof_y(args: argparse.Namespace, n_readouts: int) -> tuple[np.ndarray, np.ndarray]:
    rows_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for fold in args.folds:
        scores = np.load(args.result_dir / f"repeat_{args.repeat}" / f"fold_{fold}" / "scores.npz")
        rows = scores["test_rows"].astype(np.int64)
        cache = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets" / f"r{args.repeat}_f{fold}_outer_test.float32.bin"
        y = np.memmap(cache, dtype=np.float32, mode="r", shape=(len(rows), n_readouts))
        rows_parts.append(rows); y_parts.append(np.asarray(y))
    rows = np.concatenate(rows_parts)
    order = np.argsort(rows)
    return rows[order], np.concatenate(y_parts)[order]


def main() -> None:
    args = parse_args()
    first = np.load(args.result_dir / "oof_scores_dag_knn.npz")
    n_readouts = first["scores"].shape[1]
    rows, y = load_oof_y(args, n_readouts)
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("Duplicate OOF rows.")
    metrics = pd.read_csv(args.result_dir / "oof_exact_metrics.csv").set_index("model")
    curve_frames: list[pd.DataFrame] = []
    exact_ap: dict[str, float] = {}
    for model in MODEL_ORDER:
        saved = np.load(args.result_dir / f"oof_scores_{model}.npz")
        if not np.array_equal(saved["rows"], rows):
            raise RuntimeError(f"{model}: OOF rows do not match.")
        curve, exact_ap[model] = sampled_soft_pr(y, saved["scores"], model)
        curve_frames.append(curve)
    curves = pd.concat(curve_frames, ignore_index=True)
    curves.to_csv(args.result_dir / "oof_soft_pr_curves_all_models.csv", index=False)
    prevalence = float(y.mean())

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.75), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.14, top=0.70, wspace=0.20)
    for ax in axes:
        for model in MODEL_ORDER:
            curve = curves[curves.model == model]
            color, linestyle, width = STYLE[model]
            ax.plot(curve.soft_recall, curve.soft_precision, color=color, ls=linestyle, lw=width,
                    label=f"{DISPLAY[model]} ({exact_ap[model]:.3f})")
        ax.axhline(prevalence, color="#777777", ls=":", lw=1.0, label=f"Random ({prevalence:.3f})")
        ax.set_xlabel("Soft recall")
        ax.set_ylabel("Soft precision")
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(color="#D9D9D9", lw=0.45, alpha=0.55)
    axes[0].set_title("A  Full exact OOF curves", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 0.20)
    early = curves[curves.soft_recall <= 0.20].soft_precision
    axes[1].set_ylim(0, min(1.0, max(0.28, float(early.quantile(0.995)) * 1.05)))
    axes[1].set_title("B  Early-recall operating region", loc="left", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=3, frameon=False)
    best = metrics.loc["dag_knn"]
    axes[1].text(
        0.98, 0.96,
        f"Best overall: DAG–KNN\n"
        f"Macro soft AP={best.soft_ap:.3f}\n"
        f"Soft R@100={best.soft_recall_at_100:.3f}\n"
        f"n={int(best.n_conditions_all_included):,} conditions",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.3,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "boxstyle": "round,pad=0.3", "alpha": 0.92},
    )
    fig.suptitle("Exact OOF soft-label precision–recall for DE prediction", y=0.985, fontsize=10, fontweight="bold")
    base = args.result_dir / "oof_soft_pr_all_models"
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(json.dumps({
        "png": str(base.with_suffix('.png')), "exact_soft_ap": exact_ap,
        "random_mean_y": prevalence, "pairs": int(y.size),
    }, indent=2))


if __name__ == "__main__":
    main()
