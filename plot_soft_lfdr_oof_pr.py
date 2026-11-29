#!/usr/bin/env python3
"""Plot exact pooled soft-label PR curves from completed OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=Path("results/soft_lfdr_dag_deepsets_fixed_v1"))
    parser.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    return parser.parse_args()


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
    recall_grid = np.linspace(0, 1, 5001)
    recall_indices = np.searchsorted(recall, recall_grid, side="left").clip(0, len(order) - 1)
    early_indices = np.geomspace(1, len(order), 1500).astype(np.int64) - 1
    indices = np.unique(np.concatenate(([0], recall_indices, early_indices, [len(order) - 1])))
    frame = pd.DataFrame({
        "model": name,
        "selected_pairs": ranks[indices].astype(np.int64),
        "soft_recall": recall[indices],
        "soft_precision": precision[indices],
        "score_threshold": flat_score[order[indices]],
    })
    return frame, ap


def main() -> None:
    args = parse_args()
    all_y: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_marginal: list[np.ndarray] = []
    all_rows: list[np.ndarray] = []
    for fold in args.folds:
        saved = np.load(args.result_dir / f"repeat_{args.repeat}" / f"fold_{fold}" / "oof_scores.npz")
        rows = saved["test_rows"].astype(np.int64)
        scores = saved["scores"].astype(np.float32)
        cache = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets" / f"r{args.repeat}_f{fold}_outer_test.float32.bin"
        y = np.memmap(cache, dtype=np.float32, mode="r", shape=scores.shape)
        all_rows.append(rows)
        all_y.append(np.asarray(y))
        all_scores.append(scores)
        all_marginal.append(np.broadcast_to(saved["marginal_readout_scores"], scores.shape))

    rows = np.concatenate(all_rows)
    order = np.argsort(rows)
    y = np.concatenate(all_y)[order]
    scores = np.concatenate(all_scores)[order]
    marginal = np.concatenate(all_marginal)[order]
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("Duplicate OOF experiment rows.")

    model_curve, model_ap = soft_pr(y, scores, "DAG–DeepSets")
    marginal_curve, marginal_ap = soft_pr(y, marginal, "Readout marginal")
    curves = pd.concat((model_curve, marginal_curve), ignore_index=True)
    curves.to_csv(args.result_dir / "oof_soft_pr_curves_model_vs_marginal.csv", index=False)
    exact = json.loads((args.result_dir / "oof_exact_metrics.json").read_text())
    prevalence = float(y.mean())

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    blue, orange, grey = "#0072B2", "#E69F00", "#777777"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    for ax in axes:
        ax.plot(model_curve.soft_recall, model_curve.soft_precision, color=blue, lw=1.8,
                label=f"DAG–DeepSets (soft AP={model_ap:.3f})")
        ax.plot(marginal_curve.soft_recall, marginal_curve.soft_precision, color=orange, lw=1.5,
                ls="--", label=f"Readout marginal (soft AP={marginal_ap:.3f})")
        ax.axhline(prevalence, color=grey, lw=1.0, ls=":", label=f"Random ranking (mean Y={prevalence:.3f})")
        ax.set_xlabel("Soft recall")
        ax.set_ylabel("Soft precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="both", color="#D9D9D9", lw=0.45, alpha=0.55)
    axes[0].set_title("A  Full exact OOF curve", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 0.20)
    zoom = curves[curves.soft_recall <= 0.20].soft_precision
    axes[1].set_ylim(0, min(1.0, max(0.25, float(zoom.quantile(0.995)) * 1.06)))
    axes[1].set_title("B  Early-recall operating region", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].text(
        0.98, 0.96,
        f"Macro soft AP: {exact['soft_ap']:.3f} vs {exact['marginal_soft_ap']:.3f}\n"
        f"Soft R@100: {exact['soft_recall_at_100']:.3f} vs {exact['marginal_soft_recall_at_100']:.3f}\n"
        f"n={int(exact['n_conditions_all_included']):,} conditions",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "boxstyle": "round,pad=0.3", "alpha": 0.92},
    )
    fig.suptitle("Soft-label precision–recall for DE prediction", fontsize=10, fontweight="bold")
    base = args.result_dir / "oof_soft_pr_model_vs_marginal"
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(json.dumps({
        "png": str(base.with_suffix('.png')), "pdf": str(base.with_suffix('.pdf')),
        "model_soft_ap": model_ap, "marginal_soft_ap": marginal_ap,
        "mean_y": prevalence, "pairs": int(y.size),
    }, indent=2))


if __name__ == "__main__":
    main()
