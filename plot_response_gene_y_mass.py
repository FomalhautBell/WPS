#!/usr/bin/env python3
"""Plot the distribution of soft-label mass for response-gene rows q."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("results/modular_lowrank_soft_lfdr_v1")
LEGACY = Path("results/recall_priority_lfdr_soft_3x10")
MATRIX = Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz")


def main() -> None:
    readouts = pd.read_csv(MATRIX, usecols=[0]).iloc[:, 0].astype(str).tolist()
    n_readouts = len(readouts)
    mass = np.zeros(n_readouts, dtype=np.float64)
    n_conditions = 0

    for fold in range(1, 11):
        saved = np.load(ROOT / "repeat_1" / f"fold_{fold}" / "scores.npz")
        n_rows = len(saved["test_rows"])
        path = LEGACY / "shard_r1" / "fold_local_soft_targets" / f"r1_f{fold}_outer_test.float32.bin"
        y = np.memmap(path, dtype=np.float32, mode="r", shape=(n_rows, n_readouts))
        mass += np.asarray(y).sum(axis=0, dtype=np.float64)
        n_conditions += n_rows

    table = pd.DataFrame({"response_gene_q": readouts, "y_mass": mass})
    table.to_csv(ROOT / "response_gene_y_mass.csv", index=False)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    mean, median = float(mass.mean()), float(np.median(mass))
    fig, ax = plt.subplots(figsize=(5.8, 3.7), constrained_layout=True)
    ax.hist(mass, bins=60, color="#0072B2", edgecolor="white", linewidth=0.35)
    ax.axvline(median, color="#D55E00", lw=1.7, ls="--", label=f"Median = {median:.1f}")
    ax.axvline(mean, color="#009E73", lw=1.7, ls=":", label=f"Mean = {mean:.1f}")
    ax.set_title("Soft-label mass across response genes")
    ax.set_xlabel(f"Y mass per response gene q (sum over {n_conditions:,} conditions)")
    ax.set_ylabel("Number of response genes")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", lw=0.5, alpha=0.6)
    ax.legend(frameon=False)

    base = ROOT / "response_gene_y_mass_histogram"
    fig.savefig(base.with_suffix(".png"), dpi=400, facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)

    quantiles = np.quantile(mass, [0, .01, .05, .25, .5, .75, .95, .99, 1])
    summary = pd.DataFrame({
        "statistic": ["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max", "mean", "std"],
        "y_mass": [*quantiles, mean, float(mass.std())],
    })
    summary.to_csv(ROOT / "response_gene_y_mass_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"n_response_genes={n_readouts}; n_conditions={n_conditions}; zero_mass={(mass == 0).sum()}")


if __name__ == "__main__":
    main()
