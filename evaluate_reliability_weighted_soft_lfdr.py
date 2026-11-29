#!/usr/bin/env python3
"""Reliability-weighted DE prediction with lfdr regression checks and dualFDR labels.

The required execution order is intentionally enforced:
1. ``--legacy_check`` uses the historical fold-local lfdr caches and reproduces
   the fixed k=64 KNN and marginal baselines.
2. ``--label_diagnostics`` constructs global EmpirDE ``Y=1-dualFDR`` labels,
   maps NA to Y=0, exports the tested mask, and produces diagnostics before any
   reliability-weighted model is trained.

The training/evaluation entry point is added only after the label mapping and
NA policy have been confirmed from the diagnostic outputs.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import evaluate_modular_lowrank_soft_lfdr as modular
import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


MODELS = ("knn_one_sided", "ridge", "mlp_base", "mlp_svd_profile", "gnn_base", "gnn_svd_profile", "marginal")


@dataclass(frozen=True)
class ReliabilityConfig:
    condition_neighbors: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)
    ridge_alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
    readout_rank: int = 32
    mlp_max_epochs: int = 60
    mlp_min_epochs: int = 4
    mlp_patience: int = 4
    gnn_max_epochs: int = 100
    gnn_min_epochs: int = 5
    gnn_patience: int = 5
    gnn_condition_batch: int = 64
    mlp_condition_batch: int = 16
    seed: int = 20260902


LEGACY_EXPECTED = {
    "knn_macro_soft_ap": 0.11603049133720371,
    "knn_pooled_soft_ap": 0.1384440104467692,
    "marginal_pooled_soft_ap": 0.06638344995876891,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    parser.add_argument("--dualfdr", type=Path, default=Path("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"))
    parser.add_argument("--wald", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    parser.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    parser.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/reliability_weighted_dualfdr_v1"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    parser.add_argument("--label_source", choices=("lfdr_cache", "dualfdr"), default="dualfdr")
    parser.add_argument("--dualfdr_c", type=float, default=0.5)
    parser.add_argument("--legacy_check", action="store_true")
    parser.add_argument("--label_diagnostics", action="store_true")
    parser.add_argument("--reliability_na_diagnostics", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lambda_bce", type=float, default=1.0)
    parser.add_argument("--self_rule", choices=("on", "off"), default="off")
    parser.add_argument("--zero_floor", action="store_true")
    parser.add_argument("--train_mask_na", action="store_true")
    parser.add_argument("--stratum_low", type=float, default=0.05)
    parser.add_argument("--stratum_high", type=float, default=0.3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--mlp-max-epochs", type=int, default=60)
    parser.add_argument("--gnn-max-epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-result-dir", type=Path, default=Path("results/soft_lfdr_four_models_fixed_v1"))
    parser.add_argument("--reuse-nonclassical-from", type=Path, default=None,
                        help="Reuse MLP/GNN/marginal fold scores from a completed compatible run; only KNN/Ridge are recomputed.")
    parser.add_argument("--ablation-table", type=Path, default=Path("results/reliability_weighted_dualfdr_v1/ablations.csv"))
    return parser.parse_args()


def read_raw_header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return [str(value) for value in next(csv.reader(handle))[1:]]


def occurrence_keys(names: Sequence[str]) -> list[tuple[str, int]]:
    seen: dict[str, int] = defaultdict(int)
    result = []
    for name in names:
        result.append((str(name), seen[str(name)]))
        seen[str(name)] += 1
    return result


def align_columns(source_names: Sequence[str], requested_names: Sequence[str], source_name: str) -> np.ndarray:
    lookup = {key: i for i, key in enumerate(occurrence_keys(source_names))}
    missing = [key for key in occurrence_keys(requested_names) if key not in lookup]
    if missing:
        raise ValueError(f"{source_name} lacks {len(missing)} requested condition occurrences; first={missing[0]}")
    return np.asarray([lookup[key] for key in occurrence_keys(requested_names)], dtype=np.int64)


def load_matrix_preserving_duplicate_columns(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    columns = read_raw_header(path)
    frame = pd.read_csv(path, index_col=0)
    rows = frame.index.astype(str).tolist()
    values = frame.to_numpy(dtype=np.float32, copy=True)
    if values.shape != (len(rows), len(columns)):
        raise RuntimeError(f"{path}: matrix/header mismatch {values.shape} vs {(len(rows), len(columns))}")
    return rows, columns, values


def build_gene_term_matrix(args: argparse.Namespace, conditions: list[str], readouts: list[str]):
    genes = sorted(set(conditions).union(readouts))
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    assignments, _ = core.build_dag_assignments(args, core.FixedConfig())
    gene_term, _ = compare.annotation_matrix(genes, assignments)
    return gene_to_row, gene_term


def run_legacy_check(args: argparse.Namespace) -> dict[str, object]:
    """Recompute the historical fixed-k baseline without self-rule or weights."""
    if args.label_source != "lfdr_cache":
        raise ValueError("--legacy_check must be run with --label_source lfdr_cache")
    conditions, readouts = core.load_axes(args.sparse_matrix)
    gene_to_row, gene_term = build_gene_term_matrix(args, conditions, readouts)
    rows_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    knn_parts: list[np.ndarray] = []
    marginal_parts: list[np.ndarray] = []

    for fold in args.folds:
        split_path = args.legacy_root / "final_merged" / "splits" / f"repeat_{args.repeat}" / f"fold_{fold}.json"
        split = json.loads(split_path.read_text())
        train_rows = core.rows_for_groups(conditions, split["outer_train_groups"])
        test_rows = core.rows_for_groups(conditions, split["test_groups"])
        cache_dir = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets"
        y_train = core.load_soft_cache(
            cache_dir / f"r{args.repeat}_f{fold}_outer_train.float32.bin", len(train_rows), len(readouts)
        )
        y_test = core.load_soft_cache(
            cache_dir / f"r{args.repeat}_f{fold}_outer_test.float32.bin", len(test_rows), len(readouts)
        )
        train_groups = [conditions[i] for i in train_rows]
        test_groups = [conditions[i] for i in test_rows]
        knn = compare.predict_knn(y_train, train_groups, test_groups, gene_term, gene_to_row, 64)
        marginal = np.broadcast_to(np.asarray(y_train).mean(axis=0), y_test.shape).astype(np.float32, copy=True)
        rows_parts.append(test_rows)
        y_parts.append(np.asarray(y_test))
        knn_parts.append(knn)
        marginal_parts.append(marginal)

    rows = np.concatenate(rows_parts)
    order = np.argsort(rows)
    if len(np.unique(rows)) != len(conditions) or not np.array_equal(rows[order], np.arange(len(conditions))):
        raise RuntimeError("Legacy OOF rows are not a complete unique condition axis.")
    y = np.concatenate(y_parts)[order]
    knn = np.concatenate(knn_parts)[order]
    marginal = np.concatenate(marginal_parts)[order]
    knn_metrics, _ = core.generalized_soft_metrics(y, knn, (100, 500))
    marginal_metrics, _ = core.generalized_soft_metrics(y, marginal, (100, 500))
    observed = {
        "knn_macro_soft_ap": float(knn_metrics["soft_ap"]),
        "knn_pooled_soft_ap": float(knn_metrics["pooled_soft_ap"]),
        "marginal_pooled_soft_ap": float(marginal_metrics["pooled_soft_ap"]),
    }
    differences = {key: observed[key] - LEGACY_EXPECTED[key] for key in LEGACY_EXPECTED}
    passed = all(abs(value) <= 0.001 for value in differences.values())
    report: dict[str, object] = {
        "passed": passed,
        "tolerance": 0.001,
        "label_source": "lfdr_cache",
        "fixed_k": 64,
        "self_rule": False,
        "reliability_weighting": False,
        "observed": observed,
        "expected": LEGACY_EXPECTED,
        "difference": differences,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "legacy_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError("Legacy regression check failed; stopping before dualFDR diagnostics/training.")
    return report


def build_dualfdr_labels(args: argparse.Namespace) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    conditions, readouts = core.load_axes(args.sparse_matrix)
    source_readouts, source_conditions, fdr = load_matrix_preserving_duplicate_columns(args.dualfdr)
    if len(source_readouts) != len(set(source_readouts)):
        raise ValueError("dualFDR response-gene rows must be unique.")
    readout_lookup = {gene: i for i, gene in enumerate(source_readouts)}
    missing_readouts = [gene for gene in readouts if gene not in readout_lookup]
    if missing_readouts:
        raise ValueError(f"dualFDR lacks {len(missing_readouts)} response genes; first={missing_readouts[0]}")
    condition_columns = align_columns(source_conditions, conditions, "dualFDR")
    readout_rows = np.asarray([readout_lookup[gene] for gene in readouts], dtype=np.int64)
    aligned_fdr = fdr[np.ix_(readout_rows, condition_columns)].T
    tested_mask = np.isfinite(aligned_fdr)
    c = float(args.dualfdr_c)
    if not 0 <= c < 1:
        raise ValueError("--dualfdr_c must satisfy 0 <= c < 1")
    filled_fdr = np.where(tested_mask, aligned_fdr, 1.0)
    y = np.clip((1.0 - filled_fdr - c) / (1.0 - c), 0.0, 1.0).astype(np.float32)
    return conditions, readouts, y, tested_mask, aligned_fdr


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_label_diagnostics(args: argparse.Namespace) -> dict[str, object]:
    if args.label_source != "dualfdr":
        raise ValueError("--label_diagnostics must be run with --label_source dualfdr")
    conditions, readouts, y, tested_mask, aligned_fdr = build_dualfdr_labels(args)
    output = args.output_dir
    diagnostics = output / "label_diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output / "dualfdr_labels_and_tested_mask.npz",
        y=y, tested_mask=tested_mask.astype(np.uint8),
        conditions=np.asarray(conditions), readouts=np.asarray(readouts), c=np.asarray(args.dualfdr_c),
    )
    data_report = {
        "label_source": "dualFDR",
        "label_locality": "global (EmpirDE estimated over full library)",
        "na_policy": "FDR=1, hence Y=0",
        "mapping": "clip((1 - FDR - c) / (1 - c), 0, 1)",
        "dualfdr_c": args.dualfdr_c,
        "conditions": len(conditions),
        "readouts": len(readouts),
    }
    (output / "data_report.json").write_text(json.dumps(data_report, indent=2) + "\n")

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    blue, orange, green, pink = "#0072B2", "#E69F00", "#009E73", "#CC79A7"

    finite_fdr = aligned_fdr[tested_mask].astype(np.float64)
    distribution_report = {
        "n_pairs": int(aligned_fdr.size),
        "n_tested": int(tested_mask.sum()),
        "na_fraction": float((~tested_mask).mean()),
        "tested_fdr_equal_1_fraction": float((finite_fdr == 1.0).mean()),
        "tested_fdr_lt_0_1_fraction": float((finite_fdr < 0.1).mean()),
        "tested_fdr_le_0_5_fraction": float((finite_fdr <= 0.5).mean()),
        "tested_fdr_quantiles": {
            str(q): float(np.quantile(finite_fdr, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)
        },
    }
    fig, ax = plt.subplots(figsize=(6.0, 3.7), constrained_layout=True)
    ax.hist(finite_fdr, bins=np.linspace(0, 1, 81), color=blue, edgecolor="white", linewidth=0.25)
    ax.set_yscale("log")
    ax.set_xlabel("dualFDR among tested pairs")
    ax.set_ylabel("Pair count (log scale)")
    ax.set_title("A. dualFDR distribution before label mapping")
    ax.grid(axis="y", color="#D9D9D9", lw=0.45, alpha=0.55)
    ax.text(
        .02, .97,
        f"NA/all={distribution_report['na_fraction']:.1%}\n"
        f"FDR=1/tested={distribution_report['tested_fdr_equal_1_fraction']:.1%}\n"
        f"FDR<0.1/tested={distribution_report['tested_fdr_lt_0_1_fraction']:.1%}",
        transform=ax.transAxes, va="top", ha="left",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": .92, "boxstyle": "round,pad=.3"},
    )
    save_figure(fig, diagnostics / "01_dualfdr_distribution")

    sparse = pd.read_csv(args.sparse_matrix, index_col=0)
    sparse_readouts = sparse.index.astype(str).tolist()
    if sparse_readouts != readouts:
        raise RuntimeError("Sparse matrix response axis changed after core.load_axes().")
    sparse_values = sparse.to_numpy(dtype=np.float32)
    original_zero_readouts = np.all(sparse_values == 0, axis=1)
    zero_y = y[:, original_zero_readouts].ravel().astype(np.float64)
    zero_report = {
        "n_original_all_zero_readouts": int(original_zero_readouts.sum()),
        "n_y_values": int(zero_y.size),
        "y_mean": float(zero_y.mean()),
        "y_median": float(np.median(zero_y)),
        "y_p95": float(np.quantile(zero_y, .95)),
        "y_p99": float(np.quantile(zero_y, .99)),
        "y_positive_fraction": float((zero_y > 0).mean()),
        "y_gt_0_5_fraction": float((zero_y > .5).mean()),
    }
    fig, ax = plt.subplots(figsize=(6.0, 3.7), constrained_layout=True)
    ax.hist(zero_y, bins=np.linspace(0, 1, 81), color=orange, edgecolor="white", linewidth=.25)
    ax.set_yscale("log")
    ax.set_xlabel("Y = 1 - dualFDR")
    ax.set_ylabel("Pair count (log scale)")
    ax.set_title(f"B. Y on {original_zero_readouts.sum()} original all-zero readouts")
    ax.grid(axis="y", color="#D9D9D9", lw=.45, alpha=.55)
    ax.axvline(zero_report["y_p99"], color=pink, ls="--", lw=1.5, label=f"99th percentile={zero_report['y_p99']:.3f}")
    ax.legend(frameon=False)
    save_figure(fig, diagnostics / "02_all_zero_readout_y_distribution")

    condition_mass = y.sum(axis=1, dtype=np.float64)
    readout_mass = y.sum(axis=0, dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    axes[0].hist(condition_mass, bins=60, color=green, edgecolor="white", linewidth=.25)
    axes[0].set_xlabel("Y mass per condition")
    axes[0].set_ylabel("Condition count")
    axes[0].set_title("C1. Condition mass")
    axes[1].hist(readout_mass, bins=60, color=blue, edgecolor="white", linewidth=.25)
    axes[1].set_xlabel("Y mass per readout")
    axes[1].set_ylabel("Readout count")
    axes[1].set_title("C2. Readout mass")
    for ax in axes:
        ax.grid(axis="y", color="#D9D9D9", lw=.45, alpha=.55)
    save_figure(fig, diagnostics / "03_condition_and_readout_mass")

    readout_index = {gene: i for i, gene in enumerate(readouts)}
    self_rows = np.asarray([i for i, gene in enumerate(conditions) if gene in readout_index], dtype=np.int64)
    self_cols = np.asarray([readout_index[conditions[i]] for i in self_rows], dtype=np.int64)
    self_y = y[self_rows, self_cols]
    self_tested = tested_mask[self_rows, self_cols]
    unique_self_genes = len({conditions[i] for i in self_rows})
    self_report = {
        "n_condition_rows_with_self_readout": int(len(self_rows)),
        "n_unique_condition_genes_with_self_readout": int(unique_self_genes),
        "y_self_gt_0_5_count": int((self_y > .5).sum()),
        "y_self_gt_0_5_fraction": float((self_y > .5).mean()),
        "y_self_na_to_zero_count": int((~self_tested).sum()),
        "y_self_na_to_zero_fraction": float((~self_tested).mean()),
        "y_self_equal_zero_fraction": float((self_y == 0).mean()),
    }
    pd.DataFrame({
        "row": self_rows, "condition_wbid": [conditions[i] for i in self_rows],
        "y_self": self_y, "self_tested": self_tested.astype(np.int8),
    }).to_csv(diagnostics / "self_y_values.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.0, 3.7), constrained_layout=True)
    ax.hist(self_y, bins=np.linspace(0, 1, 61), color=pink, edgecolor="white", linewidth=.25)
    ax.set_yscale("log")
    ax.set_xlabel("Y_self")
    ax.set_ylabel("Condition-row count (log scale)")
    ax.set_title(f"D. Self-pair Y ({unique_self_genes} genes; {len(self_rows)} condition rows)")
    ax.grid(axis="y", color="#D9D9D9", lw=.45, alpha=.55)
    ax.text(
        .98, .97,
        f"Y_self>0.5: {self_report['y_self_gt_0_5_count']} ({self_report['y_self_gt_0_5_fraction']:.1%})\n"
        f"NA→0: {self_report['y_self_na_to_zero_count']} ({self_report['y_self_na_to_zero_fraction']:.1%})",
        transform=ax.transAxes, va="top", ha="right",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": .92, "boxstyle": "round,pad=.3"},
    )
    save_figure(fig, diagnostics / "04_self_y_distribution")

    report: dict[str, object] = {
        "mapping_under_diagnosis": {"c": args.dualfdr_c, "na_policy": "FDR=1 -> Y=0"},
        "dualfdr": distribution_report,
        "all_zero_readout_negative_control": zero_report,
        "mass": {
            "condition": {str(q): float(np.quantile(condition_mass, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
            "readout": {str(q): float(np.quantile(readout_mass, q)) for q in (0, .05, .25, .5, .75, .95, 1)},
        },
        "self": self_report,
    }
    (diagnostics / "label_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame({
        "row": np.arange(len(conditions)), "condition_wbid": conditions,
        "soft_mass": condition_mass, "tested_pairs": tested_mask.sum(axis=1),
    }).to_csv(diagnostics / "condition_label_summary.csv", index=False)
    pd.DataFrame({
        "readout": readouts, "soft_mass": readout_mass,
        "tested_conditions": tested_mask.sum(axis=0), "original_all_zero": original_zero_readouts.astype(np.int8),
    }).to_csv(diagnostics / "readout_label_summary.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)
    return report


def aligned_wald_by_condition(args: argparse.Namespace, conditions: list[str], readouts: list[str]) -> np.ndarray:
    source_readouts, source_conditions, wald = load_matrix_preserving_duplicate_columns(args.wald)
    readout_lookup = {gene: i for i, gene in enumerate(source_readouts)}
    missing = [gene for gene in readouts if gene not in readout_lookup]
    if missing:
        raise ValueError(f"Wald matrix lacks {len(missing)} response genes; first={missing[0]}")
    condition_columns = align_columns(source_conditions, conditions, "Wald")
    readout_rows = np.asarray([readout_lookup[gene] for gene in readouts], dtype=np.int64)
    return wald[np.ix_(readout_rows, condition_columns)].T


def run_reliability_na_diagnostics(args: argparse.Namespace) -> dict[str, object]:
    """Check high-Wald-signal/low-label-mass rows and the NA axis structure."""
    if args.label_source != "dualfdr":
        raise ValueError("--reliability_na_diagnostics requires --label_source dualfdr")
    conditions, readouts, y, tested_mask, _ = build_dualfdr_labels(args)
    wald = aligned_wald_by_condition(args, conditions, readouts)
    z_clip = np.clip(wald.astype(np.float64), -10.0, 10.0)
    mean_z2 = np.nanmean(z_clip**2, axis=1)
    lambda_hat = np.maximum(mean_z2 - 1.0, 0.0)
    r_hat = lambda_hat / (1.0 + lambda_hat)
    mass = y.sum(axis=1, dtype=np.float64)
    condition_na = 1.0 - tested_mask.mean(axis=1)
    readout_na = 1.0 - tested_mask.mean(axis=0)
    high = r_hat >= .3
    high_zero = high & (mass == 0)
    high_le_one = high & (mass <= 1)
    high_le_five = high & (mass <= 5)

    diagnostics = args.output_dir / "label_diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({
        "row": np.arange(len(conditions)), "condition_wbid": conditions,
        "lambda_hat": lambda_hat, "r_hat": r_hat, "soft_mass": mass,
        "na_fraction": condition_na, "high_stratum_at_r_0_3": high.astype(np.int8),
    })
    table.to_csv(diagnostics / "reliability_na_condition_table.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.0, 4.1), constrained_layout=True)
    ax.scatter(lambda_hat + 1e-3, mass + 1e-3, s=13, alpha=.55, color="#0072B2", linewidths=0)
    if high_le_one.any():
        ax.scatter(
            lambda_hat[high_le_one] + 1e-3, mass[high_le_one] + 1e-3,
            s=29, facecolors="none", edgecolors="#D55E00", linewidths=.9,
            label=f"r≥0.3 and mass≤1 (n={high_le_one.sum()})",
        )
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(.3 / .7 + 1e-3, color="#777777", lw=1, ls="--")
    ax.axhline(1 + 1e-3, color="#777777", lw=1, ls=":")
    ax.set_xlabel("lambda_hat + 0.001 (log scale)")
    ax.set_ylabel("dualFDR Y mass + 0.001 (log scale)")
    ax.set_title(f"Wald reliability vs dualFDR label mass (c={args.dualfdr_c:g})")
    ax.grid(color="#D9D9D9", lw=.45, alpha=.5)
    if high_le_one.any():
        ax.legend(frameon=False, loc="lower right")
    save_figure(fig, diagnostics / "05_lambda_vs_mass")

    fig, ax = plt.subplots(figsize=(6.0, 3.7), constrained_layout=True)
    ax.hist(condition_na, bins=np.linspace(0, 1, 51), color="#009E73", edgecolor="white", linewidth=.3)
    ax.axvline(np.median(condition_na), color="#D55E00", lw=1.6, ls="--",
               label=f"median={np.median(condition_na):.1%}")
    ax.set_xlabel("NA fraction within a condition row")
    ax.set_ylabel("Condition count")
    ax.set_title("Condition-level dualFDR missingness")
    ax.grid(axis="y", color="#D9D9D9", lw=.45, alpha=.55)
    ax.legend(frameon=False)
    save_figure(fig, diagnostics / "06_condition_na_fraction")

    missing_by_readout = (~tested_mask).sum(axis=0)
    total_missing = int((~tested_mask).sum())
    report: dict[str, object] = {
        "dualfdr_c": args.dualfdr_c,
        "lambda_mass": {
            "pearson_log1p": float(np.corrcoef(np.log1p(lambda_hat), np.log1p(mass))[0, 1]),
            "spearman": float(pd.Series(lambda_hat).corr(pd.Series(mass), method="spearman")),
            "high_definition": "r_hat >= 0.3 (lambda_hat >= 0.428571)",
            "n_high": int(high.sum()),
            "n_high_mass_eq_0": int(high_zero.sum()),
            "n_high_mass_le_1": int(high_le_one.sum()),
            "n_high_mass_le_5": int(high_le_five.sum()),
        },
        "condition_na_fraction": {
            str(q): float(np.quantile(condition_na, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)
        },
        "readout_na_fraction": {
            str(q): float(np.quantile(readout_na, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)
        },
        "axis_concentration": {
            "condition_na_sd": float(condition_na.std()),
            "readout_na_sd": float(readout_na.std()),
            "conditions_na_ge_0_5": int((condition_na >= .5).sum()),
            "conditions_na_ge_0_75": int((condition_na >= .75).sum()),
            "readouts_na_ge_0_9": int((readout_na >= .9).sum()),
            "readouts_always_na": int((readout_na == 1).sum()),
            "fraction_all_missing_cells_from_readouts_na_ge_0_9": float(
                missing_by_readout[readout_na >= .9].sum() / max(total_missing, 1)
            ),
        },
    }
    (diagnostics / "reliability_na_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def reliability_weights(lambda_hat: np.ndarray, rows: np.ndarray, reference_rows: np.ndarray,
                        gamma: float, mass: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    cap = float(np.quantile(lambda_hat[reference_rows], .95))
    weight = np.clip(lambda_hat[rows], 0, cap) ** gamma
    if mass is not None:
        weight = np.where(mass > 0, weight, 0.0)
    mean = float(weight.mean())
    if mean > 0:
        weight = weight / mean
    return weight.astype(np.float32), cap


def row_metrics(y: np.ndarray, score: np.ndarray, mask: np.ndarray | None = None) -> pd.DataFrame:
    records = []
    for i in range(len(y)):
        valid = np.ones(y.shape[1], bool) if mask is None else mask[i].astype(bool)
        target = y[i, valid].astype(np.float64); pred = score[i, valid]
        mass = float(target.sum())
        rec: dict[str, float] = {"soft_mass": mass, "tested_pairs": int(valid.sum())}
        if mass <= 0 or not len(target):
            rec.update({"soft_ap": math.nan, "soft_recall_at_100": math.nan, "soft_recall_at_500": math.nan})
        else:
            order = np.argsort(-pred, kind="stable"); sy = target[order]; cumulative = np.cumsum(sy)
            ranks = np.arange(1, len(sy) + 1, dtype=np.float64)
            rec["soft_ap"] = float(np.sum((cumulative / ranks) * sy) / mass)
            for k in (100, 500): rec[f"soft_recall_at_{k}"] = float(cumulative[min(k, len(sy))-1] / mass)
        records.append(rec)
    return pd.DataFrame(records)


def weighted_validation(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> float:
    ap = row_metrics(y, score).soft_ap.to_numpy()
    valid = np.isfinite(ap) & (weights > 0)
    return float(np.sum(weights[valid] * ap[valid]) / np.sum(weights[valid])) if valid.any() else -math.inf


def apply_rule(score: np.ndarray, rows: np.ndarray, conditions: list[str], readout_index: dict[str, int], enabled: bool) -> np.ndarray:
    return modular.apply_self_rule(score, rows, conditions, readout_index) if enabled else np.clip(score, 0, 1).astype(np.float32)


def prepare_train_target(y: np.ndarray, zero_cols: np.ndarray, zero_floor: bool) -> tuple[np.ndarray, float]:
    target = np.array(y, dtype=np.float32, copy=True)
    floor = float(np.quantile(target[:, zero_cols], .99)) if zero_floor else 0.0
    if zero_floor and floor > 0: target[target < floor] = 0
    return target, floor


def weighted_loss(logits: torch.Tensor, target: torch.Tensor, row_weight: torch.Tensor,
                  lambda_bce: float, positive_weight: float, pair_mask: torch.Tensor | None) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    raw = raw * (1.0 + (positive_weight - 1.0) * target)
    if pair_mask is None:
        bce_i = raw.mean(1)
    else:
        bce_i = (raw * pair_mask).sum(1) / pair_mask.sum(1).clamp_min(1)
    mass = target.sum(1); valid = mass > 1e-8
    listwise = torch.zeros_like(mass)
    if valid.any():
        distribution = target[valid] / mass[valid, None]
        listwise[valid] = -(distribution * F.log_softmax(logits[valid], dim=1)).sum(1) / math.log(target.shape[1])
    effective = row_weight * valid.to(row_weight.dtype)
    return (effective * (listwise + lambda_bce * bce_i)).sum() / effective.sum().clamp_min(1e-8)


def train_mlp_weighted(y_train: np.ndarray, train_rows: np.ndarray, embedding: np.ndarray,
                       condition_nodes: np.ndarray, readout_nodes: np.ndarray, conditions: list[str],
                       weights: np.ndarray, mask: np.ndarray | None, epochs: int, seed: int,
                       lambda_bce: float, device: torch.device, config: ReliabilityConfig,
                       y_val: np.ndarray | None = None, val_rows: np.ndarray | None = None,
                       val_weights: np.ndarray | None = None, self_enabled: bool = False,
                       readout_index: dict[str, int] | None = None):
    core.set_seed(seed); cfg = core.FixedConfig(annotation_rank=embedding.shape[1])
    y = torch.as_tensor(y_train, device=device); rw = torch.as_tensor(weights, device=device)
    pm = torch.as_tensor(mask.astype(np.float32), device=device) if mask is not None else None
    ca = torch.as_tensor(embedding[condition_nodes[train_rows]], device=device)
    ra = torch.as_tensor(embedding[readout_nodes], device=device)
    groups = [conditions[i] for i in train_rows]; ug = sorted(set(groups)); gm = {g:i for i,g in enumerate(ug)}
    inv = torch.as_tensor([gm[g] for g in groups], device=device)
    context = core.ResponseContext(y, ca, inv, len(ug))
    model = core.DagDeepSetsPredictor(cfg, y.shape[1], y.mean(0).cpu().numpy()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best=-math.inf; best_epoch=epochs; best_state=None; stale=0; history=[]
    all_rid = torch.arange(y.shape[1], device=device)
    for epoch in range(1, epochs+1):
        model.train(); order=np.random.default_rng(core.stable_seed(seed,epoch)).permutation(len(y)); losses=[]
        for start in range(0,len(order),config.mlp_condition_batch):
            ridx=torch.as_tensor(order[start:start+config.mlp_condition_batch],device=device)
            opt.zero_grad(set_to_none=True); chunks=[]
            for rs in range(0,y.shape[1],cfg.batch_readouts):
                rid=all_rid[rs:rs+cfg.batch_readouts]
                chunks.append(model(ca[ridx],ra[rid],rid,context,inv[ridx]))
            logits=torch.cat(chunks,1)
            loss=weighted_loss(logits,y[ridx],rw[ridx],lambda_bce,cfg.soft_positive_weight,None if pm is None else pm[ridx])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip); opt.step(); losses.append(float(loss.detach()))
        event={"epoch":epoch,"train_loss":float(np.mean(losses))}
        if y_val is not None:
            assert val_rows is not None and val_weights is not None and readout_index is not None
            pred=core.predict(model,torch.as_tensor(embedding[condition_nodes[val_rows]],device=device),ra,context,cfg.batch_conditions,cfg.batch_readouts)
            pred=apply_rule(pred,val_rows,conditions,readout_index,self_enabled); value=weighted_validation(y_val,pred,val_weights)
            event["validation_lambda_weighted_soft_ap"]=value
            if epoch>=config.mlp_min_epochs:
                if value>best+1e-7: best=value; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else: stale+=1
                if stale>=config.mlp_patience: history.append(event); break
        history.append(event)
    if best_state is not None: model.load_state_dict(best_state)
    return model, context, best_epoch, history


@torch.no_grad()
def predict_mlp(model, context, embedding, condition_nodes, rows, readout_nodes, device):
    cfg=core.FixedConfig(annotation_rank=embedding.shape[1])
    return core.predict(model,torch.as_tensor(embedding[condition_nodes[rows]],device=device),
                        torch.as_tensor(embedding[readout_nodes],device=device),context,cfg.batch_conditions,cfg.batch_readouts)


def train_gnn_weighted(y_train: np.ndarray, train_nodes_np: np.ndarray, graph, readout_nodes_np: np.ndarray,
                       weights: np.ndarray, mask: np.ndarray | None, epochs: int, seed: int,
                       lambda_bce: float, device: torch.device, config: ReliabilityConfig,
                       y_val: np.ndarray | None = None, val_nodes_np: np.ndarray | None = None,
                       val_weights: np.ndarray | None = None, val_rows: np.ndarray | None = None,
                       conditions: list[str] | None = None, readout_index: dict[str,int] | None = None,
                       self_enabled: bool = False):
    core.set_seed(seed); cfg=compare.ComparisonConfig(gnn_epochs=epochs)
    x,ei,ew=(z.to(device) for z in graph); tn=torch.as_tensor(train_nodes_np,device=device); rn=torch.as_tensor(readout_nodes_np,device=device)
    y=torch.as_tensor(y_train,device=device); rw=torch.as_tensor(weights,device=device)
    pm=torch.as_tensor(mask.astype(np.float32),device=device) if mask is not None else None
    model=compare.DagGcnMatrixPredictor(x.shape[1],y.shape[1],y.mean(0).cpu().numpy(),cfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    best=-math.inf; best_epoch=epochs; best_state=None; stale=0; history=[]
    for epoch in range(1,epochs+1):
        model.train(); order=np.random.default_rng(core.stable_seed(seed,epoch)).permutation(len(y)); losses=[]
        for start in range(0,len(order),config.gnn_condition_batch):
            ridx=torch.as_tensor(order[start:start+config.gnn_condition_batch],device=device)
            opt.zero_grad(set_to_none=True); logits=model(x,ei,ew,tn[ridx],rn)
            loss=weighted_loss(logits,y[ridx],rw[ridx],lambda_bce,cfg.soft_positive_weight,None if pm is None else pm[ridx])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip); opt.step(); losses.append(float(loss.detach()))
        event={"epoch":epoch,"train_loss":float(np.mean(losses))}
        if y_val is not None:
            assert val_nodes_np is not None and val_weights is not None
            pred=modular.predict_gnn_model(model,graph[0],graph[1],graph[2],val_nodes_np,readout_nodes_np,device)
            if self_enabled:
                assert val_rows is not None and conditions is not None and readout_index is not None
                pred=apply_rule(pred,val_rows,conditions,readout_index,True)
            value=weighted_validation(y_val,pred,val_weights); event["validation_lambda_weighted_soft_ap"]=value
            if epoch>=config.gnn_min_epochs:
                if value>best+1e-7: best=value; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else: stale+=1
                if stale>=config.gnn_patience: history.append(event); break
        history.append(event)
    if best_state is not None:model.load_state_dict(best_state)
    return model,best_epoch,history


def ridge_weighted(y_train,x_train,x_test,alpha,weights):
    scaler=StandardScaler(); a=scaler.fit_transform(x_train); b=scaler.transform(x_test)
    model=Ridge(alpha=alpha,fit_intercept=True,solver="cholesky"); model.fit(a,y_train,sample_weight=weights)
    return model.predict(b).astype(np.float32)


def pooled_soft_ap(y: np.ndarray, score: np.ndarray, mask: np.ndarray | None = None) -> float:
    yy=y.ravel().astype(np.float64); ss=score.ravel()
    if mask is not None: keep=mask.ravel().astype(bool); yy=yy[keep]; ss=ss[keep]
    total=float(yy.sum())
    if total<=0:return math.nan
    sy=yy[np.argsort(-ss,kind="stable")]; return float(np.sum((np.cumsum(sy)/np.arange(1,len(sy)+1))*sy)/total)


def hard_ap(y_hard: np.ndarray, score: np.ndarray, mask: np.ndarray | None = None) -> float:
    yy=y_hard.ravel().astype(np.float64); ss=score.ravel()
    if mask is not None: keep=mask.ravel().astype(bool); yy=yy[keep]; ss=ss[keep]
    total=yy.sum()
    if total<=0:return math.nan
    sy=yy[np.argsort(-ss,kind="stable")]; return float(np.sum((np.cumsum(sy)/np.arange(1,len(sy)+1))*sy)/total)


def bootstrap_mean(values: np.ndarray, weights: np.ndarray | None, n: int, rng: np.random.Generator) -> tuple[float,float,float]:
    valid=np.isfinite(values)
    values=values[valid]; w=None if weights is None else weights[valid]
    point=float(values.mean()) if w is None else float(np.sum(w*values)/np.sum(w))
    draws=[]
    for _ in range(n):
        idx=rng.integers(0,len(values),len(values)); v=values[idx]
        draws.append(float(v.mean()) if w is None else float(np.sum(w[idx]*v)/np.sum(w[idx])))
    lo,hi=np.quantile(draws,[.025,.975]); return point,float(lo),float(hi)


def bootstrap_pooled_binned(y: np.ndarray,score: np.ndarray,n: int,rng: np.random.Generator,bins: int=512) -> tuple[float,float,float]:
    """Condition bootstrap CI for pooled AP using a fine fixed-score histogram."""
    nr=len(y); counts=np.zeros((nr,bins),np.float32); masses=np.zeros_like(counts)
    bid=np.minimum((np.clip(score,0,1)*(bins-1)).astype(np.int32),bins-1)
    for i in range(nr):
        counts[i]=np.bincount(bid[i],minlength=bins); masses[i]=np.bincount(bid[i],weights=y[i],minlength=bins)
    draws=[]
    for start in range(0,n,50):
        mult=rng.multinomial(nr,np.full(nr,1/nr),size=min(50,n-start)).astype(np.float32)
        cc=(mult@counts)[:,::-1]; mm=(mult@masses)[:,::-1]; cumc=np.cumsum(cc,1); cumm=np.cumsum(mm,1)
        draws.extend((np.sum((cumm/np.maximum(cumc,1))*mm,1)/np.maximum(cumm[:,-1],1e-12)).tolist())
    lo,hi=np.quantile(draws,[.025,.975]); return pooled_soft_ap(y,score),float(lo),float(hi)


def stratum_labels(r: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.where(r<low,"low",np.where(r<high,"mid","high"))


def run_experiment(args: argparse.Namespace) -> None:
    if args.label_source != "dualfdr": raise ValueError("Main experiment requires --label_source dualfdr")
    cfg=ReliabilityConfig(mlp_max_epochs=args.mlp_max_epochs,gnn_max_epochs=args.gnn_max_epochs); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    run_reliability_na_diagnostics(args)
    conditions,readouts,y,tested_mask,fdr=build_dualfdr_labels(args)
    wald=aligned_wald_by_condition(args,conditions,readouts); z=np.clip(wald.astype(np.float64),-10,10)
    lam=np.maximum(np.nanmean(z*z,axis=1)-1,0); rel=lam/(1+lam); strata=stratum_labels(rel,args.stratum_low,args.stratum_high)
    mass=y.sum(1,dtype=np.float64); counts=Counter(conditions); self_enabled=args.self_rule=="on"
    sparse=pd.read_csv(args.sparse_matrix,index_col=0).to_numpy(dtype=np.float32); zero_cols=np.all(sparse==0,axis=1)
    genes=sorted(set(conditions).union(readouts)); g2r={g:i for i,g in enumerate(genes)}
    c_nodes=np.asarray([g2r[g] for g in conditions]); r_nodes=np.asarray([g2r[g] for g in readouts]); r_index={g:i for i,g in enumerate(readouts)}
    dag_args=argparse.Namespace(**vars(args)); dag_args.output_dir=args.base_result_dir; dag_args.rebuild_embedding=False; dag_args.seed=cfg.seed
    embedding,dag_report=core.build_or_load_embedding(genes,dag_args,core.FixedConfig())
    assignments,_=core.build_dag_assignments(args,core.FixedConfig()); gene_term,terms=compare.annotation_matrix(genes,assignments)
    base_graph = None
    if args.reuse_nonclassical_from is None:
        graph_full=compare.build_pyg_graph(gene_term,embedding,terms,args); base_graph=graph_full[:3]
    device=torch.device(args.device if args.device!="cuda" or torch.cuda.is_available() else "cpu")
    config_report={**asdict(cfg),"gamma":args.gamma,"lambda_bce":args.lambda_bce,"self_rule":args.self_rule,
                   "zero_floor":args.zero_floor,"train_mask_na":args.train_mask_na,"dualfdr_c":args.dualfdr_c,
                   "stratum_thresholds":[args.stratum_low,args.stratum_high],"device":str(device),
                   "reuse_nonclassical_from":None if args.reuse_nonclassical_from is None else str(args.reuse_nonclassical_from)}
    (out/"fixed_config.json").write_text(json.dumps(config_report,indent=2)+"\n")
    tmp_ri={g:i for i,g in enumerate(readouts)}; self_rows0=np.asarray([i for i,g in enumerate(conditions) if g in tmp_ri]); self_cols0=np.asarray([tmp_ri[conditions[i]] for i in self_rows0])
    self_hit=float((y[self_rows0,self_cols0]>.5).mean()) if len(self_rows0) else math.nan
    (out/"data_report.json").write_text(json.dumps({"label_source":"dualFDR","label_locality":"global (EmpirDE estimated over full library)",
        "na_policy":"FDR=1 -> Y=0","mapping_c":args.dualfdr_c,"tested_fraction":float(tested_mask.mean()),
        "self_rule_eligible_pairs":int(len(self_rows0)),"self_rule_hit_y_self_gt_0_5_fraction":self_hit,"dag":dag_report["combined"]},indent=2)+"\n")
    fold_of=np.full(len(conditions),-1); oof_weight=np.zeros(len(conditions),np.float32); score_parts={m:[] for m in MODELS}; row_parts=[]
    selection=[]; oracle_records=[]
    for fold in args.folds:
        split=json.loads((args.legacy_root/"final_merged"/"splits"/f"repeat_{args.repeat}"/f"fold_{fold}.json").read_text())
        inner=core.rows_for_groups(conditions,split["train_groups"]); val=core.rows_for_groups(conditions,split["val_groups"])
        outer=core.rows_for_groups(conditions,split["outer_train_groups"]); test=core.rows_for_groups(conditions,split["test_groups"])
        fold_of[test]=fold; wi,cap_i=reliability_weights(lam,inner,inner,args.gamma,mass[inner]); wv,_=reliability_weights(lam,val,inner,args.gamma,mass[val])
        wo,cap_o=reliability_weights(lam,outer,outer,args.gamma,mass[outer]); wt,_=reliability_weights(lam,test,outer,args.gamma,mass[test]); oof_weight[test]=wt
        yi,floor_i=prepare_train_target(y[inner],zero_cols,args.zero_floor); yo,floor_o=prepare_train_target(y[outer],zero_cols,args.zero_floor)
        mi=tested_mask[inner] if args.train_mask_na else None; mo=tested_mask[outer] if args.train_mask_na else None
        ig=[conditions[i] for i in inner]; vg=[conditions[i] for i in val]; og=[conditions[i] for i in outer]; tg=[conditions[i] for i in test]
        best_k=None; best=-math.inf
        for k in cfg.condition_neighbors:
            pred=compare.predict_knn(yi,ig,vg,gene_term,g2r,k); pred=apply_rule(pred,val,conditions,r_index,self_enabled)
            value=weighted_validation(y[val],pred,wv)
            if value>best: best=value; best_k=k
        knn=compare.predict_knn(yo,og,tg,gene_term,g2r,int(best_k)); knn=apply_rule(knn,test,conditions,r_index,self_enabled)
        best_a=None; best=-math.inf
        for alpha in cfg.ridge_alphas:
            pred=ridge_weighted(yi,embedding[c_nodes[inner]],embedding[c_nodes[val]],alpha,wi); pred=apply_rule(pred,val,conditions,r_index,self_enabled)
            value=weighted_validation(y[val],pred,wv)
            if value>best:best=value;best_a=alpha
        ridge=ridge_weighted(yo,embedding[c_nodes[outer]],embedding[c_nodes[test]],float(best_a),wo); ridge=apply_rule(ridge,test,conditions,r_index,self_enabled)
        fold_scores={"knn_one_sided":knn,"ridge":ridge}
        selected={"knn_one_sided":{"value":best_k,"at_grid_boundary":best_k in (cfg.condition_neighbors[0],cfg.condition_neighbors[-1])},
                  "ridge":{"value":best_a,"at_grid_boundary":best_a in (cfg.ridge_alphas[0],cfg.ridge_alphas[-1])}}
        if args.reuse_nonclassical_from is not None:
            reuse_dir=args.reuse_nonclassical_from/f"repeat_{args.repeat}"/f"fold_{fold}"
            with np.load(reuse_dir/"scores.npz") as cached:
                cached_rows=cached["test_rows"]
                if not np.array_equal(cached_rows,test):
                    raise ValueError(f"Incompatible reused test rows in fold {fold}")
                for model_name in MODELS[2:]:
                    fold_scores[model_name]=cached[model_name].astype(np.float32,copy=True)
            reused_selected=json.loads((reuse_dir/"selected_models.json").read_text())
            for model_name in MODELS[2:-1]:
                selected[model_name]=reused_selected[model_name]
        else:
            inner_prof,_=modular.fold_profile_embedding(yi,genes,readouts,g2r,embedding,cfg.readout_rank,core.stable_seed(cfg.seed,fold,"inner_svd"))
            outer_prof,_=modular.fold_profile_embedding(yo,genes,readouts,g2r,embedding,cfg.readout_rank,core.stable_seed(cfg.seed,fold,"outer_svd"))
            prof_graph_i=compare.build_pyg_graph(gene_term,inner_prof,terms,args)[:3]; prof_graph_o=compare.build_pyg_graph(gene_term,outer_prof,terms,args)[:3]
            for view,ei,eo in (("base",embedding,embedding),("svd_profile",inner_prof,outer_prof)):
                seed=core.stable_seed(cfg.seed,fold,"mlp")
                model,ctx,ep,hist=train_mlp_weighted(yi,inner,ei,c_nodes,r_nodes,conditions,wi,mi,cfg.mlp_max_epochs,seed,args.lambda_bce,device,cfg,
                    y_val=y[val],val_rows=val,val_weights=wv,self_enabled=self_enabled,readout_index=r_index)
                del model,ctx; torch.cuda.empty_cache() if device.type=="cuda" else None
                model,ctx,_,history=train_mlp_weighted(yo,outer,eo,c_nodes,r_nodes,conditions,wo,mo,ep,seed,args.lambda_bce,device,cfg)
                pred=predict_mlp(model,ctx,eo,c_nodes,test,r_nodes,device); fold_scores[f"mlp_{view}"]=apply_rule(pred,test,conditions,r_index,self_enabled)
                del model,ctx; torch.cuda.empty_cache() if device.type=="cuda" else None
                selected[f"mlp_{view}"]={"value":ep,"at_grid_boundary":ep in (cfg.mlp_min_epochs,cfg.mlp_max_epochs)}
                gi=base_graph if view=="base" else prof_graph_i; go=base_graph if view=="base" else prof_graph_o; seed=core.stable_seed(cfg.seed,fold,"gnn")
                model,gep,gh=train_gnn_weighted(yi,c_nodes[inner],gi,r_nodes,wi,mi,cfg.gnn_max_epochs,seed,args.lambda_bce,device,cfg,
                    y_val=y[val],val_nodes_np=c_nodes[val],val_weights=wv,val_rows=val,conditions=conditions,readout_index=r_index,self_enabled=self_enabled)
                del model; torch.cuda.empty_cache() if device.type=="cuda" else None
                model,_,history=train_gnn_weighted(yo,c_nodes[outer],go,r_nodes,wo,mo,gep,seed,args.lambda_bce,device,cfg)
                pred=modular.predict_gnn_model(model,go[0],go[1],go[2],c_nodes[test],r_nodes,device); fold_scores[f"gnn_{view}"]=apply_rule(pred,test,conditions,r_index,self_enabled)
                del model; torch.cuda.empty_cache() if device.type=="cuda" else None
                selected[f"gnn_{view}"]={"value":gep,"at_grid_boundary":gep in (cfg.gnn_min_epochs,cfg.gnn_max_epochs)}
            marginal=np.broadcast_to(np.average(yo,axis=0,weights=wo),(len(test),len(readouts))).astype(np.float32,copy=True)
            fold_scores["marginal"]=apply_rule(marginal,test,conditions,r_index,self_enabled)
        selected["zero_floor"]={"inner":floor_i,"outer":floor_o,"at_grid_boundary":floor_o==0}
        fdir=out/f"repeat_{args.repeat}"/f"fold_{fold}"; fdir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(fdir/"scores.npz",test_rows=test,**fold_scores)
        (fdir/"selected_models.json").write_text(json.dumps(selected,indent=2)+"\n")
        for model,item in selected.items(): selection.append({"fold":fold,"model":model,**item} if "value" in item else {"fold":fold,"model":model,"value":item.get("outer"),"at_grid_boundary":item["at_grid_boundary"]})
        groups=defaultdict(list)
        for pos,row in enumerate(test):groups[conditions[row]].append(pos)
        for group,positions in groups.items():
            if len(positions)<2:continue
            for p in positions:
                oracle=y[test[np.asarray([q for q in positions if q!=p])]].mean(0)
                om=row_metrics(y[test[p]][None],oracle[None]).iloc[0]
                oracle_records.append({"fold":fold,"row":int(test[p]),"condition_wbid":group,"stratum":strata[test[p]],"soft_ap":om.soft_ap,
                                       "soft_recall_at_100":om.soft_recall_at_100,"soft_recall_at_500":om.soft_recall_at_500})
        row_parts.append(test)
        for m in MODELS:score_parts[m].append(fold_scores[m])
        print(json.dumps({"fold_done":fold,"selected":selected}),flush=True)
    rows=np.concatenate(row_parts); order=np.argsort(rows); scores={m:np.concatenate(v)[order] for m,v in score_parts.items()}
    y_oof=y[rows[order]]; mask_oof=tested_mask[rows[order]]; fdr_oof=fdr[rows[order]]; hard=(np.isfinite(fdr_oof)&(fdr_oof<.1)).astype(np.float32)
    weight=oof_weight[rows[order]]; str_oof=strata[rows[order]]; mass_oof=mass[rows[order]]; fold_sorted=fold_of[rows[order]]
    pd.DataFrame({"row":np.arange(len(conditions)),"condition_wbid":conditions,"lambda_hat":lam,"r_hat":rel,
        "soft_mass_fold_local":mass,"n_replicates_in_group":[counts[g] for g in conditions],"fold":fold_of,
        "weight":oof_weight,"stratum":strata}).to_csv(out/"condition_reliability.csv",index=False)
    stratum_report={s:{"n":int((strata==s).sum()),"n_mass_ge_5":int(((strata==s)&(mass>=5)).sum()),"n_mass_zero":int(((strata==s)&(mass==0)).sum())} for s in ("low","mid","high")}
    (out/"stratum_counts.json").write_text(json.dumps({"thresholds":[args.stratum_low,args.stratum_high],"strata":stratum_report},indent=2)+"\n")
    per_frames=[]; summary=[]; rng=np.random.default_rng(cfg.seed)
    metric_arrays={}
    for model,score in scores.items():
        per=row_metrics(y_oof,score); masked=row_metrics(y_oof,score,mask_oof)
        per.insert(0,"model",model); per.insert(0,"condition_wbid",np.asarray(conditions)[rows[order]]); per.insert(0,"row",rows[order]); per.insert(0,"fold",fold_sorted)
        per["lambda_hat"]=lam[rows[order]];per["r_hat"]=rel[rows[order]];per["weight"]=weight;per["stratum"]=str_oof
        for col in ("soft_ap","soft_recall_at_100","soft_recall_at_500"):per[col+"_masked"]=masked[col]
        per_frames.append(per); metric_arrays[model]=per
        pp,pl,ph=bootstrap_pooled_binned(y_oof,score,args.bootstrap,rng)
        rec={"model":model,"pooled_soft_ap":pp,"pooled_soft_ap_ci_low":pl,"pooled_soft_ap_ci_high":ph,"pooled_soft_ap_masked":pooled_soft_ap(y_oof,score,mask_oof),
             "pooled_hard_ap_fdr_lt_0_1":hard_ap(hard,score),"pooled_hard_ap_fdr_lt_0_1_masked":hard_ap(hard,score,mask_oof)}
        for met in ("soft_ap","soft_recall_at_100","soft_recall_at_500"):
            vals=per[met].to_numpy(); eligible=mass_oof>=5
            for suffix,select,w in (("unweighted",eligible,None),("lambda_weighted",np.ones(len(vals),bool),weight),
                                    ("low",(str_oof=="low")&eligible,None),("mid",(str_oof=="mid")&eligible,None),("high",(str_oof=="high")&eligible,None)):
                point,lo,hi=bootstrap_mean(np.where(select,vals,np.nan),w,args.bootstrap,rng); name=("macro_soft_ap" if met=="soft_ap" else met)+"_"+suffix
                rec[name]=point;rec[name+"_ci_low"]=lo;rec[name+"_ci_high"]=hi
            mvals=per[met+"_masked"].to_numpy()
            for suffix,select,w in (("unweighted_masked",eligible,None),("lambda_weighted_masked",np.ones(len(vals),bool),weight),
                                    ("low_masked",(str_oof=="low")&eligible,None),("mid_masked",(str_oof=="mid")&eligible,None),("high_masked",(str_oof=="high")&eligible,None)):
                point,lo,hi=bootstrap_mean(np.where(select,mvals,np.nan),w,args.bootstrap,rng); name=("macro_soft_ap" if met=="soft_ap" else met)+"_"+suffix
                rec[name]=point;rec[name+"_ci_low"]=lo;rec[name+"_ci_high"]=hi
        hard_per=row_metrics(hard,score).soft_ap.to_numpy(); p,lo,hi=bootstrap_mean(np.where(mass_oof>=5,hard_per,np.nan),None,args.bootstrap,rng)
        rec.update({"macro_hard_ap_fdr_lt_0_1":p,"macro_hard_ap_fdr_lt_0_1_ci_low":lo,"macro_hard_ap_fdr_lt_0_1_ci_high":hi});summary.append(rec)
    all_per=pd.concat(per_frames,ignore_index=True);all_per.to_csv(out/"oof_per_condition.csv",index=False);summary_df=pd.DataFrame(summary);summary_df.to_csv(out/"summary_metrics.csv",index=False)
    diffs=[]
    for a,b in itertools.combinations(MODELS,2):
        for met,suffix,select,w in (("soft_ap","lambda_weighted",np.ones(len(y_oof),bool),weight),("soft_ap","high",str_oof=="high",None),
                                    ("soft_recall_at_100","lambda_weighted",np.ones(len(y_oof),bool),weight),("soft_recall_at_500","lambda_weighted",np.ones(len(y_oof),bool),weight)):
            va=metric_arrays[a][met].to_numpy();vb=metric_arrays[b][met].to_numpy();valid=select&np.isfinite(va)&np.isfinite(vb);d=va[valid]-vb[valid];ww=None if w is None else w[valid]
            point,lo,hi=bootstrap_mean(d,ww,args.bootstrap,rng);diffs.append({"model_a":a,"model_b":b,"metric":met+"_"+suffix,"diff":point,"ci_low":lo,"ci_high":hi})
    pd.DataFrame(diffs).to_csv(out/"paired_differences.csv",index=False)
    selection_df=pd.DataFrame(selection);selection_df.to_csv(out/"selected_hyperparameters.csv",index=False)
    boundary={}
    for model,frame in selection_df.groupby("model"):
        hits=int(frame.at_grid_boundary.sum()); boundary[model]={"boundary_hits":hits,"folds":len(frame),"majority":hits>len(frame)/2}
        if model=="knn_one_sided" and hits>len(frame)/2:boundary[model]["next_grid"]=[32,64,128,256,512,1024]
        if model=="ridge" and hits>len(frame)/2:boundary[model]["next_grid"]=[100,1e3,1e4,1e5,1e6]
    (out/"grid_boundary_report.json").write_text(json.dumps(boundary,indent=2)+"\n")
    oracle_df=pd.DataFrame(oracle_records); ceiling={"n_targets":len(oracle_df),"strata":{}}
    for st in ("low","mid","high"):
        if st=="low":ceiling["strata"][st]={"status":"不可评估"};continue
        od=oracle_df[oracle_df.stratum==st]; entry={"n":len(od),"oracle_soft_ap":float(od.soft_ap.mean()) if len(od) else math.nan,"models":{}}
        for m in MODELS:
            md=metric_arrays[m].set_index("row").loc[od["row"]] if len(od) else pd.DataFrame()
            ap=float(md.soft_ap.mean()) if len(md) else math.nan; entry["models"][m]={"soft_ap":ap,"model_over_oracle":ap/entry["oracle_soft_ap"] if entry["oracle_soft_ap"]>0 else math.nan}
        ceiling["strata"][st]=entry
    (out/"test_retest_ceiling.json").write_text(json.dumps(ceiling,indent=2,allow_nan=True,ensure_ascii=False)+"\n")
    plot_pr_curves(out,y_oof,scores,str_oof,summary_df)
    append_ablation(args,summary_df)
    write_readme(args,out,summary_df,ceiling,float(y_oof.mean()))
    print(summary_df[["model","macro_soft_ap_lambda_weighted","macro_soft_ap_lambda_weighted_ci_low","macro_soft_ap_lambda_weighted_ci_high","macro_soft_ap_high","pooled_soft_ap","pooled_hard_ap_fdr_lt_0_1"]].to_string(index=False),flush=True)


def pr_curve(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    yy=y.ravel().astype(np.float64); ss=score.ravel(); sy=yy[np.argsort(-ss,kind="stable")]
    total=sy.sum(); recall=np.cumsum(sy)/max(total,1e-12); precision=np.cumsum(sy)/np.arange(1,len(sy)+1)
    idx=np.unique(np.searchsorted(recall,np.linspace(0,1,2501),side="left").clip(0,len(sy)-1))
    keep=recall[idx]>0
    return np.r_[0,recall[idx][keep]],np.r_[1,precision[idx][keep]]


def plot_pr_curves(out: Path,y: np.ndarray,scores: dict[str,np.ndarray],strata: np.ndarray,summary: pd.DataFrame) -> None:
    colors=["#009E73","#CC79A7","#0072B2","#D55E00","#56B4E9","#E69F00","#777777"]
    styles=["-","-.","-","--",":",(0,(5,2)),(0,(1,2))]
    mpl.rcParams.update({"font.family":"sans-serif","font.size":8,"axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":6.6,
                         "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.35),constrained_layout=True)
    for ax,(title,sel) in zip(axes,(("A  All conditions",np.ones(len(y),bool)),("B  High reliability (r ≥ 0.3)",strata=="high"))):
        for m,color,ls in zip(MODELS,colors,styles):
            rec=summary.set_index("model").loc[m]; rr,pp=pr_curve(y[sel],scores[m][sel])
            ax.plot(rr,pp,color=color,ls=ls,lw=1.5,label=f"{m}: wAP {rec.macro_soft_ap_lambda_weighted:.3f} [{rec.macro_soft_ap_lambda_weighted_ci_low:.3f},{rec.macro_soft_ap_lambda_weighted_ci_high:.3f}]")
        ax.axhline(float(y[sel].mean()),color="#555555",lw=.9,ls=":",label=f"random {y[sel].mean():.4f}")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Soft recall",ylabel="Soft precision",title=title);ax.grid(color="#D9D9D9",lw=.4,alpha=.5)
        ax.legend(frameon=False,loc="upper right")
    fig.savefig(out/"pr_curves.pdf",bbox_inches="tight",facecolor="white");fig.savefig(out/"pr_curves.png",dpi=350,bbox_inches="tight",facecolor="white");plt.close(fig)


def append_ablation(args: argparse.Namespace,summary: pd.DataFrame) -> None:
    args.ablation_table.parent.mkdir(parents=True,exist_ok=True); row={"output_dir":str(args.output_dir),"gamma":args.gamma,"self_rule":args.self_rule,
        "zero_floor":args.zero_floor,"lambda_bce":args.lambda_bce,"train_mask_na":args.train_mask_na}
    for rec in summary.itertuples():row[f"{rec.model}_weighted_macro_ap"]=rec.macro_soft_ap_lambda_weighted
    old=pd.read_csv(args.ablation_table) if args.ablation_table.exists() else pd.DataFrame(); key=["gamma","self_rule","zero_floor","lambda_bce","train_mask_na"]
    if len(old):
        match=np.ones(len(old),bool)
        for k in key:match&=old[k].astype(str)==str(row[k])
        old=old.loc[~match]
    pd.concat((old,pd.DataFrame([row])),ignore_index=True).to_csv(args.ablation_table,index=False)


def write_readme(args: argparse.Namespace,out: Path,summary: pd.DataFrame,ceiling: dict,random_prevalence: float) -> None:
    table=summary[["model","macro_soft_ap_lambda_weighted","macro_soft_ap_lambda_weighted_ci_low","macro_soft_ap_lambda_weighted_ci_high","macro_soft_ap_low","macro_soft_ap_mid","macro_soft_ap_high"]]
    lines=["# Reliability-weighted dualFDR DE prediction","","主标签：`Y=clip((1-dualFDR-0.5)/0.5,0,1)`；NA→Y=0。",
        f"新标签下的 AP 绝对值与 lfdr 时代的 0.11/0.14 不可比；实测 soft random 线从 0.046 降到 {random_prevalence:.4f}。只比较模型/oracle 比值和模型间配对差。","",
        "## Commands","","```bash",
        "python evaluate_reliability_weighted_soft_lfdr.py --legacy_check --label_source lfdr_cache",
        f"python evaluate_reliability_weighted_soft_lfdr.py --run --output-dir {out}",
        "python evaluate_reliability_weighted_soft_lfdr.py --run --gamma 0.5 --output-dir results/reliability_weighted_dualfdr_gamma0p5",
        "python evaluate_reliability_weighted_soft_lfdr.py --run --self_rule on --output-dir results/reliability_weighted_dualfdr_self_on",
        "python evaluate_reliability_weighted_soft_lfdr.py --run --zero_floor --output-dir results/reliability_weighted_dualfdr_zero_floor",
        "python evaluate_reliability_weighted_soft_lfdr.py --run --lambda_bce 0.1 --output-dir results/reliability_weighted_dualfdr_bce0p1", "```","",
        "## Key metrics","",table.to_csv(index=False),"","Low-stratum oracle is marked 不可评估 by design."]
    (out/"README_run.md").write_text("\n".join(lines)+"\n")


def main() -> None:
    args = parse_args()
    if not args.legacy_check and not args.label_diagnostics and not args.reliability_na_diagnostics and not args.run:
        raise SystemExit(
            "Training is intentionally gated. Run --legacy_check first, then --label_diagnostics; "
            "confirm dualFDR mapping c and NA policy before training."
        )
    if args.legacy_check:
        run_legacy_check(args)
    if args.label_diagnostics:
        run_label_diagnostics(args)
    if args.reliability_na_diagnostics:
        run_reliability_na_diagnostics(args)
    if args.run:
        run_experiment(args)


if __name__ == "__main__":
    main()
