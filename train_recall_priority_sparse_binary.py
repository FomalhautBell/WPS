#!/usr/bin/env python3
"""Recall-priority modelling with fold-local lfdr soft targets.

Hard evaluation labels come from ``data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz``
(zero/nonzero). Training targets are fold-local continuous lfdr soft labels
computed from normalized Wald statistics with R ``qvalue::lfdr``. Source CSVs
are never altered.

External GO/WormCat/WormPath annotations are features, not targets.  Every
experiment using the same RNAi WBID is kept in the same split.  The default is
three independent 10-fold grouped CV repeats; all model families reuse each
saved split file.

Examples
--------
Quick implementation check (one outer fold, a small search):
  /root/miniconda3/envs/ESMENV/bin/python train_recall_priority_sparse_binary.py \\
      --repeats 1 --max-outer-folds 1 --fast

Full experiment:
  /root/miniconda3/envs/ESMENV/bin/python train_recall_priority_sparse_binary.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, GCNConv, SGConv
except ImportError:  # Handled explicitly if --models includes gnn.
    GATConv = GCNConv = SGConv = None

import train_go_mlp_wald as annotation_base


MODEL_ORDER = ("ridge", "knn", "mlp", "gnn_annotation_knn", "gnn_random_edge_control")
K_MULTIPLIERS = (1, 2, 5)
TARGET_RECALLS = (0.80, 0.90, 0.95, 0.99)
# Evaluation-only macro PR grid.  This is deliberately separate from the four
# headline working points above, whose fields are kept stable for reports.
MACRO_PR_RECALL_GRID = tuple(np.round(np.arange(0.0, 1.0001, 0.05), 2))
# Keep 0.99 as a headline metric even though it is not a 0.05-grid point.
PER_CONDITION_PR_TARGETS = tuple(sorted({*TARGET_RECALLS, *MACRO_PR_RECALL_GRID}))


@dataclass(frozen=True)
class Split:
    repeat: int
    fold: int
    outer_train_groups: tuple[str, ...]
    train_groups: tuple[str, ...]
    val_groups: tuple[str, ...]
    test_groups: tuple[str, ...]


@dataclass(frozen=True)
class NeuralConfig:
    alpha: float
    gamma: float
    learning_rate: float
    weight_decay: float
    lambda_rank: float = 0.0

    @property
    def beta(self) -> float:
        return 1.0 - self.alpha


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sparse-log2fc", type=Path,
        default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"),
    )
    parser.add_argument(
        "--normalized-wald", type=Path,
        default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"),
        help="Wald matrix used only to derive fold-local lfdr soft targets.",
    )
    parser.add_argument("--lfdr-r-script", type=Path, default=Path("compute_lfdr_soft_labels_from_binary.R"))
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--lfdr-cores", type=int, default=4)
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument(
        "--wormpath-level4", type=Path,
        default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/recall_priority_sparse_binary"),
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument(
        "--only-repeats", type=int, nargs="+", default=None,
        help="Optional outer-CV repeat IDs to run. Intended for isolated parallel workers.",
    )
    parser.add_argument(
        "--only-folds", type=int, nargs="+", default=None,
        help="Optional outer-CV fold IDs to run. Intended for isolated parallel workers.",
    )
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--annotation-rank", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--pos-per-condition", type=int, default=4)
    parser.add_argument("--neg-per-condition", type=int, default=60)
    parser.add_argument("--conditions-per-batch", type=int, default=16)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument(
        "--min-focal-epochs", type=int, default=12,
        help="Minimum Focal-Tversky epochs before neural checkpoint selection/early stopping is allowed.",
    )
    parser.add_argument("--inner-epochs", type=int, default=18)
    parser.add_argument("--outer-epochs", type=int, default=60)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--pair-batch-size", type=int, default=16384)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--knn-neighbors", type=int, nargs="+", default=[15, 31, 63])
    parser.add_argument("--ridge-c", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--ridge-pos-weights", type=float, nargs="+", default=[2.0, 5.0, 10.0, 15.0])
    parser.add_argument("--ridge-sample-rounds", type=int, default=8)
    parser.add_argument("--gnn-neighbors", type=int, default=12)
    parser.add_argument("--gnn-hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-lookup-dim", type=int, default=64)
    parser.add_argument("--gnn-architectures", nargs="+", choices=("gcn", "gat", "sgc"), default=["gcn", "gat", "sgc"])
    parser.add_argument("--gnn-steps-per-epoch", type=int, default=20)
    parser.add_argument("--rank-mode", choices=("auto", "off", "on"), default="auto")
    parser.add_argument("--rank-lambdas", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--max-outer-folds", type=int, default=0, help="0 means all folds.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Small, reproducible smoke run only.")
    parser.add_argument("--run-unit-tests", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_args(args: argparse.Namespace) -> None:
    required = (args.sparse_log2fc, args.normalized_wald, args.lfdr_r_script, args.wormcat_dir, args.gaf, args.wormpath_level4)
    absent = [str(x) for x in required if not x.exists()]
    if absent:
        raise FileNotFoundError("Missing required input(s): " + ", ".join(absent))
    if args.folds != 10:
        raise ValueError("This protocol is specified for 10-fold outer CV; --folds must be 10.")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive.")
    if args.pos_per_condition < 1 or args.neg_per_condition < 1:
        raise ValueError("Forced-ratio sampler needs positive pos/neg counts.")
    if not 3 <= args.warmup_epochs <= 5:
        raise ValueError("--warmup-epochs must be 3–5 under the protocol.")
    if args.min_focal_epochs < 1:
        raise ValueError("--min-focal-epochs must be positive.")
    if args.fast:
        args.inner_epochs = min(args.inner_epochs, 6)
        args.outer_epochs = min(args.outer_epochs, 10)
        args.steps_per_epoch = min(args.steps_per_epoch, 8)
        args.bootstrap_replicates = min(args.bootstrap_replicates, 50)
        args.ridge_c = args.ridge_c[:1]
        args.ridge_pos_weights = args.ridge_pos_weights[:1]
        args.knn_neighbors = args.knn_neighbors[:1]
        # A smoke test still needs at least one Focal-Tversky validation point.
        args.min_focal_epochs = min(args.min_focal_epochs, max(1, args.inner_epochs - args.warmup_epochs))
    if args.inner_epochs < args.warmup_epochs + args.min_focal_epochs:
        raise ValueError(
            "--inner-epochs must cover warmup plus --min-focal-epochs so selection never occurs in warmup."
        )


def load_sparse_matrix(path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Load values and derive hard labels without altering the CSV.

    ``9`` does not occur in this matrix.  The operational, user-confirmed rule
    is exact zero -> 0 and every nonzero finite value -> 1.
    """
    with path.open(newline="") as handle:
        raw_columns = next(csv.reader(handle))[1:]
    frame = pd.read_csv(path, index_col=0)
    if frame.shape[1] != len(raw_columns):
        raise RuntimeError("Raw header and parsed matrix have incompatible column counts.")
    frame.columns = raw_columns  # pandas otherwise suffixes duplicate RNAi WBIDs.
    if frame.index.has_duplicates:
        raise ValueError("Readout gene WBIDs must be unique.")
    values = frame.to_numpy(dtype=np.float32, copy=True).T
    if not np.isfinite(values).all():
        raise ValueError("Sparse Log2FC matrix contains non-finite values.")
    labels = (values != 0.0).astype(np.uint8)
    counts = Counter(raw_columns)
    report = {
        "response_source": str(path),
        "response_matrices_read": [str(path)],
        "source_matrix_modified": False,
        "hard_label_rule": "exact zero -> 0; every nonzero finite value -> 1",
        "literal_value_9_count": int((values == 9.0).sum()),
        "n_experiments": int(values.shape[0]),
        "n_unique_rnai_conditions": int(len(counts)),
        "n_duplicate_experiment_columns": int(sum(v - 1 for v in counts.values() if v > 1)),
        "n_readout_genes": int(values.shape[1]),
        "positive_pairs": int(labels.sum()),
        "negative_pairs": int(labels.size - labels.sum()),
        "positive_prevalence": float(labels.mean()),
        "soft_labels": "NotImplemented: explicitly disabled; no continuous response statistic is read.",
    }
    return raw_columns, frame.index.astype(str).tolist(), values, labels, report


def load_aligned_wald_matrix(path: Path, conditions: Sequence[str], readouts: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Align the Wald matrix to the trainer's [perturbation, readout] axes.

    The source CSV physically stores readouts as rows and perturbations as
    columns.  Its columns are occurrence-matched to the sparse response matrix
    (rather than matched by a set operation) so replicated RNAi WBIDs stay in
    their original experiment order.
    """
    with path.open(newline="") as handle:
        raw_columns = next(csv.reader(handle))[1:]
    frame = pd.read_csv(path, index_col=0)
    if frame.shape[1] != len(raw_columns):
        raise RuntimeError("Raw Wald header and parsed matrix have incompatible column counts.")
    frame.columns = raw_columns
    if frame.index.has_duplicates:
        raise ValueError("Normalized Wald readout WBIDs must be unique.")
    missing_readouts = sorted(set(readouts).difference(frame.index.astype(str)))
    if missing_readouts:
        raise ValueError(f"Wald matrix lacks {len(missing_readouts)} sparse readout WBIDs.")
    positions: dict[str, list[int]] = defaultdict(list)
    for position, gene in enumerate(raw_columns):
        positions[str(gene)].append(position)
    used: Counter[str] = Counter()
    matched_positions: list[int] = []
    for condition in conditions:
        candidate = positions.get(str(condition), [])
        occurrence = used[str(condition)]
        if occurrence >= len(candidate):
            raise ValueError(f"Wald matrix lacks occurrence {occurrence + 1} of perturbation {condition}.")
        matched_positions.append(candidate[occurrence])
        used[str(condition)] += 1
    aligned = frame.loc[list(readouts)].to_numpy(dtype=np.float32, copy=True)[:, matched_positions].T
    if not np.isfinite(aligned).all():
        raise ValueError("Aligned normalized Wald matrix contains non-finite values.")
    report = {
        "soft_target_source": str(path),
        "soft_target_axis": "trainer [perturbation, readout]; source CSV transposed after occurrence-aware WBID alignment",
        "shape": list(aligned.shape),
        "source_wald_columns": len(raw_columns),
        "matched_perturbation_columns": len(matched_positions),
        "unmatched_source_wald_columns": len(raw_columns) - len(matched_positions),
    }
    return aligned, report


def compute_fold_soft_targets(
    wald: np.ndarray, rows: np.ndarray, cache_dir: Path, cache_name: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Run exactly fold-local row/column qvalue::lfdr in R and cache Y.

    No rows outside ``rows`` are sent to R.  This is deliberate: the row and
    column empirical distributions, and hence local-FDR scale, are partition
    specific.  The returned array has the same row order as ``rows``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"{cache_name}.float32.bin"
    expected = len(rows) * wald.shape[1] * np.dtype(np.float32).itemsize
    if output.exists() and output.stat().st_size == expected:
        target = np.fromfile(output, dtype="<f4").reshape(len(rows), wald.shape[1])
    else:
        input_path = cache_dir / f"{cache_name}.wald.float32.bin"
        np.ascontiguousarray(wald[rows], dtype="<f4").tofile(input_path)
        log_path = cache_dir / f"{cache_name}.lfdr.log"
        command = [args.rscript, str(args.lfdr_r_script), str(input_path), str(len(rows)), str(wald.shape[1]), str(output), str(args.lfdr_cores)]
        try:
            with log_path.open("w") as log_handle:
                subprocess.run(command, check=True, stdout=log_handle, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Fold-local lfdr failed for {cache_name}; see {log_path}") from exc
        finally:
            input_path.unlink(missing_ok=True)
        if not output.exists() or output.stat().st_size != expected:
            raise RuntimeError(f"Fold-local lfdr output has unexpected size for {cache_name}.")
        target = np.fromfile(output, dtype="<f4").reshape(len(rows), wald.shape[1])
    if not np.isfinite(target).all() or np.any(target < 0) or np.any(target > 1):
        raise RuntimeError(f"Invalid soft targets from {cache_name}.")
    return target, {
        "partition": cache_name, "n_perturbations": int(len(rows)), "n_readouts": int(wald.shape[1]),
        "mean_y_soft": float(target.mean()), "min_y_soft": float(target.min()), "max_y_soft": float(target.max()),
    }


def save_derived_labels(output_dir: Path, conditions: Sequence[str], readouts: Sequence[str], labels: np.ndarray) -> None:
    """Write an independent compact label artifact, never overwriting source data."""
    np.savez_compressed(
        output_dir / "derived_hard_labels_zero_vs_nonzero.npz",
        condition_wbids=np.asarray(conditions),
        readout_wbids=np.asarray(readouts),
        labels=labels.astype(np.uint8, copy=False),
    )


def make_direct_annotation_features(
    genes: Sequence[str], args: argparse.Namespace
) -> tuple[sparse.csr_matrix, list[str], pd.DataFrame]:
    """Build an interpretable sparse GO/WormCat/WormPath multi-hot design.

    It is deliberately independent of labels and retains names for the Ridge
    coefficient appendix.  Names are namespace-qualified so equal text labels
    from distinct WormCat tissues/levels cannot collide.
    """
    groups = [*annotation_base.make_wormcat_groups(args.wormcat_dir)]
    groups.append(annotation_base.make_go_group(args.gaf))
    groups.append(annotation_base.make_wormpath_level4_group(args.wormpath_level4))
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    triplets: list[tuple[int, int]] = []
    names: list[str] = []
    source_rows: list[dict[str, str]] = []
    col = 0
    for group in groups:
        source = "GO" if group.name.startswith("go::") else (
            "WormPath" if group.name.startswith("wormpath::") else "WormCat"
        )
        term_to_rows: defaultdict[str, list[int]] = defaultdict(list)
        for gene, terms in group.gene_to_terms.items():
            row = gene_to_row.get(gene)
            if row is not None:
                for term in terms:
                    term_to_rows[str(term)].append(row)
        for term, rows in sorted(term_to_rows.items()):
            feature_name = f"{group.name}::{term}"
            names.append(feature_name)
            source_rows.append({"feature": feature_name, "source": source, "annotation_group": group.name, "term": term})
            triplets.extend((row, col) for row in set(rows))
            col += 1
    if not triplets:
        raise RuntimeError("No requested genes overlap GO/WormCat/WormPath annotations.")
    row, column = np.asarray(triplets, dtype=np.int32).T
    matrix = sparse.csr_matrix(
        (np.ones(len(row), dtype=np.float32), (row, column)),
        shape=(len(genes), len(names)), dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix, names, pd.DataFrame(source_rows)


def make_embedding(genes: Sequence[str], args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    """Annotation-only compact embedding for neural models and graph building."""
    wormcat = annotation_base.source_embedding(
        "wormcat", annotation_base.make_wormcat_groups(args.wormcat_dir), list(genes),
        args.annotation_rank, args.seed + 11,
    )
    go = annotation_base.source_embedding(
        "go", [annotation_base.make_go_group(args.gaf)], list(genes),
        args.annotation_rank, args.seed + 23,
    )
    wormpath = annotation_base.source_embedding(
        "wormpath", [annotation_base.make_wormpath_level4_group(args.wormpath_level4)], list(genes),
        args.annotation_rank, args.seed + 37,
    )
    emb = np.hstack((wormcat[0], go[0], wormpath[0])).astype(np.float32)
    return emb, {"wormcat": wormcat[1], "go": go[1], "wormpath": wormpath[1], "dimension": int(emb.shape[1])}


def positive_count_bins(conditions: Sequence[str], labels: np.ndarray) -> tuple[dict[str, int], dict[str, str], dict[str, Any]]:
    """Mean replicate burden per RNAi condition, binned as zero/low/high."""
    group_rows: defaultdict[str, list[int]] = defaultdict(list)
    for row, group in enumerate(conditions):
        group_rows[group].append(row)
    count_by_group = {
        group: float(labels[np.asarray(rows)].sum(axis=1).mean()) for group, rows in group_rows.items()
    }
    nonzero = np.asarray([v for v in count_by_group.values() if v > 0], dtype=float)
    if len(nonzero) < 20:
        raise ValueError("Too few RNAi conditions with positives for 10-fold stratification.")
    lo, hi = np.quantile(nonzero, [1 / 3, 2 / 3])
    bins: dict[str, str] = {}
    for group, value in count_by_group.items():
        if value <= 0:
            bins[group] = "zero"
        elif value <= lo:
            bins[group] = "low"
        elif value <= hi:
            bins[group] = "mid"
        else:
            bins[group] = "high"
    report = {
        "n_groups": len(group_rows), "cutpoints_nonzero_mean_positive_count": [float(lo), float(hi)],
        "bin_counts": dict(Counter(bins.values())),
        "count_quantiles": {str(q): float(np.quantile(list(count_by_group.values()), q)) for q in (0, .1, .25, .5, .75, .9, 1)},
    }
    return {k: int(round(v)) for k, v in count_by_group.items()}, bins, report


def create_splits(
    conditions: Sequence[str], labels: np.ndarray, args: argparse.Namespace, output_dir: Path
) -> tuple[list[Split], dict[str, int], dict[str, str], dict[str, Any]]:
    """Create/reuse strict group splits and persist train/val/test WBID lists."""
    counts, bins, bin_report = positive_count_bins(conditions, labels)
    groups = np.asarray(sorted(counts), dtype=object)
    strata = np.asarray([bins[g] for g in groups])
    splits: list[Split] = []
    for repeat in range(args.repeats):
        root = output_dir / "splits" / f"repeat_{repeat + 1}"
        root.mkdir(parents=True, exist_ok=True)
        outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + repeat)
        for fold, (outer_train_idx, test_idx) in enumerate(outer.split(groups, strata, groups), start=1):
            outer_train = groups[outer_train_idx]
            test = groups[test_idx]
            train_strata = strata[outer_train_idx]
            inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed + repeat * 101 + fold)
            inner_train_idx, val_idx = next(inner.split(outer_train, train_strata, outer_train))
            split = Split(
                repeat=repeat + 1, fold=fold,
                outer_train_groups=tuple(map(str, outer_train)),
                train_groups=tuple(map(str, outer_train[inner_train_idx])),
                val_groups=tuple(map(str, outer_train[val_idx])),
                test_groups=tuple(map(str, test)),
            )
            splits.append(split)
            payload = {
                **asdict(split), "stratification_bin_counts": bin_report["bin_counts"],
                "stratification_label": "mean positive count across replicate experiments, binned zero/low/mid/high",
            }
            (root / f"fold_{fold}.json").write_text(json.dumps(payload, indent=2) + "\n")
            if repeat == 0:
                # Contracted simple paths for the primary 10-fold partition.
                simple = output_dir / "splits" / f"fold_{fold}.json"
                simple.write_text(json.dumps(payload, indent=2) + "\n")
    return splits, counts, bins, bin_report


def rows_for_groups(conditions: Sequence[str], groups: Iterable[str]) -> np.ndarray:
    wanted = set(groups)
    return np.asarray([i for i, g in enumerate(conditions) if g in wanted], dtype=np.int64)


def expected_positive_counts(train_groups: Sequence[str], bins: dict[str, str], counts: dict[str, int]) -> dict[str, float]:
    by_bin: defaultdict[str, list[int]] = defaultdict(list)
    for g in train_groups:
        by_bin[bins[g]].append(counts[g])
    fallback = float(np.mean(list(counts.values())))
    means = {b: max(1.0, float(np.mean(v))) if v else max(1.0, fallback) for b, v in by_bin.items()}
    return {g: means.get(bins[g], max(1.0, fallback)) for g in counts}


def focal_tversky_loss(
    p: torch.Tensor, y: torch.Tensor, alpha: float = 0.75, beta: float = 0.25,
    gamma: float = 1.5, eps: float = 1e-7,
) -> torch.Tensor:
    """FN-weighted differentiable Focal Tversky loss on probabilities."""
    tp = (p * y).sum()
    fn = ((1.0 - p) * y).sum()
    fp = (p * (1.0 - y)).sum()
    index = (tp + eps) / (tp + alpha * fn + beta * fp + eps)
    return (1.0 - index).pow(gamma)


def warmup_bce(logits: torch.Tensor, y: torch.Tensor, pos_weight_cap: float = 15.0) -> torch.Tensor:
    """Capped class-weight BCE used only for the 3–5-epoch warmup."""
    n_pos = y.sum().clamp(min=1)
    n_neg = (1.0 - y).sum().clamp(min=1)
    weight = min(float((n_neg / n_pos).detach().cpu()), pos_weight_cap)
    return F.binary_cross_entropy_with_logits(
        logits, y, pos_weight=torch.as_tensor(weight, dtype=logits.dtype, device=logits.device)
    )


def asymmetric_pairwise_loss(
    scores_pos: torch.Tensor, scores_neg: torch.Tensor, miss_margin: float = 0.0,
    miss_weight: float = 3.0,
) -> torch.Tensor:
    """Optional late ranking loss, with extra cost when a positive is below a negative."""
    diff = scores_neg.unsqueeze(0) - scores_pos.unsqueeze(1)
    base = torch.sigmoid(diff)
    weight = 1.0 + (diff > miss_margin).to(base.dtype) * (miss_weight - 1.0)
    return (base * weight).mean()


class ForcedRatioPairSampler:
    """Per-condition 4:60 positive:negative sampler; never random global pairs."""

    def __init__(
        self, labels: np.ndarray, condition_rows: np.ndarray, pos_per_condition: int,
        neg_per_condition: int, conditions_per_batch: int, seed: int,
    ) -> None:
        self.labels = labels
        self.rows = np.asarray(condition_rows, dtype=np.int64)
        self.pos_per = pos_per_condition
        self.neg_per = neg_per_condition
        self.batch_conditions = conditions_per_batch
        self.rng = np.random.default_rng(seed)
        self.pos_indices = {int(r): np.flatnonzero(labels[r]) for r in self.rows}
        self.neg_indices = {int(r): np.flatnonzero(labels[r] == 0) for r in self.rows}
        self.positive_rows = np.asarray([r for r in self.rows if len(self.pos_indices[int(r)])], dtype=np.int64)
        self.zero_rows = np.asarray([r for r in self.rows if not len(self.pos_indices[int(r)])], dtype=np.int64)
        if not len(self.positive_rows):
            raise ValueError("A training split has no conditions with positive labels.")

    def sample(self, include_zero_conditions: bool = True) -> tuple[np.ndarray, np.ndarray]:
        # One all-negative condition per batch retains a false-positive signal while
        # positive-bearing conditions each satisfy the mandatory exact 4:60 ratio.
        n_zero = int(include_zero_conditions and len(self.zero_rows) > 0 and self.batch_conditions >= 4)
        n_positive = self.batch_conditions - n_zero
        chosen_pos_rows = self.rng.choice(self.positive_rows, n_positive, replace=len(self.positive_rows) < n_positive)
        row_out: list[np.ndarray] = []
        readout_out: list[np.ndarray] = []
        for row in chosen_pos_rows:
            pos = self.rng.choice(self.pos_indices[int(row)], self.pos_per, replace=len(self.pos_indices[int(row)]) < self.pos_per)
            neg = self.rng.choice(self.neg_indices[int(row)], self.neg_per, replace=False)
            row_out.append(np.full(self.pos_per + self.neg_per, row, dtype=np.int64))
            readout_out.append(np.concatenate((pos, neg)).astype(np.int64))
        if n_zero:
            row = int(self.rng.choice(self.zero_rows))
            neg = self.rng.choice(self.neg_indices[row], self.pos_per + self.neg_per, replace=False)
            row_out.append(np.full(len(neg), row, dtype=np.int64))
            readout_out.append(neg.astype(np.int64))
        return np.concatenate(row_out), np.concatenate(readout_out)


def unit_test_core_components() -> None:
    torch.manual_seed(1)
    p = torch.tensor([.9, .1, .8, .2])
    y = torch.tensor([1., 0., 1., 0.])
    loss = focal_tversky_loss(p, y, alpha=.75, beta=.25, gamma=1.5)
    assert torch.isfinite(loss) and 0 < float(loss) < 1
    logits = torch.zeros_like(y, requires_grad=True)
    bce = warmup_bce(logits, y)
    bce.backward()
    assert torch.isfinite(logits.grad).all()
    labels = np.zeros((3, 100), dtype=np.uint8)
    labels[0, :8] = 1
    labels[1, 20:24] = 1
    sampler = ForcedRatioPairSampler(labels, np.array([0, 1, 2]), 4, 60, 2, seed=7)
    rows, cols = sampler.sample(include_zero_conditions=False)
    for row in np.unique(rows):
        actual = labels[row, cols[rows == row]]
        assert int(actual.sum()) == 4 and len(actual) == 64
    assert asymmetric_pairwise_loss(torch.tensor([.1]), torch.tensor([.9])) > 0
    selection_args = argparse.Namespace(warmup_epochs=4, min_focal_epochs=12)
    assert not checkpoint_selection_is_allowed(4, selection_args)
    assert not checkpoint_selection_is_allowed(15, selection_args)
    assert checkpoint_selection_is_allowed(16, selection_args)
    curve_frame = pd.DataFrame({"n_positive": [5, 9, 2]})
    for target in MACRO_PR_RECALL_GRID:
        curve_frame[f"precision_at_recall_{target:.2f}"] = [0.7, 0.5, 0.1]
    macro_curve = macro_pr_curve_records(curve_frame, "unit", 1, 1)
    assert len(macro_curve) == 21 and np.isclose(macro_curve.loc[0, "macro_precision"], 0.6)


def recall_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    if y.sum() == 0:
        return float("nan")
    k = max(1, min(int(k), len(y)))
    top = np.argpartition(scores, -k)[-k:]
    return float(y[top].sum() / y.sum())


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = max(1, min(int(k), len(y)))
    top = np.argpartition(scores, -k)[-k:]
    return float(y[top].sum() / k)


def precision_at_target_recall(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    if y.sum() == 0:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, scores)
    possible = precision[recall >= target]
    return float(np.max(possible)) if len(possible) else float("nan")


def rank_percentile(scores: np.ndarray) -> np.ndarray:
    """Strictly comparable within-condition percentile score for micro top-k."""
    order = np.argsort(scores, kind="mergesort")
    out = np.empty(len(scores), dtype=np.float32)
    out[order] = (np.arange(len(scores), dtype=np.float32) + 1) / len(scores)
    return out


def evaluate_scores(
    labels: np.ndarray,
    scores_by_row: dict[int, np.ndarray],
    conditions: Sequence[str],
    expected_counts: dict[str, float],
    model: str,
    repeat: int,
    fold: int,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, np.ndarray]]:
    """Condition-level macro records and percentile-normalised micro summaries."""
    records: list[dict[str, Any]] = []
    y_chunks: list[np.ndarray] = []
    pct_chunks: list[np.ndarray] = []
    k_by_c: dict[int, list[int]] = {c: [] for c in K_MULTIPLIERS}
    for row, scores in scores_by_row.items():
        y = labels[row].astype(np.uint8, copy=False)
        group = conditions[row]
        expected = max(1.0, expected_counts[group])
        record: dict[str, Any] = {
            "model": model, "repeat": repeat, "fold": fold, "experiment_row": int(row),
            "condition_wbid": group, "n_positive": int(y.sum()), "expected_positive_count": expected,
        }
        for c in K_MULTIPLIERS:
            k = max(1, min(len(y), int(round(c * expected))))
            record[f"k_c{c}"] = k
            record[f"recall_c{c}"] = recall_at_k(y, scores, k)
            record[f"precision_c{c}"] = precision_at_k(y, scores, k)
            k_by_c[c].append(k)
        for target in PER_CONDITION_PR_TARGETS:
            record[f"precision_at_recall_{target:.2f}"] = precision_at_target_recall(y, scores, target)
        records.append(record)
        y_chunks.append(y)
        pct_chunks.append(rank_percentile(scores))
    frame = pd.DataFrame(records)
    y_flat = np.concatenate(y_chunks)
    pct_flat = np.concatenate(pct_chunks)
    micro: dict[str, float] = {}
    for c in K_MULTIPLIERS:
        k_total = int(sum(k_by_c[c]))
        top = np.argpartition(pct_flat, -k_total)[-k_total:]
        tp = int(y_flat[top].sum())
        micro[f"micro_recall_c{c}"] = float(tp / max(int(y_flat.sum()), 1))
        micro[f"micro_precision_c{c}"] = float(tp / k_total)
        micro[f"micro_tp_c{c}"] = tp
        micro[f"micro_total_positive_c{c}"] = int(y_flat.sum())
        micro[f"micro_k_total_c{c}"] = k_total
    for target in TARGET_RECALLS:
        micro[f"micro_precision_at_recall_{target:.2f}"] = precision_at_target_recall(y_flat, pct_flat, target)
    arrays = {"labels": y_flat, "scores_percentile": pct_flat}
    return frame, micro, arrays


def macro_pr_curve_records(
    condition_frame: pd.DataFrame, model: str, repeat: int, fold: int,
) -> pd.DataFrame:
    """Saved macro PR working points on the requested 0.05 recall grid.

    Each target is evaluated condition-by-condition first, then averaged across
    held-out RNAi conditions with at least five positives.  This exactly matches
    the primary macro P@R reporting population, unlike pooled-pair PR curves.
    """
    eligible = condition_frame.loc[condition_frame["n_positive"] >= 5]
    rows = []
    for target in MACRO_PR_RECALL_GRID:
        column = f"precision_at_recall_{target:.2f}"
        if column not in eligible:
            raise KeyError(f"Missing macro PR field: {column}")
        rows.append({
            "model": model,
            "repeat": repeat,
            "fold": fold,
            "target_recall": float(target),
            "macro_precision": float(eligible[column].mean(skipna=True)),
            "n_conditions_npos_ge5": int(len(eligible)),
            "aggregation": "macro_condition_npos_ge5",
        })
    return pd.DataFrame(rows)


def macro_metrics(frame: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    for c in K_MULTIPLIERS:
        result[f"macro_recall_c{c}"] = float(frame[f"recall_c{c}"].mean(skipna=True))
        result[f"macro_precision_c{c}"] = float(frame[f"precision_c{c}"].mean(skipna=True))
    for target in TARGET_RECALLS:
        name = f"precision_at_recall_{target:.2f}"
        result[f"macro_{name}"] = float(frame[name].mean(skipna=True))
    return result


def decision_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """Inner selection: reach coverage at c=5 first, then improve precision."""
    result = macro_metrics(frame)
    eligible = frame.loc[frame["n_positive"] >= 5]
    # Very small-positive conditions stay in every score, but their unstable
    # values are excluded from selection and CI exactly as specified.
    result["selection_recall_c5"] = float(eligible["recall_c5"].mean()) if len(eligible) else float("nan")
    result["selection_precision_c5"] = float(eligible["precision_c5"].mean()) if len(eligible) else float("nan")
    return result


def calibrate_threshold(labels: np.ndarray, scores: np.ndarray, target_recall: float = .90) -> float:
    """Per-fold validation threshold giving at least target recall when possible."""
    pos = scores[labels.astype(bool)]
    if len(pos) == 0:
        return float("nan")
    return float(np.quantile(pos, max(0.0, 1.0 - target_recall), method="lower"))


def select_best_config(log: pd.DataFrame) -> pd.Series:
    """Recall-first selection rule required for the nested validation search."""
    usable = log.loc[np.isfinite(log["selection_recall_c5"])].copy()
    if usable.empty:
        raise RuntimeError("No usable inner-validation configuration.")
    reached = usable.loc[usable["selection_recall_c5"] >= .90]
    if reached.empty:
        # Protocol: if no candidate reaches the coverage target, select the
        # highest recall configuration and explicitly retain that fact in log.
        return usable.sort_values(
            ["selection_recall_c5", "selection_precision_c5"], ascending=[False, False], kind="mergesort"
        ).iloc[0]
    return reached.sort_values(
        ["selection_precision_c5", "selection_recall_c5"], ascending=[False, False], kind="mergesort").iloc[0]


def sampled_pair_design(
    direct_features: sparse.csr_matrix, condition_gene_rows: np.ndarray,
    readout_gene_rows: np.ndarray,
) -> sparse.csr_matrix:
    """[condition annotation, readout annotation, intersection] sparse pair design."""
    left = direct_features[condition_gene_rows]
    right = direct_features[readout_gene_rows]
    return sparse.hstack((left, right, left.multiply(right)), format="csr", dtype=np.float32)


def draw_ridge_training_samples(
    labels: np.ndarray, experiment_rows: np.ndarray, rounds: int, args: argparse.Namespace, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    sampler = ForcedRatioPairSampler(
        labels, experiment_rows, args.pos_per_condition, args.neg_per_condition,
        args.conditions_per_batch, seed,
    )
    all_rows: list[np.ndarray] = []
    all_readouts: list[np.ndarray] = []
    # More rounds than neural epochs makes Ridge's one-shot optimiser see a
    # representative forced-ratio sample without materialising all 9.6M pairs.
    n_draws = max(1, math.ceil(len(experiment_rows) * rounds / args.conditions_per_batch))
    for _ in range(n_draws):
        rows, readouts = sampler.sample()
        all_rows.append(rows)
        all_readouts.append(readouts)
    return np.concatenate(all_rows), np.concatenate(all_readouts)


class SoftLogisticRidge:
    """Sparse L2 fit to logit-transformed fractional targets, then sigmoid."""

    def __init__(self, c_value: float, pos_weight: float) -> None:
        self.c_value = float(c_value)
        self.pos_weight = float(pos_weight)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self._model: Ridge | None = None

    def fit(self, x: sparse.csr_matrix, y: np.ndarray) -> "SoftLogisticRidge":
        y = np.asarray(y, dtype=np.float64)
        if np.any(y < 0) or np.any(y > 1):
            raise ValueError("Soft logistic targets must lie in [0, 1].")
        # Keep the recall-oriented positive emphasis continuously weighted.
        weights = 1.0 + (min(self.pos_weight, 15.0) - 1.0) * y
        # Ridge's sparse LSQR solver is stable for the large sparse annotation
        # design. Clipping only protects the logit transform at lfdr's exact 0/1
        # endpoints; training remains continuous for all interior Y values.
        target_logit = np.log(np.clip(y, 1e-4, 1 - 1e-4) / np.clip(1 - y, 1e-4, 1 - 1e-4))
        self._model = Ridge(alpha=1.0 / max(self.c_value, 1e-8), solver="lsqr")
        self._model.fit(x, target_logit, sample_weight=weights)
        self.coef_ = np.asarray(self._model.coef_, dtype=np.float64).reshape(1, -1)
        self.intercept_ = np.asarray([self._model.intercept_], dtype=np.float64)
        return self

    def predict_proba(self, x: sparse.csr_matrix) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model has not been fitted.")
        p = expit(np.asarray(self._model.predict(x)).ravel())
        return np.column_stack((1.0 - p, p))


def fit_ridge(
    labels: np.ndarray, soft_targets: np.ndarray, train_rows: np.ndarray, condition_gene_rows: np.ndarray,
    readout_gene_rows: np.ndarray, direct_features: sparse.csr_matrix, c_value: float,
    pos_weight: float, args: argparse.Namespace, seed: int,
) -> SoftLogisticRidge:
    pair_rows, pair_readouts = draw_ridge_training_samples(labels, train_rows, args.ridge_sample_rounds, args, seed)
    x = sampled_pair_design(direct_features, condition_gene_rows[pair_rows], readout_gene_rows[pair_readouts])
    local_row = np.searchsorted(train_rows, pair_rows)
    if not np.array_equal(train_rows[local_row], pair_rows):
        raise RuntimeError("Soft-target row lookup is inconsistent with the train split.")
    y = soft_targets[local_row, pair_readouts]
    model = SoftLogisticRidge(c_value=float(c_value), pos_weight=float(pos_weight))
    model.fit(x, y)
    return model


def predict_ridge(
    model: SoftLogisticRidge, requested_rows: np.ndarray, conditions: Sequence[str],
    condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray,
    direct_features: sparse.csr_matrix,
) -> dict[int, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    out: dict[int, np.ndarray] = {}
    all_readouts = np.arange(len(readout_gene_rows), dtype=np.int64)
    for row in requested_rows:
        group = conditions[int(row)]
        if group not in cache:
            cond_idx = np.full(len(all_readouts), condition_gene_rows[int(row)], dtype=np.int64)
            x = sampled_pair_design(direct_features, cond_idx, readout_gene_rows)
            cache[group] = model.predict_proba(x)[:, 1].astype(np.float32)
        out[int(row)] = cache[group]
    return out


def knn_similarity(
    query_features: sparse.csr_matrix, train_features: sparse.csr_matrix, metric: str
) -> np.ndarray:
    intersection = (query_features @ train_features.T).toarray().astype(np.float32)
    q_count = np.asarray(query_features.sum(axis=1)).ravel().astype(np.float32)
    t_count = np.asarray(train_features.sum(axis=1)).ravel().astype(np.float32)
    if metric == "cosine":
        denom = np.sqrt(np.maximum(q_count[:, None] * t_count[None, :], 1e-12))
        return intersection / denom
    if metric == "jaccard":
        denom = q_count[:, None] + t_count[None, :] - intersection
        return np.divide(intersection, denom, out=np.zeros_like(intersection), where=denom > 0)
    raise ValueError(metric)


def predict_knn(
    soft_targets: np.ndarray, train_rows: np.ndarray, requested_rows: np.ndarray,
    condition_gene_rows: np.ndarray, condition_features: sparse.csr_matrix,
    n_neighbors: int, metric: str,
) -> dict[int, np.ndarray]:
    sim = knn_similarity(condition_features[condition_gene_rows[requested_rows]], condition_features[condition_gene_rows[train_rows]], metric)
    train_y = soft_targets.astype(np.float32, copy=False)
    out: dict[int, np.ndarray] = {}
    for local, row in enumerate(requested_rows):
        s = sim[local]
        k = min(int(n_neighbors), len(train_rows))
        idx = np.argpartition(s, -k)[-k:]
        # 1 / distance weighting as requested; the epsilon handles exact
        # annotation duplicates without hard-voting.
        weights = 1.0 / np.maximum(1.0 - s[idx], 1e-3)
        out[int(row)] = (weights @ train_y[idx] / weights.sum()).astype(np.float32)
    return out


def write_ridge_coefficients(
    model: SoftLogisticRidge, feature_metadata: pd.DataFrame, output_path: Path
) -> None:
    d = len(feature_metadata)
    coef = model.coef_.ravel()
    if len(coef) != 3 * d:
        raise RuntimeError("Unexpected Ridge feature layout.")
    rows: list[pd.DataFrame] = []
    for offset, role in ((0, "RNAi_condition"), (d, "readout_gene"), (2 * d, "annotation_intersection")):
        item = feature_metadata.copy()
        item["role"] = role
        item["coefficient"] = coef[offset : offset + d]
        item["absolute_coefficient"] = np.abs(item["coefficient"])
        rows.append(item)
    pd.concat(rows, ignore_index=True).sort_values("absolute_coefficient", ascending=False).to_csv(output_path, index=False)


class PairMLP(nn.Module):
    """Pair-specific annotation scorer; unlike marginal models it sees g×j."""

    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        d_in = embedding_dim * 4
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, g: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        pair = torch.cat((g, j, g * j, torch.abs(g - j)), dim=-1)
        return self.net(pair).squeeze(-1)


def pair_embedding_features(
    embedding: torch.Tensor, condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray,
    experiment_rows: np.ndarray, readout_positions: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    cond_idx = torch.as_tensor(condition_gene_rows[experiment_rows], dtype=torch.long, device=embedding.device)
    readout_idx = torch.as_tensor(readout_gene_rows[readout_positions], dtype=torch.long, device=embedding.device)
    return embedding[cond_idx], embedding[readout_idx]


def rank_loss_from_batch(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-batch hard-negative mining at <=1:20, avoiding quadratic full matrices."""
    pos = logits[y > .5]
    neg = logits[y <= .5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.new_zeros(())
    n_neg = min(len(neg), max(1, 20 * len(pos)))
    hard_neg = torch.topk(neg, n_neg).values
    return asymmetric_pairwise_loss(pos, hard_neg)


def checkpoint_selection_is_allowed(epoch: int, args: argparse.Namespace) -> bool:
    """Forbid choosing a BCE-warmup checkpoint as a neural final model."""
    return epoch > args.warmup_epochs and (epoch - args.warmup_epochs) >= args.min_focal_epochs


def predict_mlp(
    model: PairMLP, requested_rows: np.ndarray, conditions: Sequence[str],
    embedding: torch.Tensor, condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray,
    pair_batch_size: int,
) -> dict[int, np.ndarray]:
    model.eval()
    cache: dict[str, np.ndarray] = {}
    out: dict[int, np.ndarray] = {}
    positions_all = np.arange(len(readout_gene_rows), dtype=np.int64)
    with torch.no_grad():
        for row in requested_rows:
            group = conditions[int(row)]
            if group not in cache:
                chunks: list[torch.Tensor] = []
                for start in range(0, len(positions_all), pair_batch_size):
                    positions = positions_all[start : start + pair_batch_size]
                    exp = np.full(len(positions), int(row), dtype=np.int64)
                    g, j = pair_embedding_features(embedding, condition_gene_rows, readout_gene_rows, exp, positions)
                    chunks.append(torch.sigmoid(model(g, j)).detach().cpu())
                cache[group] = torch.cat(chunks).numpy().astype(np.float32)
            out[int(row)] = cache[group]
    return out


def train_mlp(
    labels: np.ndarray, soft_targets: np.ndarray, train_rows: np.ndarray, validation_rows: np.ndarray | None,
    conditions: Sequence[str], expected_counts: dict[str, float], embedding: torch.Tensor,
    condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray, config: NeuralConfig,
    args: argparse.Namespace, seed: int, fixed_epochs: int | None = None,
) -> tuple[PairMLP, dict[str, Any]]:
    """Fit continuous lfdr targets; hard labels only define sampler/evaluation."""
    set_seed(seed)
    model = PairMLP(embedding.shape[1], args.hidden_dim, args.dropout).to(embedding.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    sampler = ForcedRatioPairSampler(
        labels, train_rows, args.pos_per_condition, args.neg_per_condition,
        args.conditions_per_batch, seed + 17,
    )
    total_epochs = int(fixed_epochs or args.inner_epochs)
    best_state: dict[str, torch.Tensor] | None = None
    best_metric = -np.inf
    best_epoch = total_epochs
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, total_epochs + 1):
        model.train()
        losses: list[float] = []
        for _ in range(args.steps_per_epoch):
            rows, positions = sampler.sample()
            local_rows = np.searchsorted(train_rows, rows)
            y = torch.as_tensor(soft_targets[local_rows, positions], dtype=torch.float32, device=embedding.device)
            g, j = pair_embedding_features(embedding, condition_gene_rows, readout_gene_rows, rows, positions)
            logits = model(g, j)
            if epoch <= args.warmup_epochs:
                loss = warmup_bce(logits, y)
            else:
                loss = focal_tversky_loss(torch.sigmoid(logits), y, config.alpha, config.beta, config.gamma)
                # Ranking starts at zero and is annealed after the stable focal phase.
                if config.lambda_rank > 0:
                    rank_scale = min(1.0, (epoch - args.warmup_epochs) / 3.0)
                    loss = loss + config.lambda_rank * rank_scale * rank_loss_from_batch(logits, y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()
            losses.append(float(loss.detach().cpu()))
        event: dict[str, float] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if validation_rows is not None and (epoch % args.eval_every == 0 or epoch == total_epochs):
            scores = predict_mlp(model, validation_rows, conditions, embedding, condition_gene_rows, readout_gene_rows, args.pair_batch_size)
            frame, _, arrays = evaluate_scores(labels, scores, conditions, expected_counts, "mlp", 0, 0)
            decision = decision_metrics(frame)
            metric = decision["selection_recall_c5"]
            event.update(decision)
            event["validation_threshold_recall_0.90"] = calibrate_threshold(arrays["labels"], arrays["scores_percentile"])
            event["selection_eligible"] = checkpoint_selection_is_allowed(epoch, args)
            if event["selection_eligible"]:
                if metric > best_metric + 1e-7:
                    best_metric = metric
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if stale >= args.patience:
                    event["early_stopped"] = True
                    history.append(event)
                    break
        history.append(event)
    if best_state is not None:
        model.load_state_dict(best_state)
    elif validation_rows is not None:
        raise RuntimeError("No Focal-Tversky checkpoint was eligible for selection.")
    elif validation_rows is None:
        best_metric = float("nan")
    return model, {
        "best_epoch": int(best_epoch), "best_validation_recall_c5": float(best_metric),
        "selection_starts_after_focal_epoch": int(args.min_focal_epochs), "history": history,
    }


def neural_configs(args: argparse.Namespace, include_rank: bool = False, selected_base: NeuralConfig | None = None) -> list[NeuralConfig]:
    if include_rank:
        if selected_base is None:
            raise ValueError("Rank search requires the selected first-pass configuration.")
        return [NeuralConfig(selected_base.alpha, selected_base.gamma, selected_base.learning_rate, selected_base.weight_decay, lam) for lam in args.rank_lambdas]
    configs = [
        NeuralConfig(alpha, gamma, learning_rate=1e-3, weight_decay=1e-4)
        for alpha in (.60, .70, .75, .80, .85) for gamma in (1.0, 1.5, 2.0)
    ]
    return [NeuralConfig(.75, 1.5, learning_rate=1e-3, weight_decay=1e-4)] if args.fast else configs


def ranking_is_warranted(metrics: dict[str, float]) -> bool:
    """Add ranking only when broad coverage exists but the early top-k is weak."""
    c1 = metrics.get("selection_recall_c1", metrics.get("macro_recall_c1", float("nan")))
    c5 = metrics.get("selection_recall_c5", metrics.get("macro_recall_c5", float("nan")))
    return bool(np.isfinite(c1) and np.isfinite(c5) and c5 >= .80 and c1 / max(c5, 1e-7) < .60)


def graph_annotation_features(direct_features: sparse.csr_matrix, feature_metadata: pd.DataFrame) -> sparse.csr_matrix:
    """Drop only ultra-common terms before calculating Jaccard graph edges.

    Terms in the top 5% prevalence *within their annotation group* provide
    almost no local-neighbour information yet can make a sparse overlap product
    artificially dense.  This affects only graph construction, not the Ridge
    design or neural annotations.
    """
    frequency = np.asarray(direct_features.sum(axis=0)).ravel()
    keep = np.zeros(len(frequency), dtype=bool)
    for _, frame in feature_metadata.groupby("annotation_group", sort=False):
        cols = frame.index.to_numpy(dtype=int)
        threshold = np.quantile(frequency[cols], .95)
        keep[cols] = frequency[cols] <= threshold
    return direct_features[:, keep].tocsr()


def build_annotation_knn_edges(
    features: sparse.csr_matrix, n_neighbors: int, seed: int, random_edges: bool
) -> np.ndarray:
    """Jaccard kNN topology from multi-hot annotations, plus random-edge control."""
    n = features.shape[0]
    if random_edges:
        rng = np.random.default_rng(seed)
        target = np.repeat(np.arange(n, dtype=np.int64), n_neighbors)
        source = rng.integers(0, n, size=len(target), dtype=np.int64)
        valid = source != target
        source, target = source[valid], target[valid]
    else:
        binary = features.copy().astype(np.float32)
        binary.data[:] = 1.0
        counts = np.asarray(binary.sum(axis=1)).ravel()
        overlaps = (binary @ binary.T).tocsr()
        src_chunks: list[np.ndarray] = []
        dst_chunks: list[np.ndarray] = []
        for target_node in range(n):
            start, stop = overlaps.indptr[target_node], overlaps.indptr[target_node + 1]
            source_nodes = overlaps.indices[start:stop]
            shared = overlaps.data[start:stop]
            valid = source_nodes != target_node
            source_nodes, shared = source_nodes[valid], shared[valid]
            if not len(source_nodes):
                continue
            similarity = shared / np.maximum(counts[target_node] + counts[source_nodes] - shared, 1e-12)
            k = min(n_neighbors, len(source_nodes))
            top = np.argpartition(similarity, -k)[-k:]
            src_chunks.append(source_nodes[top].astype(np.int64, copy=False))
            dst_chunks.append(np.full(k, target_node, dtype=np.int64))
        source = np.concatenate(src_chunks) if src_chunks else np.empty(0, dtype=np.int64)
        target = np.concatenate(dst_chunks) if dst_chunks else np.empty(0, dtype=np.int64)
    # SAGE/GCN/GAT all receive symmetric edges and self loops for unannotated nodes.
    self_nodes = np.arange(n, dtype=np.int64)
    return np.vstack((
        np.concatenate((source, target, self_nodes)),
        np.concatenate((target, source, self_nodes)),
    )).astype(np.int64, copy=False)


class LookupGraphPair(nn.Module):
    """Learnable gene lookup embeddings, propagated over the Jaccard graph."""

    def __init__(self, n_nodes: int, edge_index: torch.Tensor, lookup_dim: int, hidden_dim: int,
                 dropout: float, architecture: str) -> None:
        super().__init__()
        if GCNConv is None:
            raise ImportError("torch_geometric is required for the GNN model.")
        self.lookup = nn.Embedding(n_nodes, lookup_dim)
        nn.init.normal_(self.lookup.weight, mean=0.0, std=1.0 / math.sqrt(lookup_dim))
        self.register_buffer("edge_index", edge_index)
        self.architecture = architecture
        self.dropout = nn.Dropout(dropout)
        if architecture == "gcn":
            self.conv1 = GCNConv(lookup_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.single_layer = False
        elif architecture == "gat":
            self.conv1 = GATConv(lookup_dim, hidden_dim // 2, heads=2, concat=True, dropout=dropout)
            self.conv2 = GATConv(hidden_dim, hidden_dim, heads=1, concat=True, dropout=dropout)
            self.single_layer = False
        elif architecture == "sgc":
            self.conv1 = SGConv(lookup_dim, hidden_dim, K=2)
            self.conv2 = None
            self.single_layer = True
        else:
            raise ValueError(architecture)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    @property
    def device(self) -> torch.device:
        return self.lookup.weight.device

    def encode(self) -> torch.Tensor:
        node = torch.arange(self.lookup.num_embeddings, device=self.device)
        h = self.lookup(node)
        h = F.gelu(self.conv1(h, self.edge_index))
        if not self.single_layer:
            h = self.dropout(h)
            h = F.gelu(self.conv2(h, self.edge_index))
        return h

    def logits(self, condition_nodes: torch.Tensor, readout_nodes: torch.Tensor) -> torch.Tensor:
        h = self.encode()
        g = h[condition_nodes]
        j = h[readout_nodes]
        pair = torch.cat((g, j, g * j, torch.abs(g - j)), dim=-1)
        return self.head(pair).squeeze(-1)


def predict_gnn(
    model: LookupGraphPair, requested_rows: np.ndarray, conditions: Sequence[str],
    condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray,
) -> dict[int, np.ndarray]:
    model.eval()
    representatives: dict[str, int] = {}
    for row in requested_rows:
        representatives.setdefault(conditions[int(row)], int(row))
    all_readouts = torch.as_tensor(readout_gene_rows, dtype=torch.long, device=model.device)
    cache: dict[str, np.ndarray] = {}
    with torch.no_grad():
        h = model.encode()
        for group, row in representatives.items():
            g = h[condition_gene_rows[row]].unsqueeze(0).expand(len(all_readouts), -1)
            j = h[all_readouts]
            feature = torch.cat((g, j, g * j, torch.abs(g - j)), dim=-1)
            cache[group] = torch.sigmoid(model.head(feature).squeeze(-1)).cpu().numpy().astype(np.float32)
    return {int(row): cache[conditions[int(row)]] for row in requested_rows}


def train_gnn(
    labels: np.ndarray, soft_targets: np.ndarray, train_rows: np.ndarray, validation_rows: np.ndarray | None,
    conditions: Sequence[str], expected_counts: dict[str, float], model: LookupGraphPair,
    condition_gene_rows: np.ndarray, readout_gene_rows: np.ndarray, config: NeuralConfig,
    args: argparse.Namespace, seed: int, fixed_epochs: int | None = None,
) -> tuple[LookupGraphPair, dict[str, Any]]:
    """Same warmup/Tversky/forced-ratio protocol as MLP, with graph propagation."""
    set_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    sampler = ForcedRatioPairSampler(
        labels, train_rows, args.pos_per_condition, args.neg_per_condition,
        args.conditions_per_batch, seed + 31,
    )
    total_epochs = int(fixed_epochs or args.inner_epochs)
    best_state: dict[str, torch.Tensor] | None = None
    best_metric, best_epoch, stale = -np.inf, total_epochs, 0
    history: list[dict[str, float]] = []
    for epoch in range(1, total_epochs + 1):
        model.train()
        losses: list[float] = []
        for _ in range(args.gnn_steps_per_epoch):
            rows, positions = sampler.sample()
            condition_nodes = torch.as_tensor(condition_gene_rows[rows], dtype=torch.long, device=model.device)
            readout_nodes = torch.as_tensor(readout_gene_rows[positions], dtype=torch.long, device=model.device)
            local_rows = np.searchsorted(train_rows, rows)
            y = torch.as_tensor(soft_targets[local_rows, positions], dtype=torch.float32, device=model.device)
            logits = model.logits(condition_nodes, readout_nodes)
            if epoch <= args.warmup_epochs:
                loss = warmup_bce(logits, y)
            else:
                loss = focal_tversky_loss(torch.sigmoid(logits), y, config.alpha, config.beta, config.gamma)
                if config.lambda_rank > 0:
                    scale = min(1.0, (epoch - args.warmup_epochs) / 3.0)
                    loss = loss + config.lambda_rank * scale * rank_loss_from_batch(logits, y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()
            losses.append(float(loss.detach().cpu()))
        event: dict[str, float] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if validation_rows is not None and (epoch % args.eval_every == 0 or epoch == total_epochs):
            scores = predict_gnn(model, validation_rows, conditions, condition_gene_rows, readout_gene_rows)
            frame, _, arrays = evaluate_scores(labels, scores, conditions, expected_counts, "gnn", 0, 0)
            decision = decision_metrics(frame)
            metric = decision["selection_recall_c5"]
            event.update(decision)
            event["validation_threshold_recall_0.90"] = calibrate_threshold(arrays["labels"], arrays["scores_percentile"])
            event["selection_eligible"] = checkpoint_selection_is_allowed(epoch, args)
            if event["selection_eligible"]:
                if metric > best_metric + 1e-7:
                    best_metric, best_epoch, stale = metric, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= args.patience:
                    event["early_stopped"] = True
                    history.append(event)
                    break
        history.append(event)
    if best_state is not None:
        model.load_state_dict(best_state)
    elif validation_rows is not None:
        raise RuntimeError("No Focal-Tversky checkpoint was eligible for selection.")
    elif validation_rows is None:
        best_metric = float("nan")
    return model, {
        "best_epoch": int(best_epoch), "best_validation_recall_c5": float(best_metric),
        "selection_starts_after_focal_epoch": int(args.min_focal_epochs), "history": history,
    }


def pr_curve_records(arrays: dict[str, np.ndarray], model: str, repeat: int, fold: int) -> pd.DataFrame:
    """Fixed-grid PR records make cross-fold PR plots comparable."""
    y = arrays["labels"]
    scores = arrays["scores_percentile"]
    precision, recall, _ = precision_recall_curve(y, scores)
    grid = np.linspace(0.0, 1.0, 1001)
    interpolated = np.empty_like(grid)
    for i, r in enumerate(grid):
        eligible = precision[recall >= r]
        interpolated[i] = np.max(eligible) if len(eligible) else np.nan
    return pd.DataFrame({"model": model, "repeat": repeat, "fold": fold, "recall": grid, "precision": interpolated})


def plot_pr_curves(pr_records: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if pr_records.empty:
        return
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    average = pr_records.groupby(["model", "recall"], as_index=False)["precision"].mean()
    for zoom, suffix in ((False, "full"), (True, "recall_0p8_to_1p0")):
        fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
        for model, sub in average.groupby("model", sort=False):
            ax.plot(sub["recall"], sub["precision"], linewidth=2, label=model)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("交叉验证 PR 曲线" + ("（高召回放大）" if zoom else ""))
        ax.grid(alpha=.28)
        if zoom:
            ax.set_xlim(.8, 1.0)
            lower = max(0.0, float(average.loc[average["recall"] >= .8, "precision"].min()) * .95)
            ax.set_ylim(lower, 1.0)
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"pr_curve_{suffix}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_macro_pr_curves(macro_records: pd.DataFrame, output_dir: Path) -> None:
    """Plot the condition-macro PR working-point curve saved at 0.05 spacing."""
    import matplotlib.pyplot as plt

    if macro_records.empty:
        return
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    grouped = macro_records.groupby(["model", "target_recall"])["macro_precision"]
    average = grouped.mean().rename("mean").reset_index()
    spread = grouped.quantile([.05, .95]).unstack().reset_index()
    spread.columns = ["model", "target_recall", "q05", "q95"]
    average = average.merge(spread, on=["model", "target_recall"], how="left")
    for zoom, suffix in ((False, "full"), (True, "recall_0p8_to_1p0")):
        fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
        for model, sub in average.groupby("model", sort=False):
            ax.plot(sub["target_recall"], sub["mean"], linewidth=2, marker="o", markersize=3.5, label=model)
            ax.fill_between(sub["target_recall"], sub["q05"], sub["q95"], alpha=.12)
        ax.set_xlabel("Target recall")
        ax.set_ylabel("Macro precision at target recall")
        ax.set_title("Macro PR working-point curve" + (" (high-recall zoom)" if zoom else ""))
        ax.grid(alpha=.28)
        if zoom:
            ax.set_xlim(.8, 1.0)
            high = average.loc[average["target_recall"] >= .8, "mean"]
            ax.set_ylim(max(0.0, float(high.min()) * .9), min(1.0, float(high.max()) * 1.15))
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"macro_pr_curve_{suffix}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def bootstrap_macro_ci(
    group_metrics: pd.DataFrame, metric: str, n_boot: int, seed: int
) -> tuple[float, float, float, float]:
    """Condition-group bootstrap CI; repeated-CV spread is separately reported."""
    subset = group_metrics[["repeat", "condition_wbid", metric]].dropna()
    if subset.empty:
        return float("nan"), float("nan"), float("nan"), float("nan")
    table = subset.pivot(index="condition_wbid", columns="repeat", values=metric)
    values = table.to_numpy(dtype=float)
    per_repeat = np.nanmean(values, axis=0)
    point = float(np.nanmean(per_repeat))
    repeat_sd = float(np.nanstd(per_repeat, ddof=1)) if len(per_repeat) > 1 else float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        selected = rng.integers(0, len(values), size=len(values))
        draws[b] = np.nanmean(np.nanmean(values[selected], axis=0))
    return point, float(np.nanquantile(draws, .025)), float(np.nanquantile(draws, .975)), repeat_sd


def summarise_results(condition_metrics: pd.DataFrame, fold_metrics: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if condition_metrics.empty:
        return pd.DataFrame()
    # Replicate experiment columns are averaged within each RNAi WBID before
    # macro summaries/bootstrapping, so the resampling unit is the requested g.
    metric_cols = [
        *[f"recall_c{c}" for c in K_MULTIPLIERS], *[f"precision_c{c}" for c in K_MULTIPLIERS],
        *[f"precision_at_recall_{t:.2f}" for t in TARGET_RECALLS],
    ]
    eligible = condition_metrics.loc[condition_metrics["n_positive"] >= 5]
    group_metrics = eligible.groupby(["model", "repeat", "condition_wbid"], as_index=False)[metric_cols].mean()
    rows: list[dict[str, Any]] = []
    for model, sub in group_metrics.groupby("model", sort=False):
        for metric in metric_cols:
            point, lo, hi, repeat_sd = bootstrap_macro_ci(sub, metric, args.bootstrap_replicates, args.seed + hash((model, metric)) % 100000)
            rows.append({"model": model, "aggregation": "macro_condition_bootstrap_npos_ge5", "metric": metric,
                         "value": point, "ci95_low": lo, "ci95_high": hi, "cross_repeat_sd": repeat_sd})
    # Exact micro top-k is accumulated through fold-level TP/denominator fields.
    for model, sub in fold_metrics.groupby("model", sort=False):
        for c in K_MULTIPLIERS:
            values: list[tuple[float, float]] = []
            for repeat, one_repeat in sub.groupby("repeat"):
                tp = one_repeat[f"micro_tp_c{c}"].sum()
                positives = one_repeat[f"micro_total_positive_c{c}"].sum()
                k_total = one_repeat[f"micro_k_total_c{c}"].sum()
                values.append((float(tp / max(positives, 1)), float(tp / max(k_total, 1))))
            recalls, precisions = np.asarray(values).T
            for kind, values_ in (("micro_recall", recalls), ("micro_precision", precisions)):
                rows.append({"model": model, "aggregation": "micro_percentile_pooled", "metric": f"{kind}_c{c}",
                             "value": float(np.mean(values_)), "ci95_low": np.nan, "ci95_high": np.nan,
                             "cross_repeat_sd": float(np.std(values_, ddof=1)) if len(values_) > 1 else np.nan})
    return pd.DataFrame(rows)


def fmt_summary(summary: pd.DataFrame, model: str, metric: str) -> str:
    sub = summary.loc[(summary["model"] == model) & (summary["metric"] == metric)]
    if sub.empty:
        return "未运行"
    item = sub.iloc[0]
    if not np.isfinite(item["value"]):
        return "NA"
    if np.isfinite(item["ci95_low"]):
        return f"{item['value']:.3f} [{item['ci95_low']:.3f}, {item['ci95_high']:.3f}]"
    return f"{item['value']:.3f}"


def write_final_report(
    output_dir: Path, summary: pd.DataFrame, selected: pd.DataFrame, data_report: dict[str, Any],
    split_report: dict[str, Any], models: Sequence[str], pr_records: pd.DataFrame, repeats: int,
) -> None:
    display = {
        "ridge": "Ridge（soft-lfdr logit）", "knn": "KNN", "mlp": "MLP",
        "gnn_annotation_knn": "GNN（注释 kNN 图）", "gnn_random_edge_control": "GNN（随机边对照）",
    }
    soft_info = data_report.get("soft_labels", {})
    uses_soft_labels = bool(soft_info.get("implemented", False))
    soft_supervision_lines = (
        [
            f"- 连续训练目标：`{soft_info['formula']}`；Wald 来源：`{soft_info['soft_target_source']}`。",
            "- Wald 源文件的物理轴先按 WBID 对齐并转为训练器的“扰动 × readout”轴；每个 inner-train、inner-val、outer-train、outer-test 分区独立重算 lfdr。只有训练分区的 Y 进入拟合，验证/测试 Y 仅作分区审计。",
            "- Ridge 对 clip 后的 logit(Y) 做稀疏 L2 回归，预测时 sigmoid；KNN 借用训练折邻居的连续 Y 行；MLP/GNN 以连续 Y 计算 BCE warm-up 与 Focal-Tversky。",
        ]
        if uses_soft_labels else ["- 软标签：NotImplemented。"]
    )
    lines = [
        "# 稀疏 Log2FC 二分类：recall 优先报告", "",
        "## 数据与监督口径", "",
        f"- 唯一响应/标签来源：`{data_report['response_source']}`。原始文件未修改。",
        f"- 标签：精确 0 为 0，其余非零值为 1；阳性率 {data_report['positive_prevalence']:.3%}。",
        *soft_supervision_lines,
        f"- 外层：{repeats}×10 分组 CV；同一 RNAi WBID 的全部实验列处于同一折。",
        f"- 分层：RNAi 条件平均阳性数的 zero/low/mid/high 分桶；分桶计数 {split_report['bin_counts']}。",
        "",
        "## 核心指标（recall 优先）", "",
        "宏观指标的 95% CI 为按 RNAi 条件重采样的 bootstrap（阳性 <5 的条件不计入 CI）；micro 指标采用各条件内分数百分位后合并排序。", "",
        "| 模型 | recall@k(c=1) macro | recall@k(c=1) micro | precision@k(c=1) macro | precision@recall=0.90 | precision@recall=0.95 | k 定义 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in models:
        lines.append(
            f"| {display[model]} | {fmt_summary(summary, model, 'recall_c1')} | "
            f"{fmt_summary(summary, model, 'micro_recall_c1')} | {fmt_summary(summary, model, 'precision_c1')} | "
            f"{fmt_summary(summary, model, 'precision_at_recall_0.90')} | {fmt_summary(summary, model, 'precision_at_recall_0.95')} | "
            "c × 训练折内同分桶期望阳性数 |"
        )
    lines += [
        "", "该表是 recall–precision 权衡，不把 precision 与 recall 同时高作为承诺。完整 c=1/2/5 和 0.80/0.90/0.95/0.99 指标见 `summary_metrics.csv`。",
        "", "## 模型选择与训练", "",
        "- 神经模型先进行 4 epoch capped-weight BCE 热身（权重上限 15），随后使用 FN 权重更高的 Focal Tversky（α 搜索 0.60–0.85；γ 搜索 1.0/1.5/2.0）。仅完成至少 12 个 Focal epoch 后，才允许 checkpoint 选择或 patience early stopping。",
        "- 每个神经 batch 固定每个阳性条件 4 个正例、60 个负例；额外全负条件仅用于保持假阳性压力。",
        "- 内层验证首先比较 `recall@k(c=5)` 是否达到 0.90，满足者中再取 precision@k(c=5) 更高者；若没有候选达到 0.90，取召回最高者并记录在超参日志。",
        "- 可选 pairwise 排序层只在第一轮出现“c=5 覆盖较好、c=1 早排较差”时启动，且在 warmup 后从 0 退火。",
        "", "## 图与可追溯文件", "",
        "- `macro_pr_curve_records.csv`：每折、每模型的条件宏平均 PR 工作点，从 recall=0.00 到 1.00、步长 0.05；`figures/macro_pr_curve_*.png` 为其图形。",
        "- `figures/pr_curve_full.png`：pooled-pair 描述性 PR 曲线；`figures/pr_curve_recall_0p8_to_1p0.png`：高召回区间放大。",
        "- `hyperparam_search_log.csv`：每组内层候选的完整指标；`selected_hyperparameters.csv`：最终选择；`splits/`：全部分组切分。",
        "- `ridge_feature_coefficients_*.csv`：GO/WormCat/WormPath 可解释系数排序。",
        "", "## 已知局限性", "",
        "- 稀疏硬标签的负类仍可能混有检验功效不足的真实响应；lfdr 连续目标缓解了边界样本的硬切分，但不是完整的 PU-learning 校正。",
        "- precision 是次要指标：为减少漏检而优化时，更多假阳性是预期代价。应根据下游验证能力在 c=1/2/5 曲线上选择工作点。",
        "- 阳性少于 5 的条件保留在 micro 分析和附录中，但不进入 macro CI，避免把极不稳定的条件当作精确估计。",
        "- GNN 的边来自相同 GO/WormCat/WormPath 注释的 kNN 图，并非独立生物网络，存在特征信息重复导致泛化高估的风险；随机边对照用于量化该风险。",
    ]
    if selected.empty:
        lines += ["", "本报告由尚未完成的运行生成；请结合日志确认各模型是否均已完成。"]
    else:
        lines += ["", "## 选择的超参数", "", "见 `selected_hyperparameters.csv`；所有候选均已保留在超参搜索日志中。"]
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports" / "final_report.md").write_text("\n".join(lines) + "\n")


def append_csv(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hyperparameter rows have model-specific columns.  Align schemas before
    # writing instead of raw appending, otherwise a later model would create a
    # malformed CSV with a different field count.
    if path.exists():
        existing = pd.read_csv(path)
        columns = list(dict.fromkeys([*existing.columns, *frame.columns]))
        merged = pd.concat((existing.reindex(columns=columns), frame.reindex(columns=columns)), ignore_index=True)
        merged.to_csv(path, index=False)
    else:
        frame.to_csv(path, index=False)


def record_outer_result(
    output_dir: Path, condition_frame: pd.DataFrame, micro: dict[str, float], arrays: dict[str, np.ndarray],
    model: str, repeat: int, fold: int,
) -> None:
    macro = macro_metrics(condition_frame)
    fold_row = {
        "model": model, "repeat": repeat, "fold": fold,
        "n_test_experiments": len(condition_frame), "n_test_positive_pairs": int(arrays["labels"].sum()),
        **macro, **micro,
    }
    append_csv(output_dir / "condition_metrics.csv", condition_frame)
    append_csv(output_dir / "fold_metrics.csv", pd.DataFrame([fold_row]))
    append_csv(output_dir / "pr_curve_records.csv", pr_curve_records(arrays, model, repeat, fold))
    append_csv(
        output_dir / "macro_pr_curve_records.csv",
        macro_pr_curve_records(condition_frame, model, repeat, fold),
    )


def make_eda_report(output_dir: Path, data_report: dict[str, Any], split_report: dict[str, Any]) -> None:
    lines = [
        "# 数据探索：recall 优先二分类", "",
        f"- 文件：`{data_report['response_source']}`", f"- 矩阵：{data_report['n_experiments']} 个 RNAi 实验 × {data_report['n_readout_genes']} 个 readout 基因。",
        f"- RNAi WBID：{data_report['n_unique_rnai_conditions']} 个唯一条件；重复实验列 {data_report['n_duplicate_experiment_columns']} 个。",
        f"- 硬阳性：{data_report['positive_pairs']:,}；硬阴性：{data_report['negative_pairs']:,}；阳性率 {data_report['positive_prevalence']:.3%}。",
        f"- 数值 9 出现次数：{data_report['literal_value_9_count']}；据确认规则使用 `value != 0` 作为阳性，而非特别处理不存在的 9。",
        (f"- 连续训练目标：{data_report['soft_labels']['formula']}；每个 CV 分区独立重算。"
         if data_report.get("soft_labels", {}).get("implemented", False)
         else "- 未读取任何 Wald、原始 Log2FC 或 NTP 矩阵。软标签为 NotImplemented。"),
        f"- 分层分桶：{split_report['bin_counts']}；非零条件平均阳性数切点 {split_report['cutpoints_nonzero_mean_positive_count']}。",
    ]
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports" / "data_exploration.md").write_text("\n".join(lines) + "\n")


def completed_model_folds(output_dir: Path) -> set[tuple[str, int, int]]:
    path = output_dir / "fold_metrics.csv"
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["model", "repeat", "fold"])
    return {(str(x.model), int(x.repeat), int(x.fold)) for x in frame.itertuples(index=False)}


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)
    (output_dir / "training_history").mkdir(exist_ok=True)
    if args.run_unit_tests:
        unit_test_core_components()
        print("[unit-test] Focal Tversky, capped BCE, and forced 4:60 sampler: PASS", flush=True)

    device = torch.device("cpu" if args.force_cpu or not torch.cuda.is_available() else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[setup] device={device}; hard evaluation={args.sparse_log2fc}; soft training={args.normalized_wald}", flush=True)

    conditions, readouts, values, labels, data_report = load_sparse_matrix(args.sparse_log2fc)
    del values
    wald_values, soft_target_report = load_aligned_wald_matrix(args.normalized_wald, conditions, readouts)
    data_report["soft_labels"] = {
        "implemented": True,
        "formula": "Y = 1 - pmax(qvalue::lfdr(P_row), qvalue::lfdr(P_col)); P=2*(1-pnorm(abs(Z)))",
        "partition_policy": "Each inner-train, inner-validation, outer-train, and outer-test partition is independently recalculated; only train partitions enter fitting.",
        **soft_target_report,
    }
    save_derived_labels(output_dir, conditions, readouts, labels)
    splits, condition_counts, bins, split_report = create_splits(conditions, labels, args, output_dir)
    selected_splits = [
        split for split in splits
        if (args.only_repeats is None or split.repeat in args.only_repeats)
        and (args.only_folds is None or split.fold in args.only_folds)
    ]
    if not selected_splits:
        raise ValueError("No outer-CV splits match --only-repeats/--only-folds.")
    if len(selected_splits) != len(splits):
        print(
            f"[setup] isolated worker selection: "
            f"{[(s.repeat, s.fold) for s in selected_splits]}",
            flush=True,
        )
    make_eda_report(output_dir, data_report, split_report)
    (output_dir / "data_report.json").write_text(json.dumps(data_report, indent=2, sort_keys=True) + "\n")
    (output_dir / "split_report.json").write_text(json.dumps(split_report, indent=2, sort_keys=True) + "\n")

    all_genes = list(dict.fromkeys([*conditions, *readouts]))
    gene_to_row = {gene: i for i, gene in enumerate(all_genes)}
    condition_gene_rows = np.asarray([gene_to_row[g] for g in conditions], dtype=np.int64)
    readout_gene_rows = np.asarray([gene_to_row[g] for g in readouts], dtype=np.int64)
    print("[setup] building annotation feature matrices (not labels)...", flush=True)
    direct_features, _, feature_metadata = make_direct_annotation_features(all_genes, args)
    feature_metadata.to_csv(output_dir / "annotation_feature_metadata.csv", index=False)
    annotation_report = {
        "n_genes": len(all_genes), "direct_annotation_shape": list(direct_features.shape),
        "direct_annotation_nnz": int(direct_features.nnz),
        "source_counts": feature_metadata["source"].value_counts().to_dict(),
        "node_features_for_gnn": "randomly initialized learnable lookup embedding; annotations form Jaccard graph topology only",
    }
    (output_dir / "annotation_report.json").write_text(json.dumps(annotation_report, indent=2, sort_keys=True) + "\n")

    active_models = [m for m in MODEL_ORDER if m in args.models]
    embedding: torch.Tensor | None = None
    if "mlp" in active_models:
        compact_embedding, compact_report = make_embedding(all_genes, args)
        np.savez_compressed(output_dir / "annotation_embedding_for_mlp.npz", genes=np.asarray(all_genes), embedding=compact_embedding)
        (output_dir / "annotation_embedding_for_mlp_report.json").write_text(json.dumps(compact_report, indent=2, sort_keys=True) + "\n")
        embedding = torch.as_tensor(compact_embedding, dtype=torch.float32, device=device)

    graph_edges: dict[str, torch.Tensor] = {}
    if any(m.startswith("gnn_") for m in active_models):
        if GCNConv is None:
            raise ImportError("torch_geometric is unavailable in the selected environment.")
        print("[setup] building Jaccard annotation kNN graph and random-edge control...", flush=True)
        jaccard_features = graph_annotation_features(direct_features, feature_metadata)
        for name, random_edges in (("gnn_annotation_knn", False), ("gnn_random_edge_control", True)):
            if name not in active_models:
                continue
            edges_np = build_annotation_knn_edges(jaccard_features, args.gnn_neighbors, args.seed + (1 if random_edges else 0), random_edges)
            np.savez_compressed(output_dir / f"{name}_edge_index.npz", edge_index=edges_np)
            graph_edges[name] = torch.as_tensor(edges_np, dtype=torch.long, device=device)
        (output_dir / "graph_construction.json").write_text(json.dumps({
            "topology": "Jaccard kNN over filtered multi-hot GO/WormCat/WormPath annotations",
            "k": args.gnn_neighbors,
            "node_features": "learnable random lookup embedding, propagated by GCN/GAT/SGC",
            "external_independent_network": False,
            "random_edge_control": "same nodes with randomly sampled edges, plus self loops",
            "warning": "Topology and annotation provenance are identical; GNN gains need comparison to random-edge control.",
        }, indent=2) + "\n")

    done = completed_model_folds(output_dir) if args.resume else set()
    soft_cache_dir = output_dir / "fold_local_soft_targets"
    n_done = 0
    for split in selected_splits:
        if args.max_outer_folds and n_done >= args.max_outer_folds:
            break
        n_done += 1
        outer_train_rows = rows_for_groups(conditions, split.outer_train_groups)
        train_rows = rows_for_groups(conditions, split.train_groups)
        val_rows = rows_for_groups(conditions, split.val_groups)
        test_rows = rows_for_groups(conditions, split.test_groups)
        inner_expected = expected_positive_counts(split.train_groups, bins, condition_counts)
        outer_expected = expected_positive_counts(split.outer_train_groups, bins, condition_counts)
        fold_prefix = f"repeat={split.repeat} fold={split.fold}"
        print(f"\n[{fold_prefix}] train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}", flush=True)
        if all((model_name, split.repeat, split.fold) in done for model_name in active_models):
            print(f"[{fold_prefix}] all requested models already complete; reusing recorded metrics.", flush=True)
            continue
        inner_soft_targets, inner_soft_stat = compute_fold_soft_targets(
            wald_values, train_rows, soft_cache_dir, f"r{split.repeat}_f{split.fold}_inner_train", args
        )
        # These are deliberately recomputed rather than inherited from train;
        # they are audit artefacts only and never fed to fitted models.
        _, inner_val_soft_stat = compute_fold_soft_targets(
            wald_values, val_rows, soft_cache_dir, f"r{split.repeat}_f{split.fold}_inner_val", args
        )
        outer_soft_targets, outer_soft_stat = compute_fold_soft_targets(
            wald_values, outer_train_rows, soft_cache_dir, f"r{split.repeat}_f{split.fold}_outer_train", args
        )
        _, outer_test_soft_stat = compute_fold_soft_targets(
            wald_values, test_rows, soft_cache_dir, f"r{split.repeat}_f{split.fold}_outer_test", args
        )
        append_csv(output_dir / "fold_local_soft_target_stats.csv", pd.DataFrame([
            {"repeat": split.repeat, "fold": split.fold, **inner_soft_stat},
            {"repeat": split.repeat, "fold": split.fold, **inner_val_soft_stat},
            {"repeat": split.repeat, "fold": split.fold, **outer_soft_stat},
            {"repeat": split.repeat, "fold": split.fold, **outer_test_soft_stat},
        ]))

        if "ridge" in active_models and ("ridge", split.repeat, split.fold) not in done:
            search_rows: list[dict[str, Any]] = []
            for trial, (c_value, pos_weight) in enumerate(
                ((c, w) for c in args.ridge_c for w in args.ridge_pos_weights), start=1
            ):
                print(f"[{fold_prefix}] Ridge trial {trial}", flush=True)
                model = fit_ridge(labels, inner_soft_targets, train_rows, condition_gene_rows, readout_gene_rows, direct_features,
                                  c_value, pos_weight, args, args.seed + split.repeat * 1000 + split.fold * 100 + trial)
                scores = predict_ridge(model, val_rows, conditions, condition_gene_rows, readout_gene_rows, direct_features)
                frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, "ridge", split.repeat, split.fold)
                record = {"model": "ridge", "repeat": split.repeat, "fold": split.fold, "trial": trial,
                          "params_json": json.dumps({"C": c_value, "pos_weight": min(pos_weight, 15.0)}),
                          "C": c_value, "pos_weight": min(pos_weight, 15.0), **decision_metrics(frame), **micro,
                          "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])}
                search_rows.append(record)
            search = pd.DataFrame(search_rows)
            append_csv(output_dir / "hyperparam_search_log.csv", search)
            selected = select_best_config(search)
            final = fit_ridge(labels, outer_soft_targets, outer_train_rows, condition_gene_rows, readout_gene_rows, direct_features,
                              float(selected["C"]), float(selected["pos_weight"]), args, args.seed + split.repeat * 1000 + split.fold * 100 + 91)
            write_ridge_coefficients(final, feature_metadata, output_dir / f"ridge_feature_coefficients_repeat{split.repeat}_fold{split.fold}.csv")
            scores = predict_ridge(final, test_rows, conditions, condition_gene_rows, readout_gene_rows, direct_features)
            frame, micro, arrays = evaluate_scores(labels, scores, conditions, outer_expected, "ridge", split.repeat, split.fold)
            record_outer_result(output_dir, frame, micro, arrays, "ridge", split.repeat, split.fold)
            append_csv(output_dir / "selected_hyperparameters.csv", pd.DataFrame([{
                "model": "ridge", "repeat": split.repeat, "fold": split.fold, "params_json": selected["params_json"],
                "selection_recall_c5": selected["selection_recall_c5"], "selection_precision_c5": selected["selection_precision_c5"],
            }]))

        if "knn" in active_models and ("knn", split.repeat, split.fold) not in done:
            search_rows = []
            trial = 0
            for metric in ("jaccard", "cosine"):
                for n_neighbors in args.knn_neighbors:
                    trial += 1
                    print(f"[{fold_prefix}] KNN trial {trial}", flush=True)
                    scores = predict_knn(inner_soft_targets, train_rows, val_rows, condition_gene_rows, direct_features,
                                         int(n_neighbors), metric)
                    frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, "knn", split.repeat, split.fold)
                    search_rows.append({"model": "knn", "repeat": split.repeat, "fold": split.fold, "trial": trial,
                                        "params_json": json.dumps({"metric": metric, "n_neighbors": int(n_neighbors)}),
                                        "metric": metric, "n_neighbors": int(n_neighbors), **decision_metrics(frame), **micro,
                                        "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])})
            search = pd.DataFrame(search_rows)
            append_csv(output_dir / "hyperparam_search_log.csv", search)
            selected = select_best_config(search)
            scores = predict_knn(outer_soft_targets, outer_train_rows, test_rows, condition_gene_rows, direct_features,
                                 int(selected["n_neighbors"]), str(selected["metric"]))
            frame, micro, arrays = evaluate_scores(labels, scores, conditions, outer_expected, "knn", split.repeat, split.fold)
            record_outer_result(output_dir, frame, micro, arrays, "knn", split.repeat, split.fold)
            append_csv(output_dir / "selected_hyperparameters.csv", pd.DataFrame([{
                "model": "knn", "repeat": split.repeat, "fold": split.fold, "params_json": selected["params_json"],
                "selection_recall_c5": selected["selection_recall_c5"], "selection_precision_c5": selected["selection_precision_c5"],
            }]))

        if "mlp" in active_models and ("mlp", split.repeat, split.fold) not in done:
            assert embedding is not None
            trial_rows: list[dict[str, Any]] = []
            trial_lookup: dict[int, tuple[NeuralConfig, dict[str, Any]]] = {}
            for trial, config in enumerate(neural_configs(args), start=1):
                print(f"[{fold_prefix}] MLP Focal-Tversky trial {trial}/15 α={config.alpha} γ={config.gamma}", flush=True)
                model, info = train_mlp(labels, inner_soft_targets, train_rows, val_rows, conditions, inner_expected, embedding,
                                        condition_gene_rows, readout_gene_rows, config, args,
                                        args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                scores = predict_mlp(model, val_rows, conditions, embedding, condition_gene_rows, readout_gene_rows, args.pair_batch_size)
                frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, "mlp", split.repeat, split.fold)
                record = {"model": "mlp", "repeat": split.repeat, "fold": split.fold, "trial": trial,
                          "phase": "focal_tversky", "params_json": json.dumps(asdict(config)),
                          "alpha": config.alpha, "beta": config.beta, "gamma": config.gamma,
                          "lambda_rank": config.lambda_rank, "best_epoch": info["best_epoch"],
                          **decision_metrics(frame), **micro,
                          "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])}
                trial_rows.append(record)
                trial_lookup[trial] = (config, info)
                (output_dir / "training_history" / f"mlp_r{split.repeat}_f{split.fold}_trial{trial}.json").write_text(json.dumps(info, indent=2) + "\n")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            search = pd.DataFrame(trial_rows)
            best = select_best_config(search)
            base_config, base_info = trial_lookup[int(best["trial"])]
            add_rank = args.rank_mode == "on" or (args.rank_mode == "auto" and ranking_is_warranted(dict(best)))
            if add_rank:
                for config in neural_configs(args, include_rank=True, selected_base=base_config):
                    trial = len(trial_rows) + 1
                    print(f"[{fold_prefix}] MLP ranking trial {trial} λ_rank={config.lambda_rank}", flush=True)
                    model, info = train_mlp(labels, inner_soft_targets, train_rows, val_rows, conditions, inner_expected, embedding,
                                            condition_gene_rows, readout_gene_rows, config, args,
                                            args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                    scores = predict_mlp(model, val_rows, conditions, embedding, condition_gene_rows, readout_gene_rows, args.pair_batch_size)
                    frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, "mlp", split.repeat, split.fold)
                    record = {"model": "mlp", "repeat": split.repeat, "fold": split.fold, "trial": trial,
                              "phase": "focal_tversky_plus_rank", "params_json": json.dumps(asdict(config)),
                              "alpha": config.alpha, "beta": config.beta, "gamma": config.gamma,
                              "lambda_rank": config.lambda_rank, "best_epoch": info["best_epoch"],
                              **decision_metrics(frame), **micro,
                              "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])}
                    trial_rows.append(record)
                    trial_lookup[trial] = (config, info)
                    (output_dir / "training_history" / f"mlp_r{split.repeat}_f{split.fold}_trial{trial}.json").write_text(json.dumps(info, indent=2) + "\n")
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                search = pd.DataFrame(trial_rows)
                best = select_best_config(search)
            append_csv(output_dir / "hyperparam_search_log.csv", search)
            selected_config, selected_info = trial_lookup[int(best["trial"])]
            epochs = max(args.warmup_epochs + args.min_focal_epochs, int(selected_info["best_epoch"]))
            print(
                f"[{fold_prefix}] MLP outer refit: epoch={epochs} "
                f"(Focal={epochs - args.warmup_epochs}), {selected_config}", flush=True,
            )
            final, outer_info = train_mlp(labels, outer_soft_targets, outer_train_rows, None, conditions, outer_expected, embedding,
                                          condition_gene_rows, readout_gene_rows, selected_config, args,
                                          args.seed + split.repeat * 10000 + split.fold * 100 + 97, fixed_epochs=epochs)
            (output_dir / "training_history" / f"mlp_outer_r{split.repeat}_f{split.fold}.json").write_text(
                json.dumps(outer_info, indent=2) + "\n"
            )
            scores = predict_mlp(final, test_rows, conditions, embedding, condition_gene_rows, readout_gene_rows, args.pair_batch_size)
            frame, micro, arrays = evaluate_scores(labels, scores, conditions, outer_expected, "mlp", split.repeat, split.fold)
            record_outer_result(output_dir, frame, micro, arrays, "mlp", split.repeat, split.fold)
            append_csv(output_dir / "selected_hyperparameters.csv", pd.DataFrame([{
                "model": "mlp", "repeat": split.repeat, "fold": split.fold, "params_json": best["params_json"],
                "selection_recall_c5": best["selection_recall_c5"], "selection_precision_c5": best["selection_precision_c5"],
                "inner_best_epoch": int(selected_info["best_epoch"]), "best_epoch": epochs,
                "outer_focal_epochs": epochs - args.warmup_epochs, "ranking_activated": add_rank,
            }]))
            del final
            if device.type == "cuda":
                torch.cuda.empty_cache()

        selected_gnn_config: NeuralConfig | None = None
        selected_gnn_architecture: str | None = None
        selected_gnn_epochs: int | None = None
        for gnn_name in ("gnn_annotation_knn", "gnn_random_edge_control"):
            if gnn_name not in active_models or (gnn_name, split.repeat, split.fold) in done:
                continue
            # The random-edge model is a control, not an independently optimised
            # contender: use the annotation-graph's selected architecture/config
            # whenever available, so topology is the only intended difference.
            if gnn_name == "gnn_random_edge_control" and selected_gnn_config is not None:
                candidate_specs = [(selected_gnn_architecture or "gcn", selected_gnn_config)]
                control_from_annotation = True
            else:
                candidate_specs = [(arch, config) for arch in args.gnn_architectures for config in neural_configs(args)]
                control_from_annotation = False
            search_rows = []
            trial_lookup: dict[int, tuple[str, NeuralConfig, dict[str, Any]]] = {}
            for trial, (architecture, config) in enumerate(candidate_specs, start=1):
                print(f"[{fold_prefix}] {gnn_name} trial {trial}/{len(candidate_specs)} {architecture} α={config.alpha} γ={config.gamma}", flush=True)
                set_seed(args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                model = LookupGraphPair(len(all_genes), graph_edges[gnn_name], args.gnn_lookup_dim,
                                        args.gnn_hidden_dim, args.dropout, architecture).to(device)
                model, info = train_gnn(labels, inner_soft_targets, train_rows, val_rows, conditions, inner_expected, model,
                                        condition_gene_rows, readout_gene_rows, config, args,
                                        args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                scores = predict_gnn(model, val_rows, conditions, condition_gene_rows, readout_gene_rows)
                frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, gnn_name, split.repeat, split.fold)
                record = {"model": gnn_name, "repeat": split.repeat, "fold": split.fold, "trial": trial,
                          "phase": "control_fixed_from_annotation" if control_from_annotation else "focal_tversky",
                          "params_json": json.dumps({**asdict(config), "architecture": architecture}),
                          "architecture": architecture, "alpha": config.alpha, "beta": config.beta, "gamma": config.gamma,
                          "lambda_rank": config.lambda_rank, "best_epoch": info["best_epoch"],
                          **decision_metrics(frame), **micro,
                          "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])}
                search_rows.append(record)
                trial_lookup[trial] = (architecture, config, info)
                (output_dir / "training_history" / f"{gnn_name}_r{split.repeat}_f{split.fold}_trial{trial}.json").write_text(json.dumps(info, indent=2) + "\n")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            search = pd.DataFrame(search_rows)
            best = select_best_config(search)
            architecture, config, info = trial_lookup[int(best["trial"])]
            add_rank = (not control_from_annotation) and (args.rank_mode == "on" or (args.rank_mode == "auto" and ranking_is_warranted(dict(best))))
            if add_rank:
                for ranked_config in neural_configs(args, include_rank=True, selected_base=config):
                    trial = len(search_rows) + 1
                    print(f"[{fold_prefix}] {gnn_name} ranking trial {trial} λ_rank={ranked_config.lambda_rank}", flush=True)
                    set_seed(args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                    model = LookupGraphPair(len(all_genes), graph_edges[gnn_name], args.gnn_lookup_dim,
                                            args.gnn_hidden_dim, args.dropout, architecture).to(device)
                    model, rank_info = train_gnn(labels, inner_soft_targets, train_rows, val_rows, conditions, inner_expected, model,
                                                 condition_gene_rows, readout_gene_rows, ranked_config, args,
                                                 args.seed + split.repeat * 10000 + split.fold * 100 + trial)
                    scores = predict_gnn(model, val_rows, conditions, condition_gene_rows, readout_gene_rows)
                    frame, micro, arrays = evaluate_scores(labels, scores, conditions, inner_expected, gnn_name, split.repeat, split.fold)
                    search_rows.append({"model": gnn_name, "repeat": split.repeat, "fold": split.fold, "trial": trial,
                                        "phase": "focal_tversky_plus_rank", "params_json": json.dumps({**asdict(ranked_config), "architecture": architecture}),
                                        "architecture": architecture, "alpha": ranked_config.alpha, "beta": ranked_config.beta,
                                        "gamma": ranked_config.gamma, "lambda_rank": ranked_config.lambda_rank,
                                        "best_epoch": rank_info["best_epoch"], **decision_metrics(frame), **micro,
                                        "threshold_at_recall_0.90": calibrate_threshold(arrays["labels"], arrays["scores_percentile"])})
                    trial_lookup[trial] = (architecture, ranked_config, rank_info)
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                search = pd.DataFrame(search_rows)
                best = select_best_config(search)
                architecture, config, info = trial_lookup[int(best["trial"])]
            append_csv(output_dir / "hyperparam_search_log.csv", search)
            epochs = max(args.warmup_epochs + args.min_focal_epochs, int(info["best_epoch"]))
            print(
                f"[{fold_prefix}] {gnn_name} outer refit: {architecture}, epoch={epochs} "
                f"(Focal={epochs - args.warmup_epochs})", flush=True,
            )
            set_seed(args.seed + split.repeat * 10000 + split.fold * 100 + 97)
            final = LookupGraphPair(len(all_genes), graph_edges[gnn_name], args.gnn_lookup_dim,
                                    args.gnn_hidden_dim, args.dropout, architecture).to(device)
            final, outer_info = train_gnn(labels, outer_soft_targets, outer_train_rows, None, conditions, outer_expected, final,
                                          condition_gene_rows, readout_gene_rows, config, args,
                                          args.seed + split.repeat * 10000 + split.fold * 100 + 97, fixed_epochs=epochs)
            (output_dir / "training_history" / f"{gnn_name}_outer_r{split.repeat}_f{split.fold}.json").write_text(
                json.dumps(outer_info, indent=2) + "\n"
            )
            scores = predict_gnn(final, test_rows, conditions, condition_gene_rows, readout_gene_rows)
            frame, micro, arrays = evaluate_scores(labels, scores, conditions, outer_expected, gnn_name, split.repeat, split.fold)
            record_outer_result(output_dir, frame, micro, arrays, gnn_name, split.repeat, split.fold)
            append_csv(output_dir / "selected_hyperparameters.csv", pd.DataFrame([{
                "model": gnn_name, "repeat": split.repeat, "fold": split.fold, "params_json": best["params_json"],
                "selection_recall_c5": best["selection_recall_c5"], "selection_precision_c5": best["selection_precision_c5"],
                "inner_best_epoch": int(info["best_epoch"]), "best_epoch": epochs,
                "outer_focal_epochs": epochs - args.warmup_epochs,
                "ranking_activated": add_rank, "control_fixed_from_annotation": control_from_annotation,
            }]))
            if gnn_name == "gnn_annotation_knn":
                selected_gnn_config, selected_gnn_architecture, selected_gnn_epochs = config, architecture, epochs
            del final
            if device.type == "cuda":
                torch.cuda.empty_cache()

    condition_path = output_dir / "condition_metrics.csv"
    fold_path = output_dir / "fold_metrics.csv"
    pr_path = output_dir / "pr_curve_records.csv"
    macro_pr_path = output_dir / "macro_pr_curve_records.csv"
    selected_path = output_dir / "selected_hyperparameters.csv"
    condition_metrics = pd.read_csv(condition_path) if condition_path.exists() else pd.DataFrame()
    fold_metrics = pd.read_csv(fold_path) if fold_path.exists() else pd.DataFrame()
    pr_records = pd.read_csv(pr_path) if pr_path.exists() else pd.DataFrame()
    macro_pr_records = pd.read_csv(macro_pr_path) if macro_pr_path.exists() else pd.DataFrame()
    selected = pd.read_csv(selected_path) if selected_path.exists() else pd.DataFrame()
    if not condition_metrics.empty:
        small = condition_metrics.loc[condition_metrics["n_positive"] < 5].copy()
        small.to_csv(output_dir / "appendix_conditions_fewer_than_5_positives.csv", index=False)
        summary = summarise_results(condition_metrics, fold_metrics, args)
        summary.to_csv(output_dir / "summary_metrics.csv", index=False)
        plot_pr_curves(pr_records, output_dir)
        plot_macro_pr_curves(macro_pr_records, output_dir)
    else:
        summary = pd.DataFrame()
    write_final_report(output_dir, summary, selected, data_report, split_report, active_models, pr_records, args.repeats)
    print(f"\n[complete] outputs written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
