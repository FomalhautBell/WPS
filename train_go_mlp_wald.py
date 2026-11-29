#!/usr/bin/env python3
"""Leakage-safe GO-MLP benchmark for the dense Worm Perturb-Seq Wald matrix.

The WPS file is stored as readout genes x RNAi genes.  This program transposes it
for modelling, so every CV split is by RNAi gene.  Only an externally derived GO
embedding is precomputed globally; every WPS SVD and every supervised estimator is
fit within a training fold.

Run with the user-selected ESMENV environment, for example:
  /root/miniconda3/envs/ESMENV/bin/python train_go_mlp_wald.py --repeats 20

The script intentionally never reads data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold


METHODS = ("ntp_null", "go_knn", "go_ridge", "go_mlp", "wps_low_rank_oracle")


@dataclass(frozen=True)
class AnnotationGroup:
    """One annotation space for which IC is calculated independently."""

    name: str
    evaluable_genes: set[str]
    gene_to_terms: dict[str, set[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GO-MLP on dense Worm Perturb-Seq Wald scores."
    )
    parser.add_argument(
        "--wps",
        type=Path,
        default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"),
        help="Dense WPS Wald-score matrix (readout genes x RNAi genes).",
    )
    parser.add_argument(
        "--ntp",
        type=Path,
        default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz"),
        help="NTP control matrix (readout genes x controls).",
    )
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument(
        "--wormpath-level4",
        type=Path,
        default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"),
        help="WormPath workbook; only sheet LEVEL 4 is used.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/go_mlp_wald_dense"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--annotation-rank", type=int, default=64)
    parser.add_argument("--wps-rank", type=int, default=64)
    parser.add_argument(
        "--svd-backend",
        choices=("cuda", "sklearn"),
        default="cuda",
        help="Fold-specific truncated SVD backend. cuda uses torch.pca_lowrank.",
    )
    parser.add_argument("--pca-iterations", type=int, default=3)
    parser.add_argument("--noise-shrinkage", type=float, default=0.10)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument(
        "--trend-every",
        type=int,
        default=0,
        help=(
            "Record held-out GO-MLP benchmark metrics every N epochs. "
            "These snapshots are reporting-only and never control training."
        ),
    )
    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
        help="Always complete --max-epochs; validation is still recorded internally.",
    )
    parser.add_argument(
        "--unsafe-test-trends",
        action="store_true",
        help=(
            "Also record held-out test metrics at every --trend-every snapshot. "
            "Off by default: those numbers must never drive model or epoch selection. "
            "When enabled the file is written to disk and is a documented leakage risk."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help=(
            "Save a recoverable GO-MLP model checkpoint every N epochs per fold; "
            "0 disables model checkpoint files."
        ),
    )
    parser.add_argument(
        "--live-trend-output",
        action="store_true",
        help="Append each epoch-trend row immediately and print it to the training log.",
    )
    parser.add_argument("--inner-validation-fraction", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--feature-batch-size",
        type=int,
        default=2048,
        help="Readout genes sampled per MLP update for stochastic weighted Huber loss.",
    )
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument(
        "--rebuild-embedding",
        action="store_true",
        help="Ignore a cached external annotation embedding in output-dir.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed (repeat, fold) pairs found in fold_metrics.csv.",
    )
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_inputs(args: argparse.Namespace) -> None:
    required = (args.wps, args.ntp, args.wormcat_dir, args.gaf, args.wormpath_level4)
    absent = [str(path) for path in required if not path.exists()]
    if absent:
        raise FileNotFoundError("Required input(s) not found: " + ", ".join(absent))
    if args.repeats < 1 or args.folds < 2:
        raise ValueError("--repeats must be >= 1 and --folds must be >= 2.")
    if not 0 <= args.noise_shrinkage <= 1:
        raise ValueError("--noise-shrinkage must be in [0, 1].")
    if args.trend_every < 0 or args.checkpoint_every < 0:
        raise ValueError("--trend-every and --checkpoint-every must be non-negative.")


def split_category_path(value: Any) -> list[str]:
    """Split WormCat Category.3 exactly on colon separators, up to three levels."""
    if pd.isna(value):
        return []
    items = [piece.strip() for piece in re.split(r"\s*:\s*", str(value)) if piece.strip()]
    return items[:3]


def make_wormcat_groups(wormcat_dir: Path) -> list[AnnotationGroup]:
    groups: list[AnnotationGroup] = []
    paths = sorted(wormcat_dir.glob("*/rgs_and_categories.csv"))
    if not paths:
        raise FileNotFoundError(f"No WormCat rgs_and_categories.csv files under {wormcat_dir}")
    for path in paths:
        tissue = path.parent.name
        frame = pd.read_csv(path, dtype={"Wormbase.ID": str})
        required = {"Wormbase.ID", "Category.3"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing column(s): {sorted(missing)}")
        frame = frame.dropna(subset=["Wormbase.ID"])
        evaluable = set(frame["Wormbase.ID"].astype(str))
        per_level: list[defaultdict[str, set[str]]] = [defaultdict(set) for _ in range(3)]
        for gene, category_3 in frame[["Wormbase.ID", "Category.3"]].itertuples(index=False):
            for level, term in enumerate(split_category_path(category_3), start=1):
                per_level[level - 1][str(gene)].add(term)
        for level, gene_to_terms in enumerate(per_level, start=1):
            groups.append(
                AnnotationGroup(
                    name=f"wormcat::{tissue}::level_{level}",
                    evaluable_genes=evaluable,
                    gene_to_terms=dict(gene_to_terms),
                )
            )
    return groups


def make_go_group(gaf_path: Path) -> AnnotationGroup:
    evaluable: set[str] = set()
    gene_to_terms: defaultdict[str, set[str]] = defaultdict(set)
    with gzip.open(gaf_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            gene = fields[1].strip()
            qualifier = fields[3].strip()
            go_term = fields[4].strip()
            if not gene:
                continue
            evaluable.add(gene)
            # Direct annotations only: do not propagate ancestry and exclude NOT.
            if "NOT" not in qualifier.split("|") and go_term.startswith("GO:"):
                gene_to_terms[gene].add(go_term)
    return AnnotationGroup(
        name="go::direct",
        evaluable_genes=evaluable,
        gene_to_terms=dict(gene_to_terms),
    )


def make_wormpath_level4_group(workbook: Path) -> AnnotationGroup:
    try:
        table = pd.read_excel(workbook, sheet_name="LEVEL 4", header=None, dtype=str)
    except ImportError as error:
        raise ImportError(
            "Reading legacy .xls WormPath data requires xlrd in the active environment."
        ) from error
    if table.shape[1] < 2:
        raise ValueError(f"LEVEL 4 of {workbook} must have pathway and gene-list columns.")
    evaluable: set[str] = set()
    gene_to_terms: defaultdict[str, set[str]] = defaultdict(set)
    for pathway, gene_list in table.iloc[:, :2].itertuples(index=False):
        if pd.isna(pathway) or pd.isna(gene_list):
            continue
        pathway = str(pathway).strip()
        if not pathway:
            continue
        for gene in str(gene_list).split(";"):
            gene = gene.strip()
            if gene:
                evaluable.add(gene)
                gene_to_terms[gene].add(pathway)
    return AnnotationGroup(
        name="wormpath::level_4",
        evaluable_genes=evaluable,
        gene_to_terms=dict(gene_to_terms),
    )


def source_embedding(
    source_name: str,
    groups: list[AnnotationGroup],
    requested_genes: list[str],
    rank: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct IC-weighted, filtered, L2-normalized source embedding.

    IC and the low-information filter are calculated separately for every supplied
    group (WormCat tissue x level; direct GO; or WormPath LEVEL 4).  SVD is then
    performed once on the concatenated sparse matrix for this source only.
    """
    background_genes = sorted(set().union(*(group.evaluable_genes for group in groups)))
    if not background_genes:
        raise ValueError(f"No background genes for {source_name}")
    bg_index = {gene: row for row, gene in enumerate(background_genes)}
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    raw_annotation_count = np.zeros(len(background_genes), dtype=np.float32)
    token_offset = 0
    group_report: list[dict[str, Any]] = []

    for group in groups:
        n_background = len(group.evaluable_genes)
        if n_background == 0:
            continue
        term_to_genes: defaultdict[str, set[str]] = defaultdict(set)
        for gene, terms in group.gene_to_terms.items():
            if gene not in group.evaluable_genes:
                continue
            for term in terms:
                term_to_genes[term].add(gene)
                raw_annotation_count[bg_index[gene]] += 1.0
        if not term_to_genes:
            group_report.append(
                {
                    "group": group.name,
                    "n_background": n_background,
                    "n_tokens_before": 0,
                    "n_tokens_after": 0,
                    "coverage_p95": None,
                }
            )
            continue
        coverage = np.array(
            [len(genes) / n_background for genes in term_to_genes.values()], dtype=float
        )
        coverage_p95 = float(np.quantile(coverage, 0.95))
        kept_terms = [
            (term, genes)
            for term, genes in term_to_genes.items()
            if len(genes) / n_background <= coverage_p95
        ]
        # Protect against a pathological all-equal coverage distribution.
        if not kept_terms:
            kept_terms = list(term_to_genes.items())
        for local_col, (term, genes) in enumerate(sorted(kept_terms)):
            n_term = len(genes)
            ic = -math.log((n_term + 1.0) / (n_background + 1.0))
            for gene in genes:
                rows.append(bg_index[gene])
                cols.append(token_offset + local_col)
                values.append(ic)
        group_report.append(
            {
                "group": group.name,
                "n_background": n_background,
                "n_tokens_before": len(term_to_genes),
                "n_tokens_after": len(kept_terms),
                "coverage_p95": coverage_p95,
            }
        )
        token_offset += len(kept_terms)

    if token_offset < 2:
        raise ValueError(f"Too few retained annotation tokens for {source_name}")
    matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=(len(background_genes), token_offset),
        dtype=np.float32,
    )
    row_norm = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    inv_norm = np.divide(1.0, row_norm, out=np.zeros_like(row_norm), where=row_norm > 0)
    matrix = sparse.diags(inv_norm).dot(matrix).tocsr()

    n_components = min(rank, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if n_components < 1:
        raise ValueError(f"Rank is zero for {source_name}: matrix shape={matrix.shape}")
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=seed)
    coordinates = svd.fit_transform(matrix).astype(np.float32, copy=False)  # U Sigma

    present = raw_annotation_count > 0
    standardized_coordinates = np.zeros_like(coordinates, dtype=np.float32)
    coordinate_mean = coordinates[present].mean(axis=0)
    coordinate_std = coordinates[present].std(axis=0)
    coordinate_std[coordinate_std < 1e-6] = 1.0
    standardized_coordinates[present] = (
        (coordinates[present] - coordinate_mean) / coordinate_std
    ).astype(np.float32)
    log_count = np.log1p(raw_annotation_count)
    standardized_count = np.zeros((len(background_genes), 1), dtype=np.float32)
    if present.any():
        count_mean = float(log_count[present].mean())
        count_std = float(log_count[present].std())
        if count_std < 1e-6:
            count_std = 1.0
        standardized_count[present, 0] = (log_count[present] - count_mean) / count_std
    missing_indicator = (~present).astype(np.float32)[:, None]
    background_embedding = np.hstack(
        (standardized_coordinates, standardized_count, missing_indicator)
    ).astype(np.float32)

    target_embedding = np.zeros(
        (len(requested_genes), background_embedding.shape[1]), dtype=np.float32
    )
    for target_row, gene in enumerate(requested_genes):
        source_row = bg_index.get(gene)
        if source_row is None:
            target_embedding[target_row, -1] = 1.0
        else:
            target_embedding[target_row] = background_embedding[source_row]
    report = {
        "source": source_name,
        "background_genes": len(background_genes),
        "matrix_shape": list(matrix.shape),
        "retained_svd_components": int(n_components),
        "embedding_dimension": int(target_embedding.shape[1]),
        "missing_requested_genes": int(target_embedding[:, -1].sum()),
        "groups": group_report,
    }
    return target_embedding, report


def load_or_build_embedding(
    args: argparse.Namespace, rna_genes: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    cache_path = args.output_dir / "external_annotation_embedding.npz"
    metadata_path = args.output_dir / "external_annotation_embedding_metadata.json"
    if cache_path.exists() and not args.rebuild_embedding:
        cached = np.load(cache_path, allow_pickle=False)
        cached_genes = cached["rna_genes"].astype(str).tolist()
        if cached_genes != rna_genes:
            raise ValueError(
                "Cached annotation embedding RNAi gene order does not match the WPS file. "
                "Use --rebuild-embedding."
            )
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        return cached["embedding"].astype(np.float32), metadata

    print("Building external IC-weighted annotation embeddings...", flush=True)
    wormcat = source_embedding(
        "wormcat",
        make_wormcat_groups(args.wormcat_dir),
        rna_genes,
        args.annotation_rank,
        args.seed + 11,
    )
    go = source_embedding(
        "go",
        [make_go_group(args.gaf)],
        rna_genes,
        args.annotation_rank,
        args.seed + 23,
    )
    wormpath = source_embedding(
        "wormpath_level4",
        [make_wormpath_level4_group(args.wormpath_level4)],
        rna_genes,
        args.annotation_rank,
        args.seed + 37,
    )
    embedding = np.hstack((wormcat[0], go[0], wormpath[0])).astype(np.float32)
    metadata = {
        "annotation_rank_requested": args.annotation_rank,
        "sources": [wormcat[1], go[1], wormpath[1]],
        "total_embedding_dimension": int(embedding.shape[1]),
        "notes": [
            "WormCat is parsed exclusively from Category.3 with colon splitting.",
            "GO consists of direct non-NOT GAF annotations; no ancestor propagation.",
            "WormPath uses only workbook sheet LEVEL 4.",
            "Each source has independent SVD and standardization before concatenation.",
        ],
    }
    np.savez_compressed(cache_path, rna_genes=np.asarray(rna_genes), embedding=embedding)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return embedding, metadata


def load_wps_and_ntp(args: argparse.Namespace) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    print("Loading dense WPS and NTP matrices...", flush=True)
    # Do not pass dtype=float to read_csv here: recent pandas versions attempt to
    # cast the WBID index column too when index_col=0 is supplied.
    wps_frame = pd.read_csv(args.wps, index_col=0)
    if wps_frame.index.has_duplicates or wps_frame.columns.has_duplicates:
        raise ValueError("The dense WPS matrix must have unique readout and RNAi WBID labels.")
    ntp_frame = pd.read_csv(args.ntp, index_col=0)
    if ntp_frame.index.has_duplicates:
        raise ValueError("The NTP matrix must have unique readout WBID labels.")
    missing_ntp = wps_frame.index.difference(ntp_frame.index)
    if len(missing_ntp):
        raise ValueError(f"NTP lacks {len(missing_ntp)} WPS readout genes, e.g. {missing_ntp[0]}")
    ntp_frame = ntp_frame.loc[wps_frame.index]
    wps = wps_frame.to_numpy(dtype=np.float32, copy=True).T  # RNAi x readout
    ntp = ntp_frame.to_numpy(dtype=np.float32, copy=True).T  # controls x readout
    if not np.isfinite(wps).all() or not np.isfinite(ntp).all():
        raise ValueError("WPS/NTP contains non-finite values; imputation is deliberately not implicit.")
    return (
        wps_frame.columns.astype(str).tolist(),
        wps_frame.index.astype(str).tolist(),
        wps,
        ntp,
    )


def estimate_ntp_noise(ntp_controls_by_readout: np.ndarray, shrinkage: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimate empirical NTP center and shrunk, floored per-readout SD."""
    n_controls = ntp_controls_by_readout.shape[0]
    if n_controls < 2:
        raise ValueError("At least two NTP controls are needed for an empirical variance.")
    mu = ntp_controls_by_readout.mean(axis=0, dtype=np.float64).astype(np.float32)
    raw_var = ntp_controls_by_readout.var(axis=0, ddof=1, dtype=np.float64)
    median_var = float(np.median(raw_var))
    shrunk_var = (1.0 - shrinkage) * raw_var + shrinkage * median_var
    raw_sd = np.sqrt(raw_var)
    floor = float(np.quantile(raw_sd, 0.05))
    tau = np.maximum(np.sqrt(shrunk_var), floor).astype(np.float32)
    report = {
        "n_ntp_controls": int(n_controls),
        "shrinkage_lambda": shrinkage,
        "median_raw_variance": median_var,
        "sd_floor_q05_raw": floor,
        "tau_min": float(tau.min()),
        "tau_median": float(np.median(tau)),
        "tau_max": float(tau.max()),
    }
    return mu, tau, report


def fit_fold_svd(
    x_train: torch.Tensor,
    rank: int,
    backend: str,
    pca_iterations: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return training scores Z and right singular vectors V^T, train rows only."""
    max_rank = min(rank, x_train.shape[0] - 1, x_train.shape[1] - 1)
    if max_rank < 1:
        raise ValueError("A fold has too few training rows for truncated SVD.")
    if backend == "cuda":
        if device.type != "cuda":
            raise ValueError("--svd-backend cuda requires a CUDA --device.")
        torch.manual_seed(seed)
        # pca_lowrank(center=False) is randomized truncated SVD of the already
        # NTP-centered training matrix; no test RNAi row enters this operation.
        u, singular_values, v = torch.pca_lowrank(
            x_train, q=max_rank, center=False, niter=pca_iterations
        )
        z_train = u * singular_values.unsqueeze(0)
        return z_train, v.T.contiguous()
    if backend == "sklearn":
        svd = TruncatedSVD(n_components=max_rank, n_iter=pca_iterations, random_state=seed)
        z_cpu = svd.fit_transform(x_train.detach().cpu().numpy())
        vt_cpu = svd.components_
        return (
            torch.as_tensor(z_cpu, dtype=torch.float32, device=device),
            torch.as_tensor(vt_cpu, dtype=torch.float32, device=device),
        )
    raise ValueError(f"Unknown SVD backend: {backend}")


class GoMlp(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_in, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.layer_norm(self.linear1(x)))))


def weighted_huber(
    predicted_z: torch.Tensor,
    target_centered: torch.Tensor,
    vt: torch.Tensor,
    tau: torch.Tensor,
    feature_indices: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    predicted_centered = predicted_z @ vt[:, feature_indices]
    residual = (predicted_centered - target_centered[:, feature_indices]) / tau[feature_indices]
    return F.huber_loss(residual, torch.zeros_like(residual), reduction="mean", delta=delta)


def train_mlp(
    x_all: torch.Tensor,
    target_all: torch.Tensor,
    train_rows: np.ndarray,
    vt: torch.Tensor,
    tau: torch.Tensor,
    args: argparse.Namespace,
    fold_seed: int,
    device: torch.device,
    checkpoint_callback: Callable[[int, GoMlp, float, float], None] | None = None,
    model_checkpoint_callback: Callable[[int, GoMlp, float, float], None] | None = None,
) -> tuple[GoMlp, dict[str, Any]]:
    """Fit GO->SVD score MLP using an inner split of training RNAi genes only."""
    rng = np.random.default_rng(fold_seed)
    shuffled = rng.permutation(train_rows)
    n_val = max(1, int(round(len(shuffled) * args.inner_validation_fraction)))
    n_val = min(n_val, len(shuffled) - 1)
    validation_rows = shuffled[:n_val]
    fit_rows = shuffled[n_val:]
    fit_idx = torch.as_tensor(fit_rows, device=device, dtype=torch.long)
    val_idx = torch.as_tensor(validation_rows, device=device, dtype=torch.long)
    model = GoMlp(x_all.shape[1], vt.shape[0], args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    stale_checks = 0
    n_features = target_all.shape[1]
    n_sampled_features = min(args.feature_batch_size, n_features)
    all_features = torch.arange(n_features, device=device)
    epoch = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for start in range(0, len(fit_rows), args.batch_size):
            rows = fit_idx[start : start + args.batch_size]
            # The selected readout subset gives an unbiased stochastic estimate of
            # the requested NTP-weighted Huber loss while keeping 20x10 CV practical.
            features = torch.as_tensor(
                rng.choice(n_features, size=n_sampled_features, replace=False),
                device=device,
                dtype=torch.long,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_huber(
                model(x_all[rows]), target_all[rows], vt, tau, features, args.huber_delta
            )
            loss.backward()
            optimizer.step()
        should_validate = epoch % args.validation_every == 0 or epoch == args.max_epochs
        should_report_trend = checkpoint_callback is not None and epoch % args.trend_every == 0
        should_save_model = (
            model_checkpoint_callback is not None and epoch % args.checkpoint_every == 0
        )
        validation_loss = float("nan")
        if should_validate or should_report_trend or should_save_model:
            model.eval()
            with torch.no_grad():
                validation_loss = float(
                    weighted_huber(
                        model(x_all[val_idx]),
                        target_all[val_idx],
                        vt,
                        tau,
                        all_features,
                        args.huber_delta,
                    ).item()
                )
        if should_validate:
            if validation_loss < best_loss - 1e-6:
                best_loss = validation_loss
                best_epoch = epoch
                stale_checks = 0
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            else:
                stale_checks += 1
        if should_report_trend:
            model.eval()
            with torch.no_grad():
                training_loss = float(
                    weighted_huber(
                        model(x_all[fit_idx]),
                        target_all[fit_idx],
                        vt,
                        tau,
                        all_features,
                        args.huber_delta,
                    ).item()
                )
            checkpoint_callback(epoch, model, training_loss, validation_loss)
        if should_save_model:
            model_checkpoint_callback(epoch, model, float("nan"), validation_loss)
        if (
            should_validate
            and not args.disable_early_stopping
            and stale_checks >= args.patience
        ):
            break
    if best_state is None:
        raise RuntimeError("MLP failed to produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "mlp_fit_rows": int(len(fit_rows)),
        "mlp_validation_rows": int(len(validation_rows)),
        "mlp_epochs_completed": int(epoch),
        "mlp_best_epoch": int(best_epoch),
        "mlp_best_validation_huber": float(best_loss),
    }


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    a_centered = a - a.mean(axis=1, keepdims=True)
    b_centered = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a_centered * a_centered).sum(axis=1) * (b_centered * b_centered).sum(axis=1))
    result = np.divide(
        (a_centered * b_centered).sum(axis=1),
        denominator,
        out=np.full(a.shape[0], np.nan),
        where=denominator > 0,
    )
    return result.astype(np.float32)


def metric_arrays(
    predicted: np.ndarray,
    truth: np.ndarray,
    mu: np.ndarray,
    tau: np.ndarray,
    truth_spearman_ranks: np.ndarray,
) -> dict[str, np.ndarray]:
    standardized_residual = (predicted - truth) / tau
    null_standardized_residual = (mu[None, :] - truth) / tau
    mse = np.mean(standardized_residual * standardized_residual, axis=1)
    null_mse = np.mean(null_standardized_residual * null_standardized_residual, axis=1)
    effect_predicted = predicted - mu[None, :]
    effect_truth = truth - mu[None, :]
    pearson = rowwise_pearson(predicted, truth)
    spearman = rowwise_pearson(rankdata(predicted, axis=1), truth_spearman_ranks)
    directional = np.mean(np.sign(effect_predicted) == np.sign(effect_truth), axis=1)
    effect_norm_ratio = np.linalg.norm(effect_predicted, axis=1) / np.maximum(
        np.linalg.norm(effect_truth, axis=1), 1e-12
    )
    return {
        "ntp_standardized_rmse": np.sqrt(mse).astype(np.float32),
        "skill_vs_ntp_null": (1.0 - mse / np.maximum(null_mse, 1e-12)).astype(np.float32),
        "pearson_r": pearson,
        "spearman_r": spearman,
        "directional_agreement": directional.astype(np.float32),
        "effect_norm_ratio": effect_norm_ratio.astype(np.float32),
    }


def append_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def save_fold_checkpoint_context(
    checkpoint_dir: Path,
    repeat: int,
    fold: int,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
    rna_genes: list[str],
    vt: torch.Tensor,
    mu: np.ndarray,
    tau: np.ndarray,
    args: argparse.Namespace,
) -> None:
    """Persist decoder metadata once, keeping each epoch model checkpoint compact."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "repeat": repeat,
            "fold": fold,
            "train_rows": train_rows.astype(np.int32),
            "test_rows": test_rows.astype(np.int32),
            "train_rnai_genes": np.asarray(rna_genes)[train_rows],
            "test_rnai_genes": np.asarray(rna_genes)[test_rows],
            "svd_vt": vt.detach().cpu(),
            "ntp_mu": mu.astype(np.float32),
            "ntp_tau": tau.astype(np.float32),
            "model_architecture": {
                "input_dim": None,  # supplied by the epoch checkpoint
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "output_dim": int(vt.shape[0]),
            },
        },
        checkpoint_dir / "fold_context.pt",
    )


def completed_folds(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["repeat", "fold", "model"])
    result: set[tuple[int, int]] = set()
    for (repeat, fold), subset in frame.groupby(["repeat", "fold"]):
        if set(subset["model"]) == set(METHODS):
            result.add((int(repeat), int(fold)))
    return result


def prepare_output(args: argparse.Namespace) -> set[tuple[int, int]]:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"{args.output_dir} is not empty. Use a new --output-dir or --resume; "
            "existing results are never overwritten."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    if not config_path.exists():
        payload = vars(args).copy()
        for key, value in payload.items():
            if isinstance(value, Path):
                payload[key] = str(value)
        payload["python"] = sys.version
        payload["torch"] = torch.__version__
        payload["cuda_available"] = bool(torch.cuda.is_available())
        payload["cuda_device"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
        config_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return completed_folds(args.output_dir / "fold_metrics.csv") if args.resume else set()


def summarise_results(output_dir: Path) -> None:
    """Summarise metrics with intervals that respect the repeated-fold design.

    Each RNAi gene is evaluated once per repeat (20 repeats x 10 folds). Treating the
    200 fold evaluations as independent samples understates the standard error by
    roughly sqrt(repeats).  We therefore collapse to one value per gene first and
    report a cluster bootstrap over genes; the repeat-level SEM is reported too.
    """
    per_rnai_path = output_dir / "per_rnai_metrics.csv"
    fold_path = output_dir / "fold_metrics.csv"
    if not fold_path.exists() or not per_rnai_path.exists():
        return
    fold = pd.read_csv(fold_path)
    per_rnai = pd.read_csv(per_rnai_path)
    metric_columns = [
        "ntp_standardized_rmse",
        "skill_vs_ntp_null",
        "pearson_r",
        "spearman_r",
        "directional_agreement",
        "effect_norm_ratio",
    ]
    rng = np.random.default_rng(20261129)
    n_boot = 2000
    rows: list[dict[str, Any]] = []
    for model, subset in per_rnai.groupby("model", sort=False):
        fold_subset = fold[fold["model"] == model]
        for metric in metric_columns:
            gene_values = (
                subset.groupby("rna_gene")[metric].mean().dropna().to_numpy(dtype=float)
            )
            n_gene = int(len(gene_values))
            if n_gene == 0:
                continue
            mean = float(gene_values.mean())
            draws = gene_values[rng.integers(0, n_gene, size=(n_boot, n_gene))].mean(axis=1)
            ci_low = float(np.quantile(draws, 0.025))
            ci_high = float(np.quantile(draws, 0.975))
            repeat_values = (
                subset.groupby("repeat")[metric].mean().dropna().to_numpy(dtype=float)
            )
            n_repeat = int(len(repeat_values))
            repeat_sem = (
                float(repeat_values.std(ddof=1) / math.sqrt(n_repeat))
                if n_repeat > 1 else np.nan
            )
            fold_values = fold_subset[metric].dropna().to_numpy(dtype=float)
            n_fold = int(len(fold_values))
            fold_sem = (
                float(fold_values.std(ddof=1) / math.sqrt(n_fold))
                if n_fold > 1 else np.nan
            )
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n_genes": n_gene,
                    "n_repeats": n_repeat,
                    "n_fold_evaluations": n_fold,
                    "mean": mean,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "ci95_width": ci_high - ci_low,
                    "median_gene": float(np.median(gene_values)),
                    "sem_repeat": repeat_sem,
                    "sem_fold_pseudo": fold_sem,
                    "note": "CI = cluster bootstrap over genes; sem_fold_pseudo is NOT valid",
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "summary_metrics.csv", index=False)
    per_rnai.groupby("model", sort=False)[metric_columns].mean().reset_index().to_csv(
        output_dir / "summary_metrics_micro.csv", index=False
    )
    trend_path = output_dir / "mlp_epoch_trends.csv"
    if trend_path.exists():
        trend = pd.read_csv(trend_path)
        trend_metrics = [
            name for name in ["training_huber", "validation_huber", *metric_columns]
            if name in trend.columns
        ]
        trend_rows: list[dict[str, Any]] = []
        for epoch, subset in trend.groupby("epoch", sort=True):
            for metric in trend_metrics:
                # Collapse to one value per repeat before any interval is computed.
                per_repeat = (
                    subset.groupby("repeat")[metric].mean().dropna().to_numpy(dtype=float)
                )
                n_repeat = int(len(per_repeat))
                if n_repeat == 0:
                    continue
                mean = float(per_repeat.mean())
                sem = (
                    float(per_repeat.std(ddof=1) / math.sqrt(n_repeat))
                    if n_repeat > 1 else np.nan
                )
                trend_rows.append(
                    {
                        "epoch": int(epoch),
                        "metric": metric,
                        "n_repeats": n_repeat,
                        "mean": mean,
                        "sem_repeat": sem,
                        "ci95_low": mean - 1.96 * sem if n_repeat > 1 else np.nan,
                        "ci95_high": mean + 1.96 * sem if n_repeat > 1 else np.nan,
                    }
                )
        pd.DataFrame(trend_rows).to_csv(output_dir / "summary_mlp_epoch_trends.csv", index=False)


def main() -> None:
    args = parse_args()
    ensure_inputs(args)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
    device = torch.device(args.device)
    set_global_seed(args.seed)
    done = prepare_output(args)

    rna_genes, readout_genes, wps, ntp = load_wps_and_ntp(args)
    if args.folds > len(rna_genes):
        raise ValueError(f"--folds={args.folds} exceeds number of RNAi genes={len(rna_genes)}")
    embedding, annotation_report = load_or_build_embedding(args, rna_genes)
    if embedding.shape[0] != len(rna_genes):
        raise RuntimeError("Embedding and WPS RNAi gene dimensions disagree.")
    mu, tau, noise_report = estimate_ntp_noise(ntp, args.noise_shrinkage)
    pd.DataFrame(
        {
            "readout_gene": readout_genes,
            "ntp_mu": mu,
            "ntp_tau": tau,
        }
    ).to_csv(args.output_dir / "ntp_noise_parameters.csv", index=False)
    (args.output_dir / "data_and_noise_report.json").write_text(
        json.dumps(
            {
                "n_rnai_genes": len(rna_genes),
                "n_readout_genes": len(readout_genes),
                "n_ntp_controls": int(ntp.shape[0]),
                "annotation_embedding_dimension": int(embedding.shape[1]),
                "annotation_report": annotation_report,
                "ntp_noise_report": noise_report,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        f"Data: {len(rna_genes)} RNAi x {len(readout_genes)} readouts; "
        f"NTP controls={ntp.shape[0]}; GO embedding dim={embedding.shape[1]}",
        flush=True,
    )

    # These tensors contain no fitted WPS preprocessing. WPS centering uses external
    # NTP controls only; fold-specific SVD below receives training rows exclusively.
    x_all = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    x_all_norm = F.normalize(x_all, p=2, dim=1, eps=1e-12)
    target_centered = torch.as_tensor(wps - mu[None, :], dtype=torch.float32, device=device)
    tau_t = torch.as_tensor(tau, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=device)
    splitter = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    total_folds = args.repeats * args.folds
    started = time.time()

    for split_number, (train_rows, test_rows) in enumerate(splitter.split(wps)):
        repeat = split_number // args.folds + 1
        fold = split_number % args.folds + 1
        if (repeat, fold) in done:
            print(f"Skipping completed repeat={repeat} fold={fold}", flush=True)
            continue
        fold_seed = args.seed + split_number * 1009
        set_global_seed(fold_seed)
        train_index = torch.as_tensor(train_rows, dtype=torch.long, device=device)
        test_index = torch.as_tensor(test_rows, dtype=torch.long, device=device)
        x_train_centered = target_centered[train_index]
        z_train, vt = fit_fold_svd(
            x_train_centered,
            args.wps_rank,
            args.svd_backend,
            args.pca_iterations,
            fold_seed,
            device,
        )

        # Baselines and MLP are all fit only with train_rows.  When epoch trends
        # are requested, held-out WPS values are read only by the reporting callback
        # below; the callback cannot affect gradients, checkpoints, or stopping.
        ridge = Ridge(alpha=args.ridge_alpha, fit_intercept=True)
        ridge.fit(embedding[train_rows], z_train.detach().cpu().numpy())
        train_similarity = x_all_norm[test_index] @ x_all_norm[train_index].T
        nearest_train_position = train_similarity.argmax(dim=1)
        # Test labels are only attached to the reporting snapshot when the caller
        # explicitly opts in with --unsafe-test-trends.  Default: losses only.
        truth = wps[test_rows] if (args.trend_every and args.unsafe_test_trends) else None
        truth_ranks = rankdata(truth, axis=1) if truth is not None else None
        trend_rows: list[dict[str, Any]] = []
        checkpoint_dir = (
            args.output_dir / "model_checkpoints" / f"repeat_{repeat:02d}" / f"fold_{fold:02d}"
        )
        if args.checkpoint_every:
            save_fold_checkpoint_context(
                checkpoint_dir,
                repeat,
                fold,
                train_rows,
                test_rows,
                rna_genes,
                vt,
                mu,
                tau,
                args,
            )

        def record_epoch_trend(
            epoch: int,
            checkpoint_model: GoMlp,
            training_huber: float,
            validation_huber: float,
        ) -> None:
            trend_row: dict[str, Any] = {
                "repeat": repeat,
                "fold": fold,
                "epoch": epoch,
                "n_test_rnai": len(test_rows),
                "svd_rank": int(vt.shape[0]),
                "training_huber": training_huber,
                "validation_huber": validation_huber,
            }
            if truth is not None and truth_ranks is not None:
                # Explicitly opt-in diagnostic; never used for model selection.
                with torch.no_grad():
                    prediction = (
                        mu_t[None, :] + checkpoint_model(x_all[test_index]) @ vt
                    ).detach().cpu().numpy()
                values = metric_arrays(prediction, truth, mu, tau, truth_ranks)
                trend_row.update(
                    {name: float(array.mean()) for name, array in values.items()}
                )
            trend_rows.append(trend_row)
            if args.live_trend_output:
                append_frame(pd.DataFrame([trend_row]), args.output_dir / "mlp_epoch_trends.csv")
                detail = ""
                if "ntp_standardized_rmse" in trend_row:
                    detail = (
                        f", RMSE={trend_row['ntp_standardized_rmse']:.4f}"
                        f", skill={trend_row['skill_vs_ntp_null']:.4f}"
                    )
                print(
                    f"Trend repeat={repeat}/{args.repeats}, fold={fold}/{args.folds}, "
                    f"epoch={epoch}; val_huber={validation_huber:.4f}{detail}",
                    flush=True,
                )

        def save_model_checkpoint(
            epoch: int,
            checkpoint_model: GoMlp,
            _training_huber: float,
            validation_huber: float,
        ) -> None:
            model_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in checkpoint_model.state_dict().items()
            }
            torch.save(
                {
                    "epoch": epoch,
                    "fold_context": "fold_context.pt",
                    "input_dim": int(x_all.shape[1]),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "output_dim": int(vt.shape[0]),
                    "validation_huber": validation_huber,
                    "model_state_dict": model_state,
                },
                checkpoint_dir / f"epoch_{epoch:04d}.pt",
            )

        model, train_report = train_mlp(
            x_all,
            target_centered,
            train_rows,
            vt,
            tau_t,
            args,
            fold_seed + 71,
            device,
            record_epoch_trend if args.trend_every else None,
            save_model_checkpoint if args.checkpoint_every else None,
        )
        with torch.no_grad():
            if truth is None:
                truth = wps[test_rows]
                truth_ranks = rankdata(truth, axis=1)
            truth_centered = target_centered[test_index]
            prediction_null = np.broadcast_to(mu, truth.shape).copy()
            prediction_knn = wps[train_rows][nearest_train_position.detach().cpu().numpy()]
            prediction_ridge = (
                mu[None, :]
                + ridge.predict(embedding[test_rows]).astype(np.float32) @ vt.detach().cpu().numpy()
            )
            prediction_mlp = (
                mu_t[None, :] + model(x_all[test_index]) @ vt
            ).detach().cpu().numpy()
            # This uses the test row only as an explicit oracle projection into the
            # train-fold SVD output space; it is a reconstruction upper bound, not a
            # deployable predictor.
            prediction_oracle = (
                mu_t[None, :] + (truth_centered @ vt.T) @ vt
            ).detach().cpu().numpy()
        predictions = {
            "ntp_null": prediction_null,
            "go_knn": prediction_knn,
            "go_ridge": prediction_ridge,
            "go_mlp": prediction_mlp,
            "wps_low_rank_oracle": prediction_oracle,
        }
        if truth_ranks is None:
            raise RuntimeError("Test ranks were not initialized.")
        per_rnai_frames: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        for method, prediction in predictions.items():
            values = metric_arrays(prediction, truth, mu, tau, truth_ranks)
            frame = pd.DataFrame(values)
            frame.insert(0, "rna_gene", np.asarray(rna_genes)[test_rows])
            frame.insert(0, "model", method)
            frame.insert(0, "fold", fold)
            frame.insert(0, "repeat", repeat)
            per_rnai_frames.append(frame)
            fold_row: dict[str, Any] = {
                "repeat": repeat,
                "fold": fold,
                "model": method,
                "n_test_rnai": len(test_rows),
                "svd_rank": int(vt.shape[0]),
                **{name: float(array.mean()) for name, array in values.items()},
            }
            if method == "go_mlp":
                fold_row.update(train_report)
            fold_rows.append(fold_row)
        append_frame(pd.concat(per_rnai_frames, ignore_index=True), args.output_dir / "per_rnai_metrics.csv")
        append_frame(pd.DataFrame(fold_rows), args.output_dir / "fold_metrics.csv")
        if trend_rows and not args.live_trend_output:
            append_frame(pd.DataFrame(trend_rows), args.output_dir / "mlp_epoch_trends.csv")
        elapsed_minutes = (time.time() - started) / 60.0
        print(
            f"Completed repeat={repeat}/{args.repeats}, fold={fold}/{args.folds} "
            f"({split_number + 1}/{total_folds}); "
            f"GO-MLP RMSE={fold_rows[3]['ntp_standardized_rmse']:.4f}, "
            f"skill={fold_rows[3]['skill_vs_ntp_null']:.4f}; elapsed={elapsed_minutes:.1f} min",
            flush=True,
        )
        summarise_results(args.output_dir)
        torch.cuda.empty_cache()

    summarise_results(args.output_dir)
    print(f"Finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
