#!/usr/bin/env python3
"""GO + WPS set-encoder model with RNAi-gene-grouped cross-validation.

For target/readout gene q, the model observes its column under training
perturbations, X[k, q], and uses a DeepSets-style encoder:
  h_q = mean_k phi([g_k, X[k,q]])
  z_q = psi([g_q, h_q])

The test target's perturbation response row is never used as an input. Raw
duplicate RNAi WBID columns are kept as separate experiments but always grouped
into the same outer CV fold; all same-WBID context rows are masked for a training
target to prevent direct self-information leakage. The low-rank training target
can be represented in raw or asinh-Wald space; predictions are always decoded
back to raw Wald space before benchmark evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold

import train_go_mlp_wald as base


METHODS = ("ntp_null", "go_knn", "go_ridge", "go_wps_set_encoder", "wps_low_rank_oracle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GO + WPS set encoder with grouped RNAi CV.")
    parser.add_argument("--wps", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"))
    parser.add_argument("--ntp", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz"))
    parser.add_argument(
        "--sparse-significance",
        type=Path,
        default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"),
        help="Sparse matrix whose nonzero positions define the significant WPS evaluation mask.",
    )
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument("--wormpath-level4", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/go_wps_set_encoder_asinh_dw128_epoch500"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--annotation-rank", type=int, default=64)
    parser.add_argument("--wps-rank", type=int, default=128)
    parser.add_argument(
        "--target-transform",
        choices=("raw", "asinh"),
        default="asinh",
        help="Space used for WPS SVD targets and the NTP-weighted training loss.",
    )
    parser.add_argument("--svd-backend", choices=("cuda", "sklearn"), default="cuda")
    parser.add_argument("--pca-iterations", type=int, default=3)
    parser.add_argument("--noise-shrinkage", type=float, default=0.10)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--phi-dim", type=int, default=128)
    parser.add_argument("--psi-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.10)
    parser.add_argument("--target-batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=2048)
    parser.add_argument("--max-splits", type=int, default=0, help="Testing only: stop after this many outer folds; 0 runs all folds.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-embedding", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def raw_wps_and_ntp(wps_path: Path, ntp_path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load dense WPS preserving duplicated raw perturbation WBIDs exactly."""
    with wps_path.open(newline="") as handle:
        raw_columns = next(csv.reader(handle))[1:]
    frame = pd.read_csv(wps_path, index_col=0)
    if frame.shape[1] != len(raw_columns):
        raise RuntimeError("Raw WPS header and numeric matrix have incompatible column counts.")
    frame.columns = raw_columns  # overwrite pandas' .1/.2 duplicate-name mangling
    if frame.index.has_duplicates:
        raise ValueError("Readout WBIDs must be unique.")
    ntp = pd.read_csv(ntp_path, index_col=0)
    if ntp.index.has_duplicates:
        raise ValueError("NTP readout WBIDs must be unique.")
    missing = frame.index.difference(ntp.index)
    if len(missing):
        raise ValueError(f"NTP lacks {len(missing)} WPS readouts; e.g. {missing[0]}")
    ntp = ntp.loc[frame.index]
    wps_values = frame.to_numpy(dtype=np.float32, copy=True).T
    ntp_values = ntp.to_numpy(dtype=np.float32, copy=True).T
    if not np.isfinite(wps_values).all() or not np.isfinite(ntp_values).all():
        raise ValueError("WPS/NTP contains non-finite values.")
    return raw_columns, frame.index.astype(str).tolist(), wps_values, ntp_values


def transform_targets(values: np.ndarray, transform: str) -> np.ndarray:
    """Map raw WPS/NTP scores to the SVD and MLP target space."""
    if transform == "raw":
        return values.copy()
    if transform == "asinh":
        return np.arcsinh(values).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported target transform: {transform}")


def inverse_target_transform(values: np.ndarray, transform: str) -> np.ndarray:
    """Decode SVD/MLP predictions to raw Wald-score space for all benchmarks."""
    if transform == "raw":
        return values
    if transform == "asinh":
        return np.sinh(values).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported target transform: {transform}")


def sparse_significance_mask(
    sparse_path: Path,
    raw_wps_genes: list[str],
    readout_genes: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align nonzero entries of the supplied sparse graph to raw WPS experiments.

    The sparse-file values are *not* used as prediction targets: only a nonzero
    marks a readout-gene/RNAi-experiment pair as significant.  Matching retains
    raw header duplicates by aligning the k-th occurrence of each WBID in the
    sparse file to the k-th WPS experiment with that WBID.
    """
    with sparse_path.open(newline="") as handle:
        sparse_raw_columns = next(csv.reader(handle))[1:]
    sparse = pd.read_csv(sparse_path, index_col=0)
    if sparse.shape[1] != len(sparse_raw_columns):
        raise RuntimeError("Raw sparse header and numeric sparse matrix have incompatible column counts.")
    sparse.columns = sparse_raw_columns
    if sparse.index.has_duplicates:
        raise ValueError("Sparse significance matrix readout WBIDs must be unique.")
    missing_readouts = pd.Index(readout_genes).difference(sparse.index)
    if len(missing_readouts):
        raise ValueError(f"Sparse significance matrix lacks {len(missing_readouts)} WPS readouts.")
    sparse_values = sparse.loc[readout_genes].to_numpy(dtype=np.float32, copy=False)
    sparse_positions: dict[str, list[int]] = {}
    for position, gene in enumerate(sparse_raw_columns):
        sparse_positions.setdefault(gene, []).append(position)
    used_per_gene: dict[str, int] = {}
    mask = np.zeros((len(raw_wps_genes), len(readout_genes)), dtype=bool)
    matched_columns = 0
    unmatched_wps_columns: list[str] = []
    for wps_position, gene in enumerate(raw_wps_genes):
        occurrence = used_per_gene.get(gene, 0)
        used_per_gene[gene] = occurrence + 1
        candidates = sparse_positions.get(gene, [])
        if occurrence >= len(candidates):
            unmatched_wps_columns.append(gene)
            continue
        mask[wps_position] = sparse_values[:, candidates[occurrence]] != 0
        matched_columns += 1
    report = {
        "path": str(sparse_path),
        "definition": "nonzero sparse entries are an evaluation mask; sparse numeric values are not targets",
        "sparse_shape_readouts_by_experiments": [int(sparse_values.shape[0]), int(sparse_values.shape[1])],
        "n_wps_experiment_rows": int(len(raw_wps_genes)),
        "n_wps_experiments_matched_to_sparse_columns": int(matched_columns),
        "n_wps_experiments_without_sparse_column": int(len(unmatched_wps_columns)),
        "wps_genes_without_sparse_column": sorted(set(unmatched_wps_columns)),
        "n_significant_pairs": int(mask.sum()),
        "significant_pair_fraction": float(mask.mean()),
    }
    return mask, report


class WpsSetEncoder(nn.Module):
    """phi([g_k, X_kq]) -> mean -> psi([g_q, h_q])."""

    def __init__(self, g_dim: int, phi_dim: int, psi_hidden_dim: int, z_dim: int, dropout: float) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(g_dim + 1, phi_dim),
            nn.LayerNorm(phi_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.psi = nn.Sequential(
            nn.Linear(g_dim + phi_dim, psi_hidden_dim),
            nn.LayerNorm(psi_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(psi_hidden_dim, z_dim),
        )

    def forward(
        self,
        target_g: torch.Tensor,
        target_readout_positions: torch.Tensor,
        target_gene_codes: torch.Tensor,
        context_g: torch.Tensor,
        context_wps: torch.Tensor,
        context_gene_codes: torch.Tensor,
    ) -> torch.Tensor:
        # values: target batch x context perturbation rows
        values = context_wps[:, target_readout_positions].T.contiguous()
        batch_size, n_context = values.shape
        pair_g = context_g.unsqueeze(0).expand(batch_size, -1, -1)
        pair = torch.cat((pair_g, values.unsqueeze(-1)), dim=-1)
        encoded = self.phi(pair)
        # Training targets mask every replicate of the same perturbation WBID.
        valid = context_gene_codes.unsqueeze(0).ne(target_gene_codes.unsqueeze(1))
        denominator = valid.sum(dim=1, keepdim=True).clamp_min(1).to(encoded.dtype)
        h = (encoded * valid.unsqueeze(-1)).sum(dim=1) / denominator
        return self.psi(torch.cat((target_g, h), dim=1))


def weighted_huber(
    predicted_z: torch.Tensor,
    target_centered: torch.Tensor,
    vt: torch.Tensor,
    tau: torch.Tensor,
    feature_indices: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    prediction = predicted_z @ vt[:, feature_indices]
    residual = (prediction - target_centered[:, feature_indices]) / tau[feature_indices]
    return F.huber_loss(residual, torch.zeros_like(residual), reduction="mean", delta=delta)


def predict_z(
    model: WpsSetEncoder,
    target_rows: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    code_by_row: torch.Tensor,
    context_g: torch.Tensor,
    context_wps: torch.Tensor,
    context_codes: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    output: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(target_rows), batch_size):
            rows = torch.as_tensor(target_rows[start : start + batch_size], device=device, dtype=torch.long)
            output.append(
                model(
                    g_by_row[rows],
                    readout_by_row[rows],
                    code_by_row[rows],
                    context_g,
                    context_wps,
                    context_codes,
                )
            )
    return torch.cat(output, dim=0)


def fit_set_encoder(
    args: argparse.Namespace,
    target_centered: torch.Tensor,
    raw_wps: torch.Tensor,
    tau: torch.Tensor,
    vt: torch.Tensor,
    outer_train_rows: np.ndarray,
    label_train_rows: np.ndarray,
    row_codes_np: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[WpsSetEncoder, dict[str, Any]]:
    """Train all 500 epochs; retain the inner-validation-best state for testing."""
    rng = np.random.default_rng(seed)
    label_codes = np.unique(row_codes_np[label_train_rows])
    shuffled_codes = rng.permutation(label_codes)
    n_validation = max(1, int(round(len(shuffled_codes) * args.inner_validation_fraction)))
    validation_codes = shuffled_codes[:n_validation]
    fit_codes = shuffled_codes[n_validation:]
    fit_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], fit_codes)]
    validation_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], validation_codes)]
    context_rows = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
    context_g = g_by_row[context_rows]
    context_wps = raw_wps[context_rows]
    context_codes = torch.as_tensor(row_codes_np[outer_train_rows], device=device, dtype=torch.long)
    fit_rows_t = torch.as_tensor(fit_rows, device=device, dtype=torch.long)
    val_rows_t = torch.as_tensor(validation_rows, device=device, dtype=torch.long)
    model = WpsSetEncoder(
        g_dim=g_by_row.shape[1],
        phi_dim=args.phi_dim,
        psi_hidden_dim=args.psi_hidden_dim,
        z_dim=vt.shape[0],
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    all_features = torch.arange(target_centered.shape[1], device=device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    n_features = target_centered.shape[1]
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        permutation = rng.permutation(len(fit_rows))
        for start in range(0, len(fit_rows), args.target_batch_size):
            batch_rows_np = fit_rows[permutation[start : start + args.target_batch_size]]
            rows = torch.as_tensor(batch_rows_np, device=device, dtype=torch.long)
            features = torch.as_tensor(
                rng.choice(n_features, size=min(args.feature_batch_size, n_features), replace=False),
                device=device,
                dtype=torch.long,
            )
            optimizer.zero_grad(set_to_none=True)
            z = model(
                g_by_row[rows],
                readout_by_row[rows],
                torch.as_tensor(row_codes_np[batch_rows_np], device=device, dtype=torch.long),
                context_g,
                context_wps,
                context_codes,
            )
            loss = weighted_huber(z, target_centered[rows], vt, tau, features, args.huber_delta)
            loss.backward()
            optimizer.step()
        if epoch % args.validation_every != 0 and epoch != args.max_epochs:
            continue
        validation_z = predict_z(
            model,
            validation_rows,
            g_by_row,
            readout_by_row,
            torch.as_tensor(row_codes_np, device=device, dtype=torch.long),
            context_g,
            context_wps,
            context_codes,
            device,
            args.target_batch_size,
        )
        with torch.no_grad():
            validation_loss = float(
                weighted_huber(validation_z, target_centered[val_rows_t], vt, tau, all_features, args.huber_delta).item()
            )
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("No inner-validation checkpoint was created.")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "fit_label_rows": int(len(fit_rows)),
        "validation_label_rows": int(len(validation_rows)),
        "set_encoder_epochs_completed": args.max_epochs,
        "set_encoder_best_epoch": int(best_epoch),
        "set_encoder_best_validation_huber": float(best_loss),
    }


def append_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def global_summary(per_rnai: pd.DataFrame) -> pd.DataFrame:
    null_columns = ["repeat", "fold", "rna_experiment", "ntp_standardized_rmse"]
    if "significant_ntp_standardized_mse" in per_rnai.columns:
        null_columns.append("significant_ntp_standardized_mse")
    null = per_rnai[per_rnai.model == "ntp_null"][null_columns].rename(
        columns={
            "ntp_standardized_rmse": "null_rmse",
            "significant_ntp_standardized_mse": "null_significant_ntp_standardized_mse",
        }
    )
    rows: list[dict[str, Any]] = []
    for model, sub in per_rnai.groupby("model", sort=False):
        merged = sub.merge(null, on=["repeat", "fold", "rna_experiment"], validate="one_to_one")
        mse = float(np.mean(merged.ntp_standardized_rmse**2))
        null_mse = float(np.mean(merged.null_rmse**2))
        row = {
            "model": model,
            "global_ntp_standardized_rmse": math.sqrt(mse),
            "skill_vs_ntp_null": 1.0 - mse / null_mse,
            "pearson_r_mean": float(merged.pearson_r.mean()),
            "spearman_r_mean": float(merged.spearman_r.mean()),
            "directional_agreement_mean": float(merged.directional_agreement.mean()),
            "effect_norm_ratio_mean": float(merged.effect_norm_ratio.mean()),
        }
        if {
            "significant_pair_count",
            "significant_wald_mse",
            "significant_ntp_standardized_mse",
            "null_significant_ntp_standardized_mse",
        }.issubset(merged.columns):
            valid = merged.significant_pair_count > 0
            significant_count = int(merged.loc[valid, "significant_pair_count"].sum())
            if significant_count:
                weights = merged.loc[valid, "significant_pair_count"].to_numpy(dtype=np.float64)
                significant_wald_mse = float(
                    np.average(merged.loc[valid, "significant_wald_mse"], weights=weights)
                )
                significant_mse = float(
                    np.average(merged.loc[valid, "significant_ntp_standardized_mse"], weights=weights)
                )
                null_significant_mse = float(
                    np.average(merged.loc[valid, "null_significant_ntp_standardized_mse"], weights=weights)
                )
                row.update({
                    "significant_mask_n_pairs": significant_count,
                    "significant_mask_wald_mse": significant_wald_mse,
                    "significant_mask_ntp_standardized_rmse": math.sqrt(significant_mse),
                    "significant_mask_skill_vs_ntp_null": 1.0 - significant_mse / null_significant_mse,
                })
        rows.append(row)
    return pd.DataFrame(rows)


def significant_mask_metric_arrays(
    predicted: np.ndarray,
    truth: np.ndarray,
    mu: np.ndarray,
    tau: np.ndarray,
    significant_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-RNAi MSE metrics restricted to sparse-graph nonzero positions."""
    if significant_mask.shape != truth.shape:
        raise ValueError("Significance mask must have the same shape as truth/prediction.")
    counts = significant_mask.sum(axis=1).astype(np.int64)
    valid = counts > 0
    wald_mse = np.full(len(counts), np.nan, dtype=np.float32)
    standardized_mse = np.full(len(counts), np.nan, dtype=np.float32)
    null_standardized_mse = np.full(len(counts), np.nan, dtype=np.float32)
    squared_error = (predicted - truth) ** 2
    standardized_squared_error = ((predicted - truth) / tau[None, :]) ** 2
    null_standardized_squared_error = ((mu[None, :] - truth) / tau[None, :]) ** 2
    denominator = counts[valid].astype(np.float64)
    wald_mse[valid] = (squared_error[valid] * significant_mask[valid]).sum(axis=1) / denominator
    standardized_mse[valid] = (
        (standardized_squared_error[valid] * significant_mask[valid]).sum(axis=1) / denominator
    )
    null_standardized_mse[valid] = (
        (null_standardized_squared_error[valid] * significant_mask[valid]).sum(axis=1) / denominator
    )
    return {
        "significant_pair_count": counts,
        "significant_wald_mse": wald_mse,
        "significant_ntp_standardized_mse": standardized_mse,
        "significant_skill_vs_ntp_null": (
            1.0 - standardized_mse / np.maximum(null_standardized_mse, 1e-12)
        ).astype(np.float32),
    }


def completed_folds(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["repeat", "fold", "model"])
    return {
        (int(rep), int(fold))
        for (rep, fold), sub in frame.groupby(["repeat", "fold"])
        if set(sub.model) == set(METHODS)
    }


def main() -> None:
    args = parse_args()
    required = (
        args.wps,
        args.ntp,
        args.sparse_significance,
        args.wormcat_dir,
        args.gaf,
        args.wormpath_level4,
    )
    absent = [str(x) for x in required if not x.exists()]
    if absent:
        raise FileNotFoundError(", ".join(absent))
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"{args.output_dir} is not empty; use --resume or a new path.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    config = vars(args).copy()
    config.update({"python": sys.version, "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    (args.output_dir / "run_config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in config.items()}, indent=2) + "\n")

    raw_genes, readout_genes, wps, ntp = raw_wps_and_ntp(args.wps, args.ntp)
    significant_mask, significant_mask_report = sparse_significance_mask(
        args.sparse_significance, raw_genes, readout_genes
    )
    readout_index = {gene: pos for pos, gene in enumerate(readout_genes)}
    unique_groups = np.asarray(sorted(set(raw_genes)))
    group_to_code = {gene: code for code, gene in enumerate(unique_groups)}
    row_codes_np = np.asarray([group_to_code[gene] for gene in raw_genes], dtype=np.int64)
    readout_by_row_np = np.asarray([readout_index.get(gene, -1) for gene in raw_genes], dtype=np.int64)
    supervised_rows = np.flatnonzero(readout_by_row_np >= 0)
    if len(supervised_rows) == 0:
        raise RuntimeError("No perturbation gene is present as a WPS readout.")
    all_genes = sorted(set(raw_genes).union(readout_genes))
    embedding, annotation_report = base.load_or_build_embedding(args, all_genes)
    gene_to_embedding = {gene: embedding[pos] for pos, gene in enumerate(all_genes)}
    g_by_row_np = np.vstack([gene_to_embedding[gene] for gene in raw_genes]).astype(np.float32)
    # Keep all reported benchmarks in raw Wald space, but estimate the SVD/loss
    # center and noise in the requested transformed target space.
    evaluation_mu, evaluation_tau, evaluation_ntp_report = base.estimate_ntp_noise(
        ntp, args.noise_shrinkage
    )
    target_wps = transform_targets(wps, args.target_transform)
    target_ntp = transform_targets(ntp, args.target_transform)
    target_mu, target_tau, target_ntp_report = base.estimate_ntp_noise(
        target_ntp, args.noise_shrinkage
    )
    (args.output_dir / "data_report.json").write_text(json.dumps({
        "n_wps_experiment_rows": int(len(raw_genes)),
        "n_unique_rnai_genes": int(len(unique_groups)),
        "n_readout_genes": int(len(readout_genes)),
        "n_supervised_experiment_rows": int(len(supervised_rows)),
        "n_supervised_unique_genes": int(len(set(np.asarray(raw_genes)[supervised_rows]))),
        "n_rnai_genes_without_readout": int(len(unique_groups) - len(set(np.asarray(raw_genes)[supervised_rows]))),
        "sparse_significance_mask": significant_mask_report,
        "annotation_report": annotation_report,
        "target_space": {
            "transform": args.target_transform,
            "wps_svd_and_mlp_loss": args.target_transform,
            "set_encoder_context_input": "raw_wald",
            "benchmark_prediction_space": "raw_wald_after_inverse_transform",
        },
        "ntp_report": {
            "raw_wald_evaluation": evaluation_ntp_report,
            "training_target_space": target_ntp_report,
        },
        "masking": "All context experiments with the target's raw perturbation WBID are masked.",
    }, indent=2) + "\n")
    pd.DataFrame({
        "readout_gene": readout_genes,
        "ntp_mu_raw_wald": evaluation_mu,
        "ntp_tau_raw_wald": evaluation_tau,
        f"ntp_mu_{args.target_transform}": target_mu,
        f"ntp_tau_{args.target_transform}": target_tau,
    }).to_csv(args.output_dir / "ntp_noise_parameters.csv", index=False)
    print(f"Raw WPS: {len(raw_genes)} experiments / {len(unique_groups)} RNAi genes; supervised: {len(supervised_rows)} experiments / {len(set(np.asarray(raw_genes)[supervised_rows]))} genes", flush=True)

    target_centered = torch.as_tensor(
        target_wps - target_mu[None, :], dtype=torch.float32, device=device
    )
    raw_wps = torch.as_tensor(wps, dtype=torch.float32, device=device)
    tau_t = torch.as_tensor(target_tau, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(target_mu, dtype=torch.float32, device=device)
    g_by_row = torch.as_tensor(g_by_row_np, dtype=torch.float32, device=device)
    readout_by_row = torch.as_tensor(readout_by_row_np, dtype=torch.long, device=device)
    code_by_row = torch.as_tensor(row_codes_np, dtype=torch.long, device=device)
    splitter = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    done = completed_folds(args.output_dir / "fold_metrics.csv") if args.resume else set()
    started = time.time()

    for split_number, (train_group_idx, test_group_idx) in enumerate(splitter.split(unique_groups)):
        if args.max_splits and split_number >= args.max_splits:
            break
        repeat = split_number // args.folds + 1
        fold = split_number % args.folds + 1
        if (repeat, fold) in done:
            continue
        fold_seed = args.seed + split_number * 1009
        set_seed(fold_seed)
        train_codes = set(train_group_idx.tolist())
        test_codes = set(test_group_idx.tolist())
        outer_train_rows = np.flatnonzero(np.isin(row_codes_np, list(train_codes)))
        outer_test_rows = np.flatnonzero(np.isin(row_codes_np, list(test_codes)))
        label_train_rows = outer_train_rows[readout_by_row_np[outer_train_rows] >= 0]
        label_test_rows = outer_test_rows[readout_by_row_np[outer_test_rows] >= 0]
        if len(label_train_rows) < 2 or len(label_test_rows) < 1:
            raise RuntimeError("Fold has too few supervised perturbation rows.")
        outer_train_t = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
        z_train, vt = base.fit_fold_svd(target_centered[outer_train_t], args.wps_rank, args.svd_backend, args.pca_iterations, fold_seed, device)
        pos_in_outer_train = {int(row): pos for pos, row in enumerate(outer_train_rows)}
        z_label_train = z_train[torch.as_tensor([pos_in_outer_train[int(row)] for row in label_train_rows], device=device)]
        ridge = Ridge(alpha=args.ridge_alpha, fit_intercept=True).fit(g_by_row_np[label_train_rows], z_label_train.detach().cpu().numpy())
        context_norm = F.normalize(g_by_row[outer_train_t], p=2, dim=1, eps=1e-12)
        test_norm = F.normalize(g_by_row[torch.as_tensor(label_test_rows, device=device)], p=2, dim=1, eps=1e-12)
        nearest = (test_norm @ context_norm.T).argmax(dim=1).detach().cpu().numpy()
        model, train_report = fit_set_encoder(args, target_centered, raw_wps, tau_t, vt, outer_train_rows, label_train_rows, row_codes_np, g_by_row, readout_by_row, device, fold_seed + 71)
        context_g = g_by_row[outer_train_t]
        context_wps = raw_wps[outer_train_t]
        context_codes = code_by_row[outer_train_t]
        prediction_z = predict_z(model, label_test_rows, g_by_row, readout_by_row, code_by_row, context_g, context_wps, context_codes, device, args.target_batch_size)
        with torch.no_grad():
            truth = wps[label_test_rows]
            truth_centered = target_centered[torch.as_tensor(label_test_rows, device=device)]
            ridge_target_prediction = (
                target_mu[None, :]
                + ridge.predict(g_by_row_np[label_test_rows]).astype(np.float32) @ vt.detach().cpu().numpy()
            )
            set_encoder_target_prediction = (
                mu_t[None, :] + prediction_z @ vt
            ).detach().cpu().numpy()
            oracle_target_prediction = (
                mu_t[None, :] + (truth_centered @ vt.T) @ vt
            ).detach().cpu().numpy()
            predictions = {
                "ntp_null": np.broadcast_to(evaluation_mu, truth.shape).copy(),
                "go_knn": wps[outer_train_rows][nearest],
                "go_ridge": inverse_target_transform(ridge_target_prediction, args.target_transform),
                "go_wps_set_encoder": inverse_target_transform(set_encoder_target_prediction, args.target_transform),
                "wps_low_rank_oracle": inverse_target_transform(oracle_target_prediction, args.target_transform),
            }
        truth_ranks = rankdata(truth, axis=1)
        test_significant_mask = significant_mask[label_test_rows]
        null_values = base.metric_arrays(
            predictions["ntp_null"], truth, evaluation_mu, evaluation_tau, truth_ranks
        )
        null_significant_values = significant_mask_metric_arrays(
            predictions["ntp_null"], truth, evaluation_mu, evaluation_tau, test_significant_mask
        )
        per_frames: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        for method, prediction in predictions.items():
            values = base.metric_arrays(
                prediction, truth, evaluation_mu, evaluation_tau, truth_ranks
            )
            values.update(
                significant_mask_metric_arrays(
                    prediction, truth, evaluation_mu, evaluation_tau, test_significant_mask
                )
            )
            per_frame = pd.DataFrame(values)
            per_frame.insert(0, "rna_gene", np.asarray(raw_genes)[label_test_rows])
            per_frame.insert(0, "rna_experiment", label_test_rows)
            per_frame.insert(0, "model", method)
            per_frame.insert(0, "fold", fold)
            per_frame.insert(0, "repeat", repeat)
            per_frames.append(per_frame)
            model_mse = float(np.mean(values["ntp_standardized_rmse"] ** 2))
            null_mse = float(np.mean(null_values["ntp_standardized_rmse"] ** 2))
            row = {
                "repeat": repeat,
                "fold": fold,
                "model": method,
                "n_outer_train_experiments": len(outer_train_rows),
                "n_test_experiments": len(label_test_rows),
                "svd_rank": int(vt.shape[0]),
                "ntp_standardized_rmse": math.sqrt(model_mse),
                "skill_vs_ntp_null": 1.0 - model_mse / null_mse,
                "pearson_r": float(values["pearson_r"].mean()),
                "spearman_r": float(values["spearman_r"].mean()),
                "directional_agreement": float(values["directional_agreement"].mean()),
                "effect_norm_ratio": float(values["effect_norm_ratio"].mean()),
            }
            significant_count = int(values["significant_pair_count"].sum())
            if significant_count:
                valid = values["significant_pair_count"] > 0
                weights = values["significant_pair_count"][valid].astype(np.float64)
                significant_wald_mse = float(np.average(values["significant_wald_mse"][valid], weights=weights))
                significant_mse = float(
                    np.average(values["significant_ntp_standardized_mse"][valid], weights=weights)
                )
                # The NTP-null masked denominator uses exactly the same sparse positions.
                null_significant_mse = float(
                    np.average(
                        null_significant_values["significant_ntp_standardized_mse"][valid], weights=weights
                    )
                )
                row.update({
                    "significant_mask_n_pairs": significant_count,
                    "significant_mask_wald_mse": significant_wald_mse,
                    "significant_mask_ntp_standardized_rmse": math.sqrt(significant_mse),
                    "significant_mask_skill_vs_ntp_null": 1.0 - significant_mse / null_significant_mse,
                })
            if method == "go_wps_set_encoder":
                row.update(train_report)
            fold_rows.append(row)
        append_frame(pd.concat(per_frames, ignore_index=True), args.output_dir / "per_rnai_metrics.csv")
        append_frame(pd.DataFrame(fold_rows), args.output_dir / "fold_metrics.csv")
        per_all = pd.read_csv(args.output_dir / "per_rnai_metrics.csv")
        global_summary(per_all).to_csv(args.output_dir / "summary_global_metrics.csv", index=False)
        set_encoder_row = fold_rows[3]
        print(
            f"Completed repeat={repeat}/{args.repeats}, fold={fold}/{args.folds} "
            f"({split_number+1}/{args.repeats*args.folds}); "
            f"set-encoder RMSE={set_encoder_row['ntp_standardized_rmse']:.4f}, "
            f"skill={set_encoder_row['skill_vs_ntp_null']:.4f}, "
            f"significant-mask skill={set_encoder_row.get('significant_mask_skill_vs_ntp_null', float('nan')):.4f}; "
            f"elapsed={(time.time()-started)/60:.1f} min",
            flush=True,
        )
        torch.cuda.empty_cache()

    print(f"Finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
