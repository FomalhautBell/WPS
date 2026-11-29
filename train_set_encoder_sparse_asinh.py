#!/usr/bin/env python3
"""Sparse-Wald-trained, strict-asinh Worm Perturb-Seq Set Encoder.

This isolated implementation leaves ``train_set_encoder_wps.py`` unchanged.
The numerical WPS matrix is the aligned sparse table
``data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz`` after ``asinh``
transformation. Every entry of every available sparse-Wald perturbation column,
including numerical zeros, is supervised and evaluated.
The dense WPS file is used solely for its canonical raw perturbation-column and
readout-row alignment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold

import train_go_mlp_wald as annotation_base
import train_set_encoder_wps as set_base


METHODS = ("ntp_null", "go_knn", "go_ridge", "go_wps_set_encoder", "wps_low_rank_oracle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wps", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"))
    parser.add_argument("--ntp", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz"))
    parser.add_argument("--sparse-significance", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument("--wormpath-level4", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/go_wps_set_encoder_sparse_wald_asinh_allvalues_zero_masked_eval_dw256_epoch500"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--annotation-rank", type=int, default=64)
    parser.add_argument("--wps-rank", type=int, default=256)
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
    parser.add_argument("--max-splits", type=int, default=0, help="Smoke-test limit; 0 completes all folds.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-embedding", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(target_transform="asinh")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    required = (args.wps, args.ntp, args.sparse_significance, args.wormcat_dir, args.gaf, args.wormpath_level4)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))
    if args.repeats < 1 or args.folds < 2 or args.max_epochs < 1:
        raise ValueError("--repeats, --folds, and --max-epochs must be positive (folds >= 2).")
    if args.wps_rank != 256:
        raise ValueError("This fixed experiment requires --wps-rank 256.")
    if args.target_transform != "asinh":
        raise ValueError("This script is intentionally strict-asinh only.")


def completed_folds(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["repeat", "fold", "model"])
    return {
        (int(repeat), int(fold))
        for (repeat, fold), sub in frame.groupby(["repeat", "fold"])
        if set(sub.model) == set(METHODS)
    }


def load_aligned_sparse_wald(
    sparse_path: Path, raw_wps_genes: list[str], readout_genes: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Align sparse numerical Wald values to all dense-WPS experiment columns.

    Duplicated WBIDs are matched by occurrence order. Two WPS experiment columns
    have no sparse counterpart; they remain unavailable and contribute no target
    pair, never an invented numeric zero.
    """
    import csv

    with sparse_path.open(newline="") as handle:
        sparse_raw_columns = next(csv.reader(handle))[1:]
    sparse = pd.read_csv(sparse_path, index_col=0)
    if sparse.shape[1] != len(sparse_raw_columns):
        raise RuntimeError("Raw sparse header and numeric sparse matrix have incompatible column counts.")
    sparse.columns = sparse_raw_columns
    if sparse.index.has_duplicates:
        raise ValueError("Sparse Wald readout WBIDs must be unique.")
    missing_readouts = pd.Index(readout_genes).difference(sparse.index)
    if len(missing_readouts):
        raise ValueError(f"Sparse Wald matrix lacks {len(missing_readouts)} WPS readouts.")
    source = sparse.loc[readout_genes].to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(source).all():
        raise ValueError("Sparse Wald matrix contains non-finite values.")
    positions: dict[str, list[int]] = {}
    for position, gene in enumerate(sparse_raw_columns):
        positions.setdefault(gene, []).append(position)
    values = np.zeros((len(raw_wps_genes), len(readout_genes)), dtype=np.float32)
    available = np.zeros(len(raw_wps_genes), dtype=bool)
    seen: dict[str, int] = {}
    absent: list[str] = []
    for wps_position, gene in enumerate(raw_wps_genes):
        occurrence = seen.get(gene, 0)
        seen[gene] = occurrence + 1
        candidates = positions.get(gene, [])
        if occurrence >= len(candidates):
            absent.append(gene)
            continue
        values[wps_position] = source[:, candidates[occurrence]]
        available[wps_position] = True
    # Zeros are valid sparse-Wald targets in this experiment.  The only mask is
    # whether the sparse table contains this perturbation column at all.
    observed = np.broadcast_to(available[:, None], values.shape).copy()
    nonzero = (values != 0) & observed
    report = {
        "definition": "aligned sparse Wald values are the WPS numerical source; every value, including zero, is supervised/evaluated",
        "sparse_shape_readouts_by_experiments": [int(source.shape[0]), int(source.shape[1])],
        "n_wps_experiments": int(len(raw_wps_genes)),
        "n_wps_experiments_matched_to_sparse_columns": int(available.sum()),
        "n_wps_experiments_without_sparse_column": int((~available).sum()),
        "wps_genes_without_sparse_column": sorted(set(absent)),
        "n_observed_sparse_wald_pairs_including_zeros": int(observed.sum()),
        "observed_pair_fraction_over_full_wps": float(observed.mean()),
        "n_nonzero_sparse_wald_pairs": int(nonzero.sum()),
    }
    return values, observed, nonzero, available, report


def masked_weighted_huber(
    predicted_z: torch.Tensor,
    target_centered: torch.Tensor,
    vt: torch.Tensor,
    tau: torch.Tensor,
    target_mask: torch.Tensor,
    feature_indices: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """NTP-weighted Huber loss over every observed sparse-Wald target pair."""
    prediction = predicted_z @ vt[:, feature_indices]
    residual = (prediction - target_centered[:, feature_indices]) / tau[feature_indices]
    point_loss = F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=delta)
    selected = target_mask[:, feature_indices]
    selected_count = selected.sum()
    if not bool(selected_count):
        # The feature pool below prevents this in normal training. Returning a
        # graph-connected zero keeps smoke tests robust if a pathological batch
        # occurs with an unusually sparse target subset.
        return prediction.sum() * 0.0
    return (point_loss * selected.to(point_loss.dtype)).sum() / selected_count.to(point_loss.dtype)


def predict_z(
    model: set_base.WpsSetEncoder,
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
            output.append(model(g_by_row[rows], readout_by_row[rows], code_by_row[rows], context_g, context_wps, context_codes))
    return torch.cat(output, dim=0)


def fit_sparse_mask_set_encoder(
    args: argparse.Namespace,
    target_centered: torch.Tensor,
    asinh_wps: torch.Tensor,
    tau: torch.Tensor,
    sparse_mask: torch.Tensor,
    vt: torch.Tensor,
    outer_train_rows: np.ndarray,
    label_train_rows: np.ndarray,
    row_codes_np: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[set_base.WpsSetEncoder, dict[str, Any]]:
    """Fit 500 epochs using all observed sparse-Wald target entries."""
    rng = np.random.default_rng(seed)
    label_codes = np.unique(row_codes_np[label_train_rows])
    shuffled_codes = rng.permutation(label_codes)
    n_validation = max(1, int(round(len(shuffled_codes) * args.inner_validation_fraction)))
    validation_codes = shuffled_codes[:n_validation]
    fit_codes = shuffled_codes[n_validation:]
    fit_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], fit_codes)]
    validation_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], validation_codes)]
    if not len(fit_rows) or not len(validation_rows):
        raise RuntimeError("Inner split produced no fit or validation RNAi rows.")
    context_rows = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
    context_g = g_by_row[context_rows]
    context_wps = asinh_wps[context_rows]
    context_codes = torch.as_tensor(row_codes_np[outer_train_rows], device=device, dtype=torch.long)
    fit_mask = sparse_mask[torch.as_tensor(fit_rows, device=device, dtype=torch.long)]
    selected_features_np = torch.nonzero(fit_mask.any(dim=0), as_tuple=False).squeeze(1).detach().cpu().numpy()
    if not len(selected_features_np):
        raise RuntimeError("No observed sparse-Wald pairs in inner-training targets.")
    model = set_base.WpsSetEncoder(
        g_dim=g_by_row.shape[1], phi_dim=args.phi_dim, psi_hidden_dim=args.psi_hidden_dim,
        z_dim=vt.shape[0], dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    fit_rows_t = torch.as_tensor(fit_rows, device=device, dtype=torch.long)
    validation_rows_t = torch.as_tensor(validation_rows, device=device, dtype=torch.long)
    validation_mask = sparse_mask[validation_rows_t]
    validation_features = torch.nonzero(validation_mask.any(dim=0), as_tuple=False).squeeze(1)
    if not len(validation_features):
        raise RuntimeError("No observed sparse-Wald pairs in inner-validation targets.")
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        permutation = rng.permutation(len(fit_rows))
        for start in range(0, len(fit_rows), args.target_batch_size):
            batch_rows_np = fit_rows[permutation[start : start + args.target_batch_size]]
            rows = torch.as_tensor(batch_rows_np, device=device, dtype=torch.long)
            feature_count = min(args.feature_batch_size, len(selected_features_np))
            features = torch.as_tensor(
                rng.choice(selected_features_np, size=feature_count, replace=False), device=device, dtype=torch.long
            )
            optimizer.zero_grad(set_to_none=True)
            z = model(
                g_by_row[rows], readout_by_row[rows],
                torch.as_tensor(row_codes_np[batch_rows_np], device=device, dtype=torch.long),
                context_g, context_wps, context_codes,
            )
            loss = masked_weighted_huber(z, target_centered[rows], vt, tau, sparse_mask[rows], features, args.huber_delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if epoch % args.validation_every != 0 and epoch != args.max_epochs:
            continue
        validation_z = predict_z(
            model, validation_rows, g_by_row, readout_by_row,
            torch.as_tensor(row_codes_np, device=device, dtype=torch.long),
            context_g, context_wps, context_codes, device, args.target_batch_size,
        )
        with torch.no_grad():
            validation_loss = float(masked_weighted_huber(
                validation_z, target_centered[validation_rows_t], vt, tau,
                validation_mask, validation_features, args.huber_delta,
            ).item())
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("No inner-validation checkpoint was produced.")
    model.load_state_dict(best_state)
    return model.eval(), {
        "set_encoder_epochs_completed": int(args.max_epochs),
        "set_encoder_best_epoch": int(best_epoch),
        "set_encoder_best_sparse_validation_huber": float(best_loss),
        "fit_label_rows": int(len(fit_rows)),
        "validation_label_rows": int(len(validation_rows)),
        "inner_training_observed_sparse_wald_pairs": int(fit_mask.sum().item()),
    }


def _masked_sse(prediction: np.ndarray, truth: np.ndarray, mu: np.ndarray, tau: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = mask.sum(axis=1).astype(np.int64)
    standardized_sse = ((((prediction - truth) / tau[None, :]) ** 2) * mask).sum(axis=1, dtype=np.float64)
    null_sse = ((((mu[None, :] - truth) / tau[None, :]) ** 2) * mask).sum(axis=1, dtype=np.float64)
    return count, standardized_sse, null_sse


def sparse_accumulator(
    prediction: np.ndarray, truth: np.ndarray, mu: np.ndarray, tau: np.ndarray,
    observed_mask: np.ndarray, nonzero_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Sufficient statistics for all values and the post-hoc zero-masked view."""
    observed_count, observed_sse, observed_null_sse = _masked_sse(prediction, truth, mu, tau, observed_mask)
    nonzero_count, nonzero_sse, nonzero_null_sse = _masked_sse(prediction, truth, mu, tau, nonzero_mask)
    return {
        "observed_sparse_wald_pair_count": observed_count,
        "observed_sparse_wald_standardized_sse": observed_sse,
        "observed_sparse_wald_null_standardized_sse": observed_null_sse,
        "nonzero_sparse_wald_pair_count": nonzero_count,
        "nonzero_sparse_wald_standardized_sse": nonzero_sse,
        "nonzero_sparse_wald_null_standardized_sse": nonzero_null_sse,
    }


def summarise_sparse_skill(output_dir: Path) -> None:
    path = output_dir / "per_rnai_sparse_accumulators.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    rows: list[dict[str, Any]] = []
    for model, subset in data.groupby("model", sort=False):
        all_sse = float(subset.observed_sparse_wald_standardized_sse.sum())
        all_null_sse = float(subset.observed_sparse_wald_null_standardized_sse.sum())
        nonzero_sse = float(subset.nonzero_sparse_wald_standardized_sse.sum())
        nonzero_null_sse = float(subset.nonzero_sparse_wald_null_standardized_sse.sum())
        rows.append({
            "model": model,
            "observed_sparse_wald_n_pairs_including_zeros": int(subset.observed_sparse_wald_pair_count.sum()),
            "sparse_wald_skill_vs_ntp_null_all_values": float(1.0 - all_sse / max(all_null_sse, 1e-12)),
            "nonzero_sparse_wald_n_pairs": int(subset.nonzero_sparse_wald_pair_count.sum()),
            "sparse_wald_skill_vs_ntp_null_zero_masked": float(1.0 - nonzero_sse / max(nonzero_null_sse, 1e-12)),
        })
    pd.DataFrame(rows).to_csv(output_dir / "summary_sparse_skill.csv", index=False)


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"{args.output_dir} is nonempty; use --resume or a new path.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_base.set_seed(args.seed)
    device = torch.device(args.device)
    configuration = vars(args).copy()
    configuration.update({"python": sys.version, "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    (args.output_dir / "run_config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in configuration.items()}, indent=2) + "\n")
    done = completed_folds(args.output_dir / "fold_metrics.csv") if args.resume else set()

    raw_genes, readout_genes, _dense_wps_unused, raw_ntp = set_base.raw_wps_and_ntp(args.wps, args.ntp)
    sparse_wald, sparse_mask_np, nonzero_sparse_mask_np, sparse_available_np, sparse_report = load_aligned_sparse_wald(
        args.sparse_significance, raw_genes, readout_genes
    )
    wps = set_base.transform_targets(sparse_wald, "asinh")
    ntp = set_base.transform_targets(raw_ntp, "asinh")
    readout_index = {gene: pos for pos, gene in enumerate(readout_genes)}
    unique_groups = np.asarray(sorted(set(raw_genes)))
    group_to_code = {gene: code for code, gene in enumerate(unique_groups)}
    row_codes_np = np.asarray([group_to_code[gene] for gene in raw_genes], dtype=np.int64)
    readout_by_row_np = np.asarray([readout_index.get(gene, -1) for gene in raw_genes], dtype=np.int64)
    supervised_rows = np.flatnonzero(readout_by_row_np >= 0)
    all_genes = sorted(set(raw_genes).union(readout_genes))
    annotation_embedding, annotation_report = annotation_base.load_or_build_embedding(args, all_genes)
    by_gene = {gene: annotation_embedding[pos] for pos, gene in enumerate(all_genes)}
    g_by_row_np = np.vstack([by_gene[gene] for gene in raw_genes]).astype(np.float32)
    mu, tau, noise_report = annotation_base.estimate_ntp_noise(ntp, args.noise_shrinkage)
    (args.output_dir / "data_and_noise_report.json").write_text(json.dumps({
        "target_and_evaluation_space": "asinh(aligned sparse Wald score)",
        "ntp_noise_space": "asinh(NTP controls), then shrinkage and SD floor",
        "sparse_wald_source_and_observation_mask": sparse_report,
        "reported_metrics": [
            "sparse_wald_skill_vs_ntp_null_all_values",
            "sparse_wald_skill_vs_ntp_null_zero_masked",
        ],
        "outer_cv": "20x10 RepeatedKFold over unique RNAi WBIDs; duplicate experiment columns are grouped",
        "annotation_embedding_dimension": int(g_by_row_np.shape[1]),
        "annotation_report": annotation_report,
        "ntp_noise_report": noise_report,
        "set_encoder_context_input": "asinh(aligned sparse Wald training rows)",
    }, indent=2, sort_keys=True) + "\n")
    print(
        f"Strict-asinh sparse-Wald training: {len(raw_genes)} experiments / {len(unique_groups)} RNAi genes; "
        f"{int(sparse_mask_np.sum()):,} observed targets including zeros; dW={args.wps_rank}; features={g_by_row_np.shape[1]}.", flush=True
    )

    target_centered = torch.as_tensor(wps - mu[None, :], dtype=torch.float32, device=device)
    asinh_wps_t = torch.as_tensor(wps, dtype=torch.float32, device=device)
    tau_t = torch.as_tensor(tau, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=device)
    sparse_mask_t = torch.as_tensor(sparse_mask_np, dtype=torch.bool, device=device)
    g_by_row = torch.as_tensor(g_by_row_np, dtype=torch.float32, device=device)
    readout_by_row = torch.as_tensor(readout_by_row_np, dtype=torch.long, device=device)
    code_by_row = torch.as_tensor(row_codes_np, dtype=torch.long, device=device)
    splitter = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    started = time.time()

    for split_number, (train_group_idx, test_group_idx) in enumerate(splitter.split(unique_groups)):
        if args.max_splits and split_number >= args.max_splits:
            break
        repeat, fold = split_number // args.folds + 1, split_number % args.folds + 1
        if (repeat, fold) in done:
            print(f"Skipping completed repeat={repeat} fold={fold}", flush=True)
            continue
        fold_seed = args.seed + split_number * 1009
        set_base.set_seed(fold_seed)
        # Do not invent an all-zero sparse row for either of the two WPS
        # experiments absent from the sparse table.
        outer_train_rows = np.flatnonzero(np.isin(row_codes_np, train_group_idx) & sparse_available_np)
        outer_test_rows = np.flatnonzero(np.isin(row_codes_np, test_group_idx) & sparse_available_np)
        label_train_rows = outer_train_rows[readout_by_row_np[outer_train_rows] >= 0]
        label_test_rows = outer_test_rows[readout_by_row_np[outer_test_rows] >= 0]
        if not len(label_train_rows) or not len(label_test_rows):
            raise RuntimeError("Fold has no supervised perturbation rows.")
        train_index = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
        z_train, vt = annotation_base.fit_fold_svd(target_centered[train_index], args.wps_rank, args.svd_backend, args.pca_iterations, fold_seed, device)
        position = {int(row): pos for pos, row in enumerate(outer_train_rows)}
        z_label_train = z_train[torch.as_tensor([position[int(row)] for row in label_train_rows], device=device)]
        ridge = Ridge(alpha=args.ridge_alpha, fit_intercept=True).fit(g_by_row_np[label_train_rows], z_label_train.detach().cpu().numpy())
        train_norm = F.normalize(g_by_row[train_index], p=2, dim=1, eps=1e-12)
        test_index = torch.as_tensor(label_test_rows, device=device, dtype=torch.long)
        nearest = (F.normalize(g_by_row[test_index], p=2, dim=1, eps=1e-12) @ train_norm.T).argmax(dim=1).detach().cpu().numpy()
        model, train_report = fit_sparse_mask_set_encoder(
            args, target_centered, asinh_wps_t, tau_t, sparse_mask_t, vt, outer_train_rows,
            label_train_rows, row_codes_np, g_by_row, readout_by_row, device, fold_seed + 71,
        )
        context_g = g_by_row[train_index]
        context_wps = asinh_wps_t[train_index]
        context_codes = code_by_row[train_index]
        z_prediction = predict_z(model, label_test_rows, g_by_row, readout_by_row, code_by_row, context_g, context_wps, context_codes, device, args.target_batch_size)
        with torch.no_grad():
            truth = wps[label_test_rows]
            truth_centered = target_centered[test_index]
            predictions = {
                "ntp_null": np.broadcast_to(mu, truth.shape).copy(),
                "go_knn": wps[outer_train_rows][nearest],
                "go_ridge": mu[None, :] + ridge.predict(g_by_row_np[label_test_rows]).astype(np.float32) @ vt.detach().cpu().numpy(),
                "go_wps_set_encoder": (mu_t[None, :] + z_prediction @ vt).detach().cpu().numpy(),
                "wps_low_rank_oracle": (mu_t[None, :] + (truth_centered @ vt.T) @ vt).detach().cpu().numpy(),
            }
        test_observed_mask = sparse_mask_np[label_test_rows]
        test_nonzero_mask = nonzero_sparse_mask_np[label_test_rows]
        all_rows: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        for method, prediction in predictions.items():
            values = sparse_accumulator(prediction, truth, mu, tau, test_observed_mask, test_nonzero_mask)
            frame = pd.DataFrame(values)
            frame.insert(0, "rna_experiment", label_test_rows)
            frame.insert(0, "model", method)
            frame.insert(0, "fold", fold)
            frame.insert(0, "repeat", repeat)
            all_rows.append(frame)
            all_numerator = float(values["observed_sparse_wald_standardized_sse"].sum())
            all_denominator = float(values["observed_sparse_wald_null_standardized_sse"].sum())
            nonzero_numerator = float(values["nonzero_sparse_wald_standardized_sse"].sum())
            nonzero_denominator = float(values["nonzero_sparse_wald_null_standardized_sse"].sum())
            fold_row: dict[str, Any] = {
                "repeat": repeat, "fold": fold, "model": method,
                "observed_sparse_wald_pair_count_including_zeros": int(values["observed_sparse_wald_pair_count"].sum()),
                "sparse_wald_skill_vs_ntp_null_all_values": float(1.0 - all_numerator / max(all_denominator, 1e-12)),
                "nonzero_sparse_wald_pair_count": int(values["nonzero_sparse_wald_pair_count"].sum()),
                "sparse_wald_skill_vs_ntp_null_zero_masked": float(1.0 - nonzero_numerator / max(nonzero_denominator, 1e-12)),
            }
            if method == "go_wps_set_encoder":
                fold_row.update(train_report)
            fold_rows.append(fold_row)
        set_base.append_frame(pd.concat(all_rows, ignore_index=True), args.output_dir / "per_rnai_sparse_accumulators.csv")
        set_base.append_frame(pd.DataFrame(fold_rows), args.output_dir / "fold_metrics.csv")
        summarise_sparse_skill(args.output_dir)
        set_row = next(row for row in fold_rows if row["model"] == "go_wps_set_encoder")
        print(
            f"Completed repeat={repeat}/{args.repeats}, fold={fold}/{args.folds}; "
            f"zero-masked sparse-Wald skill={set_row['sparse_wald_skill_vs_ntp_null_zero_masked']:.4f}; "
            f"elapsed={(time.time()-started)/60:.1f} min", flush=True,
        )
        torch.cuda.empty_cache()
    summarise_sparse_skill(args.output_dir)
    print(f"Finished. Sole benchmark summary: {args.output_dir / 'summary_sparse_skill.csv'}", flush=True)


if __name__ == "__main__":
    main()
