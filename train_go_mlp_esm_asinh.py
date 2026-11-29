#!/usr/bin/env python3
"""Strict-asinh GO/annotation/ESM MLP benchmark for dense Worm Perturb-Seq.

This is deliberately separate from ``train_go_mlp_wald.py``.  It reuses that
file's externally annotated, IC-weighted sources and MLP primitives, but adds an
independent ESM-C protein-embedding source and enforces a single asinh(Wald)
space for SVD, training, NTP noise estimation, predictions, and evaluation.

The 1,152-D ESM-C 600M protein vectors are loaded from the local SQLite cache;
no ESM forward pass occurs here.  Linear PCA is fitted only on these external
protein embeddings (never WPS labels), the first 128 score dimensions are z
standardized within the ESM source, and then concatenated with the independently
standardized 198-D annotation embedding, giving 326 input dimensions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold

import train_go_mlp_wald as base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wps", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"))
    parser.add_argument("--ntp", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz"))
    parser.add_argument("--sparse-significance", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument("--wormpath-level4", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    parser.add_argument("--esm-db", type=Path, default=Path("esm/worm_esmc600_gene_embeddings.sqlite"))
    parser.add_argument("--esm-model", default="esmc_600m")
    parser.add_argument("--esm-rank", type=int, default=128)
    parser.add_argument(
        "--no-esm",
        action="store_true",
        help="Matched annotation-only ablation: omit the ESM block and use 198 features.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/go_mlp_esm_asinh_dw256_epoch500"))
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
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--feature-batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-embedding", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-splits", type=int, default=0, help="0 means all 20x10 splits; nonzero is smoke-test only.")
    # The requested protocol is exactly 500 epochs per fold rather than an
    # early-stopped upper bound.  These attributes are consumed by the imported
    # training routine and are written to run_config.json for auditability.
    parser.set_defaults(
        target_transform="asinh",
        disable_early_stopping=True,
        patience=10,
        trend_every=0,
        checkpoint_every=0,
        live_trend_output=False,
    )
    return parser.parse_args()


def ensure_inputs(args: argparse.Namespace) -> None:
    needed = [args.wps, args.ntp, args.sparse_significance, args.wormcat_dir, args.gaf, args.wormpath_level4]
    if not args.no_esm:
        needed.append(args.esm_db)
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError("Required input(s) not found: " + ", ".join(missing))
    if args.repeats < 1 or args.folds < 2 or args.max_epochs < 1:
        raise ValueError("--repeats, --folds, and --max-epochs must be positive (folds >= 2).")
    if args.esm_rank != 128:
        raise ValueError("This fixed experiment requires --esm-rank 128, giving 198+128=326 features.")
    if args.wps_rank != 256:
        raise ValueError("This fixed experiment requires --wps-rank 256.")
    if not 0 <= args.noise_shrinkage <= 1:
        raise ValueError("--noise-shrinkage must be in [0, 1].")


def load_wps_preserving_duplicate_rnai(wps_path: Path, ntp_path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load WPS as experiment x readout and preserve duplicated raw WBIDs."""
    with wps_path.open(newline="") as handle:
        raw_rnai = next(csv.reader(handle))[1:]
    frame = pd.read_csv(wps_path, index_col=0)
    if len(frame.columns) != len(raw_rnai):
        raise RuntimeError("Raw WPS header and numeric matrix have incompatible column counts.")
    frame.columns = raw_rnai  # undo pandas .1/.2 duplicate-header name mangling
    if frame.index.has_duplicates:
        raise ValueError("WPS readout WBIDs must be unique.")
    ntp_frame = pd.read_csv(ntp_path, index_col=0)
    if ntp_frame.index.has_duplicates:
        raise ValueError("NTP readout WBIDs must be unique.")
    missing = frame.index.difference(ntp_frame.index)
    if len(missing):
        raise ValueError(f"NTP lacks {len(missing)} WPS readouts; e.g. {missing[0]}")
    ntp_frame = ntp_frame.loc[frame.index]
    wps = frame.to_numpy(dtype=np.float32, copy=True).T
    ntp = ntp_frame.to_numpy(dtype=np.float32, copy=True).T
    if not np.isfinite(wps).all() or not np.isfinite(ntp).all():
        raise ValueError("WPS/NTP contains non-finite values.")
    return raw_rnai, frame.index.astype(str).tolist(), wps, ntp


def asinh_targets(values: np.ndarray) -> np.ndarray:
    return np.arcsinh(values).astype(np.float32, copy=False)


def sparse_significance_mask(sparse_path: Path, raw_rnai: list[str], readout_genes: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Use sparse nonzeros only as an evaluation mask, preserving duplicate columns."""
    with sparse_path.open(newline="") as handle:
        sparse_columns = next(csv.reader(handle))[1:]
    sparse = pd.read_csv(sparse_path, index_col=0)
    if sparse.shape[1] != len(sparse_columns):
        raise RuntimeError("Raw sparse header and numeric matrix have incompatible column counts.")
    sparse.columns = sparse_columns
    missing = pd.Index(readout_genes).difference(sparse.index)
    if len(missing):
        raise ValueError(f"Sparse significance mask lacks {len(missing)} WPS readouts.")
    values = sparse.loc[readout_genes].to_numpy(dtype=np.float32, copy=False)
    positions: dict[str, list[int]] = {}
    for pos, gene in enumerate(sparse_columns):
        positions.setdefault(gene, []).append(pos)
    seen: dict[str, int] = {}
    mask = np.zeros((len(raw_rnai), len(readout_genes)), dtype=bool)
    absent: list[str] = []
    for wps_pos, gene in enumerate(raw_rnai):
        occurrence = seen.get(gene, 0)
        seen[gene] = occurrence + 1
        candidates = positions.get(gene, [])
        if occurrence >= len(candidates):
            absent.append(gene)
            continue
        mask[wps_pos] = values[:, candidates[occurrence]] != 0
    return mask, {
        "definition": "nonzero sparse entries are an evaluation mask; values are never targets",
        "n_wps_experiments_matched": int(len(raw_rnai) - len(absent)),
        "n_wps_experiments_without_sparse_column": int(len(absent)),
        "wps_genes_without_sparse_column": sorted(set(absent)),
        "n_significant_pairs": int(mask.sum()),
    }


def significant_asinh_metrics(predicted: np.ndarray, truth: np.ndarray, mu: np.ndarray, tau: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per-RNAi metrics restricted to the sparse nonzero mask, all in asinh space."""
    if predicted.shape != truth.shape or mask.shape != truth.shape:
        raise ValueError("Prediction, truth, and sparse mask shapes must agree.")
    count = mask.sum(axis=1).astype(np.int64)
    valid = count > 0
    target_mse = np.full(len(count), np.nan, dtype=np.float32)
    standardized_mse = np.full(len(count), np.nan, dtype=np.float32)
    null_standardized_mse = np.full(len(count), np.nan, dtype=np.float32)
    squared = (predicted - truth) ** 2
    standardized = ((predicted - truth) / tau[None, :]) ** 2
    null_standardized = ((mu[None, :] - truth) / tau[None, :]) ** 2
    denominator = count[valid].astype(np.float64)
    target_mse[valid] = (squared[valid] * mask[valid]).sum(axis=1) / denominator
    standardized_mse[valid] = (standardized[valid] * mask[valid]).sum(axis=1) / denominator
    null_standardized_mse[valid] = (null_standardized[valid] * mask[valid]).sum(axis=1) / denominator
    return {
        "significant_pair_count": count,
        "significant_asinh_mse": target_mse,
        "significant_ntp_standardized_mse": standardized_mse,
        "significant_skill_vs_ntp_null": (1.0 - standardized_mse / np.maximum(null_standardized_mse, 1e-12)).astype(np.float32),
        "null_significant_ntp_standardized_mse": null_standardized_mse,
    }


def summarise_global_asinh(output_dir: Path) -> None:
    """Make an explicit micro-averaged, same-space summary including sparse-mask skill."""
    path = output_dir / "per_rnai_metrics.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    null = data[data.model == "ntp_null"][
        ["repeat", "fold", "rna_experiment", "ntp_standardized_rmse", "significant_ntp_standardized_mse"]
    ].rename(columns={
        "ntp_standardized_rmse": "null_rmse",
        "significant_ntp_standardized_mse": "null_significant_mse",
    })
    rows: list[dict[str, Any]] = []
    for model, subset in data.groupby("model", sort=False):
        merged = subset.merge(null, on=["repeat", "fold", "rna_experiment"], validate="one_to_one")
        mse = float(np.mean(merged.ntp_standardized_rmse**2))
        null_mse = float(np.mean(merged.null_rmse**2))
        row: dict[str, Any] = {
            "model": model,
            "global_asinh_ntp_standardized_rmse": float(np.sqrt(mse)),
            "skill_vs_ntp_null": float(1.0 - mse / null_mse),
            "pearson_r_mean_asinh": float(merged.pearson_r.mean()),
            "spearman_r_mean_asinh": float(merged.spearman_r.mean()),
            "directional_agreement_mean_asinh": float(merged.directional_agreement.mean()),
            "effect_norm_ratio_mean_asinh": float(merged.effect_norm_ratio.mean()),
        }
        valid = merged.significant_pair_count > 0
        if valid.any():
            weights = merged.loc[valid, "significant_pair_count"].to_numpy(dtype=np.float64)
            target_mse = float(np.average(merged.loc[valid, "significant_asinh_mse"], weights=weights))
            std_mse = float(np.average(merged.loc[valid, "significant_ntp_standardized_mse"], weights=weights))
            null_std_mse = float(np.average(merged.loc[valid, "null_significant_mse"], weights=weights))
            row.update({
                "significant_mask_n_pairs": int(weights.sum()),
                "significant_mask_asinh_mse": target_mse,
                "significant_mask_asinh_ntp_standardized_rmse": float(np.sqrt(std_mse)),
                "significant_mask_skill_vs_ntp_null": float(1.0 - std_mse / null_std_mse),
            })
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "summary_global_asinh_metrics.csv", index=False)


def _load_esm_source_matrix(db_path: Path, model: str) -> tuple[list[str], np.ndarray]:
    db = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT wbid, embedding_dim, embedding FROM gene_embeddings WHERE model=? ORDER BY wbid",
            (model,),
        ).fetchall()
    finally:
        db.close()
    if not rows:
        raise RuntimeError(f"No {model!r} vectors found in {db_path}")
    dimensions = {int(row[1]) for row in rows}
    if dimensions != {1152}:
        raise RuntimeError(f"Expected only 1152-D ESM-C vectors, found dimensions {sorted(dimensions)}")
    genes = [str(row[0]) for row in rows]
    matrix = np.vstack([np.frombuffer(row[2], dtype=np.float32, count=1152) for row in rows])
    if not np.isfinite(matrix).all():
        raise RuntimeError("ESM SQLite contains a non-finite vector.")
    return genes, matrix


def load_or_build_esm_pca_embedding(args: argparse.Namespace, requested_genes: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """PCA the external 1152-D ESM source, then independently z-score its scores."""
    cache_path = args.output_dir / "esm_pca128_embedding.npz"
    report_path = args.output_dir / "esm_pca128_embedding_metadata.json"
    if cache_path.exists() and not args.rebuild_embedding:
        cached = np.load(cache_path, allow_pickle=False)
        saved_genes = cached["rna_genes"].astype(str).tolist()
        if saved_genes != requested_genes:
            raise ValueError("Cached ESM embedding gene order differs; use --rebuild-embedding.")
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        embedding = cached["embedding"].astype(np.float32)
        if embedding.shape != (len(requested_genes), args.esm_rank):
            raise ValueError("Cached ESM embedding has the wrong shape.")
        return embedding, report

    source_genes, source_matrix = _load_esm_source_matrix(args.esm_db, args.esm_model)
    if source_matrix.shape[0] <= args.esm_rank:
        raise ValueError("Too few ESM vectors for 128-component PCA.")
    print(f"Fitting label-free ESM PCA: {source_matrix.shape[0]:,} genes x {source_matrix.shape[1]} dimensions -> {args.esm_rank} …", flush=True)
    pca = PCA(
        n_components=args.esm_rank,
        svd_solver="randomized",
        iterated_power=7,
        random_state=args.seed + 53,
    )
    scores = pca.fit_transform(source_matrix).astype(np.float32, copy=False)
    source_mean = scores.mean(axis=0, dtype=np.float64)
    source_sd = scores.std(axis=0, dtype=np.float64)
    source_sd[source_sd < 1e-6] = 1.0
    scores = ((scores - source_mean) / source_sd).astype(np.float32)
    by_gene = {gene: scores[row] for row, gene in enumerate(source_genes)}
    target = np.zeros((len(requested_genes), args.esm_rank), dtype=np.float32)
    present = np.zeros(len(requested_genes), dtype=bool)
    for row, gene in enumerate(requested_genes):
        vector = by_gene.get(gene)
        if vector is not None:
            target[row] = vector
            present[row] = True
    report = {
        "source": "ESM-C 600M longest-protein mean-pooling vectors from SQLite",
        "sqlite_path": str(args.esm_db.resolve()),
        "model": args.esm_model,
        "source_genes_with_embedding": int(len(source_genes)),
        "source_input_dimension": int(source_matrix.shape[1]),
        "pca_components": int(args.esm_rank),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "standardization": "PCA score z-score independently over all source genes with ESM vectors",
        "requested_experiments_with_embedding": int(present.sum()),
        "requested_experiments_missing_embedding": int((~present).sum()),
        "requested_unique_genes_missing_embedding": sorted(set(np.asarray(requested_genes)[~present].tolist())),
        "missing_embedding_encoding": "all-zero ESM block; no extra indicator to preserve 326-D specified input",
    }
    np.savez_compressed(cache_path, rna_genes=np.asarray(requested_genes), embedding=target)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return target, report


def build_feature_embedding(args: argparse.Namespace, rna_genes: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    annotations, annotation_report = base.load_or_build_embedding(args, rna_genes)
    if args.no_esm:
        if annotations.shape[1] != 198:
            raise RuntimeError(f"Expected 198 annotation dimensions in no-ESM ablation, got {annotations.shape[1]}")
        return annotations, {
            "annotation_embedding_dimension": int(annotations.shape[1]),
            "esm_embedding_dimension": 0,
            "total_embedding_dimension": int(annotations.shape[1]),
            "annotation_report": annotation_report,
            "esm_report": {"ablation": "ESM source omitted"},
            "notes": [
                "Matched annotation-only ablation: WormCat, GO, and WormPath are independently standardized exactly as in the ESM model.",
                "No ESM embedding, ESM PCA, or ESM missing-value encoding is used.",
            ],
        }
    esm, esm_report = load_or_build_esm_pca_embedding(args, rna_genes)
    full = np.hstack((annotations, esm)).astype(np.float32)
    if annotations.shape[1] != 198 or esm.shape[1] != 128 or full.shape[1] != 326:
        raise RuntimeError(f"Expected 198 + 128 = 326 dimensions, got {annotations.shape[1]} + {esm.shape[1]} = {full.shape[1]}")
    return full, {
        "annotation_embedding_dimension": int(annotations.shape[1]),
        "esm_embedding_dimension": int(esm.shape[1]),
        "total_embedding_dimension": int(full.shape[1]),
        "annotation_report": annotation_report,
        "esm_report": esm_report,
        "notes": [
            "WormCat, GO, and WormPath are independently IC-weighted/SVD-standardized sources from train_go_mlp_wald.py.",
            "ESM-C is independently PCA-score standardized before concatenation.",
            "All models receive the same 326-D concatenated external feature vector.",
        ],
    }


def grouped_splits(rna_genes: list[str], args: argparse.Namespace):
    """Yield strict outer CV splits grouped by raw RNAi WBID, including replicates."""
    unique_genes = np.asarray(sorted(set(rna_genes)))
    if args.folds > len(unique_genes):
        raise ValueError(f"--folds={args.folds} exceeds {len(unique_genes)} unique RNAi genes")
    code_of = {gene: index for index, gene in enumerate(unique_genes)}
    codes = np.asarray([code_of[gene] for gene in rna_genes], dtype=np.int32)
    splitter = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    for split_number, (train_gene_codes, test_gene_codes) in enumerate(splitter.split(unique_genes)):
        train_rows = np.flatnonzero(np.isin(codes, train_gene_codes))
        test_rows = np.flatnonzero(np.isin(codes, test_gene_codes))
        train_set = set(np.asarray(rna_genes)[train_rows])
        test_set = set(np.asarray(rna_genes)[test_rows])
        if train_set & test_set:
            raise RuntimeError("RNAi-group CV leakage: the same WBID appears in train and test.")
        yield split_number, train_rows, test_rows, len(unique_genes)


def save_run_report(args: argparse.Namespace, rna_genes: list[str], readout_genes: list[str], feature_report: dict[str, Any], noise_report: dict[str, Any], sparse_report: dict[str, Any], n_ntp: int, mu: np.ndarray, tau: np.ndarray) -> None:
    pd.DataFrame({"readout_gene": readout_genes, "ntp_mu_asinh": mu, "ntp_tau_asinh": tau}).to_csv(
        args.output_dir / "ntp_noise_parameters_asinh.csv", index=False
    )
    (args.output_dir / "data_and_noise_report.json").write_text(
        json.dumps(
            {
                "n_rnai_experiments": len(rna_genes),
                "n_unique_rnai_genes": len(set(rna_genes)),
                "n_readout_genes": len(readout_genes),
                "n_ntp_controls": int(n_ntp),
                "outer_cv": "RepeatedKFold over unique RNAi WBIDs; all duplicate experiment columns stay in one fold",
                "target_and_evaluation_space": "asinh(raw Wald score)",
                "ntp_noise_space": "asinh(NTP controls), then variance shrinkage and SD floor",
                "knn_prediction_space": "asinh(WPS training row)",
                "ridge_mlp_oracle_prediction_space": "asinh low-rank reconstruction; no inverse sinh before metrics",
                "feature_report": feature_report,
                "sparse_significance_mask": sparse_report,
                "ntp_noise_report": noise_report,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def main() -> None:
    args = parse_args()
    ensure_inputs(args)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a GPU.")
    device = torch.device(args.device)
    base.set_global_seed(args.seed)
    done = base.prepare_output(args)

    rna_genes, readout_genes, raw_wps, raw_ntp = load_wps_preserving_duplicate_rnai(args.wps, args.ntp)
    wps = asinh_targets(raw_wps)
    ntp = asinh_targets(raw_ntp)
    sparse_mask, sparse_report = sparse_significance_mask(args.sparse_significance, rna_genes, readout_genes)
    features, feature_report = build_feature_embedding(args, rna_genes)
    mu, tau, noise_report = base.estimate_ntp_noise(ntp, args.noise_shrinkage)
    save_run_report(args, rna_genes, readout_genes, feature_report, noise_report, sparse_report, ntp.shape[0], mu, tau)
    print(
        f"Data: {len(rna_genes)} RNAi experiments / {len(set(rna_genes))} unique RNAi genes x "
        f"{len(readout_genes)} readouts; features={features.shape[1]} "
        f"({'198 annotation only' if args.no_esm else '198 annotation + 128 ESM'}); "
        "all targets and metrics=asinh(Wald).",
        flush=True,
    )

    x_all = torch.as_tensor(features, dtype=torch.float32, device=device)
    x_all_norm = F.normalize(x_all, p=2, dim=1, eps=1e-12)
    target_centered = torch.as_tensor(wps - mu[None, :], dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=device)
    tau_t = torch.as_tensor(tau, dtype=torch.float32, device=device)
    started = time.time()
    total_folds = args.repeats * args.folds

    for split_number, train_rows, test_rows, n_unique in grouped_splits(rna_genes, args):
        if args.max_splits and split_number >= args.max_splits:
            break
        repeat = split_number // args.folds + 1
        fold = split_number % args.folds + 1
        if (repeat, fold) in done:
            print(f"Skipping completed repeat={repeat} fold={fold}", flush=True)
            continue
        fold_seed = args.seed + split_number * 1009
        base.set_global_seed(fold_seed)
        train_index = torch.as_tensor(train_rows, dtype=torch.long, device=device)
        test_index = torch.as_tensor(test_rows, dtype=torch.long, device=device)
        z_train, vt = base.fit_fold_svd(
            target_centered[train_index], args.wps_rank, args.svd_backend,
            args.pca_iterations, fold_seed, device,
        )
        ridge = Ridge(alpha=args.ridge_alpha, fit_intercept=True).fit(
            features[train_rows], z_train.detach().cpu().numpy()
        )
        nearest = (x_all_norm[test_index] @ x_all_norm[train_index].T).argmax(dim=1).detach().cpu().numpy()
        model, train_report = base.train_mlp(
            x_all, target_centered, train_rows, vt, tau_t, args, fold_seed + 71, device
        )
        with torch.no_grad():
            truth = wps[test_rows]
            truth_ranks = rankdata(truth, axis=1)
            truth_centered = target_centered[test_index]
            predictions = {
                "ntp_null": np.broadcast_to(mu, truth.shape).copy(),
                "go_knn": wps[train_rows][nearest],
                "go_ridge": mu[None, :] + ridge.predict(features[test_rows]).astype(np.float32) @ vt.detach().cpu().numpy(),
                "go_mlp": (mu_t[None, :] + model(x_all[test_index]) @ vt).detach().cpu().numpy(),
                "wps_low_rank_oracle": (mu_t[None, :] + (truth_centered @ vt.T) @ vt).detach().cpu().numpy(),
            }
        per_frames: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        test_sparse_mask = sparse_mask[test_rows]
        for method, prediction in predictions.items():
            values = base.metric_arrays(prediction, truth, mu, tau, truth_ranks)
            values.update(significant_asinh_metrics(prediction, truth, mu, tau, test_sparse_mask))
            frame = pd.DataFrame(values)
            frame.insert(0, "rna_experiment", test_rows)
            frame.insert(0, "rna_gene", np.asarray(rna_genes)[test_rows])
            frame.insert(0, "model", method)
            frame.insert(0, "fold", fold)
            frame.insert(0, "repeat", repeat)
            per_frames.append(frame)
            row: dict[str, Any] = {
                "repeat": repeat,
                "fold": fold,
                "model": method,
                "n_train_experiments": int(len(train_rows)),
                "n_test_experiments": int(len(test_rows)),
                "n_train_unique_rnai": int(len(set(np.asarray(rna_genes)[train_rows]))),
                "n_test_unique_rnai": int(len(set(np.asarray(rna_genes)[test_rows]))),
                "n_total_unique_rnai": int(n_unique),
                "svd_rank": int(vt.shape[0]),
                **{name: float(array.mean()) for name, array in values.items()},
            }
            if method == "go_mlp":
                row.update(train_report)
            fold_rows.append(row)
        base.append_frame(pd.concat(per_frames, ignore_index=True), args.output_dir / "per_rnai_metrics.csv")
        base.append_frame(pd.DataFrame(fold_rows), args.output_dir / "fold_metrics.csv")
        base.summarise_results(args.output_dir)
        summarise_global_asinh(args.output_dir)
        mlp_row = next(row for row in fold_rows if row["model"] == "go_mlp")
        print(
            f"Completed repeat={repeat}/{args.repeats}, fold={fold}/{args.folds} "
            f"({split_number + 1}/{total_folds}); asinh NTP-RMSE={mlp_row['ntp_standardized_rmse']:.4f}, "
            f"skill={mlp_row['skill_vs_ntp_null']:.4f}; elapsed={(time.time()-started)/60:.1f} min",
            flush=True,
        )
        torch.cuda.empty_cache()
    base.summarise_results(args.output_dir)
    summarise_global_asinh(args.output_dir)
    print(f"Finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
