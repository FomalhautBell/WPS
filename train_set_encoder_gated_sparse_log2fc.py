#!/usr/bin/env python3
"""Gated × magnitude Set Encoder for sparse Log2FC prediction.

The sole numerical matrix is ``data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz``
(RNAi experiments × readout genes after transposition).  Its exact zeros are
valid supervised targets; its nonzero pattern supplies the binary gate label.
No NTP controls, NTP centre, or NTP noise scale are loaded or used.

For each outer RNAi-gene-grouped CV fold, the magnitude matrix and the binary
significance matrix receive separate training-only truncated-SVD decompositions.
The Set Encoder preserves the existing GO/WormCat/WormPath embedding and
``phi -> masked mean -> shared`` context pipeline, then emits separate latent
scores for a sigmoid gate and a linear magnitude branch.  Inference always uses
``prediction = sigmoid(z_s @ V_s.T) * (z_m @ V_m.T)``; it never uses labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedKFold

import train_go_mlp_wald as annotation_base
import train_set_encoder_wps as set_base


HUBER_DELTA = 4.0
METHODS = (
    "go_knn",
    "go_ridge",
    "gated_set_encoder",
    "magnitude_low_rank_oracle",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sparse-log2fc",
        type=Path,
        default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"),
        help="Sparse Log2FC matrix; this is the only numerical target/context input.",
    )
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument(
        "--wormpath-level4", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/go_wps_set_encoder_gated_sparse_log2fc_lam0p5_auprc_dw256_epoch500"),
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--annotation-rank", type=int, default=64)
    parser.add_argument("--wps-rank", type=int, default=256)
    parser.add_argument("--svd-backend", choices=("cuda", "sklearn"), default="cuda")
    parser.add_argument("--pca-iterations", type=int, default=3)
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
    parser.add_argument(
        "--gate-loss-weight", type=float, default=0.5,
        help="Fixed lambda in L_main + lambda * L_gate for this run.",
    )
    parser.add_argument("--max-splits", type=int, default=0, help="Smoke-test limit; 0 runs all folds.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-embedding", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    required = (args.sparse_log2fc, args.wormcat_dir, args.gaf, args.wormpath_level4)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))
    if args.repeats < 1 or args.folds < 2 or args.max_epochs < 1:
        raise ValueError("--repeats and --max-epochs must be positive; --folds must be >= 2.")
    if args.wps_rank < 1:
        raise ValueError("--wps-rank must be positive.")
    if args.target_batch_size < 1:
        raise ValueError("--target-batch-size must be positive.")
    if args.gate_loss_weight <= 0:
        raise ValueError("--gate-loss-weight must be positive.")


def completed_folds(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["repeat", "fold", "model"])
    return {
        (int(repeat), int(fold))
        for (repeat, fold), subset in frame.groupby(["repeat", "fold"])
        if set(subset["model"]) == set(METHODS)
    }


def load_sparse_log2fc(path: Path) -> tuple[list[str], list[str], np.ndarray, dict[str, Any]]:
    """Load a duplicate-preserving RNAi-by-readout sparse Log2FC matrix."""
    with path.open(newline="") as handle:
        raw_columns = next(csv.reader(handle))[1:]
    frame = pd.read_csv(path, index_col=0)
    if frame.shape[1] != len(raw_columns):
        raise RuntimeError("Raw sparse header and numeric matrix have incompatible column counts.")
    frame.columns = raw_columns  # Avoid pandas' duplicate-column suffixing.
    if frame.index.has_duplicates:
        raise ValueError("Sparse Log2FC readout WBIDs must be unique.")
    values = frame.to_numpy(dtype=np.float32, copy=True).T
    if not np.isfinite(values).all():
        raise ValueError("Sparse Log2FC matrix contains non-finite values.")
    nonzero = values != 0.0
    counts = Counter(raw_columns)
    report = {
        "path": str(path),
        "matrix_orientation": "RNAi experiments x readout genes",
        "n_rnai_experiment_columns": int(len(raw_columns)),
        "n_unique_rnai_genes": int(len(counts)),
        "n_duplicate_rnai_experiment_columns": int(sum(count - 1 for count in counts.values() if count > 1)),
        "n_readout_genes": int(frame.shape[0]),
        "n_nonzero_log2fc_pairs": int(nonzero.sum()),
        "nonzero_log2fc_fraction": float(nonzero.mean()),
        "zero_entries": "valid numerical targets and negative gate labels",
    }
    return raw_columns, frame.index.astype(str).tolist(), values, report


class GatedMagnitudeSetEncoder(nn.Module):
    """Existing Set Encoder body with a shared layer and independent output heads."""

    def __init__(self, g_dim: int, phi_dim: int, shared_dim: int, z_dim: int, dropout: float) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(g_dim + 1, phi_dim),
            nn.LayerNorm(phi_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # This is the pre-output portion of the existing psi path.  Only the
        # former final regression layer is replaced by the two output heads.
        self.shared = nn.Sequential(
            nn.Linear(g_dim + phi_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_head = nn.Linear(shared_dim, z_dim)
        self.magnitude_head = nn.Linear(shared_dim, z_dim)

    def forward(
        self,
        target_g: torch.Tensor,
        target_readout_positions: torch.Tensor,
        target_gene_codes: torch.Tensor,
        context_g: torch.Tensor,
        context_wps: torch.Tensor,
        context_gene_codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Context aggregation is intentionally unchanged from WpsSetEncoder.
        values = context_wps[:, target_readout_positions].T.contiguous()
        batch_size, _ = values.shape
        pair_g = context_g.unsqueeze(0).expand(batch_size, -1, -1)
        encoded = self.phi(torch.cat((pair_g, values.unsqueeze(-1)), dim=-1))
        valid = context_gene_codes.unsqueeze(0).ne(target_gene_codes.unsqueeze(1))
        denominator = valid.sum(dim=1, keepdim=True).clamp_min(1).to(encoded.dtype)
        h = (encoded * valid.unsqueeze(-1)).sum(dim=1) / denominator
        shared = self.shared(torch.cat((target_g, h), dim=1))
        return self.gate_head(shared), self.magnitude_head(shared)


def decode_components(
    gate_z: torch.Tensor,
    magnitude_z: torch.Tensor,
    gate_vt: torch.Tensor,
    magnitude_vt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode separate bases and apply the mandated gate × magnitude coupling."""
    gate = torch.sigmoid(gate_z @ gate_vt)
    magnitude = magnitude_z @ magnitude_vt
    return gate, magnitude, gate * magnitude


def losses_from_components(
    gate: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    labels: torch.Tensor,
    gate_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full-position Huber(δ=4) plus full-position BCE; no masks or tau."""
    main_loss = F.huber_loss(prediction, target, reduction="mean", delta=HUBER_DELTA)
    gate_loss = F.binary_cross_entropy(gate, labels, reduction="mean")
    return main_loss + gate_loss_weight * gate_loss, main_loss, gate_loss


def predict_components(
    model: GatedMagnitudeSetEncoder,
    target_rows: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    code_by_row: torch.Tensor,
    context_g: torch.Tensor,
    context_wps: torch.Tensor,
    context_codes: torch.Tensor,
    gate_vt: torch.Tensor,
    magnitude_vt: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gate_batches: list[torch.Tensor] = []
    magnitude_batches: list[torch.Tensor] = []
    prediction_batches: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(target_rows), batch_size):
            rows = torch.as_tensor(target_rows[start : start + batch_size], device=device, dtype=torch.long)
            gate_z, magnitude_z = model(
                g_by_row[rows],
                readout_by_row[rows],
                code_by_row[rows],
                context_g,
                context_wps,
                context_codes,
            )
            gate, magnitude, prediction = decode_components(gate_z, magnitude_z, gate_vt, magnitude_vt)
            gate_batches.append(gate)
            magnitude_batches.append(magnitude)
            prediction_batches.append(prediction)
    return (
        torch.cat(gate_batches, dim=0),
        torch.cat(magnitude_batches, dim=0),
        torch.cat(prediction_batches, dim=0),
    )


def metric_summary(
    prediction: torch.Tensor,
    target: torch.Tensor,
    labels: torch.Tensor,
    gate: torch.Tensor | None = None,
    magnitude: torch.Tensor | None = None,
) -> dict[str, float | int]:
    """Significant-position raw-Log2FC and gate detection metrics only."""
    error = prediction - target
    significant = labels.bool()
    significant_count = int(significant.sum().item())
    result: dict[str, float | int] = {
        "significant_pair_count": significant_count,
        "gate_positive_prevalence": float(labels.mean().item()),
    }
    if significant_count:
        significant_error = error[significant]
        significant_target = target[significant]
        significant_sse = float(significant_error.square().sum().item())
        significant_null_sse = float(significant_target.square().sum().item())
        result.update({
            "significant_sse": significant_sse,
            "significant_null_sse": significant_null_sse,
            "significant_rmse": math.sqrt(significant_sse / significant_count),
            "significant_null_rmse": math.sqrt(significant_null_sse / significant_count),
            "significant_skill_vs_zero_null": 1.0 - significant_sse / max(significant_null_sse, 1e-12),
        })
        if magnitude is not None:
            result["magnitude_significant_rmse"] = float(
                torch.sqrt(((magnitude[significant] - significant_target).square()).mean()).item()
            )
    else:
        result.update({
            "significant_sse": float("nan"),
            "significant_null_sse": float("nan"),
            "significant_rmse": float("nan"),
            "significant_null_rmse": float("nan"),
            "significant_skill_vs_zero_null": float("nan"),
            "magnitude_significant_rmse": float("nan"),
        })
    if gate is not None:
        y = labels.detach().cpu().numpy().reshape(-1)
        scores = gate.detach().cpu().numpy().reshape(-1)
        if np.unique(y).size == 2:
            result["gate_auroc"] = float(roc_auc_score(y, scores))
            result["gate_auprc"] = float(average_precision_score(y, scores))
            result["gate_auprc_over_prevalence"] = float(result["gate_auprc"] / max(float(labels.mean().item()), 1e-12))
        else:
            result["gate_auroc"] = float("nan")
            result["gate_auprc"] = float("nan")
            result["gate_auprc_over_prevalence"] = float("nan")
    return result


def initialise_loss_probe(
    args: argparse.Namespace,
    fit_rows: np.ndarray,
    outer_train_rows: np.ndarray,
    row_codes_np: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    sparse_wps: torch.Tensor,
    labels: torch.Tensor,
    gate_vt: torch.Tensor,
    magnitude_vt: torch.Tensor,
    device: torch.device,
    seed: int,
) -> dict[str, float | int]:
    """Report the requested pre-training main/gate loss magnitudes once per fold."""
    set_base.set_seed(seed)
    model = GatedMagnitudeSetEncoder(
        g_dim=g_by_row.shape[1], phi_dim=args.phi_dim, shared_dim=args.psi_hidden_dim,
        z_dim=args.wps_rank, dropout=args.dropout,
    ).to(device).eval()
    batch_rows_np = fit_rows[: min(len(fit_rows), args.target_batch_size)]
    rows = torch.as_tensor(batch_rows_np, device=device, dtype=torch.long)
    context_rows = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
    with torch.no_grad():
        gate_z, magnitude_z = model(
            g_by_row[rows], readout_by_row[rows],
            torch.as_tensor(row_codes_np[batch_rows_np], device=device, dtype=torch.long),
            g_by_row[context_rows], sparse_wps[context_rows],
            torch.as_tensor(row_codes_np[outer_train_rows], device=device, dtype=torch.long),
        )
        gate, _, prediction = decode_components(gate_z, magnitude_z, gate_vt, magnitude_vt)
        _, main_loss, gate_loss = losses_from_components(
            gate, prediction, sparse_wps[rows], labels[rows], gate_loss_weight=1.0
        )
    del model
    return {
        "initial_batch_rows": int(len(batch_rows_np)),
        "initial_main_loss": float(main_loss.item()),
        "initial_gate_loss": float(gate_loss.item()),
        "initial_main_over_gate": float(main_loss.item() / max(gate_loss.item(), 1e-12)),
    }


def fit_candidate(
    args: argparse.Namespace,
    gate_loss_weight: float,
    sparse_wps: torch.Tensor,
    labels: torch.Tensor,
    gate_vt: torch.Tensor,
    magnitude_vt: torch.Tensor,
    outer_train_rows: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    row_codes_np: np.ndarray,
    g_by_row: torch.Tensor,
    readout_by_row: torch.Tensor,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    """Train the fixed-lambda model, retaining its lowest inner-val-loss state."""
    set_base.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = GatedMagnitudeSetEncoder(
        g_dim=g_by_row.shape[1], phi_dim=args.phi_dim, shared_dim=args.psi_hidden_dim,
        z_dim=args.wps_rank, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    context_rows = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
    context_g = g_by_row[context_rows]
    context_wps = sparse_wps[context_rows]
    context_codes = torch.as_tensor(row_codes_np[outer_train_rows], device=device, dtype=torch.long)
    validation_rows_t = torch.as_tensor(validation_rows, device=device, dtype=torch.long)
    best_state: dict[str, torch.Tensor] | None = None
    best_report: dict[str, float | int] | None = None
    best_total_loss = float("inf")
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        permutation = rng.permutation(len(fit_rows))
        for start in range(0, len(fit_rows), args.target_batch_size):
            # Every update covers every readout gene, so the epoch loss covers
            # every (training RNAi, readout) pair, including all exact zeros.
            batch_rows_np = fit_rows[permutation[start : start + args.target_batch_size]]
            rows = torch.as_tensor(batch_rows_np, device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            gate_z, magnitude_z = model(
                g_by_row[rows], readout_by_row[rows],
                torch.as_tensor(row_codes_np[batch_rows_np], device=device, dtype=torch.long),
                context_g, context_wps, context_codes,
            )
            gate, _, prediction = decode_components(gate_z, magnitude_z, gate_vt, magnitude_vt)
            total_loss, _, _ = losses_from_components(
                gate, prediction, sparse_wps[rows], labels[rows], gate_loss_weight
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if epoch % args.validation_every and epoch != args.max_epochs:
            continue
        gate, magnitude, prediction = predict_components(
            model, validation_rows, g_by_row, readout_by_row,
            torch.as_tensor(row_codes_np, device=device, dtype=torch.long),
            context_g, context_wps, context_codes, gate_vt, magnitude_vt, device, args.target_batch_size,
        )
        with torch.no_grad():
            validation_total, validation_main, validation_gate = losses_from_components(
                gate, prediction, sparse_wps[validation_rows_t], labels[validation_rows_t], gate_loss_weight
            )
            validation_metrics = metric_summary(
                prediction, sparse_wps[validation_rows_t], labels[validation_rows_t], gate, magnitude
            )
        validation_total_value = float(validation_total.item())
        if validation_total_value < best_total_loss - 1e-8:
            best_total_loss = validation_total_value
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_report = {
                "gate_loss_weight": float(gate_loss_weight),
                "best_epoch": int(epoch),
                "validation_total_loss": validation_total_value,
                "validation_main_loss": float(validation_main.item()),
                "validation_gate_loss": float(validation_gate.item()),
                **validation_metrics,
            }
    if best_state is None or best_report is None:
        raise RuntimeError("No inner-validation checkpoint was produced.")
    del model
    return best_state, best_report


def append_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def summarise_outer_metrics(output_dir: Path) -> None:
    path = output_dir / "fold_metrics.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    rows: list[dict[str, Any]] = []
    for model, subset in data.groupby("model", sort=False):
        significant_sse = float(subset["significant_sse"].sum())
        significant_null_sse = float(subset["significant_null_sse"].sum())
        significant_count = int(subset["significant_pair_count"].sum())
        row: dict[str, Any] = {
            "model": model,
            "outer_test_significant_pair_count": significant_count,
            "significant_rmse": math.sqrt(significant_sse / max(significant_count, 1)),
            "significant_skill_vs_zero_null": 1.0 - significant_sse / max(significant_null_sse, 1e-12),
        }
        if model == "gated_set_encoder":
            row.update({
                "gate_auroc_mean_across_outer_folds": float(subset["gate_auroc"].mean()),
                "gate_auprc_mean_across_outer_folds": float(subset["gate_auprc"].mean()),
                "gate_positive_prevalence_mean_across_outer_folds": float(
                    subset["gate_positive_prevalence"].mean()
                ),
                "gate_auprc_lift_over_prevalence_mean_across_outer_folds": float(
                    subset["gate_auprc_over_prevalence"].mean()
                ),
                "magnitude_significant_rmse_mean_across_outer_folds": float(
                    subset["magnitude_significant_rmse"].mean()
                ),
            })
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "summary_outer_metrics.csv", index=False)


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
    config = vars(args).copy()
    config.update({
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "huber_delta": HUBER_DELTA,
        "inference_rule": "sigmoid(z_s @ V_s.T) * (z_m @ V_m.T)",
        "ntp_controls_used": False,
        "zero_null_definition": "all-zero Log2FC prediction, used only for significant-position skill",
    })
    (args.output_dir / "run_config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in config.items()}, indent=2)
        + "\n"
    )
    done = completed_folds(args.output_dir / "fold_metrics.csv") if args.resume else set()

    raw_genes, readout_genes, sparse_wps_np, data_report = load_sparse_log2fc(args.sparse_log2fc)
    readout_index = {gene: position for position, gene in enumerate(readout_genes)}
    unique_groups = np.asarray(sorted(set(raw_genes)))
    group_to_code = {gene: code for code, gene in enumerate(unique_groups)}
    row_codes_np = np.asarray([group_to_code[gene] for gene in raw_genes], dtype=np.int64)
    readout_by_row_np = np.asarray([readout_index.get(gene, -1) for gene in raw_genes], dtype=np.int64)
    supervised_rows = np.flatnonzero(readout_by_row_np >= 0)
    if not len(supervised_rows):
        raise RuntimeError("No RNAi experiment gene is available as a readout gene for Set Encoder context.")
    all_genes = sorted(set(raw_genes).union(readout_genes))
    embedding, annotation_report = annotation_base.load_or_build_embedding(args, all_genes)
    embedding_by_gene = {gene: embedding[position] for position, gene in enumerate(all_genes)}
    g_by_row_np = np.vstack([embedding_by_gene[gene] for gene in raw_genes]).astype(np.float32)
    data_report.update({
        "n_set_encoder_supervised_experiment_rows": int(len(supervised_rows)),
        "n_rnai_experiment_rows_without_readout_feature": int(len(raw_genes) - len(supervised_rows)),
        "target_and_context_space": "raw sparse Log2FC; no asinh transform",
        "gate_label_definition": "1 exactly where sparse Log2FC != 0, else 0",
        "loss": "mean Huber(delta=4) over all positions + lambda * mean BCE over all positions",
        "outer_cv": "RepeatedKFold grouped by RNAi WBGene; test groups do not enter SVD or model fitting",
        "annotation_report": annotation_report,
    })
    (args.output_dir / "data_report.json").write_text(json.dumps(data_report, indent=2, sort_keys=True) + "\n")
    print(
        f"Sparse Log2FC: {len(raw_genes)} experiments / {len(unique_groups)} RNAi genes / "
        f"{len(readout_genes)} readouts; Set Encoder targets={len(supervised_rows)}; "
        f"nonzero labels={int((sparse_wps_np != 0).sum()):,}; dW={args.wps_rank}.",
        flush=True,
    )

    sparse_wps = torch.as_tensor(sparse_wps_np, dtype=torch.float32, device=device)
    labels = torch.as_tensor((sparse_wps_np != 0).astype(np.float32), dtype=torch.float32, device=device)
    g_by_row = torch.as_tensor(g_by_row_np, dtype=torch.float32, device=device)
    readout_by_row = torch.as_tensor(readout_by_row_np, dtype=torch.long, device=device)
    code_by_row = torch.as_tensor(row_codes_np, dtype=torch.long, device=device)
    splitter = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
    started = time.time()

    for split_number, (train_group_indices, test_group_indices) in enumerate(splitter.split(unique_groups)):
        if args.max_splits and split_number >= args.max_splits:
            break
        repeat, fold = split_number // args.folds + 1, split_number % args.folds + 1
        if (repeat, fold) in done:
            print(f"Skipping completed repeat={repeat} fold={fold}", flush=True)
            continue
        fold_seed = args.seed + split_number * 1009
        set_base.set_seed(fold_seed)
        outer_train_rows = np.flatnonzero(np.isin(row_codes_np, train_group_indices))
        outer_test_rows = np.flatnonzero(np.isin(row_codes_np, test_group_indices))
        label_train_rows = outer_train_rows[readout_by_row_np[outer_train_rows] >= 0]
        label_test_rows = outer_test_rows[readout_by_row_np[outer_test_rows] >= 0]
        if len(label_train_rows) < 2 or not len(label_test_rows):
            raise RuntimeError("Fold has too few Set Encoder target rows.")

        # Both bases are fit from outer-training rows only, and intentionally do
        # not share a low-rank expansion matrix.
        outer_train_t = torch.as_tensor(outer_train_rows, device=device, dtype=torch.long)
        magnitude_z_train, magnitude_vt = annotation_base.fit_fold_svd(
            sparse_wps[outer_train_t], args.wps_rank, args.svd_backend,
            args.pca_iterations, fold_seed + 11, device,
        )
        gate_z_train, gate_vt = annotation_base.fit_fold_svd(
            labels[outer_train_t], args.wps_rank, args.svd_backend,
            args.pca_iterations, fold_seed + 29, device,
        )
        if magnitude_vt.shape != gate_vt.shape:
            raise RuntimeError("Gate and magnitude SVD ranks unexpectedly differ.")
        position_in_outer_train = {int(row): position for position, row in enumerate(outer_train_rows)}
        label_train_positions = torch.as_tensor(
            [position_in_outer_train[int(row)] for row in label_train_rows], device=device, dtype=torch.long
        )
        ridge = Ridge(alpha=args.ridge_alpha, fit_intercept=True).fit(
            g_by_row_np[label_train_rows], magnitude_z_train[label_train_positions].detach().cpu().numpy()
        )
        context_norm = F.normalize(g_by_row[outer_train_t], p=2, dim=1, eps=1e-12)
        test_t = torch.as_tensor(label_test_rows, device=device, dtype=torch.long)
        nearest = (
            F.normalize(g_by_row[test_t], p=2, dim=1, eps=1e-12) @ context_norm.T
        ).argmax(dim=1).detach().cpu().numpy()

        label_codes = np.unique(row_codes_np[label_train_rows])
        if len(label_codes) < 2:
            raise RuntimeError("Inner validation requires at least two supervised RNAi genes.")
        split_rng = np.random.default_rng(fold_seed + 71)
        shuffled_codes = split_rng.permutation(label_codes)
        n_validation_codes = min(
            max(1, int(round(len(shuffled_codes) * args.inner_validation_fraction))), len(shuffled_codes) - 1
        )
        validation_codes = shuffled_codes[:n_validation_codes]
        fit_codes = shuffled_codes[n_validation_codes:]
        fit_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], fit_codes)]
        validation_rows = label_train_rows[np.isin(row_codes_np[label_train_rows], validation_codes)]
        if not len(fit_rows) or not len(validation_rows):
            raise RuntimeError("Inner split produced no fit or validation Set Encoder targets.")

        initial = initialise_loss_probe(
            args, fit_rows, outer_train_rows, row_codes_np, g_by_row, readout_by_row,
            sparse_wps, labels, gate_vt, magnitude_vt, device, fold_seed + 101,
        )
        initial_row = {
            "repeat": repeat,
            "fold": fold,
            "gate_loss_weight": args.gate_loss_weight,
            **initial,
        }
        append_frame(pd.DataFrame([initial_row]), args.output_dir / "initial_loss_diagnostics.csv")
        print(
            f"repeat={repeat} fold={fold} initial batch: L_main={initial['initial_main_loss']:.6g}; "
            f"L_gate={initial['initial_gate_loss']:.6g}; L_main/L_gate={initial['initial_main_over_gate']:.6g}; "
            f"lambda={args.gate_loss_weight:g}",
            flush=True,
        )

        model_state, train_report = fit_candidate(
            args, args.gate_loss_weight, sparse_wps, labels, gate_vt, magnitude_vt,
            outer_train_rows, fit_rows, validation_rows, row_codes_np, g_by_row,
            readout_by_row, device, fold_seed + 101,
        )
        append_frame(pd.DataFrame([{
            "repeat": repeat,
            "fold": fold,
            **train_report,
        }]), args.output_dir / "inner_validation_diagnostics.csv")

        selected_model = GatedMagnitudeSetEncoder(
            g_dim=g_by_row.shape[1], phi_dim=args.phi_dim, shared_dim=args.psi_hidden_dim,
            z_dim=args.wps_rank, dropout=args.dropout,
        ).to(device)
        selected_model.load_state_dict(model_state)
        context_g = g_by_row[outer_train_t]
        context_wps = sparse_wps[outer_train_t]
        context_codes = code_by_row[outer_train_t]
        gate, magnitude, gated_prediction = predict_components(
            selected_model, label_test_rows, g_by_row, readout_by_row, code_by_row,
            context_g, context_wps, context_codes, gate_vt, magnitude_vt, device, args.target_batch_size,
        )
        truth = sparse_wps[test_t]
        truth_labels = labels[test_t]
        ridge_prediction = torch.as_tensor(
            ridge.predict(g_by_row_np[label_test_rows]).astype(np.float32) @ magnitude_vt.detach().cpu().numpy(),
            device=device,
        )
        oracle_prediction = (truth @ magnitude_vt.T) @ magnitude_vt
        predictions: dict[str, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {
            "go_knn": (sparse_wps[outer_train_t][torch.as_tensor(nearest, device=device)], None, None),
            "go_ridge": (ridge_prediction, None, None),
            "gated_set_encoder": (gated_prediction, gate, magnitude),
            "magnitude_low_rank_oracle": (oracle_prediction, None, None),
        }
        fold_rows: list[dict[str, Any]] = []
        for method, (prediction, method_gate, method_magnitude) in predictions.items():
            values = metric_summary(prediction, truth, truth_labels, method_gate, method_magnitude)
            fold_row: dict[str, Any] = {
                "repeat": repeat,
                "fold": fold,
                "model": method,
                "n_outer_train_experiments": int(len(outer_train_rows)),
                "n_outer_test_set_encoder_targets": int(len(label_test_rows)),
                "magnitude_svd_rank": int(magnitude_vt.shape[0]),
                "gate_svd_rank": int(gate_vt.shape[0]),
                **values,
            }
            if method == "gated_set_encoder":
                fold_row.update({
                    "gate_loss_weight": args.gate_loss_weight,
                    "set_encoder_best_epoch": train_report["best_epoch"],
                    "inner_validation_total_loss": train_report["validation_total_loss"],
                    "inner_validation_main_loss": train_report["validation_main_loss"],
                    "inner_validation_gate_loss": train_report["validation_gate_loss"],
                })
            fold_rows.append(fold_row)
        append_frame(pd.DataFrame(fold_rows), args.output_dir / "fold_metrics.csv")
        summarise_outer_metrics(args.output_dir)
        gated_row = next(row for row in fold_rows if row["model"] == "gated_set_encoder")
        print(
            f"Completed repeat={repeat}/{args.repeats}, fold={fold}/{args.folds}; "
            f"lambda={args.gate_loss_weight:g}; significant-skill={gated_row['significant_skill_vs_zero_null']:.4f}; "
            f"gate-AUROC={gated_row['gate_auroc']:.4f}; gate-AUPRC={gated_row['gate_auprc']:.4f}; "
            f"AUPRC/prevalence={gated_row['gate_auprc_over_prevalence']:.2f}x; "
            f"elapsed={(time.time() - started) / 60:.1f} min",
            flush=True,
        )
        del selected_model
        torch.cuda.empty_cache()

    summarise_outer_metrics(args.output_dir)
    print(f"Finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
