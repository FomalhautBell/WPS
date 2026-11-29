#!/usr/bin/env python3
"""Leakage-safe modular/low-rank soft-lfdr experiment.

This experiment keeps the saved RNAi-group outer/inner splits and the fold-local
soft targets, then evaluates four model families:

* condition KNN and a bilateral condition/readout kernel smoother;
* DAG Ridge with alpha selected on the inner validation fold;
* DAG DeepSets with fold-local readout SVD/profile factors;
* DAG GNN with the same factors and many optimizer steps per epoch.

Every response-derived object (readout correlation kernel, SVD factors and a
target gene's own response-column profile) is constructed from the applicable
training partition only.  The held-out response row is never an input.  The
identity rule ``perturbation gene == readout gene`` is applied after prediction
by assigning score 1.0.  Duplicate RNAi columns are also evaluated as an oracle
leave-one-replicate-out test--retest ceiling.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.extmath import randomized_svd

import evaluate_esm_fusion_soft_lfdr as fusion
import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


FINAL_MODELS = ("knn_bilateral", "ridge", "mlp_svd_profile", "gnn_svd_profile")
ALL_MODELS = (
    "knn_one_sided", "knn_bilateral", "ridge",
    "mlp_base", "mlp_svd_profile", "gnn_base", "gnn_svd_profile", "marginal",
)


@dataclass(frozen=True)
class ExperimentConfig:
    condition_neighbors: tuple[int, ...] = (8, 16, 32, 64, 128)
    readout_neighbors: tuple[int, ...] = (4, 8, 16, 32, 64)
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    readout_rank: int = 32
    mlp_max_epochs: int = 20
    mlp_min_epochs: int = 4
    mlp_patience: int = 4
    gnn_max_epochs: int = 30
    gnn_min_epochs: int = 5
    gnn_patience: int = 5
    gnn_condition_batch: int = 64
    seed: int = 20260902


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    p.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    p.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    p.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    p.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    p.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--base-result-dir", type=Path, default=Path("results/soft_lfdr_four_models_fixed_v1"))
    p.add_argument("--output-dir", type=Path, default=Path("results/modular_lowrank_soft_lfdr_v1"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--readout-rank", type=int, default=ExperimentConfig.readout_rank)
    p.add_argument("--mlp-max-epochs", type=int, default=ExperimentConfig.mlp_max_epochs)
    p.add_argument("--gnn-max-epochs", type=int, default=ExperimentConfig.gnn_max_epochs)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Use one fold and short neural schedules.")
    return p.parse_args()


def load_original_values(path: Path) -> np.ndarray:
    values = pd.read_csv(path, index_col=0).to_numpy(dtype=np.float32).T
    if not np.isfinite(values).all():
        raise ValueError("The original sparse matrix contains non-finite values.")
    return values


def cache_path(args: argparse.Namespace, fold: int, partition: str) -> Path:
    return (
        args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets"
        / f"r{args.repeat}_f{fold}_{partition}.float32.bin"
    )


def load_partition(args: argparse.Namespace, fold: int, partition: str, n_rows: int, n_readouts: int) -> np.ndarray:
    return np.asarray(core.load_soft_cache(cache_path(args, fold, partition), n_rows, n_readouts))


def apply_self_rule(
    scores: np.ndarray, row_indices: np.ndarray, conditions: Sequence[str], readout_index: dict[str, int],
) -> np.ndarray:
    result = np.clip(np.asarray(scores, dtype=np.float32), 0.0, 1.0).copy()
    for local, row in enumerate(row_indices):
        readout = readout_index.get(conditions[int(row)])
        if readout is not None:
            result[local, readout] = 1.0
    return result


def metric_bundle(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    metrics, _ = core.generalized_soft_metrics(y, score, (10, 50, 100, 250, 500))
    return metrics


def validation_value(y: np.ndarray, score: np.ndarray) -> float:
    return float(metric_bundle(y, score)["soft_ap"])


def group_similarity(
    train_groups_by_row: Sequence[str], requested_groups_by_row: Sequence[str],
    gene_to_row: dict[str, int], dag_matrix,
) -> tuple[np.ndarray, list[str], list[str]]:
    train_groups = sorted(set(train_groups_by_row))
    requested_groups = sorted(set(requested_groups_by_row))
    train_nodes = [gene_to_row[g] for g in train_groups]
    requested_nodes = [gene_to_row[g] for g in requested_groups]
    similarity = (dag_matrix[requested_nodes] @ dag_matrix[train_nodes].T).toarray().astype(np.float32)
    return similarity, train_groups, requested_groups


def condition_knn_scores(
    similarity: np.ndarray, y_train: np.ndarray, train_groups_by_row: Sequence[str],
    requested_groups_by_row: Sequence[str], k: int,
) -> np.ndarray:
    return fusion.knn_from_similarity(similarity, y_train, train_groups_by_row, requested_groups_by_row, k)


def readout_correlation_neighbors(
    y_train: np.ndarray, max_neighbors: int, device: torch.device, block: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Top positive Pearson-correlation neighbours for every target readout.

    Returned arrays are [target_readout, neighbour_rank].  The self readout is
    explicitly assigned correlation one, including constant/zero columns.
    """
    y = torch.as_tensor(np.asarray(y_train, dtype=np.float32), device=device)
    y = y - y.mean(0, keepdim=True)
    norms = torch.linalg.vector_norm(y, dim=0)
    z = y / norms.clamp_min(1e-8)
    n_readouts = y.shape[1]
    k = min(max_neighbors, n_readouts)
    all_idx = np.empty((n_readouts, k), dtype=np.int32)
    all_val = np.empty((n_readouts, k), dtype=np.float32)
    for start in range(0, n_readouts, block):
        stop = min(start + block, n_readouts)
        corr = (z.T @ z[:, start:stop]).clamp_min_(0)
        local = torch.arange(stop - start, device=device)
        corr[torch.arange(start, stop, device=device), local] = 1.0
        values, indices = torch.topk(corr, k=k, dim=0, largest=True, sorted=True)
        all_idx[start:stop] = indices.T.cpu().numpy().astype(np.int32)
        all_val[start:stop] = values.T.cpu().numpy().astype(np.float32)
        del corr, values, indices
    report = {
        "constant_readout_columns": int((norms <= 1e-8).sum().item()),
        "mean_top_nonself_positive_correlation": float(all_val[:, 1:].mean()) if k > 1 else 0.0,
        "max_neighbors_materialized": int(k),
    }
    del y, z, norms
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return all_idx, all_val, report


def right_kernel_smooth(
    left_scores: np.ndarray, neighbor_idx: np.ndarray, neighbor_weight: np.ndarray,
    k: int, block: int = 512,
) -> np.ndarray:
    output = np.empty_like(left_scores, dtype=np.float32)
    kk = min(k, neighbor_idx.shape[1])
    for start in range(0, left_scores.shape[1], block):
        stop = min(start + block, left_scores.shape[1])
        idx = neighbor_idx[start:stop, :kk]
        weight = neighbor_weight[start:stop, :kk]
        weight = weight / np.maximum(weight.sum(1, keepdims=True), 1e-8)
        # gathered: conditions x target-readouts-in-block x source-neighbours
        gathered = left_scores[:, idx]
        output[:, start:stop] = np.einsum("btk,tk->bt", gathered, weight, optimize=True)
    return output


def select_kernel_config(
    y_train: np.ndarray, y_val: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
    conditions: Sequence[str], gene_to_row: dict[str, int], dag_matrix,
    readout_index: dict[str, int], config: ExperimentConfig, device: torch.device,
) -> tuple[dict[str, int], dict[str, int], list[dict[str, float | int]], dict[str, float]]:
    train_groups = [conditions[i] for i in train_rows]
    val_groups = [conditions[i] for i in val_rows]
    similarity, _, _ = group_similarity(train_groups, val_groups, gene_to_row, dag_matrix)
    idx, weight, kernel_report = readout_correlation_neighbors(y_train, max(config.readout_neighbors), device)
    search: list[dict[str, float | int]] = []
    best_one = {"k_condition": config.condition_neighbors[0]}
    best_bilateral = {"k_condition": config.condition_neighbors[0], "k_readout": config.readout_neighbors[0]}
    best_one_metric = best_bilateral_metric = -math.inf
    for kc in config.condition_neighbors:
        one = condition_knn_scores(similarity, y_train, train_groups, val_groups, kc)
        one_eval = apply_self_rule(one, val_rows, conditions, readout_index)
        one_metrics = metric_bundle(y_val, one_eval)
        search.append({
            "variant": "one_sided", "k_condition": kc, "k_readout": 0,
            "soft_ap": one_metrics["soft_ap"], "pooled_soft_ap": one_metrics["pooled_soft_ap"],
        })
        if one_metrics["soft_ap"] > best_one_metric:
            best_one_metric = float(one_metrics["soft_ap"]); best_one = {"k_condition": kc}
        for kr in config.readout_neighbors:
            bilateral = right_kernel_smooth(one, idx, weight, kr)
            bilateral_eval = apply_self_rule(bilateral, val_rows, conditions, readout_index)
            metrics = metric_bundle(y_val, bilateral_eval)
            search.append({
                "variant": "bilateral", "k_condition": kc, "k_readout": kr,
                "soft_ap": metrics["soft_ap"], "pooled_soft_ap": metrics["pooled_soft_ap"],
            })
            if metrics["soft_ap"] > best_bilateral_metric:
                best_bilateral_metric = float(metrics["soft_ap"])
                best_bilateral = {"k_condition": kc, "k_readout": kr}
    return best_one, best_bilateral, search, kernel_report


def outer_kernel_predictions(
    y_train: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray, conditions: Sequence[str],
    gene_to_row: dict[str, int], dag_matrix, config_one: dict[str, int], config_bilateral: dict[str, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    train_groups = [conditions[i] for i in train_rows]
    test_groups = [conditions[i] for i in test_rows]
    similarity, _, _ = group_similarity(train_groups, test_groups, gene_to_row, dag_matrix)
    one = condition_knn_scores(similarity, y_train, train_groups, test_groups, config_one["k_condition"])
    left = condition_knn_scores(similarity, y_train, train_groups, test_groups, config_bilateral["k_condition"])
    idx, weight, report = readout_correlation_neighbors(y_train, config_bilateral["k_readout"], device)
    bilateral = right_kernel_smooth(left, idx, weight, config_bilateral["k_readout"])
    return one, bilateral, report


def fold_profile_embedding(
    y_train: np.ndarray, genes: Sequence[str], readouts: Sequence[str], gene_to_row: dict[str, int],
    dag_embedding: np.ndarray, rank: int, seed: int,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    centered = np.asarray(y_train, dtype=np.float32) - np.asarray(y_train, dtype=np.float32).mean(0, keepdims=True)
    usable_rank = min(rank, centered.shape[0] - 1, centered.shape[1] - 1)
    _, singular, vt = randomized_svd(centered, n_components=usable_rank, n_iter=5, random_state=seed)
    factors = vt.T.astype(np.float32)
    factors -= factors.mean(0, keepdims=True)
    factors /= np.maximum(factors.std(0, keepdims=True), 1e-6)
    aux = np.zeros((len(genes), usable_rank + 1), dtype=np.float32)
    for readout_position, gene in enumerate(readouts):
        aux[gene_to_row[gene], :-1] = factors[readout_position]
        aux[gene_to_row[gene], -1] = 1.0
    embedding = np.concatenate((dag_embedding, aux), axis=1).astype(np.float32)
    variance_fraction = float(np.square(singular).sum() / max(float(np.square(centered).sum()), 1e-12))
    return embedding, {
        "rank": int(usable_rank), "centered_training_y_variance_explained": variance_fraction,
        "target_profile_encoding": "right singular-vector coordinates from training Y only",
        "profile_present_genes": int(aux[:, -1].sum()),
    }


def train_mlp_with_validation(
    y_train: np.ndarray, train_rows: np.ndarray, y_val: np.ndarray, val_rows: np.ndarray,
    conditions: Sequence[str], condition_nodes: np.ndarray, readout_nodes: np.ndarray,
    embedding: np.ndarray, config: ExperimentConfig, readout_index: dict[str, int],
    seed: int, device: torch.device,
) -> tuple[int, list[dict[str, float]]]:
    core.set_seed(seed)
    cfg = core.FixedConfig(annotation_rank=embedding.shape[1])
    y = torch.as_tensor(np.array(y_train, dtype=np.float32, copy=True), device=device)
    condition_ann = torch.as_tensor(embedding[condition_nodes[train_rows]], device=device)
    readout_ann = torch.as_tensor(embedding[readout_nodes], device=device)
    groups = [conditions[i] for i in train_rows]
    unique_groups = sorted(set(groups)); group_map = {group: i for i, group in enumerate(unique_groups)}
    inverse = torch.as_tensor([group_map[g] for g in groups], device=device, dtype=torch.long)
    context = core.ResponseContext(y, condition_ann, inverse, len(unique_groups))
    model = core.DagDeepSetsPredictor(cfg, y.shape[1], y.mean(0).cpu().numpy()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    val_ann = torch.as_tensor(embedding[condition_nodes[val_rows]], device=device)
    best_metric = -math.inf; best_epoch = config.mlp_min_epochs; stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, config.mlp_max_epochs + 1):
        model.train(); started = time.time()
        rng = np.random.default_rng(core.stable_seed(seed, epoch))
        condition_order = rng.permutation(y.shape[0]); readout_order = rng.permutation(y.shape[1])
        total_loss = total_pairs = 0.0
        for bs in range(0, len(condition_order), cfg.batch_conditions):
            rows = torch.as_tensor(condition_order[bs:bs + cfg.batch_conditions], device=device, dtype=torch.long)
            for rs in range(0, len(readout_order), cfg.batch_readouts):
                rid = torch.as_tensor(readout_order[rs:rs + cfg.batch_readouts], device=device, dtype=torch.long)
                target = y[rows][:, rid]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(condition_ann[rows], readout_ann[rid], rid, context, inverse[rows])
                    raw_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                    weights = 1.0 + (cfg.soft_positive_weight - 1.0) * target
                    bce = (raw_bce * weights).mean()
                    mass = target.sum(1); valid = mass > 1e-6
                    if valid.any():
                        distribution = target[valid] / mass[valid, None]
                        rank_loss = -(distribution * F.log_softmax(logits[valid], dim=1)).sum(1).mean()
                        rank_loss = rank_loss / math.log(max(2, target.shape[1]))
                    else:
                        rank_loss = logits.sum() * 0
                    loss = bce + cfg.listwise_weight * rank_loss
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip); optimizer.step()
                total_loss += float(loss.detach()) * target.numel(); total_pairs += target.numel()
        val_score = core.predict(model, val_ann, readout_ann, context, cfg.batch_conditions, cfg.batch_readouts)
        val_score = apply_self_rule(val_score, val_rows, conditions, readout_index)
        value = validation_value(y_val, val_score)
        history.append({"epoch": float(epoch), "train_loss": total_loss / total_pairs,
                        "validation_soft_ap": value, "seconds": time.time() - started})
        if epoch >= config.mlp_min_epochs:
            if value > best_metric + 1e-7:
                best_metric = value; best_epoch = epoch; stale = 0
            else:
                stale += 1
            if stale >= config.mlp_patience:
                break
    del model, context, y, condition_ann, readout_ann, val_ann
    if device.type == "cuda": torch.cuda.empty_cache()
    return best_epoch, history


def fit_predict_mlp_outer(
    y_train: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray, conditions: Sequence[str],
    condition_nodes: np.ndarray, readout_nodes: np.ndarray, embedding: np.ndarray,
    epochs: int, seed: int, device: torch.device,
) -> tuple[np.ndarray, dict[str, object]]:
    cfg = core.FixedConfig(annotation_rank=embedding.shape[1], epochs=epochs)
    model, context, history = core.train_fold(
        y_train, embedding[condition_nodes[train_rows]], [conditions[i] for i in train_rows],
        embedding[readout_nodes], cfg, epochs, seed, device, False,
    )
    scores = core.predict(
        model, torch.as_tensor(embedding[condition_nodes[test_rows]], device=device),
        torch.as_tensor(embedding[readout_nodes], device=device), context,
        cfg.batch_conditions, cfg.batch_readouts,
    )
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "config": asdict(cfg), "history": history}
    del model, context
    if device.type == "cuda": torch.cuda.empty_cache()
    return scores, payload


@torch.no_grad()
def predict_gnn_model(
    model: compare.DagGcnMatrixPredictor, node_x: torch.Tensor, edge_index: torch.Tensor,
    edge_weight: torch.Tensor, condition_nodes: np.ndarray, readout_nodes: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    logits = model(
        node_x.to(device), edge_index.to(device), edge_weight.to(device),
        torch.as_tensor(condition_nodes, device=device, dtype=torch.long),
        torch.as_tensor(readout_nodes, device=device, dtype=torch.long),
    )
    return torch.sigmoid(logits).float().cpu().numpy()


def train_gnn_multistep(
    y_train_np: np.ndarray, train_condition_nodes: np.ndarray,
    node_x_cpu: torch.Tensor, edge_index_cpu: torch.Tensor, edge_weight_cpu: torch.Tensor,
    readout_nodes_np: np.ndarray, epochs: int, batch_conditions: int, seed: int,
    device: torch.device, y_val: np.ndarray | None = None, val_rows: np.ndarray | None = None,
    val_condition_nodes: np.ndarray | None = None, conditions: Sequence[str] | None = None,
    readout_index: dict[str, int] | None = None, min_epochs: int = 1, patience: int = 10_000,
) -> tuple[compare.DagGcnMatrixPredictor, int, list[dict[str, float]]]:
    core.set_seed(seed)
    cfg = compare.ComparisonConfig(gnn_epochs=epochs)
    x = node_x_cpu.to(device); edge_index = edge_index_cpu.to(device); edge_weight = edge_weight_cpu.to(device)
    train_nodes = torch.as_tensor(train_condition_nodes, device=device, dtype=torch.long)
    readout_nodes = torch.as_tensor(readout_nodes_np, device=device, dtype=torch.long)
    y = torch.as_tensor(np.array(y_train_np, dtype=np.float32, copy=True), device=device)
    model = compare.DagGcnMatrixPredictor(x.shape[1], y.shape[1], y.mean(0).cpu().numpy(), cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_metric = -math.inf; best_epoch = min_epochs; best_state = None; stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        started = time.time(); model.train()
        order = np.random.default_rng(core.stable_seed(seed, epoch)).permutation(len(train_nodes))
        total_loss = total_pairs = 0.0; steps = 0
        for start in range(0, len(order), batch_conditions):
            rows = torch.as_tensor(order[start:start + batch_conditions], device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, edge_index, edge_weight, train_nodes[rows], readout_nodes)
            target = y[rows]
            raw_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            weights = 1.0 + (cfg.soft_positive_weight - 1.0) * target
            bce = (raw_bce * weights).mean()
            mass = target.sum(1); valid = mass > 1e-6
            if valid.any():
                distribution = target[valid] / mass[valid, None]
                rank_loss = -(distribution * F.log_softmax(logits[valid], dim=1)).sum(1).mean()
                rank_loss = rank_loss / math.log(target.shape[1])
            else:
                rank_loss = logits.sum() * 0
            loss = bce + cfg.listwise_weight * rank_loss
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip); optimizer.step()
            total_loss += float(loss.detach()) * target.numel(); total_pairs += target.numel(); steps += 1
        event = {"epoch": float(epoch), "optimizer_steps": float(steps),
                 "train_loss": total_loss / total_pairs, "seconds": time.time() - started}
        if y_val is not None:
            assert val_rows is not None and val_condition_nodes is not None
            assert conditions is not None and readout_index is not None
            val_score = predict_gnn_model(model, node_x_cpu, edge_index_cpu, edge_weight_cpu,
                                          val_condition_nodes, readout_nodes_np, device)
            val_score = apply_self_rule(val_score, val_rows, conditions, readout_index)
            value = validation_value(y_val, val_score); event["validation_soft_ap"] = value
            if epoch >= min_epochs:
                if value > best_metric + 1e-7:
                    best_metric = value; best_epoch = epoch; stale = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= patience:
                    history.append(event); break
        history.append(event)
    if best_state is not None:
        model.load_state_dict(best_state)
    elif y_val is None:
        best_epoch = epochs
    del y, x, edge_index, edge_weight, train_nodes, readout_nodes
    if device.type == "cuda": torch.cuda.empty_cache()
    return model, best_epoch, history


def inner_select_gnn(
    y_train: np.ndarray, train_rows: np.ndarray, y_val: np.ndarray, val_rows: np.ndarray,
    conditions: Sequence[str], condition_nodes: np.ndarray, readout_nodes: np.ndarray,
    graph: tuple[torch.Tensor, torch.Tensor, torch.Tensor], config: ExperimentConfig,
    readout_index: dict[str, int], seed: int, device: torch.device,
) -> tuple[int, list[dict[str, float]]]:
    x, edge_index, edge_weight = graph
    model, best_epoch, history = train_gnn_multistep(
        y_train, condition_nodes[train_rows], x, edge_index, edge_weight, readout_nodes,
        config.gnn_max_epochs, config.gnn_condition_batch, seed, device,
        y_val=y_val, val_rows=val_rows, val_condition_nodes=condition_nodes[val_rows],
        conditions=conditions, readout_index=readout_index,
        min_epochs=config.gnn_min_epochs, patience=config.gnn_patience,
    )
    del model
    if device.type == "cuda": torch.cuda.empty_cache()
    return best_epoch, history


def fit_predict_gnn_outer(
    y_train: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray,
    condition_nodes: np.ndarray, readout_nodes: np.ndarray,
    graph: tuple[torch.Tensor, torch.Tensor, torch.Tensor], epochs: int,
    config: ExperimentConfig, seed: int, device: torch.device,
) -> tuple[np.ndarray, dict[str, object]]:
    x, edge_index, edge_weight = graph
    model, _, history = train_gnn_multistep(
        y_train, condition_nodes[train_rows], x, edge_index, edge_weight, readout_nodes,
        epochs, config.gnn_condition_batch, seed, device,
    )
    scores = predict_gnn_model(model, x, edge_index, edge_weight, condition_nodes[test_rows], readout_nodes, device)
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "epochs": epochs, "history": history}
    del model
    if device.type == "cuda": torch.cuda.empty_cache()
    return scores, payload


def select_ridge_alpha(
    y_train: np.ndarray, y_val: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
    condition_nodes: np.ndarray, dag_embedding: np.ndarray, alphas: Sequence[float],
    conditions: Sequence[str], readout_index: dict[str, int],
) -> tuple[float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []; best_alpha = float(alphas[0]); best = -math.inf
    for alpha in alphas:
        score = compare.predict_ridge(
            y_train, dag_embedding[condition_nodes[train_rows]], dag_embedding[condition_nodes[val_rows]], alpha,
        )
        score = apply_self_rule(score, val_rows, conditions, readout_index)
        metrics = metric_bundle(y_val, score)
        rows.append({"alpha": float(alpha), "soft_ap": metrics["soft_ap"],
                     "pooled_soft_ap": metrics["pooled_soft_ap"]})
        if metrics["soft_ap"] > best:
            best = float(metrics["soft_ap"]); best_alpha = float(alpha)
    return best_alpha, rows


def repeated_condition_ceiling(
    fold: int, test_rows: np.ndarray, y_test: np.ndarray, conditions: Sequence[str],
) -> tuple[list[dict[str, float | int | str]], list[np.ndarray], list[np.ndarray], list[int]]:
    local_by_group: dict[str, list[int]] = defaultdict(list)
    for local, row in enumerate(test_rows): local_by_group[conditions[int(row)]].append(local)
    records: list[dict[str, float | int | str]] = []
    targets: list[np.ndarray] = []; scores: list[np.ndarray] = []; global_rows: list[int] = []
    for group, positions in local_by_group.items():
        if len(positions) < 2: continue
        for target_local in positions:
            source = [p for p in positions if p != target_local]
            prediction = y_test[source].mean(0)
            target = y_test[target_local]
            metrics = metric_bundle(target[None, :], prediction[None, :])
            records.append({
                "fold": fold, "condition_wbid": group, "target_global_row": int(test_rows[target_local]),
                "n_other_replicates": len(source), "soft_ap": metrics["soft_ap"],
                "soft_recall_at_100": metrics["soft_recall_at_100"],
                "soft_recall_at_500": metrics["soft_recall_at_500"],
            })
            targets.append(target); scores.append(prediction); global_rows.append(int(test_rows[target_local]))
    return records, targets, scores, global_rows


def score_cache_valid(path: Path, n_test: int, n_readouts: int) -> bool:
    if not path.exists(): return False
    saved = np.load(path, allow_pickle=False)
    return {"test_rows", *ALL_MODELS}.issubset(saved.files) and all(
        saved[name].shape == (n_test, n_readouts) for name in ALL_MODELS
    )


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        readout_rank=args.readout_rank,
        mlp_max_epochs=(5 if args.smoke else args.mlp_max_epochs),
        mlp_min_epochs=(2 if args.smoke else ExperimentConfig.mlp_min_epochs),
        mlp_patience=(2 if args.smoke else ExperimentConfig.mlp_patience),
        gnn_max_epochs=(6 if args.smoke else args.gnn_max_epochs),
        gnn_min_epochs=(2 if args.smoke else ExperimentConfig.gnn_min_epochs),
        gnn_patience=(2 if args.smoke else ExperimentConfig.gnn_patience),
    )
    folds = [args.folds[0]] if args.smoke else args.folds
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fixed_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    conditions, readouts = core.load_axes(args.sparse_matrix)
    original_values = load_original_values(args.sparse_matrix)
    if original_values.shape != (len(conditions), len(readouts)):
        raise RuntimeError("Original matrix axes do not match load_axes().")
    genes = sorted(set(conditions).union(readouts)); gene_to_row = {gene: i for i, gene in enumerate(genes)}
    readout_index = {gene: i for i, gene in enumerate(readouts)}
    condition_nodes = np.asarray([gene_to_row[g] for g in conditions], dtype=np.int64)
    readout_nodes = np.asarray([gene_to_row[g] for g in readouts], dtype=np.int64)
    dag_args = argparse.Namespace(**vars(args)); dag_args.output_dir = args.base_result_dir; dag_args.rebuild_embedding = False
    dag_config = core.FixedConfig()
    dag_embedding, dag_report = core.build_or_load_embedding(genes, dag_args, dag_config)
    assignments, _ = core.build_dag_assignments(args, dag_config)
    dag_matrix, terms = compare.annotation_matrix(genes, assignments)
    base_graph_full = compare.build_pyg_graph(dag_matrix, dag_embedding, terms, args)
    base_graph = base_graph_full[:3]
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    duplicate_groups = {g: conditions.count(g) for g in sorted(set(conditions)) if conditions.count(g) > 1}
    data_report = {
        "conditions": len(conditions), "unique_condition_genes": len(set(conditions)),
        "readouts": len(readouts), "duplicate_condition_groups": len(duplicate_groups),
        "extra_duplicate_experiment_columns": int(sum(v - 1 for v in duplicate_groups.values())),
        "duplicate_group_sizes": duplicate_groups,
        "condition_genes_with_response_column": int(sum(g in readout_index for g in set(conditions))),
        "original_nonzero_rate": float((original_values != 0).mean()),
        "dag": dag_report["combined"], "base_graph": base_graph_full[3], "device": str(device),
        "leakage_policy": "all response kernels/SVD/profile features use only the relevant train partition",
    }
    (args.output_dir / "data_report.json").write_text(json.dumps(data_report, indent=2) + "\n")
    print(json.dumps(data_report), flush=True)

    fold_metric_rows: list[dict[str, float | int | str]] = []
    selection_rows: list[dict[str, object]] = []
    profile_reports: list[dict[str, object]] = []
    oof_rows_parts: list[np.ndarray] = []; oof_y_parts: list[np.ndarray] = []
    score_parts: dict[str, list[np.ndarray]] = {m: [] for m in ALL_MODELS}
    ceiling_records: list[dict[str, float | int | str]] = []
    ceiling_y_parts: list[np.ndarray] = []; ceiling_score_parts: list[np.ndarray] = []; ceiling_global_rows: list[int] = []

    for fold in folds:
        fold_dir = args.output_dir / f"repeat_{args.repeat}" / f"fold_{fold}"; fold_dir.mkdir(parents=True, exist_ok=True)
        split = json.loads((args.legacy_root / "final_merged" / "splits" / f"repeat_{args.repeat}" / f"fold_{fold}.json").read_text())
        inner_train_rows = core.rows_for_groups(conditions, split["train_groups"])
        val_rows = core.rows_for_groups(conditions, split["val_groups"])
        outer_train_rows = core.rows_for_groups(conditions, split["outer_train_groups"])
        test_rows = core.rows_for_groups(conditions, split["test_groups"])
        y_inner = load_partition(args, fold, "inner_train", len(inner_train_rows), len(readouts))
        y_val = load_partition(args, fold, "inner_val", len(val_rows), len(readouts))
        y_outer = load_partition(args, fold, "outer_train", len(outer_train_rows), len(readouts))
        y_test = load_partition(args, fold, "outer_test", len(test_rows), len(readouts))
        score_path = fold_dir / "scores.npz"
        if args.resume and score_cache_valid(score_path, len(test_rows), len(readouts)):
            saved = np.load(score_path, allow_pickle=False)
            stored = {model: saved[model].astype(np.float32) for model in ALL_MODELS}
        else:
            started = time.time()
            best_one, best_bilateral, kernel_search, inner_kernel_report = select_kernel_config(
                y_inner, y_val, inner_train_rows, val_rows, conditions, gene_to_row, dag_matrix,
                readout_index, config, device,
            )
            one, bilateral, outer_kernel_report = outer_kernel_predictions(
                y_outer, outer_train_rows, test_rows, conditions, gene_to_row, dag_matrix,
                best_one, best_bilateral, device,
            )
            best_alpha, ridge_search = select_ridge_alpha(
                y_inner, y_val, inner_train_rows, val_rows, condition_nodes, dag_embedding,
                config.ridge_alphas, conditions, readout_index,
            )
            ridge = compare.predict_ridge(
                y_outer, dag_embedding[condition_nodes[outer_train_rows]], dag_embedding[condition_nodes[test_rows]], best_alpha,
            )

            inner_profile, inner_profile_report = fold_profile_embedding(
                y_inner, genes, readouts, gene_to_row, dag_embedding, config.readout_rank,
                core.stable_seed(config.seed, fold, "inner_svd"),
            )
            outer_profile, outer_profile_report = fold_profile_embedding(
                y_outer, genes, readouts, gene_to_row, dag_embedding, config.readout_rank,
                core.stable_seed(config.seed, fold, "outer_svd"),
            )
            inner_profile_graph_full = compare.build_pyg_graph(dag_matrix, inner_profile, terms, args)
            outer_profile_graph_full = compare.build_pyg_graph(dag_matrix, outer_profile, terms, args)
            inner_profile_graph = inner_profile_graph_full[:3]; outer_profile_graph = outer_profile_graph_full[:3]

            neural_scores: dict[str, np.ndarray] = {}; neural_payloads: dict[str, object] = {}
            for view, inner_embedding, outer_embedding in (
                ("base", dag_embedding, dag_embedding), ("svd_profile", inner_profile, outer_profile),
            ):
                # Match seeds across the base and augmented views.  The input
                # dimensionality still differs, but avoid adding an unrelated
                # view-specific randomization to the paired ablation.
                mlp_seed = core.stable_seed(config.seed, fold, "mlp")
                best_mlp_epoch, mlp_selection_history = train_mlp_with_validation(
                    y_inner, inner_train_rows, y_val, val_rows, conditions, condition_nodes, readout_nodes,
                    inner_embedding, config, readout_index, mlp_seed, device,
                )
                mlp_score, mlp_payload = fit_predict_mlp_outer(
                    y_outer, outer_train_rows, test_rows, conditions, condition_nodes, readout_nodes,
                    outer_embedding, best_mlp_epoch, mlp_seed, device,
                )
                neural_scores[f"mlp_{view}"] = mlp_score
                neural_payloads[f"mlp_{view}"] = {
                    **mlp_payload, "selected_epoch": best_mlp_epoch,
                    "inner_selection_history": mlp_selection_history,
                }

                gnn_seed = core.stable_seed(config.seed, fold, "gnn")
                inner_graph = base_graph if view == "base" else inner_profile_graph
                outer_graph = base_graph if view == "base" else outer_profile_graph
                best_gnn_epoch, gnn_selection_history = inner_select_gnn(
                    y_inner, inner_train_rows, y_val, val_rows, conditions, condition_nodes, readout_nodes,
                    inner_graph, config, readout_index, gnn_seed, device,
                )
                gnn_score, gnn_payload = fit_predict_gnn_outer(
                    y_outer, outer_train_rows, test_rows, condition_nodes, readout_nodes,
                    outer_graph, best_gnn_epoch, config, gnn_seed, device,
                )
                neural_scores[f"gnn_{view}"] = gnn_score
                neural_payloads[f"gnn_{view}"] = {
                    **gnn_payload, "selected_epoch": best_gnn_epoch,
                    "inner_selection_history": gnn_selection_history,
                }
                selection_rows.extend([
                    {"fold": fold, "model": f"mlp_{view}", "selected_epoch": best_mlp_epoch,
                     "validation_soft_ap": max(h["validation_soft_ap"] for h in mlp_selection_history)},
                    {"fold": fold, "model": f"gnn_{view}", "selected_epoch": best_gnn_epoch,
                     "validation_soft_ap": max(h["validation_soft_ap"] for h in gnn_selection_history)},
                ])

            stored = {
                "knn_one_sided": apply_self_rule(one, test_rows, conditions, readout_index),
                "knn_bilateral": apply_self_rule(bilateral, test_rows, conditions, readout_index),
                "ridge": apply_self_rule(ridge, test_rows, conditions, readout_index),
                "mlp_base": apply_self_rule(neural_scores["mlp_base"], test_rows, conditions, readout_index),
                "mlp_svd_profile": apply_self_rule(neural_scores["mlp_svd_profile"], test_rows, conditions, readout_index),
                "gnn_base": apply_self_rule(neural_scores["gnn_base"], test_rows, conditions, readout_index),
                "gnn_svd_profile": apply_self_rule(neural_scores["gnn_svd_profile"], test_rows, conditions, readout_index),
                "marginal": apply_self_rule(
                    np.broadcast_to(y_outer.mean(0), (len(test_rows), len(readouts))), test_rows, conditions, readout_index,
                ),
            }
            np.savez_compressed(score_path, test_rows=test_rows, **stored)
            torch.save(neural_payloads, fold_dir / "neural_models.pt")
            pd.DataFrame(kernel_search).to_csv(fold_dir / "kernel_search.csv", index=False)
            pd.DataFrame(ridge_search).to_csv(fold_dir / "ridge_search.csv", index=False)
            (fold_dir / "selected_classical.json").write_text(json.dumps({
                "knn_one_sided": best_one, "knn_bilateral": best_bilateral, "ridge_alpha": best_alpha,
            }, indent=2) + "\n")
            profile_reports.append({
                "fold": fold, "inner_profile": inner_profile_report, "outer_profile": outer_profile_report,
                "inner_readout_kernel": inner_kernel_report, "outer_readout_kernel": outer_kernel_report,
                "inner_profile_graph": inner_profile_graph_full[3], "outer_profile_graph": outer_profile_graph_full[3],
            })
            selection_rows.extend([
                {"fold": fold, "model": "knn_one_sided", **best_one},
                {"fold": fold, "model": "knn_bilateral", **best_bilateral},
                {"fold": fold, "model": "ridge", "alpha": best_alpha},
            ])
            print(json.dumps({"fold": fold, "training_seconds": time.time() - started}), flush=True)

        for model in ALL_MODELS:
            metrics = metric_bundle(y_test, stored[model])
            fold_metric_rows.append({"fold": fold, "model": model, **metrics})
            score_parts[model].append(stored[model])
        records, target_parts, prediction_parts, global_parts = repeated_condition_ceiling(
            fold, test_rows, y_test, conditions,
        )
        ceiling_records.extend(records); ceiling_y_parts.extend(target_parts); ceiling_score_parts.extend(prediction_parts)
        ceiling_global_rows.extend(global_parts)
        oof_rows_parts.append(test_rows); oof_y_parts.append(y_test)
        print(json.dumps({"fold_done": fold}), flush=True)

    pd.DataFrame(fold_metric_rows).to_csv(args.output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(args.output_dir / "selected_hyperparameters.csv", index=False)
    if profile_reports:
        (args.output_dir / "fold_profile_reports.json").write_text(json.dumps(profile_reports, indent=2) + "\n")
    oof_rows = np.concatenate(oof_rows_parts); order = np.argsort(oof_rows)
    oof_rows = oof_rows[order]; oof_y = np.concatenate(oof_y_parts)[order]
    if len(np.unique(oof_rows)) != len(oof_rows): raise RuntimeError("Duplicate OOF experiment rows.")
    exact_rows: list[dict[str, float | str]] = []
    for model in ALL_MODELS:
        scores = np.concatenate(score_parts[model])[order]
        metrics = metric_bundle(oof_y, scores); exact_rows.append({"model": model, **metrics})
        np.savez_compressed(args.output_dir / f"oof_scores_{model}.npz", rows=oof_rows, scores=scores)
        core.pooled_pr_curve(oof_y, scores, points=2001).assign(model=model).to_csv(
            args.output_dir / f"oof_soft_pr_{model}.csv", index=False,
        )
    exact = pd.DataFrame(exact_rows); exact.to_csv(args.output_dir / "oof_exact_metrics.csv", index=False)

    ceiling_frame = pd.DataFrame(ceiling_records)
    ceiling_frame.to_csv(args.output_dir / "test_retest_per_target.csv", index=False)
    if ceiling_y_parts:
        ceiling_y = np.stack(ceiling_y_parts); ceiling_score = np.stack(ceiling_score_parts)
        ceiling_metrics = metric_bundle(ceiling_y, ceiling_score)
        duplicate_rows = np.asarray(ceiling_global_rows, dtype=np.int64)
        row_to_oof = {int(row): i for i, row in enumerate(oof_rows)}
        duplicate_positions = np.asarray([row_to_oof[int(row)] for row in duplicate_rows], dtype=np.int64)
        restricted = {}
        for model in FINAL_MODELS:
            scores = np.concatenate(score_parts[model])[order][duplicate_positions]
            restricted[model] = metric_bundle(oof_y[duplicate_positions], scores)
        ceiling_report = {
            "n_duplicate_groups": len(duplicate_groups), "n_leave_one_replicate_out_targets": len(ceiling_y),
            "oracle_test_retest": ceiling_metrics, "models_on_identical_duplicate_target_subset": restricted,
            "definition": "each replicate Y is predicted by the mean soft-Y of the other replicate(s) of the same RNAi condition",
        }
        (args.output_dir / "test_retest_ceiling.json").write_text(json.dumps(ceiling_report, indent=2) + "\n")
    print(exact[["model", "soft_ap", "pooled_soft_ap", "soft_recall_at_100", "soft_recall_at_500"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
