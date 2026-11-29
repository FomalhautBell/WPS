#!/usr/bin/env python3
"""Evaluate MLP-DeepSets, DAG-GNN, DAG-KNN and DAG-Ridge identically.

All models use the same grouped outer folds, fold-local continuous Y=1-lfdr
targets and hard-threshold-free soft PR metrics. Hyperparameters are fixed.
The already completed MLP-DeepSets OOF predictions are reused byte-for-byte.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv

import train_soft_lfdr_dag_deepsets as core


MODELS = ("mlp_deepsets", "dag_gnn", "dag_knn", "dag_ridge", "marginal")


@dataclass(frozen=True)
class ComparisonConfig:
    knn_neighbors: int = 64
    ridge_alpha: float = 10.0
    gnn_hidden_dim: int = 128
    gnn_latent_dim: int = 96
    gnn_dropout: float = 0.10
    gnn_epochs: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    soft_positive_weight: float = 6.0
    listwise_weight: float = 0.10
    gradient_clip: float = 5.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    p.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    p.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    p.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    p.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    p.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--mlp-result-dir", type=Path, default=Path("results/soft_lfdr_dag_deepsets_fixed_v1"))
    p.add_argument("--output-dir", type=Path, default=Path("results/soft_lfdr_four_models_fixed_v1"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--gnn-epochs", type=int, default=ComparisonConfig.gnn_epochs)
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def annotation_matrix(
    genes: Sequence[str], assignments: dict[str, dict[str, float]],
) -> tuple[sparse.csr_matrix, list[str]]:
    terms = sorted({term for mapping in assignments.values() for term in mapping})
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    term_to_col = {term: i for i, term in enumerate(terms)}
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for gene, mapping in assignments.items():
        row = gene_to_row.get(gene)
        if row is None:
            continue
        for term, value in mapping.items():
            rows.append(row); cols.append(term_to_col[term]); values.append(value)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(genes), len(terms)), dtype=np.float32)
    df = np.asarray((matrix > 0).sum(axis=0)).ravel()
    ic = np.log((len(genes) + 1.0) / (df + 1.0)).astype(np.float32)
    matrix = matrix.multiply(ic).tocsr()
    norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = (sparse.diags(1.0 / np.maximum(norm, 1e-8)) @ matrix).tocsr()
    return matrix, terms


def term_dag_edges(args: argparse.Namespace, term_to_col: dict[str, int]) -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()

    def add(child: str, parent: str) -> None:
        if child in term_to_col and parent in term_to_col and child != parent:
            edges.add((term_to_col[child], term_to_col[parent]))

    go_parents, obsolete = core.parse_obo(args.go_obo)
    for child, parents in go_parents.items():
        if child in obsolete:
            continue
        for parent in parents:
            add(f"go:{child}", f"go:{parent}")

    levels = pd.read_csv(args.wormpath_levels, sep="\t", dtype=str).fillna("")
    for row in levels.itertuples(index=False, name=None):
        tokens = [f"wormpath:L{i + 1}:{str(value).strip()}" for i, value in enumerate(row)]
        for child, parent in zip(tokens[:0:-1], tokens[-2::-1]):
            add(child, parent)

    for path in sorted(args.wormcat_dir.glob("*/rgs_and_categories.csv")):
        tissue = path.parent.name
        frame = pd.read_csv(path, dtype=str).fillna("")
        for _, row in frame.iterrows():
            chain = []
            for level in (1, 2, 3):
                value = str(row.get(f"Category.{level}", "")).strip()
                if value:
                    chain.append(f"wormcat:{tissue}:L{level}:{value}")
            for child, parent in zip(chain[:0:-1], chain[-2::-1]):
                add(child, parent)
    return sorted(edges)


def build_pyg_graph(
    matrix: sparse.csr_matrix, embedding: np.ndarray, terms: Sequence[str], args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    n_genes, n_terms = matrix.shape
    term_mass = np.asarray(matrix.sum(axis=0)).ravel()
    term_features = np.asarray(matrix.T @ embedding) / np.maximum(term_mass[:, None], 1e-8)
    node_features = np.concatenate((embedding, term_features.astype(np.float32)), axis=0)
    coo = matrix.tocoo()
    gene_nodes = coo.row.astype(np.int64)
    term_nodes = coo.col.astype(np.int64) + n_genes
    source = np.concatenate((gene_nodes, term_nodes))
    target = np.concatenate((term_nodes, gene_nodes))
    weights = np.concatenate((coo.data, coo.data)).astype(np.float32)
    term_map = {term: i for i, term in enumerate(terms)}
    hierarchy = term_dag_edges(args, term_map)
    if hierarchy:
        child = np.asarray([edge[0] + n_genes for edge in hierarchy], dtype=np.int64)
        parent = np.asarray([edge[1] + n_genes for edge in hierarchy], dtype=np.int64)
        source = np.concatenate((source, child, parent))
        target = np.concatenate((target, parent, child))
        weights = np.concatenate((weights, np.ones(2 * len(hierarchy), dtype=np.float32)))
    edge_index = torch.as_tensor(np.stack((source, target)), dtype=torch.long)
    edge_weight = torch.as_tensor(weights, dtype=torch.float32)
    report = {
        "gene_nodes": n_genes, "term_nodes": n_terms,
        "bidirectional_gene_term_edges": int(2 * coo.nnz),
        "bidirectional_term_dag_edges": int(2 * len(hierarchy)),
        "total_edges_before_self_loops": int(len(weights)),
    }
    return torch.as_tensor(node_features, dtype=torch.float32), edge_index, edge_weight, report


def group_mean_targets(
    y: np.ndarray, row_groups: Sequence[str], group_order: Sequence[str],
) -> np.ndarray:
    positions: dict[str, list[int]] = defaultdict(list)
    for i, group in enumerate(row_groups):
        positions[group].append(i)
    return np.stack([np.asarray(y[positions[group]]).mean(axis=0) for group in group_order]).astype(np.float32)


def predict_knn(
    y_train: np.ndarray, train_groups_by_row: Sequence[str], test_groups_by_row: Sequence[str],
    gene_matrix: sparse.csr_matrix, gene_to_row: dict[str, int], k: int,
) -> np.ndarray:
    train_groups = sorted(set(train_groups_by_row))
    test_groups = sorted(set(test_groups_by_row))
    train_y = group_mean_targets(y_train, train_groups_by_row, train_groups)
    train_gene_rows = [gene_to_row[group] for group in train_groups]
    test_gene_rows = [gene_to_row[group] for group in test_groups]
    similarities = (gene_matrix[test_gene_rows] @ gene_matrix[train_gene_rows].T).toarray().astype(np.float32)
    kk = min(k, len(train_groups))
    nearest = np.argpartition(similarities, -kk, axis=1)[:, -kk:]
    weights = np.take_along_axis(similarities, nearest, axis=1)
    group_scores: dict[str, np.ndarray] = {}
    marginal = train_y.mean(axis=0)
    for i, group in enumerate(test_groups):
        denominator = float(weights[i].sum())
        if denominator <= 1e-12:
            group_scores[group] = marginal
        else:
            group_scores[group] = (weights[i, :, None] * train_y[nearest[i]]).sum(axis=0) / denominator
    return np.stack([group_scores[group] for group in test_groups_by_row]).astype(np.float32)


def predict_ridge(
    y_train: np.ndarray, train_embedding: np.ndarray, test_embedding: np.ndarray, alpha: float,
) -> np.ndarray:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_embedding)
    x_test = scaler.transform(test_embedding)
    model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    model.fit(x_train, np.asarray(y_train))
    return model.predict(x_test).astype(np.float32)


class DagGcnMatrixPredictor(nn.Module):
    def __init__(self, input_dim: int, n_readouts: int, marginal: np.ndarray, config: ComparisonConfig) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_dim, config.gnn_hidden_dim, cached=True, normalize=True)
        self.conv2 = GCNConv(config.gnn_hidden_dim, config.gnn_latent_dim, cached=True, normalize=True)
        self.skip = nn.Linear(input_dim, config.gnn_latent_dim, bias=False)
        self.condition_projection = nn.Sequential(nn.Linear(config.gnn_latent_dim, config.gnn_latent_dim), nn.GELU())
        self.readout_projection = nn.Sequential(nn.Linear(config.gnn_latent_dim, config.gnn_latent_dim), nn.GELU())
        self.condition_bias = nn.Sequential(nn.Linear(config.gnn_latent_dim, 32), nn.GELU(), nn.Linear(32, 1))
        initial = np.log(np.clip(marginal, 1e-5, 1 - 1e-5) / np.clip(1 - marginal, 1e-5, 1))
        self.readout_bias = nn.Parameter(torch.as_tensor(initial, dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float32))
        self.dropout = config.gnn_dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.conv1(x, edge_index, edge_weight))
        hidden = F.dropout(hidden, self.dropout, self.training)
        return F.layer_norm(self.conv2(hidden, edge_index, edge_weight) + self.skip(x), (self.skip.out_features,))

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
        condition_nodes: torch.Tensor, readout_nodes: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encode(x, edge_index, edge_weight)
        condition = F.normalize(self.condition_projection(encoded[condition_nodes]), dim=-1)
        readout = F.normalize(self.readout_projection(encoded[readout_nodes]), dim=-1)
        scale = self.log_scale.exp().clamp(max=50)
        return scale * (condition @ readout.T) + self.condition_bias(condition) + self.readout_bias[None, :]


def fit_predict_gnn(
    y_train_np: np.ndarray, train_condition_nodes: np.ndarray, test_condition_nodes: np.ndarray,
    readout_nodes_np: np.ndarray, node_x_cpu: torch.Tensor, edge_index_cpu: torch.Tensor,
    edge_weight_cpu: torch.Tensor, config: ComparisonConfig, seed: int, device: torch.device,
) -> tuple[np.ndarray, DagGcnMatrixPredictor, list[dict[str, float]]]:
    core.set_seed(seed)
    x = node_x_cpu.to(device)
    edge_index = edge_index_cpu.to(device)
    edge_weight = edge_weight_cpu.to(device)
    train_nodes = torch.as_tensor(train_condition_nodes, device=device, dtype=torch.long)
    test_nodes = torch.as_tensor(test_condition_nodes, device=device, dtype=torch.long)
    readout_nodes = torch.as_tensor(readout_nodes_np, device=device, dtype=torch.long)
    y = torch.as_tensor(np.array(y_train_np, dtype=np.float32, copy=True), device=device)
    cfg = ComparisonConfig(**{**config.__dict__})
    model = DagGcnMatrixPredictor(x.shape[1], y.shape[1], y.mean(0).cpu().numpy(), cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history: list[dict[str, float]] = []
    for epoch in range(1, cfg.gnn_epochs + 1):
        started = time.time()
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits = model(x, edge_index, edge_weight, train_nodes, readout_nodes)
        raw_bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        weights = 1.0 + (cfg.soft_positive_weight - 1.0) * y
        bce = (raw_bce * weights).mean()
        mass = y.sum(1).clamp_min(1e-6)
        distribution = y / mass[:, None]
        rank_loss = -(distribution * F.log_softmax(logits, dim=1)).sum(1).mean() / math.log(y.shape[1])
        loss = bce + cfg.listwise_weight * rank_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        optimizer.step()
        history.append({
            "epoch": float(epoch), "loss": float(loss.detach()), "weighted_soft_bce": float(bce.detach()),
            "normalized_listwise_loss": float(rank_loss.detach()), "seconds": time.time() - started,
        })
        print(json.dumps({"gnn": history[-1]}), flush=True)
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_weight, test_nodes, readout_nodes)
        scores = torch.sigmoid(logits).float().cpu().numpy()
    return scores, model, history


def completed_fold_scores(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    saved = np.load(path, allow_pickle=False)
    required = {"test_rows", *MODELS}
    if not required.issubset(saved.files):
        return None
    return {key: saved[key] for key in required}


def main() -> None:
    args = parse_args()
    config = ComparisonConfig(gnn_epochs=args.gnn_epochs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fixed_config.json").write_text(json.dumps(config.__dict__, indent=2) + "\n")
    conditions, readouts = core.load_axes(args.sparse_matrix)
    genes = sorted(set(conditions).union(readouts))
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    dag_config = core.FixedConfig()
    embedding, dag_report = core.build_or_load_embedding(genes, args, dag_config)
    assignments, _ = core.build_dag_assignments(args, dag_config)
    gene_term, terms = annotation_matrix(genes, assignments)
    node_x, edge_index, edge_weight, graph_report = build_pyg_graph(gene_term, embedding, terms, args)
    (args.output_dir / "gnn_graph_report.json").write_text(json.dumps(graph_report, indent=2) + "\n")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    condition_gene_nodes = np.asarray([gene_to_row[g] for g in conditions], dtype=np.int64)
    readout_gene_nodes = np.asarray([gene_to_row[g] for g in readouts], dtype=np.int64)
    print(json.dumps({"device": str(device), "dag": dag_report["combined"], "graph": graph_report}), flush=True)

    fold_metric_rows: list[dict[str, float | str]] = []
    rows_by_fold: list[np.ndarray] = []
    y_by_fold: list[np.ndarray] = []
    scores_by_model: dict[str, list[np.ndarray]] = {model: [] for model in MODELS}
    for fold in args.folds:
        fold_dir = args.output_dir / f"repeat_{args.repeat}" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        score_path = fold_dir / "scores.npz"
        cached = completed_fold_scores(score_path) if args.resume else None
        split = json.loads((args.legacy_root / "final_merged" / "splits" / f"repeat_{args.repeat}" / f"fold_{fold}.json").read_text())
        train_rows = core.rows_for_groups(conditions, split["outer_train_groups"])
        test_rows = core.rows_for_groups(conditions, split["test_groups"])
        cache_dir = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets"
        y_train = core.load_soft_cache(cache_dir / f"r{args.repeat}_f{fold}_outer_train.float32.bin", len(train_rows), len(readouts))
        y_test = core.load_soft_cache(cache_dir / f"r{args.repeat}_f{fold}_outer_test.float32.bin", len(test_rows), len(readouts))
        if cached is None:
            mlp_saved = np.load(args.mlp_result_dir / f"repeat_{args.repeat}" / f"fold_{fold}" / "oof_scores.npz")
            if not np.array_equal(mlp_saved["test_rows"], test_rows):
                raise RuntimeError(f"Fold {fold}: MLP OOF rows do not match the shared split.")
            fold_scores: dict[str, np.ndarray] = {
                "mlp_deepsets": mlp_saved["scores"].astype(np.float32),
                "marginal": np.broadcast_to(mlp_saved["marginal_readout_scores"], (len(test_rows), len(readouts))).copy(),
            }
            train_groups = [conditions[i] for i in train_rows]
            test_groups = [conditions[i] for i in test_rows]
            fold_scores["dag_knn"] = predict_knn(
                y_train, train_groups, test_groups, gene_term, gene_to_row, config.knn_neighbors,
            )
            fold_scores["dag_ridge"] = predict_ridge(
                y_train, embedding[condition_gene_nodes[train_rows]], embedding[condition_gene_nodes[test_rows]], config.ridge_alpha,
            )
            gnn_scores, gnn_model, history = fit_predict_gnn(
                y_train, condition_gene_nodes[train_rows], condition_gene_nodes[test_rows], readout_gene_nodes,
                node_x, edge_index, edge_weight, config, core.stable_seed(args.seed, args.repeat, fold), device,
            )
            fold_scores["dag_gnn"] = gnn_scores
            torch.save({"state_dict": gnn_model.state_dict(), "config": config.__dict__}, fold_dir / "dag_gnn.pt")
            (fold_dir / "dag_gnn_history.json").write_text(json.dumps(history, indent=2) + "\n")
            np.savez_compressed(score_path, test_rows=test_rows, **fold_scores)
            del gnn_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            test_rows = cached.pop("test_rows").astype(np.int64)
            fold_scores = cached

        for model in MODELS:
            metrics, _ = core.generalized_soft_metrics(np.asarray(y_test), fold_scores[model], (10, 50, 100, 250, 500))
            fold_metric_rows.append({"repeat": args.repeat, "fold": fold, "model": model, **metrics})
            scores_by_model[model].append(fold_scores[model].astype(np.float32))
        rows_by_fold.append(test_rows)
        y_by_fold.append(np.asarray(y_test))
        print(json.dumps({"fold_done": fold}), flush=True)

    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    oof_rows = np.concatenate(rows_by_fold)
    oof_y = np.concatenate(y_by_fold)
    order = np.argsort(oof_rows)
    oof_rows = oof_rows[order]
    oof_y = oof_y[order]
    if len(np.unique(oof_rows)) != len(oof_rows):
        raise RuntimeError("OOF experiment rows are duplicated.")
    exact_rows: list[dict[str, float | str]] = []
    for model in MODELS:
        scores = np.concatenate(scores_by_model[model])[order]
        metrics, per_condition = core.generalized_soft_metrics(oof_y, scores, (10, 50, 100, 250, 500))
        exact_rows.append({"model": model, **metrics})
        per_condition.insert(0, "condition_wbid", [conditions[i] for i in oof_rows])
        per_condition.insert(1, "global_row", oof_rows)
        per_condition.to_csv(args.output_dir / f"oof_per_condition_{model}.csv", index=False)
        core.pooled_pr_curve(oof_y, scores, points=2001).assign(model=model).to_csv(
            args.output_dir / f"oof_soft_pr_{model}.csv", index=False,
        )
        np.savez_compressed(args.output_dir / f"oof_scores_{model}.npz", rows=oof_rows, scores=scores)
    exact = pd.DataFrame(exact_rows)
    exact.to_csv(args.output_dir / "oof_exact_metrics.csv", index=False)
    (args.output_dir / "oof_exact_metrics.json").write_text(
        json.dumps({row["model"]: {k: v for k, v in row.items() if k != "model"} for row in exact_rows}, indent=2, allow_nan=True) + "\n"
    )
    print(exact[["model", "soft_ap", "pooled_soft_ap", "soft_recall_at_100", "soft_recall_at_500"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
