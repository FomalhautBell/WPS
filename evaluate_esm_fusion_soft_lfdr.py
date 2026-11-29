#!/usr/bin/env python3
"""Fixed ESM-C mean-pool fusion ablations for four soft-lfdr models.

The script evaluates ESM-only, early/kernel fusion and late score fusion for
DAG-KNN, DAG-Ridge, MLP-DeepSets and DAG-GNN.  It runs the same grouped OOF
folds twice: once with all 9,491 readouts, and once after removing the 77
readouts that are exactly zero in every column of the original sparse table.
No hard threshold is used as a training target or evaluation target.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import PCA

import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


ARCHITECTURES = ("knn", "ridge", "mlp", "gnn")
STORED_VARIANTS = tuple(
    f"{view}_{architecture}"
    for architecture in ARCHITECTURES
    for view in ("base", "esm", "fused")
) + ("marginal",)
ALL_VARIANTS = STORED_VARIANTS + tuple(f"late_{architecture}" for architecture in ARCHITECTURES)


@dataclass(frozen=True)
class FusionConfig:
    esm_pca_dim: int = 128
    view_weight: float = 0.50
    knn_neighbors: int = 64
    ridge_alpha: float = 10.0
    mlp_epochs: int = 8
    gnn_epochs: int = 16
    seed: int = 20260902


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    p.add_argument("--esm-db", type=Path, default=Path("esm/worm_esmc600_gene_embeddings.sqlite"))
    p.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    p.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    p.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    p.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    p.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--base-result-dir", type=Path, default=Path("results/soft_lfdr_four_models_fixed_v1"))
    p.add_argument("--output-dir", type=Path, default=Path("results/soft_lfdr_esm_fusion_fixed_v1"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--scenarios", choices=("with_zero", "drop_zero77"), nargs="*", default=["with_zero", "drop_zero77"])
    p.add_argument("--mlp-epochs", type=int, default=FusionConfig.mlp_epochs)
    p.add_argument("--gnn-epochs", type=int, default=FusionConfig.gnn_epochs)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def load_esm_views(
    genes: Sequence[str], db_path: Path, output_dir: Path, config: FusionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    cache = output_dir / "esm_views.npz"
    report_path = output_dir / "esm_embedding_report.json"
    if cache.exists() and report_path.exists():
        saved = np.load(cache, allow_pickle=False)
        if saved["genes"].astype(str).tolist() == list(genes):
            return (
                saved["raw_normalized"].astype(np.float32),
                saved["projected"].astype(np.float32),
                saved["present"].astype(bool),
                json.loads(report_path.read_text()),
            )
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT wbid, embedding_dim, embedding FROM gene_embeddings ORDER BY wbid").fetchall()
    db.close()
    dimensions = {int(row[1]) for row in rows}
    if len(dimensions) != 1:
        raise RuntimeError(f"Mixed ESM dimensions: {dimensions}")
    dimension = dimensions.pop()
    mapping = {str(wbid): np.frombuffer(blob, dtype=np.float32).copy() for wbid, _, blob in rows}
    raw = np.zeros((len(genes), dimension), dtype=np.float32)
    present = np.asarray([gene in mapping for gene in genes], dtype=bool)
    for i, gene in enumerate(genes):
        if present[i]:
            raw[i] = mapping[gene]
    if not np.isfinite(raw[present]).all():
        raise ValueError("ESM embeddings contain non-finite values.")
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    raw_normalized = raw / np.maximum(norm, 1e-8)

    observed = raw[present].astype(np.float64)
    coordinate_mean = observed.mean(axis=0)
    coordinate_sd = observed.std(axis=0)
    standardized = ((observed - coordinate_mean) / np.maximum(coordinate_sd, 1e-8)).astype(np.float32)
    pca = PCA(n_components=config.esm_pca_dim, svd_solver="randomized", iterated_power=7, random_state=config.seed)
    reduced_observed = pca.fit_transform(standardized).astype(np.float32)
    reduced_observed -= reduced_observed.mean(axis=0, keepdims=True)
    reduced_observed /= np.maximum(reduced_observed.std(axis=0, keepdims=True), 1e-6)
    projected = np.zeros((len(genes), config.esm_pca_dim + 1), dtype=np.float32)
    projected[present, :-1] = reduced_observed
    projected[:, -1] = present.astype(np.float32)
    report = {
        "database": str(db_path), "database_embeddings": len(rows), "model_axis_genes": len(genes),
        "covered_model_genes": int(present.sum()), "missing_model_genes": int((~present).sum()),
        "raw_dimension": dimension, "projected_dimension_plus_presence": int(projected.shape[1]),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "raw_preprocessing": "row L2 normalization for cosine KNN",
        "projected_preprocessing": "coordinate z-score over covered genes, randomized PCA, component z-score, explicit presence bit",
    }
    np.savez_compressed(cache, genes=np.asarray(genes), raw_normalized=raw_normalized, projected=projected, present=present)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return raw_normalized, projected, present, report


def grouped_targets(y: np.ndarray, groups_by_row: Sequence[str], ordered_groups: Sequence[str]) -> np.ndarray:
    positions: dict[str, list[int]] = {}
    for i, group in enumerate(groups_by_row):
        positions.setdefault(group, []).append(i)
    return np.stack([np.asarray(y[positions[group]]).mean(axis=0) for group in ordered_groups]).astype(np.float32)


def knn_from_similarity(
    similarity: np.ndarray, train_y: np.ndarray, train_groups_by_row: Sequence[str],
    test_groups_by_row: Sequence[str], k: int,
) -> np.ndarray:
    train_groups = sorted(set(train_groups_by_row))
    test_groups = sorted(set(test_groups_by_row))
    if similarity.shape != (len(test_groups), len(train_groups)):
        raise ValueError("KNN similarity axes are inconsistent with grouped targets.")
    group_y = grouped_targets(train_y, train_groups_by_row, train_groups)
    kk = min(k, len(train_groups))
    nearest = np.argpartition(similarity, -kk, axis=1)[:, -kk:]
    weights = np.take_along_axis(similarity, nearest, axis=1).clip(min=0)
    marginal = group_y.mean(axis=0)
    predictions: dict[str, np.ndarray] = {}
    for i, group in enumerate(test_groups):
        denominator = float(weights[i].sum())
        predictions[group] = marginal if denominator <= 1e-12 else (
            weights[i, :, None] * group_y[nearest[i]]
        ).sum(axis=0) / denominator
    return np.stack([predictions[group] for group in test_groups_by_row]).astype(np.float32)


def knn_views(
    y_train: np.ndarray, train_groups_by_row: Sequence[str], test_groups_by_row: Sequence[str],
    gene_to_row: dict[str, int], dag_matrix: sparse.csr_matrix, esm_raw: np.ndarray,
    config: FusionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_groups = sorted(set(train_groups_by_row)); test_groups = sorted(set(test_groups_by_row))
    train_rows = [gene_to_row[g] for g in train_groups]; test_rows = [gene_to_row[g] for g in test_groups]
    dag_similarity = (dag_matrix[test_rows] @ dag_matrix[train_rows].T).toarray().astype(np.float32)
    esm_similarity = (esm_raw[test_rows] @ esm_raw[train_rows].T).astype(np.float32).clip(min=0)
    fused_similarity = (1 - config.view_weight) * dag_similarity + config.view_weight * esm_similarity
    base = knn_from_similarity(dag_similarity, y_train, train_groups_by_row, test_groups_by_row, config.knn_neighbors)
    esm = knn_from_similarity(esm_similarity, y_train, train_groups_by_row, test_groups_by_row, config.knn_neighbors)
    fused = knn_from_similarity(fused_similarity, y_train, train_groups_by_row, test_groups_by_row, config.knn_neighbors)
    return base, esm, fused


def mlp_fit_predict(
    y_train: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray, conditions: Sequence[str],
    condition_gene_nodes: np.ndarray, readout_gene_nodes: np.ndarray, embedding: np.ndarray,
    seed: int, device: torch.device, epochs: int,
) -> tuple[np.ndarray, dict[str, object]]:
    config = core.FixedConfig(annotation_rank=embedding.shape[1], epochs=epochs)
    model, context, history = core.train_fold(
        y_train, embedding[condition_gene_nodes[train_rows]], [conditions[i] for i in train_rows],
        embedding[readout_gene_nodes], config, epochs, seed, device, False,
    )
    scores = core.predict(
        model, torch.as_tensor(embedding[condition_gene_nodes[test_rows]], device=device),
        torch.as_tensor(embedding[readout_gene_nodes], device=device), context,
        config.batch_conditions, config.batch_readouts,
    )
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": asdict(config), "history": history}
    del model, context
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, payload


def gnn_fit_predict(
    y_train: np.ndarray, train_rows: np.ndarray, test_rows: np.ndarray,
    condition_gene_nodes: np.ndarray, readout_gene_nodes: np.ndarray,
    node_x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
    seed: int, device: torch.device, epochs: int,
) -> tuple[np.ndarray, dict[str, object]]:
    config = compare.ComparisonConfig(gnn_epochs=epochs)
    scores, model, history = compare.fit_predict_gnn(
        y_train, condition_gene_nodes[train_rows], condition_gene_nodes[test_rows], readout_gene_nodes,
        node_x, edge_index, edge_weight, config, seed, device,
    )
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": asdict(config), "history": history}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, payload


def derive_late(stored: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    output = dict(stored)
    for architecture in ARCHITECTURES:
        base = stored[f"base_{architecture}"]
        esm = stored[f"esm_{architecture}"]
        if architecture == "ridge":
            base, esm = np.clip(base, 0, 1), np.clip(esm, 0, 1)
        output[f"late_{architecture}"] = 0.5 * base + 0.5 * esm
    return output


def valid_fold_cache(path: Path, n_test: int, n_readouts: int) -> bool:
    if not path.exists():
        return False
    saved = np.load(path, allow_pickle=False)
    return {"test_rows", *STORED_VARIANTS}.issubset(saved.files) and all(
        saved[key].shape == (n_test, n_readouts) for key in STORED_VARIANTS
    )


def main() -> None:
    args = parse_args()
    config = FusionConfig(mlp_epochs=args.mlp_epochs, gnn_epochs=args.gnn_epochs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fixed_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    conditions, readouts = core.load_axes(args.sparse_matrix)
    original = pd.read_csv(args.sparse_matrix, index_col=0)
    if original.index.astype(str).tolist() != readouts:
        raise RuntimeError("Original sparse response axis is inconsistent.")
    always_zero = (original.to_numpy(dtype=np.float32, copy=False) != 0).sum(axis=1) == 0
    zero_genes = np.asarray(readouts)[always_zero]
    if int(always_zero.sum()) != 77:
        raise RuntimeError(f"Expected 77 always-zero readouts, found {always_zero.sum()}.")
    (args.output_dir / "always_zero_77_genes.txt").write_text("\n".join(zero_genes) + "\n")

    genes = sorted(set(conditions).union(readouts)); gene_to_row = {gene: i for i, gene in enumerate(genes)}
    condition_gene_nodes = np.asarray([gene_to_row[g] for g in conditions], dtype=np.int64)
    all_readout_nodes = np.asarray([gene_to_row[g] for g in readouts], dtype=np.int64)
    dag_args = argparse.Namespace(**vars(args)); dag_args.output_dir = args.base_result_dir
    dag_args.rebuild_embedding = False
    dag_config = core.FixedConfig()
    dag_embedding, dag_report = core.build_or_load_embedding(genes, dag_args, dag_config)
    assignments, _ = core.build_dag_assignments(args, dag_config)
    dag_matrix, terms = compare.annotation_matrix(genes, assignments)
    esm_raw, esm_projected, esm_present, esm_report = load_esm_views(genes, args.esm_db, args.output_dir, config)
    combined_embedding = np.concatenate((dag_embedding, esm_projected), axis=1).astype(np.float32)
    graph_views = {
        "base": compare.build_pyg_graph(dag_matrix, dag_embedding, terms, args)[:3],
        "esm": compare.build_pyg_graph(dag_matrix, esm_projected, terms, args)[:3],
        "fused": compare.build_pyg_graph(dag_matrix, combined_embedding, terms, args)[:3],
    }
    coverage = {
        **esm_report, "condition_genes_covered": int(esm_present[np.unique(condition_gene_nodes)].sum()),
        "condition_genes_total": int(len(np.unique(condition_gene_nodes))),
        "readout_genes_covered": int(esm_present[all_readout_nodes].sum()),
        "readout_genes_total": len(readouts),
        "always_zero_readouts": 77,
        "always_zero_esm_covered": int(esm_present[all_readout_nodes[always_zero]].sum()),
        "dag_report": dag_report["combined"],
    }
    (args.output_dir / "coverage_report.json").write_text(json.dumps(coverage, indent=2) + "\n")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "coverage": coverage}), flush=True)

    scenario_summaries: list[pd.DataFrame] = []
    for scenario in args.scenarios:
        keep = np.ones(len(readouts), dtype=bool) if scenario == "with_zero" else ~always_zero
        selected_readout_nodes = all_readout_nodes[keep]
        scenario_dir = args.output_dir / scenario; scenario_dir.mkdir(parents=True, exist_ok=True)
        fold_metric_rows: list[dict[str, object]] = []
        oof_rows_parts: list[np.ndarray] = []
        oof_y_parts: list[np.ndarray] = []
        score_parts: dict[str, list[np.ndarray]] = {name: [] for name in ALL_VARIANTS}
        zero_soft_mass = 0.0
        total_soft_mass = 0.0
        for fold in args.folds:
            fold_dir = scenario_dir / f"repeat_{args.repeat}" / f"fold_{fold}"; fold_dir.mkdir(parents=True, exist_ok=True)
            score_path = fold_dir / "scores.npz"
            split = json.loads((args.legacy_root / "final_merged" / "splits" / f"repeat_{args.repeat}" / f"fold_{fold}.json").read_text())
            train_rows = core.rows_for_groups(conditions, split["outer_train_groups"])
            test_rows = core.rows_for_groups(conditions, split["test_groups"])
            cache_dir = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets"
            y_train_full = core.load_soft_cache(cache_dir / f"r{args.repeat}_f{fold}_outer_train.float32.bin", len(train_rows), len(readouts))
            y_test_full = core.load_soft_cache(cache_dir / f"r{args.repeat}_f{fold}_outer_test.float32.bin", len(test_rows), len(readouts))
            zero_soft_mass += float(np.asarray(y_test_full)[:, always_zero].sum())
            total_soft_mass += float(np.asarray(y_test_full).sum())
            y_train = np.asarray(y_train_full)[:, keep]
            y_test = np.asarray(y_test_full)[:, keep]
            if args.resume and valid_fold_cache(score_path, len(test_rows), int(keep.sum())):
                saved = np.load(score_path, allow_pickle=False)
                stored = {name: saved[name].astype(np.float32) for name in STORED_VARIANTS}
            else:
                started = time.time()
                previous = np.load(args.base_result_dir / f"repeat_{args.repeat}" / f"fold_{fold}" / "scores.npz")
                if not np.array_equal(previous["test_rows"], test_rows):
                    raise RuntimeError("Base fold rows are inconsistent.")
                stored: dict[str, np.ndarray] = {"marginal": previous["marginal"][:, keep].astype(np.float32)}
                train_groups = [conditions[i] for i in train_rows]; test_groups = [conditions[i] for i in test_rows]
                base_knn, esm_knn, fused_knn = knn_views(
                    y_train, train_groups, test_groups, gene_to_row, dag_matrix, esm_raw, config,
                )
                stored.update(base_knn=base_knn, esm_knn=esm_knn, fused_knn=fused_knn)
                stored["base_ridge"] = compare.predict_ridge(
                    y_train, dag_embedding[condition_gene_nodes[train_rows]], dag_embedding[condition_gene_nodes[test_rows]], config.ridge_alpha,
                )
                stored["esm_ridge"] = compare.predict_ridge(
                    y_train, esm_projected[condition_gene_nodes[train_rows]], esm_projected[condition_gene_nodes[test_rows]], config.ridge_alpha,
                )
                stored["fused_ridge"] = compare.predict_ridge(
                    y_train, combined_embedding[condition_gene_nodes[train_rows]], combined_embedding[condition_gene_nodes[test_rows]], config.ridge_alpha,
                )

                model_payloads: dict[str, object] = {}
                if scenario == "with_zero":
                    stored["base_mlp"] = previous["mlp_deepsets"].astype(np.float32)
                    stored["base_gnn"] = previous["dag_gnn"].astype(np.float32)
                else:
                    # Match the original all-readout fold seed so the removal
                    # ablation does not confound readout filtering with a new
                    # random initialization.
                    base_seed = core.stable_seed(config.seed, args.repeat, fold)
                    stored["base_mlp"], model_payloads["base_mlp"] = mlp_fit_predict(
                        y_train, train_rows, test_rows, conditions, condition_gene_nodes, selected_readout_nodes,
                        dag_embedding, base_seed, device, config.mlp_epochs,
                    )
                    bx, bei, bew = graph_views["base"]
                    stored["base_gnn"], model_payloads["base_gnn"] = gnn_fit_predict(
                        y_train, train_rows, test_rows, condition_gene_nodes, selected_readout_nodes,
                        bx, bei, bew, base_seed, device, config.gnn_epochs,
                    )
                for view, embedding in (("esm", esm_projected), ("fused", combined_embedding)):
                    # Use the same per-view seed in both readout scenarios.
                    view_mlp_seed = core.stable_seed(config.seed, "with_zero", fold, f"{view}_mlp")
                    view_gnn_seed = core.stable_seed(config.seed, "with_zero", fold, f"{view}_gnn")
                    stored[f"{view}_mlp"], model_payloads[f"{view}_mlp"] = mlp_fit_predict(
                        y_train, train_rows, test_rows, conditions, condition_gene_nodes, selected_readout_nodes,
                        embedding, view_mlp_seed, device, config.mlp_epochs,
                    )
                    gx, gei, gew = graph_views[view]
                    stored[f"{view}_gnn"], model_payloads[f"{view}_gnn"] = gnn_fit_predict(
                        y_train, train_rows, test_rows, condition_gene_nodes, selected_readout_nodes,
                        gx, gei, gew, view_gnn_seed, device, config.gnn_epochs,
                    )
                torch.save(model_payloads, fold_dir / "neural_models.pt")
                np.savez_compressed(score_path, test_rows=test_rows, **stored)
                print(json.dumps({"scenario": scenario, "fold": fold, "training_seconds": time.time() - started}), flush=True)

            all_scores = derive_late(stored)
            for name in ALL_VARIANTS:
                metrics, _ = core.generalized_soft_metrics(y_test, all_scores[name], (10, 50, 100, 250, 500))
                fold_metric_rows.append({"scenario": scenario, "repeat": args.repeat, "fold": fold, "model": name, **metrics})
                score_parts[name].append(all_scores[name])
            oof_rows_parts.append(test_rows); oof_y_parts.append(y_test)
            print(json.dumps({"scenario": scenario, "fold_done": fold}), flush=True)

        fold_metrics = pd.DataFrame(fold_metric_rows)
        fold_metrics.to_csv(scenario_dir / "fold_metrics.csv", index=False)
        oof_rows = np.concatenate(oof_rows_parts); oof_y = np.concatenate(oof_y_parts); order = np.argsort(oof_rows)
        oof_rows = oof_rows[order]; oof_y = oof_y[order]
        exact_rows: list[dict[str, object]] = []
        for name in ALL_VARIANTS:
            scores = np.concatenate(score_parts[name])[order]
            metrics, _ = core.generalized_soft_metrics(oof_y, scores, (10, 50, 100, 250, 500))
            exact_rows.append({"scenario": scenario, "model": name, **metrics})
            core.pooled_pr_curve(oof_y, scores, points=2001).assign(model=name, scenario=scenario).to_csv(
                scenario_dir / f"oof_soft_pr_{name}.csv", index=False,
            )
        exact = pd.DataFrame(exact_rows)
        exact.to_csv(scenario_dir / "oof_exact_metrics.csv", index=False)
        (scenario_dir / "soft_mass_report.json").write_text(json.dumps({
            "all_9491_readout_soft_mass": total_soft_mass,
            "always_zero_77_soft_mass": zero_soft_mass,
            "always_zero_77_soft_mass_fraction": zero_soft_mass / total_soft_mass,
            "evaluated_readouts": int(keep.sum()), "evaluated_pairs": int(oof_y.size),
        }, indent=2) + "\n")
        scenario_summaries.append(exact)
        print(exact.sort_values("soft_ap", ascending=False)[["scenario", "model", "soft_ap", "pooled_soft_ap", "soft_recall_at_100"]].to_string(index=False), flush=True)

    combined = pd.concat(scenario_summaries, ignore_index=True)
    combined.to_csv(args.output_dir / "all_scenarios_exact_metrics.csv", index=False)


if __name__ == "__main__":
    main()
