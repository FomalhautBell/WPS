#!/usr/bin/env python3
"""Leakage-safe OOF prediction of condition-level soft-Y mass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import evaluate_modular_lowrank_soft_lfdr as modular
import evaluate_soft_lfdr_models_fixed as compare
import train_soft_lfdr_dag_deepsets as core


RESULT = Path("results/modular_lowrank_soft_lfdr_v1")
LEGACY = Path("results/recall_priority_lfdr_soft_3x10")
BASE = Path("results/soft_lfdr_four_models_fixed_v1")
MATRIX = Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz")
K_VALUES = (8, 16, 32, 64, 128)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def grouped_scalar(values: np.ndarray, groups: Sequence[str], ordered: Sequence[str]) -> np.ndarray:
    positions: dict[str, list[int]] = {}
    for i, group in enumerate(groups):
        positions.setdefault(group, []).append(i)
    return np.asarray([values[positions[group]].mean() for group in ordered], dtype=np.float64)


def knn_predict(similarity: np.ndarray, target: np.ndarray, train_groups_by_row: Sequence[str],
                test_groups_by_row: Sequence[str], k: int) -> np.ndarray:
    train_groups = sorted(set(train_groups_by_row))
    test_groups = sorted(set(test_groups_by_row))
    group_target = grouped_scalar(target, train_groups_by_row, train_groups)
    kk = min(k, len(train_groups))
    nearest = np.argpartition(similarity, -kk, axis=1)[:, -kk:]
    weights = np.take_along_axis(similarity, nearest, axis=1).clip(min=0)
    fallback = float(group_target.mean())
    predictions: dict[str, float] = {}
    for i, group in enumerate(test_groups):
        denominator = float(weights[i].sum())
        predictions[group] = fallback if denominator <= 1e-12 else float(
            np.dot(weights[i], group_target[nearest[i]]) / denominator
        )
    return np.asarray([predictions[group] for group in test_groups_by_row], dtype=np.float64)


def ridge_predict(x_train: np.ndarray, target: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    scaler = StandardScaler()
    train = scaler.fit_transform(x_train)
    test = scaler.transform(x_test)
    model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    model.fit(train, target)
    return model.predict(test).astype(np.float64)


def spearman(y: np.ndarray, prediction: np.ndarray) -> float:
    yr = pd.Series(y).rank(method="average").to_numpy()
    pr = pd.Series(prediction).rank(method="average").to_numpy()
    return float(np.corrcoef(yr, pr)[0, 1])


def main() -> None:
    conditions, readouts = core.load_axes(MATRIX)
    genes = sorted(set(conditions).union(readouts))
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    condition_nodes = np.asarray([gene_to_row[g] for g in conditions], dtype=np.int64)

    dag_args = argparse.Namespace(
        gaf=Path("worm_go/CAEEL-mod.gaf.gz"), go_obo=Path("worm_go/go-basic.obo"),
        wormpath_xls=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"),
        wormpath_levels=Path("wormpath/CategoriesAtFourLevels.tsv"), wormcat_dir=Path("wormcat"),
    )
    assignments, _ = core.build_dag_assignments(dag_args, core.FixedConfig())
    dag_matrix, _ = compare.annotation_matrix(genes, assignments)

    embedding_cache = np.load(BASE / "dag_annotation_embedding.npz", allow_pickle=False)
    if embedding_cache["genes"].astype(str).tolist() != genes:
        raise RuntimeError("Cached DAG embedding gene axis does not match this experiment.")
    embedding = embedding_cache["embedding"].astype(np.float32)

    rows_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    prediction_parts: dict[str, list[np.ndarray]] = {
        "knn_logmass": [], "ridge_logmass": [], "knn_score_sum_control": []
    }
    selection: list[dict[str, float | int | str]] = []

    for fold in range(1, 11):
        split = json.loads((LEGACY / "final_merged" / "splits" / "repeat_1" / f"fold_{fold}.json").read_text())
        inner_rows = core.rows_for_groups(conditions, split["train_groups"])
        val_rows = core.rows_for_groups(conditions, split["val_groups"])
        outer_rows = core.rows_for_groups(conditions, split["outer_train_groups"])
        test_rows = core.rows_for_groups(conditions, split["test_groups"])

        def load(partition: str, rows: np.ndarray) -> np.ndarray:
            path = LEGACY / "shard_r1" / "fold_local_soft_targets" / f"r1_f{fold}_{partition}.float32.bin"
            return np.asarray(core.load_soft_cache(path, len(rows), len(readouts)))

        y_inner = load("inner_train", inner_rows)
        y_val = load("inner_val", val_rows)
        y_outer = load("outer_train", outer_rows)
        y_test = load("outer_test", test_rows)
        t_inner = np.log1p(y_inner.sum(axis=1, dtype=np.float64))
        t_val = np.log1p(y_val.sum(axis=1, dtype=np.float64))
        t_outer = np.log1p(y_outer.sum(axis=1, dtype=np.float64))
        test_mass = y_test.sum(axis=1, dtype=np.float64)

        inner_groups = [conditions[i] for i in inner_rows]
        val_groups = [conditions[i] for i in val_rows]
        outer_groups = [conditions[i] for i in outer_rows]
        test_groups = [conditions[i] for i in test_rows]

        sim_val, _, _ = modular.group_similarity(inner_groups, val_groups, gene_to_row, dag_matrix)
        k_losses = []
        for k in K_VALUES:
            pred = knn_predict(sim_val, t_inner, inner_groups, val_groups, k)
            k_losses.append((float(np.mean((pred - t_val) ** 2)), k))
        best_k_loss, best_k = min(k_losses)
        sim_test, _, _ = modular.group_similarity(outer_groups, test_groups, gene_to_row, dag_matrix)
        knn_test = knn_predict(sim_test, t_outer, outer_groups, test_groups, best_k)

        alpha_losses = []
        x_inner = embedding[condition_nodes[inner_rows]]
        x_val = embedding[condition_nodes[val_rows]]
        for alpha in ALPHAS:
            pred = ridge_predict(x_inner, t_inner, x_val, alpha)
            alpha_losses.append((float(np.mean((pred - t_val) ** 2)), alpha))
        best_alpha_loss, best_alpha = min(alpha_losses)
        ridge_test = ridge_predict(
            embedding[condition_nodes[outer_rows]], t_outer,
            embedding[condition_nodes[test_rows]], best_alpha,
        )

        saved = np.load(RESULT / "repeat_1" / f"fold_{fold}" / "scores.npz", allow_pickle=False)
        if not np.array_equal(saved["test_rows"].astype(np.int64), test_rows):
            raise RuntimeError(f"Fold {fold}: cached score rows differ from split rows.")
        control = saved["knn_one_sided"].astype(np.float64).sum(axis=1)

        rows_parts.append(test_rows)
        target_parts.append(test_mass)
        prediction_parts["knn_logmass"].append(knn_test)
        prediction_parts["ridge_logmass"].append(ridge_test)
        prediction_parts["knn_score_sum_control"].append(control)
        selection.extend([
            {"fold": fold, "model": "knn_logmass", "selected_value": best_k,
             "parameter": "k", "validation_logmass_mse": best_k_loss},
            {"fold": fold, "model": "ridge_logmass", "selected_value": best_alpha,
             "parameter": "alpha", "validation_logmass_mse": best_alpha_loss},
        ])

    rows = np.concatenate(rows_parts)
    order = np.argsort(rows)
    target_mass = np.concatenate(target_parts)[order]
    target_log = np.log1p(target_mass)
    positive = target_mass >= 100.0
    if len(np.unique(rows)) != len(conditions) or not np.array_equal(rows[order], np.arange(len(conditions))):
        raise RuntimeError("OOF rows do not form a complete unique condition axis.")

    metrics: list[dict[str, float | int | str]] = []
    output = pd.DataFrame({
        "global_row": rows[order], "condition": np.asarray(conditions)[rows[order]],
        "true_mass": target_mass, "true_log1p_mass": target_log,
        "mass_ge_100": positive.astype(np.int8),
    })
    for model, parts in prediction_parts.items():
        pred = np.concatenate(parts)[order]
        output[f"prediction_{model}"] = pred
        metrics.append({
            "model": model,
            "spearman": spearman(target_log, pred),
            "mass_ge_100_auroc": float(roc_auc_score(positive, pred)),
            "n_conditions": len(target_mass),
            "n_mass_ge_100": int(positive.sum()),
            "mass_ge_100_prevalence": float(positive.mean()),
        })
    metric_frame = pd.DataFrame(metrics)
    metric_frame.to_csv(RESULT / "condition_mass_predictability_metrics.csv", index=False)
    output.to_csv(RESULT / "condition_mass_predictability_oof.csv", index=False)
    pd.DataFrame(selection).to_csv(RESULT / "condition_mass_predictability_selection.csv", index=False)

    report = [
        "# Condition mass predictability (OOF)", "",
        f"Target: log1p(sum_q Y_iq); conditions: {len(target_mass)}; mass >= 100 positives: {positive.sum()} ({positive.mean():.1%}).",
        "Hyperparameters were selected by inner-validation log-mass MSE within every outer fold.",
        "The zero-cost control is the row sum of the already-saved one-sided KNN response predictions (including the existing self-gene hotfix).",
        "", "| model | Spearman | AUROC (mass >= 100) |", "| --- | ---: | ---: |",
    ]
    for row in metrics:
        report.append(f"| {row['model']} | {row['spearman']:.4f} | {row['mass_ge_100_auroc']:.4f} |")
    report_text = "\n".join(report) + "\n"
    (RESULT / "condition_mass_predictability_report.md").write_text(report_text)
    print(report_text)
    print(pd.DataFrame(selection).pivot(index="fold", columns="model", values="selected_value").to_string())


if __name__ == "__main__":
    main()
