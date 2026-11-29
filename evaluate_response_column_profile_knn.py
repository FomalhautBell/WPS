#!/usr/bin/env python3
"""Strict outer-fold response-column-profile KNN versus GO-KNN.

For a gene g with a readout column, its profile is
    c_g = (1[Y[k, g] != 0]) for k in the current fold's context rows only.
For a held-out perturbation q, ``c_q`` is therefore a *column* observed across
training perturbations, never the held-out response row ``Y[q, :]``.  Candidate
profiles c_X use the same context rows.  Neighbour labels are their training
response rows and are combined with inverse-cosine-distance weights.

The evaluation is necessarily restricted to perturbation genes with a matching
readout column.  GO-KNN is recomputed on exactly that subset, with the already
selected per-fold GO-KNN hyperparameters, for a like-for-like comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import train_recall_priority_sparse_binary as protocol


PROFILE_MODEL = "response_column_profile_knn"
GO_MODEL = "go_knn_matched_profile_subset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-log2fc", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    parser.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    parser.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    parser.add_argument("--wormpath-level4", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--knn-selected-hyperparameters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[1, 3, 5, 10, 15, 31, 63])
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def saved_outer_splits(splits_dir: Path) -> list[dict[str, object]]:
    paths = sorted(
        splits_dir.glob("repeat_*/fold_*.json"),
        key=lambda path: (int(path.parent.name.removeprefix("repeat_")), int(path.stem.removeprefix("fold_"))),
    )
    if not paths:
        raise FileNotFoundError(f"No saved repeat_*/fold_*.json files under {splits_dir}")
    splits = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    keys = [(int(split["repeat"]), int(split["fold"])) for split in splits]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate repeat/fold split payloads.")
    return splits


def response_profile_knn_scores(
    labels: np.ndarray,
    context_rows: np.ndarray,
    candidate_rows: np.ndarray,
    requested_rows: np.ndarray,
    conditions: list[str],
    readout_position_by_row: np.ndarray,
    n_neighbors: int,
) -> dict[int, np.ndarray]:
    """Predict held-out rows using column-profile cosine KNN.

    ``context_rows`` and ``candidate_rows`` must contain training rows only.
    Every profile c_g is constructed exclusively from labels[context_rows, g].
    """
    context_rows = np.asarray(context_rows, dtype=np.int64)
    candidate_rows = np.asarray(candidate_rows, dtype=np.int64)
    requested_rows = np.asarray(requested_rows, dtype=np.int64)
    if np.intersect1d(context_rows, requested_rows).size:
        raise RuntimeError("A requested test row was included in response-profile context.")
    if np.intersect1d(candidate_rows, requested_rows).size:
        raise RuntimeError("A requested test row was included among KNN candidates.")
    candidate_columns = readout_position_by_row[candidate_rows]
    if np.any(candidate_columns < 0):
        raise ValueError("All response-profile candidates must have readout columns.")
    requested_columns = readout_position_by_row[requested_rows]
    if np.any(requested_columns < 0):
        raise ValueError("Every requested row must have a readout column.")

    # profiles has one row per candidate X: c_X=(Y[k,X])_{k in context_rows}.
    profiles = labels[np.ix_(context_rows, candidate_columns)].T.astype(np.float32, copy=False)
    candidate_norm = np.linalg.norm(profiles, axis=1)
    candidate_y = labels[candidate_rows].astype(np.float32, copy=False)
    out: dict[int, np.ndarray] = {}
    by_group: dict[str, np.ndarray] = {}
    for row, column in zip(requested_rows, requested_columns, strict=True):
        group = conditions[int(row)]
        if group not in by_group:
            c_q = labels[context_rows, int(column)].astype(np.float32, copy=False)
            q_norm = float(np.linalg.norm(c_q))
            if q_norm == 0.0:
                similarity = np.zeros(len(candidate_rows), dtype=np.float32)
            else:
                similarity = (profiles @ c_q) / np.maximum(candidate_norm * q_norm, 1e-12)
            # Stable candidate-row tie break is independent of held-out labels.
            order = np.lexsort((candidate_rows, -similarity))
            chosen = order[: min(int(n_neighbors), len(order))]
            weights = 1.0 / np.maximum(1.0 - similarity[chosen], 1e-3)
            by_group[group] = (weights @ candidate_y[chosen] / weights.sum()).astype(np.float32)
        out[int(row)] = by_group[group]
    return out


def run_unit_test() -> None:
    labels = np.asarray(
        [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 1]], dtype=np.uint8
    )
    context, candidates, requested = np.asarray([0, 1]), np.asarray([0, 1]), np.asarray([2])
    readout_by_row = np.arange(4, dtype=np.int64)
    base = response_profile_knn_scores(labels, context, candidates, requested, ["a", "b", "c", "d"], readout_by_row, 1)[2]
    mutated = labels.copy()
    mutated[2] = 1 - mutated[2]  # held-out response row changes must not affect scores.
    retest = response_profile_knn_scores(mutated, context, candidates, requested, ["a", "b", "c", "d"], readout_by_row, 1)[2]
    assert np.array_equal(base, retest)


def add_results(
    output_dir: Path,
    model: str,
    labels: np.ndarray,
    scores: dict[int, np.ndarray],
    conditions: list[str],
    expected_counts: dict[str, float],
    repeat: int,
    fold: int,
) -> None:
    frame, micro, arrays = protocol.evaluate_scores(labels, scores, conditions, expected_counts, model, repeat, fold)
    protocol.record_outer_result(output_dir, frame, micro, arrays, model, repeat, fold)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")
    for path in (args.sparse_log2fc, args.knn_selected_hyperparameters):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_unit_test()

    conditions, readouts, _, labels, data_report = protocol.load_sparse_matrix(args.sparse_log2fc)
    condition_counts, bins, split_report = protocol.positive_count_bins(conditions, labels)
    splits = saved_outer_splits(args.splits_dir)
    readout_index = {gene: position for position, gene in enumerate(readouts)}
    readout_position_by_row = np.asarray([readout_index.get(group, -1) for group in conditions], dtype=np.int64)
    supported_rows = readout_position_by_row >= 0
    if not supported_rows.any():
        raise RuntimeError("No RNAi perturbation genes have matching readout columns.")

    # Rebuild the exact GO-KNN feature matrix, then reuse its selected outer-fold
    # settings so that GO-KNN is evaluated on the identical c_q-available rows.
    all_genes = list(dict.fromkeys([*conditions, *readouts]))
    gene_to_row = {gene: position for position, gene in enumerate(all_genes)}
    condition_gene_rows = np.asarray([gene_to_row[group] for group in conditions], dtype=np.int64)
    direct_features, _, _ = protocol.make_direct_annotation_features(all_genes, args)
    selected = pd.read_csv(args.knn_selected_hyperparameters)
    selected = selected.loc[selected["model"] == "knn"].copy()
    selected_map = {
        (int(row.repeat), int(row.fold)): json.loads(row.params_json)
        for row in selected.itertuples(index=False)
    }
    expected_keys = {(int(split["repeat"]), int(split["fold"])) for split in splits}
    if set(selected_map) != expected_keys:
        raise RuntimeError("KNN selected-hyperparameter keys do not exactly match saved outer splits.")

    args.output_dir.mkdir(parents=True)
    (args.output_dir / "reports").mkdir()
    shutil.copytree(args.splits_dir, args.output_dir / "splits")
    protocol.save_derived_labels(args.output_dir, conditions, readouts, labels)
    (args.output_dir / "data_report.json").write_text(json.dumps({
        **data_report,
        "c_q_definition": "binary response column c_q=(1[Y[k,q]!=0]) over only current outer-training rows k",
        "outer_test_response_row_used_as_input": False,
        "comparison_scope": "only held-out perturbation rows whose RNAi WBID has a readout column",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    audit_rows: list[dict[str, int | float]] = []
    search_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    for split in splits:
        repeat, fold = int(split["repeat"]), int(split["fold"])
        outer_train_rows = protocol.rows_for_groups(conditions, split["outer_train_groups"])
        inner_train_rows = protocol.rows_for_groups(conditions, split["train_groups"])
        validation_rows = protocol.rows_for_groups(conditions, split["val_groups"])
        outer_test_rows = protocol.rows_for_groups(conditions, split["test_groups"])
        outer_test_supported = outer_test_rows[supported_rows[outer_test_rows]]
        validation_supported = validation_rows[supported_rows[validation_rows]]
        inner_candidates = inner_train_rows[supported_rows[inner_train_rows]]
        outer_candidates = outer_train_rows[supported_rows[outer_train_rows]]
        if not len(validation_supported) or not len(outer_test_supported) or not len(inner_candidates) or not len(outer_candidates):
            raise RuntimeError(f"No c_q-supported train/validation/test rows in repeat={repeat}, fold={fold}")
        if np.intersect1d(outer_train_rows, outer_test_rows).size:
            raise RuntimeError(f"Outer split row overlap in repeat={repeat}, fold={fold}")
        if np.intersect1d(inner_train_rows, validation_rows).size:
            raise RuntimeError(f"Inner split row overlap in repeat={repeat}, fold={fold}")

        inner_expected = protocol.expected_positive_counts(split["train_groups"], bins, condition_counts)
        search: list[dict[str, object]] = []
        for trial, n_neighbors in enumerate(args.neighbors, start=1):
            score = response_profile_knn_scores(
                labels, inner_train_rows, inner_candidates, validation_supported,
                conditions, readout_position_by_row, n_neighbors,
            )
            frame, micro, arrays = protocol.evaluate_scores(
                labels, score, conditions, inner_expected, PROFILE_MODEL, repeat, fold
            )
            search.append({
                "model": PROFILE_MODEL, "repeat": repeat, "fold": fold, "trial": trial,
                "params_json": json.dumps({"n_neighbors": int(n_neighbors)}), "n_neighbors": int(n_neighbors),
                **protocol.decision_metrics(frame), **micro,
                "threshold_at_recall_0.90": protocol.calibrate_threshold(arrays["labels"], arrays["scores_percentile"]),
            })
        search_frame = pd.DataFrame(search)
        protocol.append_csv(args.output_dir / "hyperparam_search_log.csv", search_frame)
        chosen = protocol.select_best_config(search_frame)
        n_neighbors = int(chosen["n_neighbors"])
        profile_scores = response_profile_knn_scores(
            labels, outer_train_rows, outer_candidates, outer_test_supported,
            conditions, readout_position_by_row, n_neighbors,
        )
        outer_expected = protocol.expected_positive_counts(split["outer_train_groups"], bins, condition_counts)
        add_results(args.output_dir, PROFILE_MODEL, labels, profile_scores, conditions, outer_expected, repeat, fold)
        selected_rows.append({
            "model": PROFILE_MODEL, "repeat": repeat, "fold": fold, "params_json": chosen["params_json"],
            "selection_recall_c5": chosen["selection_recall_c5"],
            "selection_precision_c5": chosen["selection_precision_c5"],
        })

        go_params = selected_map[(repeat, fold)]
        go_scores = protocol.predict_knn(
            labels, outer_train_rows, outer_test_supported, condition_gene_rows, direct_features,
            int(go_params["n_neighbors"]), str(go_params["metric"]),
        )
        add_results(args.output_dir, GO_MODEL, labels, go_scores, conditions, outer_expected, repeat, fold)
        audit_rows.append({
            "repeat": repeat, "fold": fold,
            "outer_context_rows": int(len(outer_train_rows)),
            "outer_test_rows": int(len(outer_test_rows)),
            "outer_test_rows_with_cq": int(len(outer_test_supported)),
            "outer_candidate_rows_with_cx": int(len(outer_candidates)),
            "context_test_row_overlap": int(np.intersect1d(outer_train_rows, outer_test_rows).size),
            "candidate_test_row_overlap": int(np.intersect1d(outer_candidates, outer_test_rows).size),
            "selected_cq_knn_neighbors": n_neighbors,
            "selected_go_knn_neighbors": int(go_params["n_neighbors"]),
            "selected_go_knn_metric": str(go_params["metric"]),
        })
        print(
            f"[repeat={repeat} fold={fold}] context={len(outer_train_rows)} test_cq={len(outer_test_supported)} "
            f"c_q-K={n_neighbors} GO-K={go_params['n_neighbors']} ({go_params['metric']})",
            flush=True,
        )

    protocol.append_csv(args.output_dir / "selected_hyperparameters.csv", pd.DataFrame(selected_rows))
    pd.DataFrame(audit_rows).to_csv(args.output_dir / "fold_context_audit.csv", index=False)
    condition_metrics = pd.read_csv(args.output_dir / "condition_metrics.csv")
    fold_metrics = pd.read_csv(args.output_dir / "fold_metrics.csv")
    summary_args = SimpleNamespace(bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
    summary = protocol.summarise_results(condition_metrics, fold_metrics, summary_args)
    summary.to_csv(args.output_dir / "summary_metrics.csv", index=False)
    protocol.plot_pr_curves(pd.read_csv(args.output_dir / "pr_curve_records.csv"), args.output_dir)
    report = [
        "# 严格训练折 response-column-profile KNN", "",
        "- 对测试 RNAi 基因 q，c_q 只使用该 outer fold 的训练行 k：`c_q[k]=1[Y[k,q] != 0]`。", 
        "- q 的测试响应行 `Y[q,:]` 从不作为 c_q 输入；每折 `context_test_row_overlap=0`。",
        "- 对候选训练基因 X，c_X 使用完全相同的训练行 k；候选行也不与测试行重叠。",
        "- 预测为 c_q cosine 最近训练 X 的真实训练响应行的 inverse-distance 加权平均。",
        "- c_q 需要 q 本身有 readout 列，因此只在此子集上比较；GO-KNN 已按该同一子集和其原外层折选定超参数重算。",
        "", "详见 `summary_metrics.csv`、`fold_context_audit.csv` 与 `hyperparam_search_log.csv`。",
    ]
    (args.output_dir / "reports" / "cq_profile_knn_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print({"output": str(args.output_dir), "outer_folds": len(splits), "unit_test": "PASS"})


if __name__ == "__main__":
    main()
