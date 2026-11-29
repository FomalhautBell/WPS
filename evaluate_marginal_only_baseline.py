#!/usr/bin/env python3
"""Evaluate a pair-free readout-prevalence baseline on saved outer CV splits.

For every outer fold, the only score for readout ``j`` is its positive rate in
the *outer training* experiments.  The same score vector is applied to every
held-out RNAi condition, so the predictor contains no condition identity,
condition feature, or pair-specific information.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import train_recall_priority_sparse_binary as protocol


MODEL_NAME = "marginal_readout_prevalence"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-log2fc", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    parser.add_argument("--splits-dir", type=Path, required=True, help="Saved `splits/` directory from the KNN run.")
    parser.add_argument("--knn-summary", type=Path, required=True, help="summary_metrics.csv from the completed KNN run.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; it must not already exist.")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=202506)
    return parser.parse_args()


def saved_outer_splits(splits_dir: Path) -> list[dict[str, object]]:
    paths = sorted(splits_dir.glob("repeat_*/fold_*.json"), key=lambda p: (int(p.parent.name.split("_")[1]), int(p.stem.split("_")[1])))
    if not paths:
        raise FileNotFoundError(f"No repeat_*/fold_*.json files under {splits_dir}")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    keys = [(int(item["repeat"]), int(item["fold"])) for item in payloads]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Saved split files contain duplicate (repeat, fold) keys.")
    return payloads


def tie_broken_prevalence(labels: np.ndarray, train_rows: np.ndarray, readouts: list[str]) -> np.ndarray:
    """Return one shared score vector, with a label-free deterministic tie break.

    Ties in column hit-rate are resolved by readout WBID lexical order.  This
    affects only equal c_j values, is fixed before looking at test labels, and
    preserves the required ordering by c_j.
    """
    prevalence = labels[train_rows].mean(axis=0, dtype=np.float64)
    lexical_order = np.argsort(np.asarray(readouts, dtype=object), kind="mergesort")
    lexical_rank = np.empty(len(readouts), dtype=np.float64)
    lexical_rank[lexical_order] = np.arange(len(readouts), dtype=np.float64)
    # The smallest distinct prevalence step is 1 / n_train, so 1e-12 cannot
    # change a genuine c_j ordering even in the largest fold.
    return prevalence + (lexical_rank + 1.0) / (len(readouts) + 1.0) * 1e-12


def run_unit_test() -> None:
    labels = np.asarray([[1, 0, 1], [1, 0, 0]], dtype=np.uint8)
    scores = tie_broken_prevalence(labels, np.asarray([0, 1]), ["WBGene3", "WBGene2", "WBGene1"])
    assert int(np.argmax(scores)) == 0  # c_0=1 > c_2=.5 > c_1=0
    assert scores[2] > scores[1]


def comparison_table(summary: pd.DataFrame, knn_summary: pd.DataFrame) -> pd.DataFrame:
    marginal = summary.loc[summary["model"] == MODEL_NAME].copy()
    knn = knn_summary.loc[knn_summary["model"] == "knn"].copy()
    columns = ["aggregation", "metric", "value", "ci95_low", "ci95_high", "cross_repeat_sd"]
    result = marginal[columns].merge(knn[columns], on=["aggregation", "metric"], how="inner", suffixes=("_marginal", "_knn"))
    result["marginal_to_knn_ratio"] = result["value_marginal"] / result["value_knn"]
    return result.sort_values(["aggregation", "metric"], kind="stable")


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")
    if not args.sparse_log2fc.is_file():
        raise FileNotFoundError(args.sparse_log2fc)
    if not args.knn_summary.is_file():
        raise FileNotFoundError(args.knn_summary)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    run_unit_test()

    conditions, readouts, _, labels, data_report = protocol.load_sparse_matrix(args.sparse_log2fc)
    condition_counts, bins, split_report = protocol.positive_count_bins(conditions, labels)
    splits = saved_outer_splits(args.splits_dir)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "reports").mkdir()
    shutil.copytree(args.splits_dir, args.output_dir / "splits")
    protocol.save_derived_labels(args.output_dir, conditions, readouts, labels)
    (args.output_dir / "data_report.json").write_text(json.dumps(data_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "split_report.json").write_text(json.dumps(split_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prevalence_rows: list[dict[str, object]] = []
    for split in splits:
        repeat, fold = int(split["repeat"]), int(split["fold"])
        outer_train_groups = list(split["outer_train_groups"])
        test_groups = list(split["test_groups"])
        train_rows = protocol.rows_for_groups(conditions, outer_train_groups)
        test_rows = protocol.rows_for_groups(conditions, test_groups)
        if set(outer_train_groups) & set(test_groups):
            raise RuntimeError(f"Overlapping train/test RNAi groups in repeat={repeat}, fold={fold}")
        scores = tie_broken_prevalence(labels, train_rows, readouts)
        scores_by_row = {int(row): scores for row in test_rows}
        expected = protocol.expected_positive_counts(outer_train_groups, bins, condition_counts)
        frame, micro, arrays = protocol.evaluate_scores(
            labels, scores_by_row, conditions, expected, MODEL_NAME, repeat, fold
        )
        protocol.record_outer_result(args.output_dir, frame, micro, arrays, MODEL_NAME, repeat, fold)
        prevalence_rows.append({
            "model": MODEL_NAME,
            "repeat": repeat,
            "fold": fold,
            "n_outer_train_experiments": int(len(train_rows)),
            "n_test_experiments": int(len(test_rows)),
            "column_prevalence_min": float(scores.min()),
            "column_prevalence_max": float(scores.max()),
            "column_prevalence_mean": float(labels[train_rows].mean()),
        })
        print(f"[repeat={repeat} fold={fold}] train={len(train_rows)} test={len(test_rows)}", flush=True)

    pd.DataFrame(prevalence_rows).to_csv(args.output_dir / "fold_column_prevalence.csv", index=False)
    condition_metrics = pd.read_csv(args.output_dir / "condition_metrics.csv")
    fold_metrics = pd.read_csv(args.output_dir / "fold_metrics.csv")
    summary_args = SimpleNamespace(bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
    summary = protocol.summarise_results(condition_metrics, fold_metrics, summary_args)
    summary.to_csv(args.output_dir / "summary_metrics.csv", index=False)
    protocol.plot_pr_curves(pd.read_csv(args.output_dir / "pr_curve_records.csv"), args.output_dir)

    knn_summary = pd.read_csv(args.knn_summary)
    comparison = comparison_table(summary, knn_summary)
    comparison.to_csv(args.output_dir / "knn_vs_marginal_only.csv", index=False)
    lines = [
        "# KNN 与 marginal-only readout-prevalence 基线", "",
        "- 每个外层折仅计算训练实验中每个 readout 的阳性率 c_j。",
        "- 所有测试 RNAi 条件使用同一条 c_j 排序；没有条件身份、条件特征、注释、邻居或任何 pair-specific 信息。",
        "- 训练/测试 RNAi 条件分组、k 定义、macro/micro 汇总和 bootstrap 与完成的 KNN 运行一致。",
        "- 精确相同 c_j 的 readout 仅按 WBID 字典序稳定打破平局，不读取测试标签。",
        "",
        "完整数值见 `knn_vs_marginal_only.csv` 与 `summary_metrics.csv`。",
    ]
    (args.output_dir / "reports" / "knn_vs_marginal_only.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({
        "output": str(args.output_dir),
        "outer_folds": len(splits),
        "model": MODEL_NAME,
        "unit_test": "PASS",
    })


if __name__ == "__main__":
    main()
