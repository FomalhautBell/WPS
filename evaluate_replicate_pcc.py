#!/usr/bin/env python3
"""Compute within-condition replicate PCCs from full soft-label Y vectors."""

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/modular_lowrank_soft_lfdr_v1")
LEGACY = Path("results/recall_priority_lfdr_soft_3x10")
MATRIX = Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz")


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        formatted = [f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value) for value in values]
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join(rows)


def main() -> None:
    with MATRIX.open(newline="") as handle:
        conditions = [str(x) for x in next(csv.reader(handle))[1:]]
    n_conditions = len(conditions)
    n_readouts = len(pd.read_csv(MATRIX, usecols=[0]))
    y_oof = np.empty((n_conditions, n_readouts), dtype=np.float32)
    seen = np.zeros(n_conditions, dtype=bool)

    for fold in range(1, 11):
        saved = np.load(ROOT / "repeat_1" / f"fold_{fold}" / "scores.npz")
        rows = saved["test_rows"].astype(np.int64)
        path = LEGACY / "shard_r1" / "fold_local_soft_targets" / f"r1_f{fold}_outer_test.float32.bin"
        y = np.memmap(path, dtype=np.float32, mode="r", shape=(len(rows), n_readouts))
        y_oof[rows] = np.asarray(y)
        seen[rows] = True
    if not seen.all():
        raise RuntimeError("OOF Y does not cover every condition.")

    groups: dict[str, list[int]] = defaultdict(list)
    for row, gene in enumerate(conditions):
        groups[gene].append(row)
    groups = {gene: rows for gene, rows in groups.items() if len(rows) > 1}

    pair_records: list[dict[str, object]] = []
    for gene, rows in sorted(groups.items()):
        for a, b in itertools.combinations(rows, 2):
            ya = y_oof[a].astype(np.float64, copy=False)
            yb = y_oof[b].astype(np.float64, copy=False)
            sa, sb = float(ya.std()), float(yb.std())
            valid = sa > 1e-12 and sb > 1e-12
            pcc = float(np.corrcoef(ya, yb)[0, 1]) if valid else np.nan
            pair_records.append({
                "condition_gene": gene,
                "n_replicates": len(rows),
                "replicate_row_a": a,
                "replicate_row_b": b,
                "y_mass_a": float(ya.sum()),
                "y_mass_b": float(yb.sum()),
                "std_a": sa,
                "std_b": sb,
                "pcc": pcc,
                "status": "valid" if valid else "undefined_constant_vector",
            })
    pairs = pd.DataFrame(pair_records)
    pairs.to_csv(ROOT / "replicate_pairwise_pcc.csv", index=False)

    group_rows: list[dict[str, object]] = []
    for gene, frame in pairs.groupby("condition_gene", sort=True):
        valid = frame.pcc.dropna()
        group_rows.append({
            "condition_gene": gene,
            "n_replicates": int(frame.n_replicates.iloc[0]),
            "n_pairs": len(frame),
            "n_valid_pairs": len(valid),
            "mean_pcc": float(valid.mean()) if len(valid) else np.nan,
            "min_pcc": float(valid.min()) if len(valid) else np.nan,
            "max_pcc": float(valid.max()) if len(valid) else np.nan,
            "mean_y_mass": float(pd.concat((frame.y_mass_a, frame.y_mass_b)).mean()),
        })
    group_summary = pd.DataFrame(group_rows)
    group_summary.to_csv(ROOT / "replicate_group_pcc_summary.csv", index=False)

    valid = pairs.pcc.dropna()
    q = valid.quantile([0, .05, .25, .5, .75, .95, 1])
    valid_groups = group_summary.mean_pcc.dropna()
    top = group_summary.sort_values("mean_pcc", ascending=False).head(5)
    bottom = group_summary.dropna(subset=["mean_pcc"]).sort_values("mean_pcc").head(5)
    undefined = pairs[pairs.pcc.isna()]

    lines = [
        "# Replicate soft-Y vector PCC report",
        "",
        f"- Vector definition: one vector per experiment column, containing Y for all {n_readouts:,} response genes.",
        f"- Duplicate-condition groups: {len(groups)}; replicate columns: {sum(map(len, groups.values()))}.",
        f"- All within-group pairs: {len(pairs)}; valid PCCs: {len(valid)}; undefined constant-vector pairs: {len(undefined)}.",
        f"- Pairwise PCC mean: {valid.mean():.4f}; median: {valid.median():.4f}; SD: {valid.std(ddof=1):.4f}.",
        f"- Pairwise PCC range: {valid.min():.4f} to {valid.max():.4f}.",
        f"- Quantiles (5/25/50/75/95%): {q.loc[.05]:.4f}, {q.loc[.25]:.4f}, {q.loc[.5]:.4f}, {q.loc[.75]:.4f}, {q.loc[.95]:.4f}.",
        f"- Fraction PCC > 0: {(valid > 0).mean():.1%}; >= 0.3: {(valid >= .3).mean():.1%}; >= 0.5: {(valid >= .5).mean():.1%}.",
        f"- Group-mean PCC mean: {valid_groups.mean():.4f}; median: {valid_groups.median():.4f} ({len(valid_groups)} groups with at least one valid pair).",
        "",
        "## Highest group-mean PCC",
        "",
        markdown_table(top[["condition_gene", "n_replicates", "n_valid_pairs", "mean_pcc"]]),
        "",
        "## Lowest group-mean PCC",
        "",
        markdown_table(bottom[["condition_gene", "n_replicates", "n_valid_pairs", "mean_pcc"]]),
    ]
    if len(undefined):
        lines.extend([
            "",
            "## Undefined pairs",
            "",
            "PCC is undefined when either replicate Y vector is constant (in this dataset, typically all-zero).",
            "",
            markdown_table(undefined[["condition_gene", "replicate_row_a", "replicate_row_b", "y_mass_a", "y_mass_b"]]),
        ])
    report = "\n".join(lines) + "\n"
    (ROOT / "replicate_pcc_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
