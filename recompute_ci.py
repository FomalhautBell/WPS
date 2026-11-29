#!/usr/bin/env python3
"""按"基因"重算置信区间，修掉 20 次 repeat 造成的伪重复。

旧做法：把 200 个 fold 评估当独立样本 -> sem = sd/sqrt(200)，低估约 sqrt(20) 倍。
新做法：每个 RNAi 基因在其所有 repeat 上取均值（n≈1013），再对基因做 cluster bootstrap。
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("ntp_standardized_rmse", "skill_vs_ntp_null", "pearson_r",
           "spearman_r", "directional_agreement", "effect_norm_ratio")


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 2000):
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    d = args.result_dir
    fold = pd.read_csv(d / "fold_metrics.csv")
    per = pd.read_csv(d / "per_rnai_metrics.csv")
    rng = np.random.default_rng(args.seed)

    rows = []
    for model, sub in per.groupby("model", sort=False):
        fsub = fold[fold["model"] == model]
        for metric in METRICS:
            fold_vals = fsub[metric].dropna().to_numpy(float)
            # --- 旧口径（保留，用于对照） ---
            n_fold = len(fold_vals)
            old_mean = float(fold_vals.mean())
            old_sem = float(fold_vals.std(ddof=1) / math.sqrt(n_fold)) if n_fold > 1 else math.nan
            # --- 新口径：基因级 ---
            gene_mean = sub.groupby("rna_gene")[metric].mean().dropna()
            vals = gene_mean.to_numpy(float)
            n_gene = len(vals)
            new_mean = float(vals.mean())
            lo, hi = bootstrap_ci(vals, rng, args.n_boot)
            # --- repeat 级（n=20）---
            repeat_mean = sub.groupby("repeat")[metric].mean().to_numpy(float)
            n_rep = len(repeat_mean)
            rep_sd = float(repeat_mean.std(ddof=1)) if n_rep > 1 else math.nan
            rep_sem = rep_sd / math.sqrt(n_rep) if n_rep > 1 else math.nan
            rows.append({
                "model": model, "metric": metric,
                "n_fold_evaluations": n_fold, "n_repeats": n_rep, "n_genes": n_gene,
                "mean_gene": new_mean,
                "ci95_low_gene": lo, "ci95_high_gene": hi,
                "ci95_width_gene": hi - lo,
                "mean_repeat": float(repeat_mean.mean()),
                "sem_repeat": rep_sem,
                "ci95_low_repeat": float(repeat_mean.mean() - 1.96 * rep_sem) if n_rep > 1 else math.nan,
                "ci95_high_repeat": float(repeat_mean.mean() + 1.96 * rep_sem) if n_rep > 1 else math.nan,
                "mean_old_macro": old_mean,
                "ci95_low_old": old_mean - 1.96 * old_sem if n_fold > 1 else math.nan,
                "ci95_high_old": old_mean + 1.96 * old_sem if n_fold > 1 else math.nan,
                "ci95_width_old": 3.92 * old_sem if n_fold > 1 else math.nan,
            })

    out = pd.DataFrame(rows)
    out["ci95_width_ratio_old_over_new"] = out["ci95_width_old"] / out["ci95_width_gene"]
    out.to_csv(d / "summary_metrics_corrected.csv", index=False)
    print("wrote", d / "summary_metrics_corrected.csv")

    focus = out[(out["model"] == "go_mlp")]
    print("\n== go_mlp: 旧 CI 宽度 / 新 CI 宽度 ==")
    for _, r in focus.iterrows():
        print("  %-24s old 3.92*sem/√200 = %.5f | new bootstrap = %.5f | 旧/新 = %.1fx"
              % (r["metric"], r["ci95_width_old"], r["ci95_width_gene"],
                 r["ci95_width_ratio_old_over_new"]))


if __name__ == "__main__":
    main()
