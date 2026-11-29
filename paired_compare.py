#!/usr/bin/env python3
"""配对比较：同 fold 上 model 与 baseline 的差，给 paired t 区间 + bootstrap 符号检验。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def paired(frame, model, baseline, metric, rng):
    a = frame[frame.model == model].set_index("fold")[metric]
    b = frame[frame.model == baseline].set_index("fold")[metric]
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return None
    diff = (a.loc[common] - b.loc[common]).to_numpy(float)
    n = len(diff)
    mean = float(diff.mean())
    sem = float(diff.std(ddof=1) / np.sqrt(n))
    crit = float(stats.t.ppf(0.975, n - 1))
    lo, hi = mean - crit * sem, mean + crit * sem
    boots = diff[rng.integers(0, n, size=(4000, n))].mean(axis=1)
    p_two = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return dict(n=n, mean=mean, lo=lo, hi=hi,
                boot_lo=float(np.quantile(boots, 0.025)),
                boot_hi=float(np.quantile(boots, 0.975)),
                wins=int((diff > 0).sum()), sign_p=p_two)


def main() -> None:
    rng = np.random.default_rng(20261129)
    jobs = [
        ("results/soft_lfdr_four_models_fixed_v1/fold_metrics.csv", "marginal", "soft_ap",
         ["dag_knn", "dag_ridge", "mlp_deepsets", "dag_gnn"]),
        ("results/modular_lowrank_soft_lfdr_v1/fold_metrics.csv", "mlp_base", "soft_ap",
         ["mlp_svd_profile", "gnn_svd_profile", "knn_one_sided", "ridge"]),
    ]
    for path, base, metric, models in jobs:
        frame = pd.read_csv(path)
        print("==", Path(path).parent.name, "vs", base, "|", metric, "==")
        for m in models:
            r = paired(frame, m, base, metric, rng)
            if r is None:
                continue
            print("  %-18s Δ=%+.4f  t95[%+.4f, %+.4f]  boot95[%+.4f, %+.4f]  wins %d/%d  sign_p=%.3f" % (
                m, r["mean"], r["lo"], r["hi"], r["boot_lo"], r["boot_hi"],
                r["wins"], r["n"], r["sign_p"]))
        print()


if __name__ == "__main__":
    main()