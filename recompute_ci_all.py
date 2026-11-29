#!/usr/bin/env python3
"""对所有结果目录重算置信区间，统一口径：先按实验单元折叠，再对单元做 t 区间。

旧做法把 repeat x fold 的每一次评估当独立样本，20 次 repeat 造成约 sqrt(20) 倍的
标准误低估。这里统一改成：每个 (model, repeat) 先取均值（重复实验是相关样本），
再对 repeat 求均值与 t 区间；没有 repeat 列的实验退化为按 fold，并在 unit 列标注。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ID_COLS = {"model", "repeat", "fold", "unit"}


def metric_columns(frame: pd.DataFrame) -> list[str]:
    cols = []
    for c in frame.columns:
        if c in ID_COLS or c.startswith("n_"):
            continue
        if pd.api.types.is_numeric_dtype(frame[c]):
            cols.append(c)
    return cols


def summarise(frame: pd.DataFrame, unit: str) -> pd.DataFrame:
    rows = []
    metrics = metric_columns(frame)
    for model, sub in frame.groupby("model", sort=False):
        for metric in metrics:
            vals = sub[metric].dropna().to_numpy(float)
            n = len(vals)
            if n == 0:
                continue
            mean = float(vals.mean())
            if n > 1:
                sd = float(vals.std(ddof=1))
                sem = sd / np.sqrt(n)
                crit = float(stats.t.ppf(0.975, n - 1))
                lo, hi = mean - crit * sem, mean + crit * sem
            else:
                sd = sem = lo = hi = np.nan
            rows.append({
                "model": model, "metric": metric, "unit": unit, "n_units": n,
                "mean": mean, "sd": sd, "sem": sem,
                "ci95_low": lo, "ci95_high": hi,
                "ci95_width": hi - lo if n > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    out_dir = root / "ci_corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    for exp in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "ci_corrected"):
        files = sorted(exp.glob("fold_metrics.csv")) + sorted(exp.glob("*/fold_metrics.csv"))
        if not files:
            continue
        frames = []
        for f in files:
            d = pd.read_csv(f)
            d["shard"] = f.parent.name if f.parent != exp else ""
            frames.append(d)
        frame = pd.concat(frames, ignore_index=True)
        if "repeat" in frame.columns and frame["repeat"].nunique() > 1:
            unit = "repeat"
            frame["unit"] = frame["repeat"].astype(str)
        else:
            unit = "fold"
            frame["unit"] = frame["fold"].astype(str)
        per_unit = frame.groupby(["model", "unit"])[metric_columns(frame)].mean().reset_index()
        table = summarise(per_unit, unit)
        if table.empty:
            continue
        table.insert(0, "experiment", exp.name)
        table.to_csv(out_dir / f"{exp.name}.csv", index=False)
        combined.append(table)
        print("%-50s models=%2d metrics=%2d unit=%s" % (
            exp.name, table["model"].nunique(), table["metric"].nunique(), unit))
    if combined:
        allt = pd.concat(combined, ignore_index=True)
        allt.to_csv(out_dir / "all_summary.csv", index=False)
        print("\ncombined rows:", len(allt), "->", out_dir / "all_summary.csv")


if __name__ == "__main__":
    main()
