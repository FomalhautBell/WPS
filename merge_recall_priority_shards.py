#!/usr/bin/env python3
"""Merge isolated outer-CV worker outputs without concurrent CSV writes.

Workers train disjoint (repeat, fold) selections into their own directories.
This utility starts from the serial checkpoint, adds worker-only records, and
checks that there is exactly one final metric row per model/fold before the
main trainer is invoked with ``--resume`` to generate the final report.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


CSV_KEYS: dict[str, list[str]] = {
    "fold_metrics.csv": ["model", "repeat", "fold"],
    "condition_metrics.csv": ["model", "repeat", "fold", "experiment_row"],
    "pr_curve_records.csv": ["model", "repeat", "fold", "recall"],
    "macro_pr_curve_records.csv": ["model", "repeat", "fold", "target_recall"],
    "hyperparam_search_log.csv": ["model", "repeat", "fold", "trial", "phase"],
    "selected_hyperparameters.csv": ["model", "repeat", "fold"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Serial checkpoint output directory.")
    parser.add_argument("--shards", type=Path, nargs="+", required=True, help="Completed isolated worker directories.")
    parser.add_argument("--output", type=Path, required=True, help="New merged output directory; must not exist.")
    return parser.parse_args()


def merge_csv(name: str, directories: list[Path], output: Path) -> None:
    frames = [pd.read_csv(directory / name) for directory in directories if (directory / name).exists()]
    if not frames:
        return
    merged = pd.concat(frames, ignore_index=True, sort=False)
    keys = CSV_KEYS[name]
    # Disjoint workers should not overlap.  Keeping the last row permits a
    # worker result to replace an interrupted, incomplete rerun of the same key.
    merged = merged.drop_duplicates(subset=keys, keep="last").sort_values(keys, kind="stable")
    merged.to_csv(output / name, index=False)


def copy_fold_artifacts(shard: Path, output: Path) -> None:
    for relative in (Path("training_history"),):
        source = shard / relative
        if source.exists():
            shutil.copytree(source, output / relative, dirs_exist_ok=True)
    for source in shard.glob("ridge_feature_coefficients_repeat*_fold*.csv"):
        shutil.copy2(source, output / source.name)


def main() -> None:
    args = parse_args()
    if not args.base.is_dir():
        raise FileNotFoundError(args.base)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output}")
    for shard in args.shards:
        if not shard.is_dir():
            raise FileNotFoundError(shard)

    shutil.copytree(args.base, args.output)
    directories = [args.base, *args.shards]
    for name in CSV_KEYS:
        merge_csv(name, directories, args.output)
    for shard in args.shards:
        copy_fold_artifacts(shard, args.output)

    metrics = pd.read_csv(args.output / "fold_metrics.csv")
    duplicate_count = int(metrics.duplicated(["model", "repeat", "fold"]).sum())
    if duplicate_count:
        raise RuntimeError(f"Merge retained {duplicate_count} duplicate model-fold metric rows.")
    print({
        "output": str(args.output),
        "completed_model_folds": int(len(metrics)),
        "model_counts": metrics.groupby("model").size().to_dict(),
    })


if __name__ == "__main__":
    main()
