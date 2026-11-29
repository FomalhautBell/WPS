#!/usr/bin/env python3
"""Single evaluation protocol for WPS: delta-AP versus the marginal baseline.

Labels   : hard DE calls from cosineSimilarity_inputMat_stationery_metabolic.csv
           (nonzero -> 1). Fixed, external, never re-estimated per fold.
Splits   : repeated K-fold grouped by perturbed-gene WBID (no WBID is ever in
           both train and test).
Baseline : marginal = per-readout positive rate in the training conditions.
Metric   : (AP primary; R-precision secondary, see r_precision) for every held-out condition with >= MIN_POS positives, AP of the
           model ranking minus AP of the marginal ranking. Averaged over
           repeats per condition, then over conditions. 95% CI is a bootstrap
           over conditions (the unit; WBIDs are unique in this matrix).
Fixed    : hyper-parameters are set below and NOT tuned on held-out folds.
Control  : --shuffle-control permutes annotations across conditions; any
           model that still beats marginal there has a leak.

Usage: python eval_protocol.py [--repeats 3] [--folds 10] [--out results/eval_protocol_v1]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

LABELS = "cosineSimilarity_inputMat_stationery_metabolic.csv"
GAF = "worm_go/CAEEL-mod.gaf.gz"
OBO = "worm_go/go-basic.obo"
MIN_POS = 10           # eligibility threshold (primary); 5 and 20 reported as sensitivity
K_NEIGHBORS = 31       # fixed
RIDGE_ALPHA = 10.0     # fixed
TERM_MIN, TERM_MAX = 2, 150
MODELS = ("knn", "ridge")


def load_labels(path):
    df = pd.read_csv(path, index_col=0)
    return list(df.columns), list(df.index), (df.values.T != 0).astype(np.uint8)


def go_features(conds):
    parents, cur = collections.defaultdict(set), None
    for line in open(OBO):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: GO:"):
            cur = line[4:]
        elif line.startswith("is_a: ") and cur:
            parents[cur].add(line[6:].split()[0])
    memo = {}

    def anc(t):
        if t not in memo:
            s = {t}
            for p in parents.get(t, ()):
                s |= anc(p)
            memo[t] = s
        return memo[t]

    ann = collections.defaultdict(set)
    for line in gzip.open(GAF, "rt"):
        if line[0] == "!":
            continue
        f = line.split("\t")
        if "NOT" not in f[3]:
            ann[f[1]] |= anc(f[4])
    counts = collections.Counter(t for c in conds for t in ann.get(c, ()))
    keep = {t: i for i, t in enumerate(t for t, n in counts.items() if TERM_MIN <= n <= TERM_MAX)}
    X = np.zeros((len(conds), len(keep)), np.float32)
    for i, c in enumerate(conds):
        for t in ann.get(c, ()):
            if t in keep:
                X[i, keep[t]] = 1
    return X


def predict(model, Xtr, Ytr, Xte, marg):
    """Scores (n_test x n_readouts). Rows without annotation fall back to marginal."""
    norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    A, B = norm(Xtr), norm(Xte)
    has = Xte.sum(1) > 0
    if model == "knn":
        S = B @ A.T
        out = np.tile(marg, (len(Xte), 1))
        for a in np.where(has)[0]:
            idx = np.argsort(-S[a])[:K_NEIGHBORS]
            w = S[a, idx]
            if w.sum() > 0:
                out[a] = (w[:, None] * Ytr[idx]).sum(0) / w.sum()
    elif model == "ridge":
        # dual ridge on centred labels; exact, no tuning
        mu = Ytr.mean(0)
        K = A @ A.T + RIDGE_ALPHA * np.eye(len(A))
        coef = np.linalg.solve(K, Ytr - mu)
        out = mu + (B @ A.T) @ coef
        out[~has] = marg
    else:
        raise ValueError(model)
    return out + 1e-6 * marg  # deterministic tie-break by marginal


def r_precision(y, score):
    """Precision among the top-n scored readouts, n = number of true positives.
    Unlike AP it needs the model to commit to the right *number* of calls."""
    n = int(y.sum())
    return float(y[np.argsort(-score, kind="stable")[:n]].sum() / n)


def run(Y, X, groups, repeats, folds, seed):
    rows = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        perm = rng.permutation(len(groups))  # GroupKFold is deterministic; shuffle group order per repeat
        for tr, te in GroupKFold(folds).split(perm, groups=groups[perm]):
            tr, te = perm[tr], perm[te]
            assert not set(groups[tr]) & set(groups[te]), "group leak between train and test"
            marg = Y[tr].mean(0)
            scores = {m: predict(m, X[tr], Y[tr], X[te], marg) for m in MODELS}
            for a, i in enumerate(te):
                if Y[i].sum() < 5:
                    continue
                ap_m = average_precision_score(Y[i], marg)
                row = {"repeat": r, "cond": i, "npos": int(Y[i].sum()), "ap_marginal": ap_m,
                       "rp_marginal": r_precision(Y[i], marg)}
                for m in MODELS:
                    row[f"ap_{m}"] = average_precision_score(Y[i], scores[m][a])
                    row[f"rp_{m}"] = r_precision(Y[i], scores[m][a])
                rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, min_pos, seed=0):
    d = df[df.npos >= min_pos].groupby("cond").mean(numeric_only=True)  # collapse repeats per condition
    rng = np.random.default_rng(seed)
    out = []
    for m in ("marginal",) + MODELS:
        row = {"model": m, "min_pos": min_pos, "n_conditions": len(d)}
        for k in ("ap", "rp"):
            row[k] = d[f"{k}_{m}"].mean()
            if m != "marginal":
                diff = (d[f"{k}_{m}"] - d[f"{k}_marginal"]).values
                bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(2000)])
                row.update({f"delta_{k}": diff.mean(), f"{k}_ci95_low": np.percentile(bs, 2.5),
                            f"{k}_ci95_high": np.percentile(bs, 97.5)})
        if m != "marginal":
            row["frac_conditions_improved_ap"] = ((d[f"ap_{m}"] - d["ap_marginal"]) > 0).mean()
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, default=Path("results/eval_protocol_v1"))
    p.add_argument("--shuffle-control", action="store_true", help="permute annotations across conditions")
    a = p.parse_args()
    conds, readouts, Y = load_labels(LABELS)
    X = go_features(conds)
    if a.shuffle_control:
        X = X[np.random.default_rng(a.seed).permutation(len(conds))]
    groups = np.array(conds)
    df = run(Y, X, groups, a.repeats, a.folds, a.seed)
    tag = "shuffle_control" if a.shuffle_control else "main"
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / f"per_condition_{tag}.csv", index=False)
    summ = pd.concat([summarise(df, t) for t in (MIN_POS, 5, 20)])
    summ.to_csv(a.out / f"summary_{tag}.csv", index=False)
    (a.out / f"config_{tag}.json").write_text(json.dumps({
        "labels": LABELS, "min_pos_primary": MIN_POS, "k": K_NEIGHBORS, "ridge_alpha": RIDGE_ALPHA,
        "term_size": [TERM_MIN, TERM_MAX], "repeats": a.repeats, "folds": a.folds, "seed": a.seed,
        "n_conditions": len(conds), "n_readouts": len(readouts), "n_go_terms": int(X.shape[1]),
        "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 160)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
