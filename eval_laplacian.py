#!/usr/bin/env python3
"""Regularised Laplacian kernel on a text-kNN graph: semi-supervised smoothing across unlabeled perturbations.

Single factor on top of the text-kernel neighbour transfer.
Graph  : symmetric kNN graph (k in {10, 30}) built from the text kernel over ALL 1013 constructs.  Held-out constructs
         enter the graph with their FEATURES only (never their responses), so diffusion can pass through unlabeled
         nodes -- the one thing the plain kernel smoother cannot do.  (Transductive pre-processing, like the text PCA.)
Kernel : R = (I + alpha L_sym)^-1, cosine-normalised.  alpha in {100, 1000, 10000}, chosen from the kernel scale
         (top-5 neighbour similarity 0.18-0.33 / 0.56-0.59 / ... vs 0.675 for the text kernel), not from labels;
         alpha <= 10 gives an almost-identity kernel.
Model  : K = (1-h) K_text + h R, h in {0.25, 0.5, 1.0}; weighted neighbour mean over all training constructs, gamma in
         {1,3,6}.  Tuning/evaluation/shuffle control as in eval_kernels.py (shuffle permutes the features the graph is built from).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import eval_kernels as ek
import eval_protocol as ep
import laplacian_kernel as lk

MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
KNN = (10, 30)
ALPHAS = (100.0, 1000.0, 10000.0)
HS = (0.25, 0.5, 1.0)
GAMMAS = (1.0, 3.0, 6.0)
CONFIGS = [("base", None, None, None, g) for g in GAMMAS]
CONFIGS += [("L", k, al, h, g) for k in KNN for al in ALPHAS for h in HS for g in GAMMAS]
SUBSETS = {"base": lambda c: c[0] == "base", "laplacian": lambda c: True,
           "laplacian_mixed_only": lambda c: c[0] == "base" or c[3] < 1.0}
G = {}


def predict_configs(tr, te, configs):
    Ytr = G["Y"][tr].astype(np.float64)
    mu = Ytr.mean(0)
    out, S = {}, {}
    for cfg in configs:
        ck = cfg[:4]
        if ck not in S:
            K = G["Kt"] if cfg[0] == "base" else (1 - cfg[3]) * G["Kt"] + cfg[3] * G["R"][(cfg[1], cfg[2])]
            S[ck] = K[np.ix_(te, tr)]
        out[cfg] = ek.knn_pred(S[ck], Ytr, len(tr), cfg[4], 0.0, mu)
    return out, mu


def inner_scores(tr, seed):
    Y, groups = G["Y"], G["groups"]
    perm = tr[np.random.default_rng(seed).permutation(len(tr))]
    acc = {c: [] for c in CONFIGS}
    for itr, iva in GroupKFold(INNER_FOLDS).split(perm, groups=groups[perm]):
        itr, iva = perm[itr], perm[iva]
        elig = iva[Y[iva].sum(1) >= MIN_POS]
        if len(elig) == 0:
            continue
        scores, mu = predict_configs(itr, elig, CONFIGS)
        for cfg, Sm in scores.items():
            Sm = Sm + 1e-6 * mu
            acc[cfg] += [ek.fast_ap(Y[i], Sm[a]) for a, i in enumerate(elig)]
    return {c: (float(np.mean(v)) if v else -1.0) for c, v in acc.items()}


def outer_task(args):
    r, fold, tr, te, seed = args
    Y, groups = G["Y"], G["groups"]
    sc = inner_scores(tr, seed * 7919 + r * 101 + fold)
    chosen = {}
    for name, pred in SUBSETS.items():
        cand = [c for c in CONFIGS if pred(c)]
        chosen[name] = max(cand, key=lambda c: (sc[c], -cand.index(c)))
    need = sorted(set(chosen.values()), key=CONFIGS.index)
    scores, mu = predict_configs(tr, te, need)
    rows = []
    for a, i in enumerate(te):
        if Y[i].sum() < 5:
            continue
        y = Y[i]
        row = {"repeat": r, "col": int(i), "wbid": groups[i], "npos": int(y.sum()),
               "ap_marginal": average_precision_score(y, mu)}
        for name, cfg in chosen.items():
            row[f"ap_{name}"] = average_precision_score(y, scores[cfg][a] + 1e-6 * mu)
        rows.append(row)
    sel = [{"repeat": r, "fold": fold, "model": n, "config": json.dumps(c), "inner_ap": sc[c]} for n, c in chosen.items()]
    return rows, sel


def summarise(m, models, min_pos, seed=0):
    d = m[m.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    refs = {"marginal": "ap_marginal", "ep_ridge": "ap_ridge", "base": "ap_base"}
    out = []
    for name in ("marginal",) + tuple(models) + ("ep_ridge",):
        col = refs.get(name, f"ap_{name}")
        row = {"model": name, "min_pos": min_pos, "n_wbids": len(d), "ap": d[col].mean()}
        for ref, rc in refs.items():
            if ref == name or name == "marginal":
                continue
            mean, lo, hi = ep._cluster_boot((d[col] - d[rc]).values, np.arange(len(d)), seed=seed)
            row.update({f"d_vs_{ref}": mean, f"d_vs_{ref}_lo": lo, f"d_vs_{ref}_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = Path("results/eval_laplacian_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    Kgo, Kt, cov_t = ek.build_kernels(groups)
    if a.shuffle_control:
        pm = np.random.default_rng(a.seed).permutation(len(groups))
        Kt = Kt[np.ix_(pm, pm)]                       # the graph below is then built from the permuted features
    R = {}
    for k in KNN:
        A = lk.knn_graph(Kt, k)
        for al in ALPHAS:
            R[(k, al)] = lk.regularised_laplacian(A, al)
    G.update(Y=Y, groups=groups, Kt=Kt, R=R)

    tasks = []
    for r in range(a.repeats):
        perm = np.random.default_rng(a.seed + r).permutation(len(groups))
        for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(perm, groups=groups[perm])):
            tr, te = perm[tr], perm[te]
            assert not set(groups[tr]) & set(groups[te])
            tasks.append((r, fold, tr, te, a.seed))
    print(f"{len(tasks)} outer folds, {len(CONFIGS)} configs", flush=True)
    rows, sel = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (rw, sl) in enumerate(ex.map(outer_task, tasks), 1):
            rows += rw
            sel += sl
            print(f"  outer fold {k}/{len(tasks)} done", flush=True)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_condition.csv", index=False)
    pd.DataFrame(sel).to_csv(out / "selected_configs.csv", index=False)
    base = Path("results/eval_protocol_dualfdr") / ("per_condition_shuffle_control.csv" if a.shuffle_control
                                                    else "per_condition_main.csv")
    m = ek.paired_vs(df, base)
    summ = pd.concat([summarise(m, list(SUBSETS), t) for t in (MIN_POS, 5, 20)])
    summ.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "shuffle_control": a.shuffle_control, "knn": KNN, "alpha": ALPHAS, "h": HS, "gamma": GAMMAS,
        "n_configs": len(CONFIGS), "laplacian": "(I + alpha L_sym)^-1, cosine-normalised"}, indent=2))
    pd.set_option("display.width", 260)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_base", "d_vs_base_lo", "d_vs_base_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
