#!/usr/bin/env python3
"""Perturbation-side modules, single factor: do module centroids denoise the training responses?

Factor : the TRAINING perturbations' response profiles are replaced by  Y_dn = (1-lam) Y + lam * C,  where C_i is the
         mean response of the OTHER members of i's module(s) (leave-one-out, so a construct never contributes to its own
         centroid); constructs without another member keep Y.  lam = 0 is the plain model.
Modules (two sources):
  prior : annotation modules of the perturbed gene -- WormCat L2, WormCat L3, WormPath L3 (memberships from readout_modules.py)
  data  : KMeans (M in {20, 60, 150}) on the top-50 SVD scores of the TRAINING responses; recomputed inside every
          outer training set and inside every inner CV split, never touching held-out responses.
Everything else is unchanged: text kernel, k = all neighbours, gamma in {1,3,6}, same outer folds (asserted), inner
5-fold WBID-grouped CV on training constructs, a priori grids, ablations = subsets of one score table.  The readout side
stays at the gene level.  Shuffle control permutes which gene each construct's features (kernel AND prior memberships)
come from.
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
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.extmath import randomized_svd

import eval_kernels as ek
import eval_protocol as ep
from readout_modules import membership_wormcat, membership_wormpath

MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
LAMS = (0.5, 1.0)
PRIOR = ("WormCat L2", "WormCat L3", "WormPath L3")
DATA_M = (20, 60, 150)
GAMMAS = (1.0, 3.0, 6.0)

CONFIGS = [("base", None, None, g) for g in GAMMAS]
CONFIGS += [("prior", name, lam, g) for name in PRIOR for lam in LAMS for g in GAMMAS]
CONFIGS += [("data", m, lam, g) for m in DATA_M for lam in LAMS for g in GAMMAS]
SUBSETS = {
    "base": lambda c: c[0] == "base",
    "prior_any": lambda c: c[0] in ("base", "prior"),
    "data_any": lambda c: c[0] in ("base", "data"),
    "both_any": lambda c: True,
    "prior_wormcat_l2": lambda c: c[0] == "base" or (c[0] == "prior" and c[1] == "WormCat L2"),
    "prior_wormpath_l3": lambda c: c[0] == "base" or (c[0] == "prior" and c[1] == "WormPath L3"),
}
G = {}


def loo_centroid(M, Y):
    """Mean response of the other members of each row's module(s); rows without another member return their own Y."""
    n = M.sum(0)
    valid = n > 1
    Mv = M[:, valid].astype(np.float64)
    nv = n[valid]
    S = Mv.T @ Y                                              # module sums
    c = Mv.sum(1)                                             # number of usable modules per row
    num = (Mv / (nv - 1)) @ S - Y * (Mv / (nv - 1)).sum(1, keepdims=True)
    out = np.where(c[:, None] > 0, num / np.maximum(c, 1)[:, None], Y)
    return out


def data_modules(tr, m):
    key = (tuple(tr[:5]), len(tr), m)
    if key in G["_cache"]:
        return G["_cache"][key]
    Ytr = G["Y"][tr].astype(np.float64)
    U, S, Vt = randomized_svd(Ytr - Ytr.mean(0), 50, random_state=0)
    emb = U * S
    lab = KMeans(n_clusters=m, n_init=3, random_state=0).fit_predict(emb)
    M = np.zeros((len(tr), m)); M[np.arange(len(tr)), lab] = 1
    G["_cache"][key] = M
    return M


def denoised(tr, cfg):
    Ytr = G["Y"][tr].astype(np.float64)
    if cfg[0] == "base":
        return Ytr
    lam = cfg[2]
    M = G["Mprior"][cfg[1]][tr] if cfg[0] == "prior" else data_modules(tr, cfg[1])
    return (1 - lam) * Ytr + lam * loo_centroid(M, Ytr)


def predict_configs(tr, te, configs):
    Ytr = G["Y"][tr].astype(np.float64)
    mu = Ytr.mean(0)
    K = G["Kt"][np.ix_(te, tr)]
    out, D = {}, {}
    for cfg in configs:
        dk = cfg[:3]
        if dk not in D:
            D[dk] = denoised(tr, cfg)
        out[cfg] = ek.knn_pred(K, D[dk], len(tr), cfg[3], 0.0, mu)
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
    out = Path("results/eval_pert_modules_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    Kgo, Kt, cov_t = ek.build_kernels(groups)
    genes = list(groups)
    Mprior = {"WormCat L2": membership_wormcat(genes, 2), "WormCat L3": membership_wormcat(genes, 3),
              "WormPath L3": membership_wormpath(genes, 3)}
    if a.shuffle_control:
        pm = np.random.default_rng(a.seed).permutation(len(groups))
        Kt = Kt[np.ix_(pm, pm)]
        Mprior = {k: v[pm] for k, v in Mprior.items()}
    for k, M in Mprior.items():
        print(f"prior modules {k}: {M.shape[1]} modules, perturbed constructs covered {100 * (M.sum(1) > 0).mean():.1f}%", flush=True)
    G.update(Y=Y, groups=groups, Kt=Kt, Mprior=Mprior, _cache={})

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
        "shuffle_control": a.shuffle_control, "lambda": LAMS, "prior": PRIOR, "data_M": DATA_M, "gamma": GAMMAS,
        "n_configs": len(CONFIGS), "svd_dims": 50}, indent=2))
    pd.set_option("display.width", 260)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_base", "d_vs_base_lo", "d_vs_base_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
