#!/usr/bin/env python3
"""Multi-kernel ridge and evidence-weighted neighbour transfer under the eval_protocol splits.

Same labels, same outer folds (seed, repeats, WBID-grouped K-fold) and same metric as
eval_protocol.py, so per-construct results can be paired with its `knn` / `ridge` rows.

Kernels   : K(w) = (1-w) * K_GO + w * K_TEXT, cosine kernels over perturbed genes.
            K_TEXT = cosine of PCA-64 of the OpenAI text-embedding-3-large gene descriptions
            (standardised, PCA fitted on the perturbed genes' features only, label-free).
Model MKR : kernel ridge on centred labels;  score = mu + K(te,tr) (K(tr,tr)+lam I)^-1 (Y-mu).
Model WKNN: top-k neighbours under K(w); weight = max(K,0)**gamma * r_i with
            r_i = calls_i / (calls_i + c)   (c = 0 -> r_i = 1): an evidence-reliability weight
            in the spirit of the Virtual Cell Challenge 2026 winners.
Tuning    : grids are fixed below, a priori. For every outer fold the config is chosen by an
            inner 5-fold WBID-grouped CV on the TRAINING constructs only (criterion: mean AP over
            inner-validation constructs with >= MIN_POS calls). Outer test folds never influence
            a choice. Ablations (GO-only, text-only, plain kNN) are subsets of the SAME inner
            score table, so every variant gets an equally tuned baseline.
Output    : results/eval_kernels_<labels>[_shuffle]/ ; --shuffle-control permutes the gene each
            construct's features come from (jointly for GO and text).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import eval_protocol as ep

TEXT_NPZ = Path("esm/text_emb.npz")
MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
W_TEXT = (0.0, 0.25, 0.5, 0.75, 1.0)
LAMBDAS = (3.0, 10.0, 30.0)
W_TEXT_KNN = (0.0, 0.5, 1.0)
K_NEI = (15, 31, 63)
GAMMAS = (1.0, 3.0)
C_REL = (0.0, 20.0)

CONFIGS = []


def set_grid(version):
    """v1: the grid fixed a priori.  v2: neighbours/gamma extended after v1 selected the upper
    edge of k (30/30 outer folds) and of gamma (27/30). Reported alongside v1, never instead of it."""
    global K_NEI, GAMMAS, CONFIGS
    if version == "v2":
        K_NEI, GAMMAS = (15, 31, 63, 127, 255), (1.0, 3.0, 6.0)
    CONFIGS[:] = ([("mkr", w, lam) for w in W_TEXT for lam in LAMBDAS]
                  + [("knn", w, k, g, c) for w in W_TEXT_KNN for k in K_NEI for g in GAMMAS for c in C_REL])


set_grid("v1")

# model name -> predicate selecting the configs it may choose among
SUBSETS = {
    "mkr_go": lambda c: c[0] == "mkr" and c[1] == 0.0,
    "mkr_text": lambda c: c[0] == "mkr" and c[1] == 1.0,
    "mkr_multi": lambda c: c[0] == "mkr",
    "wknn_go_plain": lambda c: c[0] == "knn" and c[1] == 0.0 and c[3] == 1.0 and c[4] == 0.0,   # only k tuned
    "wknn_go": lambda c: c[0] == "knn" and c[1] == 0.0,
    "wknn_multi": lambda c: c[0] == "knn",
}

G = {}   # populated before forking: Y, groups, kernels, ...


def fast_ap(y, s):
    o = np.argsort(-s, kind="stable")
    yy = y[o].astype(np.float64)
    tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(y) + 1) * yy).sum() / yy.sum())


def cosine_kernel(F):
    n = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    return n @ n.T


def build_kernels(groups, shuffle_seed=None):
    X = ep.go_features(list(groups))
    z = np.load(TEXT_NPZ, allow_pickle=False)
    pos = {str(g): i for i, g in enumerate(z["ids"])}
    E = np.asarray(z["emb"], np.float32)
    have = np.array([g in pos for g in groups])
    T = np.zeros((len(groups), E.shape[1]), np.float32)
    T[have] = E[[pos[g] for g in groups[have]]]
    Zs = (T - T[have].mean(0)) / np.maximum(T[have].std(0), 1e-8)
    P = np.zeros((len(groups), 64), np.float32)
    P[have] = PCA(n_components=64, svd_solver="randomized", iterated_power=5,
                  random_state=0).fit_transform(Zs[have]).astype(np.float32)
    if shuffle_seed is not None:
        perm = np.random.default_rng(shuffle_seed).permutation(len(groups))
        X, P = X[perm], P[perm]
    return cosine_kernel(X), cosine_kernel(P), float(have.mean())


def kern(w):
    return (1.0 - w) * G["Kgo"] + w * G["Kt"]


def mkr_fit(K, tr, Yc):
    e, V = np.linalg.eigh(K[np.ix_(tr, tr)])
    return np.maximum(e, 0.0), V, V.T @ Yc


def mkr_pred(K, tr, te, fit, lam, mu):
    e, V, P = fit
    return mu + ((K[np.ix_(te, tr)] @ V) / (e + lam)) @ P


def knn_pred(S, Ytr, k, gamma, c, marg):
    S = np.maximum(S, 0.0)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rel = np.ones(len(Ytr)) if c == 0.0 else (lambda n: n / (n + c))(Ytr.sum(1).astype(np.float64))
    w = np.take_along_axis(S, idx, 1) ** gamma * rel[idx]
    W = np.zeros_like(S)
    np.put_along_axis(W, idx, w, 1)
    tot = W.sum(1, keepdims=True)
    out = (W @ Ytr) / np.maximum(tot, 1e-12)
    out[tot[:, 0] <= 0] = marg
    return out


def predict_configs(tr, te, configs):
    """scores[config] -> (len(te), n_readouts) using `tr` as the training set."""
    Y = G["Y"]
    Ytr = Y[tr].astype(np.float64)
    mu = Ytr.mean(0)
    out, fits = {}, {}
    for cfg in configs:
        w = cfg[1]
        if cfg[0] == "mkr":
            if w not in fits:
                fits[w] = mkr_fit(kern(w), tr, Ytr - mu)
            out[cfg] = mkr_pred(kern(w), tr, te, fits[w], cfg[2], mu)
        else:
            if ("S", w) not in fits:
                fits[("S", w)] = kern(w)[np.ix_(te, tr)]
            out[cfg] = knn_pred(fits[("S", w)], Ytr, cfg[2], cfg[3], cfg[4], mu)
    return out, mu


def inner_scores(tr, seed):
    """Mean AP over inner-validation constructs with >= MIN_POS calls, per config."""
    Y, groups = G["Y"], G["groups"]
    rng = np.random.default_rng(seed)
    perm = tr[rng.permutation(len(tr))]
    acc = {cfg: [] for cfg in CONFIGS}
    for itr, iva in GroupKFold(INNER_FOLDS).split(perm, groups=groups[perm]):
        itr, iva = perm[itr], perm[iva]
        elig = iva[Y[iva].sum(1) >= MIN_POS]
        if len(elig) == 0:
            continue
        scores, mu = predict_configs(itr, elig, CONFIGS)
        for cfg, S in scores.items():
            S = S + 1e-6 * mu
            acc[cfg] += [fast_ap(Y[i], S[a]) for a, i in enumerate(elig)]
    return {cfg: (float(np.mean(v)) if v else -1.0) for cfg, v in acc.items()}


def outer_task(args):
    r, fold, tr, te, seed = args
    Y, groups = G["Y"], G["groups"]
    sc = inner_scores(tr, seed * 7919 + r * 101 + fold)
    chosen = {}
    for name, pred in SUBSETS.items():
        cand = [c for c in CONFIGS if pred(c)]
        chosen[name] = max(cand, key=lambda c: (sc[c], -cand.index(c)))   # first max in grid order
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
    sel = [{"repeat": r, "fold": fold, "model": n, "config": json.dumps(c),
            "inner_ap": sc[c]} for n, c in chosen.items()]
    return rows, sel


def paired_vs(df, base_path, min_pos=MIN_POS):
    """Add paired differences against eval_protocol's fixed-hyper-parameter knn/ridge, by (repeat, col)."""
    b = pd.read_csv(base_path)[["repeat", "col", "ap_knn", "ap_ridge", "ap_marginal"]]
    m = df.merge(b, on=["repeat", "col"], suffixes=("", "_ep"))
    assert np.allclose(m.ap_marginal, m.ap_marginal_ep), "outer folds differ from eval_protocol"
    return m


def summarise(m, models, min_pos, seed=0):
    d = m[m.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    out = []
    for name in ("marginal",) + tuple(models) + ("ep_knn", "ep_ridge"):
        col = {"ep_knn": "ap_knn", "ep_ridge": "ap_ridge"}.get(name, f"ap_{name}")
        row = {"model": name, "min_pos": min_pos, "n_wbids": len(d), "ap": d[col].mean()}
        if name != "marginal":
            for ref, rc in (("marginal", "ap_marginal"), ("ep_ridge", "ap_ridge"), ("ep_knn", "ap_knn")):
                if ref == name:
                    continue
                diff = (d[col] - d[rc]).values
                mean, lo, hi = ep._cluster_boot(diff, np.arange(len(diff)), seed=seed)
                row.update({f"d_vs_{ref}": mean, f"d_vs_{ref}_lo": lo, f"d_vs_{ref}_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--labels", default="dualfdr", choices=("dualfdr", "portal", "cos"))
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", choices=("v1", "v2"), default="v1")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    set_grid(a.grid)
    out = a.out or Path(f"results/eval_kernels_{a.labels}" + ("" if a.grid == "v1" else "_grid2")
                        + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels(a.labels, 0.05)
    groups = np.array(groups)
    Kgo, Kt, cov = build_kernels(groups, a.seed if a.shuffle_control else None)
    G.update(Y=Y, groups=groups, Kgo=Kgo, Kt=Kt)
    tasks = []
    for r in range(a.repeats):
        perm = np.random.default_rng(a.seed + r).permutation(len(groups))    # identical to eval_protocol.run
        for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(perm, groups=groups[perm])):
            tr, te = perm[tr], perm[te]
            assert not set(groups[tr]) & set(groups[te])
            tasks.append((r, fold, tr, te, a.seed))
    print(f"{len(tasks)} outer folds, {len(CONFIGS)} configs, text coverage {cov:.3f}", flush=True)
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
    base = Path(f"results/eval_protocol_{a.labels}" + ("" if not a.shuffle_control else "")) / (
        "per_condition_shuffle_control.csv" if a.shuffle_control else "per_condition_main.csv")
    m = paired_vs(df, base)
    summ = pd.concat([summarise(m, list(SUBSETS), t) for t in (MIN_POS, 5, 20)])
    summ.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "labels": a.labels, "shuffle_control": a.shuffle_control, "repeats": a.repeats, "folds": a.folds,
        "seed": a.seed, "inner_folds": INNER_FOLDS, "min_pos": MIN_POS, "w_text": W_TEXT, "lambdas": LAMBDAS,
        "grid": a.grid, "w_text_knn": W_TEXT_KNN, "k": K_NEI, "gamma": GAMMAS, "c_rel": C_REL, "n_configs": len(CONFIGS),
        "text_coverage": cov, "baseline_file": str(base)}, indent=2))
    pd.set_option("display.width", 220)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_ep_ridge", "d_vs_ep_ridge_lo", "d_vs_ep_ridge_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
