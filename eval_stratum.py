#!/usr/bin/env python3
"""Stratified evaluation at the noise floor (calls >= TAU) and two simple revisits of retired branches.

Design, declared before running
-------------------------------
Labels     : dualFDR < 0.05 (NaN = not called), as in eval_protocol.py. n_calls = labels per construct.
Stratum    : "responsive" = n_calls >= TAU (21; NOISE_FLOOR.md).
Splits     : library-out CV (72 libraries -> `folds` folds; train never contains the test library nor the test WBIDs).
Models     : fixed hyper-parameters, no tuning: GO kNN (k=31), GO dual ridge (alpha=10), text kernel (OpenAI
             embedding, cosine^3 weighted mean over all training constructs). Same as eval_protocol / eval_kernels' defaults.
Training   : three variants of the *training set* for each model (the only thing that changes)
               all  : every training construct
               hard : only training constructs with n_calls >= TAU                 (retired 'hurdle', RESP_MIN=5 -> now TAU)
               soft : every training construct with n_calls >= 1, weight n/(n+TAU) (retired 'evidence weighting', c=TAU)
Baselines  : marginal over all training constructs (the protocol baseline), and marginal over the 'hard' training set
             (the fair baseline when we only ever predict for responsive constructs).
Metric     : AP per held-out construct, minus baseline AP; repeats -> construct -> WBID; 95% CI by WBID cluster bootstrap.
             Primary population: held-out constructs with n_calls >= TAU. Also reported: n_calls >= 10 (old protocol), and
             1 <= n_calls < TAU (what the stratum leaves out).
Gate       : does the annotation predict n_calls >= TAU (and >= 10)? AUC, same splits, ridge on GO and text kernel.
Two-step   : pooled AP over all (construct, readout) cells: one-step vs gate x conditional (text kernel and GO kNN trained on
             'hard'), with the perfect gate as the ceiling.
Control    : --shuffle-control permutes GO and text features across constructs; every gain over marginal should vanish.

Output: results/eval_stratum_dualfdr[_shuffle]/ ; an existing run is not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import eval_protocol as ep

TAU = 21
K, ALPHA, GAMMA = ep.K_NEIGHBORS, ep.RIDGE_ALPHA, 3
PRE = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.pre_RNAi_WBID.csv.gz"
TEXT = Path("esm/text_emb.npz")
VARIANTS = ("all", "hard", "soft")
MODELS = ("knn", "ridge", "text")
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def _header(path):
    with gzip.open(path, "rt") as fh:
        return next(csv.reader(fh))[1:]


def load(tau):
    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    # library of every construct: occurrence-align the WBID columns to the construct-keyed matrix
    cols = ep.occurrence_align(list(groups), _header(ep.LFC_PATH))
    keys = _header(PRE)
    lib = np.array([re.search(r"(met\d+_lib\d+)$", keys[j]).group(1) for j in cols])
    X, _ = ep.go_shared_features(list(groups), readouts)
    with np.load(TEXT, allow_pickle=False) as t:
        tid = {g: i for i, g in enumerate(t["ids"])}
        emb = t["emb"]
    T = np.zeros((len(groups), emb.shape[1]), np.float32)
    for i, g in enumerate(groups):
        if g in tid:
            T[i] = emb[tid[g]]
    return groups, readouts, Y.astype(np.float32), lib, X, _norm(T)


def wmean(Y, u):
    return Y.mean(0) if u is None else (u[:, None] * Y).sum(0) / u.sum()


def p_knn(Xtr, Ytr, Xte, u, marg):
    A, B = _norm(Xtr), _norm(Xte)
    S, out = B @ A.T, np.tile(marg, (len(Xte), 1))
    for a in np.where(Xte.sum(1) > 0)[0]:
        idx = np.argsort(-S[a])[:K]
        w = S[a, idx] * (1.0 if u is None else u[idx])
        if w.sum() > 0:
            out[a] = (w[:, None] * Ytr[idx]).sum(0) / w.sum()
    return out + 1e-6 * marg


def p_ridge(Xtr, Ytr, Xte, u, marg):
    A, B = _norm(Xtr), _norm(Xte)
    mu = wmean(Ytr, u)
    reg = ALPHA * (np.eye(len(A)) if u is None else np.diag(1.0 / u))
    coef = np.linalg.solve(A @ A.T + reg, Ytr - mu)
    out = mu + (B @ A.T) @ coef
    out[Xte.sum(1) == 0] = marg
    return out + 1e-6 * marg


def p_text(Ttr, Ytr, Tte, u, marg):
    S = np.maximum(Tte @ Ttr.T, 0.0) ** GAMMA
    if u is not None:
        S = S * u
    out, ok = np.tile(marg, (len(Tte), 1)), S.sum(1) > 0
    out[ok] = (S[ok] @ Ytr) / S[ok].sum(1, keepdims=True)
    return out


def gate_text(Ttr, ytr, Tte):
    S = np.maximum(Tte @ Ttr.T, 0.0) ** GAMMA
    ok = S.sum(1) > 0
    out = np.full(len(Tte), ytr.mean())
    out[ok] = (S[ok] @ ytr) / S[ok].sum(1)
    return out


def library_folds(lib, folds, seed):
    ul = np.unique(lib)
    order = np.random.default_rng(seed).permutation(ul)
    fold_of = {l: i % folds for i, l in enumerate(order)}
    f = np.array([fold_of[l] for l in lib])
    return [np.where(f == k)[0] for k in range(folds)]


def train_sets(tr, n, tau):
    """name -> (train indices, weights or None)."""
    hard = tr[n[tr] >= tau]
    soft = tr[n[tr] >= 1]
    return {"all": (tr, None), "hard": (hard, None), "soft": (soft, n[soft] / (n[soft] + tau))}


def run(groups, Y, lib, X, T, tau, repeats, folds, seed):
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    hasT = np.abs(T).sum(1) > 0
    rows, gate, pooled = [], [], []
    for r in range(repeats):
        full = {k: np.zeros((N, R), np.float32) for k in
                ("marg", "text_all", "text_hard", "knn_all", "knn_hard")}
        g21 = np.zeros(N)
        for te in library_folds(lib, folds, seed + r):
            tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
            assert not set(lib[tr]) & set(lib[te]) and not set(groups[tr]) & set(groups[te]), "leak"
            sets = train_sets(tr, n, tau)
            marg = {v: wmean(Y[idx], u) for v, (idx, u) in sets.items()}
            sc = {}
            for v, (idx, u) in sets.items():
                sc[("knn", v)] = p_knn(X[idx], Y[idx], X[te], u, marg[v])
                sc[("ridge", v)] = p_ridge(X[idx], Y[idx], X[te], u, marg[v])
                sc[("text", v)] = p_text(T[idx], Y[idx], T[te], u, marg[v])
                sc[("text", v)][~hasT[te]] = marg[v]
            for thr in (10, tau):
                yb = (n[tr] >= thr).astype(float)
                gr = ep.gate_scores(X[tr], yb, X[te])
                gt = gate_text(T[tr], yb, T[te])
                gt[~hasT[te]] = yb.mean()
                gate += [{"repeat": r, "col": int(i), "wbid": groups[i], "thr": thr, "y": int(n[i] >= thr),
                          "ridge_go": float(a), "text": float(b)} for i, a, b in zip(te, gr, gt)]
                if thr == tau:
                    g21[te] = gt
            full["marg"][te] = marg["all"]
            for key in ("text", "knn"):
                full[f"{key}_all"][te] = sc[(key, "all")]
                full[f"{key}_hard"][te] = sc[(key, "hard")]
            for a, i in enumerate(te):
                if n[i] < 1:
                    continue
                y = Y[i]
                row = {"repeat": r, "col": int(i), "wbid": groups[i], "n_calls": int(n[i]),
                       "ap_marg_all": average_precision_score(y, marg["all"]),
                       "ap_marg_hard": average_precision_score(y, marg["hard"]),
                       "ap_marg_soft": average_precision_score(y, marg["soft"])}
                for (m, v), s in sc.items():
                    row[f"ap_{m}_{v}"] = average_precision_score(y, s[a])
                rows.append(row)
        # pooled AP over all cells: one-step vs gate x conditional vs perfect gate
        yall, oracle = Y.ravel(), (n >= tau).astype(np.float32)[:, None]
        g = g21.astype(np.float32)[:, None]
        sc_p = {"marginal": full["marg"], "text_onestep": full["text_all"], "knn_onestep": full["knn_all"],
                "text_twostep": g * full["text_hard"], "knn_twostep": g * full["knn_hard"],
                "text_oracle_gate": oracle * full["text_hard"], "knn_oracle_gate": oracle * full["knn_hard"]}
        pooled.append({"repeat": r, **{k: float(average_precision_score(yall, v.ravel())) for k, v in sc_p.items()}})
    return pd.DataFrame(rows), pd.DataFrame(gate), pd.DataFrame(pooled)


def _boot(d):
    return ep._cluster_boot(np.asarray(d, float), np.arange(len(d)))


def summarise(df, tau):
    per = df.groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()    # repeats -> construct
    pops = {"ge_tau": per.n_calls >= tau, "ge_10": per.n_calls >= 10, "lt_tau_ge_1": per.n_calls < tau}
    out = []
    for pname, mask in pops.items():
        d = per[mask].groupby("wbid").mean(numeric_only=True)                    # constructs -> WBID
        row0 = {"population": pname, "n_wbids": len(d), "marginal_all_ap": d.ap_marg_all.mean(),
                "marginal_hard_ap": d.ap_marg_hard.mean()}
        for m in MODELS:
            for v in VARIANTS:
                c = f"ap_{m}_{v}"
                r = dict(row0, model=m, train=v, ap=d[c].mean())
                for base in ("all", "hard"):
                    mu, lo, hi = _boot((d[c] - d[f"ap_marg_{base}"]).values)
                    r.update({f"d_vs_marg_{base}": mu, f"lo_{base}": lo, f"hi_{base}": hi})
                if v != "all":                                                   # paired against the same model trained on all
                    mu, lo, hi = _boot((d[c] - d[f"ap_{m}_all"]).values)
                    r.update({"d_vs_train_all": mu, "lo_vs_train_all": lo, "hi_vs_train_all": hi})
                out.append(r)
    return pd.DataFrame(out)


def gate_auc(gate):
    g = gate.groupby(["thr", "col", "wbid"]).mean(numeric_only=True).reset_index()
    rng, out = np.random.default_rng(0), {}
    for thr, d in g.groupby("thr"):
        ids, inv = np.unique(d.wbid.values, return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(ids))]
        for m in ("ridge_go", "text"):
            bs = []
            for _ in range(1000):
                i = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
                if 0 < d.y.values[i].sum() < len(i):
                    bs.append(roc_auc_score(d.y.values[i], d[m].values[i]))
            out[f"{m}_ge_{thr}"] = {"n_constructs": len(d), "n_positive": int(d.y.sum()),
                                    "auc": float(roc_auc_score(d.y, d[m])),
                                    "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tau", type=int, default=TAU)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_stratum_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, T = load(a.tau)
    if a.shuffle_control:
        perm = np.random.default_rng(a.seed).permutation(len(groups))
        X, T = X[perm], T[perm]
    df, gate, pooled = run(groups, Y, lib, X, T, a.tau, a.repeats, a.folds, a.seed)
    summ = summarise(df, a.tau)
    ga = gate_auc(gate)

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    pooled.to_csv(out / "pooled_ap.csv", index=False)
    (out / "gate_auc.json").write_text(json.dumps(ga, indent=2))
    n = Y.sum(1)
    (out / "config.json").write_text(json.dumps({
        "tau": a.tau, "k": K, "ridge_alpha": ALPHA, "text_gamma": GAMMA, "repeats": a.repeats, "folds": a.folds,
        "seed": a.seed, "split": "library-out (no test library, no test WBID in training)",
        "n_constructs": int(len(groups)), "n_libraries": int(len(set(lib))), "n_ge_tau": int((n >= a.tau).sum()),
        "n_wbids_ge_tau": int(len(set(groups[n >= a.tau]))), "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 250)
    cols = ["population", "model", "train", "n_wbids", "marginal_all_ap", "ap", "d_vs_marg_all", "lo_all", "hi_all",
            "d_vs_marg_hard", "d_vs_train_all"]
    print(summ[summ.population == "ge_tau"][cols].round(4).to_string(index=False))
    print("gate AUC:", json.dumps(ga))
    print(pooled.mean(numeric_only=True).drop("repeat").round(4).to_string())


if __name__ == "__main__":
    main()
