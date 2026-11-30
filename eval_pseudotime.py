#!/usr/bin/env python3
"""Pseudo-time model: a perturbation lands at a random position on a shared axis, then adds its specific effect.

Idea (from the discussion of the two-step model): every perturbation moves the animal along one shared trajectory and
readouts are recruited in order along it. Where a perturbation stops is uncertain (a "floating probability"); its
expected position depends on the perturbed gene (baseline expression, annotation). Then a gene-specific effect is added.
Supporting check before this script: with the TRUE call count, a marginal computed over training perturbations of
similar strength beats the global marginal (responsive stratum +0.022 [+0.016, +0.027]; 1-20 calls +0.052).

Design, declared before running
-------------------------------
Labels/splits : dualFDR < 0.05; library-out CV, 10 folds x `repeats`, same folds and seeds as eval_twostep.py.
Position      : u = log1p(n_calls). Predicted from a-priori features only: GO (dual ridge regression of u on GO, the
                training-side score being inner out-of-fold) + baseline expression of the perturbed gene (427 controls,
                log1p CPM, and an 'absent' flag); ordinary least squares on these three. Uncertainty sigma = SD of the
                training residuals (with the inner out-of-fold GO score). The knockdown fold change is NOT used.
Pseudo-time baseline (PT): for a held-out perturbation i, mean training response weighted by
                w_ij = exp(-(u_j - u_hat_i)^2 / (2 sigma^2)) over training perturbations j (u_j = their true position).
                Oracle version: u_hat_i = true u_i and sigma = 0.5 (fixed), an upper bound.
Specific part : GO kNN (k=31) enrichment over the global marginal, (knn + 1e-3) / (marginal + 1e-3), multiplied onto PT.
Variants      : marginal | GO kNN one-step | expression gate x GO kNN (best of eval_twostep) | PT predicted |
                PT predicted x kNN enrichment | PT oracle | PT oracle x kNN enrichment.  No tuning.
Metrics       : per-construct AP in the >= 21-call stratum and in the 1-20 stratum (delta vs global marginal and paired
                vs GO kNN, WBID bootstrap); pooled AP over all cells with WBID-bootstrap CIs and paired contrasts
                (same replicates for all variants and repeats; tie-aware weighted AP from eval_twostep_ci.py).
Control       : --shuffle-control permutes the GO features across constructs (expression left as is); --boot 0 skips
                the pooled bootstrap.
Output        : results/eval_pseudotime_dualfdr[_shuffle]/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score

import eval_protocol as ep
from eval_stratum import TAU, library_folds, load, p_knn
from eval_twostep import ctrl_expression
from eval_twostep_ci import WeightedAP

ORACLE_SIGMA = 0.5
EPS = 1e-3
VARIANTS = ("marginal", "knn", "expr_gate x knn", "pt_pred", "pt_pred x knn_enrich", "pt_oracle", "pt_oracle x knn_enrich")
CONTRASTS = (("pt_pred x knn_enrich", "knn"), ("pt_pred x knn_enrich", "expr_gate x knn"), ("pt_pred", "marginal"),
             ("pt_pred x knn_enrich", "pt_pred"), ("pt_oracle", "marginal"), ("pt_oracle x knn_enrich", "knn"))


def pt_baseline(Ytr, u_tr, u_hat, sigma):
    W = np.exp(-((u_tr[None, :] - u_hat[:, None]) ** 2) / (2.0 * sigma ** 2))
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    return (W @ Ytr).astype(np.float32)


def run_repeat(groups, Y, lib, X, fe, rep, seed):
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    u = np.log1p(n)
    y = (n >= TAU).astype(int)
    S = {v: np.zeros((N, R), np.float32) for v in VARIANTS}
    st1 = np.zeros(N)
    sig = []
    for te in library_folds(lib, 10, seed + rep):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        m_all = Y[tr].mean(0)
        knn = p_knn(X[tr], Y[tr], X[te], None, m_all)
        enrich = (knn + EPS) / (m_all + EPS)
        # stage 1: position from GO (inner OOF on the training side) + baseline expression
        g_te = ep.gate_scores(X[tr], u[tr], X[te])
        g_tr = np.zeros(len(tr))
        for te2 in library_folds(lib[tr], 5, seed + 1000 + rep):
            tr2 = np.setdiff1d(np.arange(len(tr)), te2)
            tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
            g_tr[te2] = ep.gate_scores(X[tr][tr2], u[tr][tr2], X[tr][te2])
        A_tr, A_te = np.c_[g_tr, fe[tr]], np.c_[g_te, fe[te]]
        ols = LinearRegression().fit(A_tr, u[tr])
        u_hat = ols.predict(A_te)
        sigma = float(np.std(u[tr] - ols.predict(A_tr)))
        sig.append(sigma)
        st1[te] = u_hat
        pt_p = pt_baseline(Y[tr], u[tr], u_hat, sigma)
        pt_o = pt_baseline(Y[tr], u[tr], u[te], ORACLE_SIGMA)
        gate = LogisticRegression(max_iter=1000).fit(fe[tr], y[tr]).predict_proba(fe[te])[:, 1]
        S["marginal"][te] = m_all
        S["knn"][te] = knn
        S["expr_gate x knn"][te] = gate[:, None] * knn
        S["pt_pred"][te] = pt_p + 1e-6 * m_all
        S["pt_pred x knn_enrich"][te] = pt_p * enrich
        S["pt_oracle"][te] = pt_o + 1e-6 * m_all
        S["pt_oracle x knn_enrich"][te] = pt_o * enrich
    return S, st1, float(np.mean(sig))


def per_construct_ap(S, Y, groups, rep):
    n = Y.sum(1)
    rows = []
    for i in np.where(n >= 1)[0]:
        r = {"repeat": rep, "col": int(i), "wbid": groups[i], "n_calls": int(n[i])}
        for v in VARIANTS:
            r[f"ap_{v}"] = average_precision_score(Y[i], S[v][i])
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_pseudotime_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, _ = load(TAU)
    fe = ctrl_expression(groups)
    if a.shuffle_control:
        X = X[np.random.default_rng(a.seed).permutation(len(groups))]
    n = Y.sum(1)
    u = np.log1p(n)
    ids, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    wc = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(a.boot)])[:, inv] \
        if a.boot else np.zeros((0, len(groups)))
    ones = np.ones(len(groups))

    rows, point, boot, st1, sigmas = [], {v: [] for v in VARIANTS}, {v: np.zeros((a.repeats, a.boot)) for v in VARIANTS}, [], []
    for rep in range(a.repeats):
        S, uh, sg = run_repeat(groups, Y, lib, X, fe, rep, a.seed)
        st1.append(uh)
        sigmas.append(sg)
        rows += per_construct_ap(S, Y, groups, rep)
        for v in VARIANTS:
            w = WeightedAP(S[v], Y)
            point[v].append(w(ones))
            for b in range(a.boot):
                boot[v][rep, b] = w(wc[b].astype(np.float64))
            del w
        print(f"repeat {rep} done", flush=True)

    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)
    df = pd.DataFrame(rows)
    per = df.groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    summ = []
    for pname, mask in (("ge_21", per.n_calls >= TAU), ("calls_1_20", per.n_calls < TAU)):
        d = per[mask].groupby("wbid").mean(numeric_only=True)
        for v in VARIANTS:
            r = {"population": pname, "n_wbids": len(d), "variant": v, "ap": d[f"ap_{v}"].mean()}
            for base in ("marginal", "knn"):
                if v != base:
                    mu, lo, hi = ep._cluster_boot((d[f"ap_{v}"] - d[f"ap_{base}"]).values, np.arange(len(d)))
                    r.update({f"d_vs_{base}": mu, f"lo_vs_{base}": lo, f"hi_vs_{base}": hi})
            summ.append(r)
    pooled = []
    for v in VARIANTS:
        lo, hi = ci(boot[v].mean(0)) if a.boot else (np.nan, np.nan)
        pooled.append({"variant": v, "pooled_ap": float(np.mean(point[v])), "ci95_low": lo, "ci95_high": hi})
    contrasts = []
    for v1, v2 in CONTRASTS:
        dd = boot[v1].mean(0) - boot[v2].mean(0) if a.boot else np.array([])
        lo, hi = ci(dd)
        contrasts.append({"contrast": f"{v1}  minus  {v2}", "diff": float(np.mean(point[v1]) - np.mean(point[v2])),
                          "ci95_low": lo, "ci95_high": hi})
    uh = np.mean(st1, 0)
    from scipy.stats import spearmanr
    stage1 = {"spearman_pred_vs_true_logcalls": float(spearmanr(uh, u)[0]), "mean_sigma": float(np.mean(sigmas)),
              "coverage_1sigma": float(np.mean(np.abs(u - uh) <= np.mean(sigmas)))}

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "pooled_ci.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "contrasts_ci.csv", index=False)
    (out / "stage1.json").write_text(json.dumps(stage1, indent=2))
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "repeats": a.repeats, "bootstrap": a.boot, "seed": a.seed, "oracle_sigma": ORACLE_SIGMA,
        "eps": EPS, "split": "library-out 10-fold (same folds/seeds as eval_twostep.py)",
        "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 220)
    print(json.dumps(stage1))
    print(pd.DataFrame(summ).round(4).to_string(index=False))
    print(pd.DataFrame(pooled).round(4).to_string(index=False))
    print(pd.DataFrame(contrasts).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
