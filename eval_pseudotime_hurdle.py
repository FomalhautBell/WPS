#!/usr/bin/env python3
"""Pseudo-time model with a two-part (hurdle) stage 1: does it respond, and if so how strongly?

Follow-up to eval_pseudotime.py (#16). There, stage 1 was one linear regression of u = log1p(calls) although ~40% of
perturbations have 0 calls; Spearman(pred, true) was 0.50 and the realistic model did not beat the best two-step one.

Design, declared before running
-------------------------------
Labels/splits : dualFDR < 0.05; library-out CV, 10 folds x `repeats`, same folds and seeds as eval_twostep.py.
Stage 1, part A (responds?) : pi = P(calls >= TAU) by logistic regression on [GO gate score (dual ridge on the
                indicator; training side inner out-of-fold), baseline expression (427 controls, log1p CPM), absent flag]
                -- the best a-priori gate of eval_twostep (#15).
Stage 1, part B (how strongly, given it responds) : on the responding training perturbations only, u regressed by
                least squares on [GO dual-ridge score of u (training side inner out-of-fold), expression, absent];
                sigma_B = SD of those training residuals.
Position distribution and baseline : with probability 1 - pi the perturbation sits with the non-responders, whose
                mean training response is used; with probability pi it sits on the responder axis near u_hat_B:
                responder training responses weighted by exp(-(u_j - u_hat_B)^2 / (2 sigma_B^2)).
Specific part : GO kNN (k=31) enrichment over the global marginal, multiplied on (as in #16).
Variants      : marginal | GO kNN | expression gate x GO kNN (#15) | linear pseudo-time x kNN (#16) |
                hurdle pseudo-time | hurdle pseudo-time x kNN.  No tuning.
Metrics       : stage-1 diagnostics (AUC of pi, Spearman of u_hat_B among responders, Spearman of E[u] vs true u);
                per-construct AP in >= 21 and 1-20 strata (delta vs marginal and vs GO kNN, WBID bootstrap);
                pooled AP with WBID-bootstrap CIs and paired contrasts.
Control       : --shuffle-control permutes GO features across constructs (expression left as is).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import eval_protocol as ep
from eval_pseudotime import EPS, pt_baseline
from eval_stratum import TAU, library_folds, load, p_knn
from eval_twostep import ctrl_expression
from eval_twostep_ci import WeightedAP

VARIANTS = ("marginal", "knn", "expr_gate x knn", "pt_linear x knn", "pt_hurdle", "pt_hurdle x knn")
CONTRASTS = (("pt_hurdle x knn", "expr_gate x knn"), ("pt_hurdle x knn", "pt_linear x knn"),
             ("pt_hurdle x knn", "knn"), ("pt_hurdle", "marginal"))


def inner_oof(groups, lib, X, idx, target, seed):
    """Training-side out-of-fold dual-ridge scores of `target` on GO, library-out 5-fold inside `idx`."""
    out = np.zeros(len(idx))
    for te2 in library_folds(lib[idx], 5, seed):
        tr2 = np.setdiff1d(np.arange(len(idx)), te2)
        tr2 = tr2[~np.isin(groups[idx][tr2], groups[idx][te2])]
        out[te2] = ep.gate_scores(X[idx][tr2], target[tr2], X[idx][te2])
    return out


def run_repeat(groups, Y, lib, X, fe, rep, seed):
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    u = np.log1p(n)
    resp = n >= TAU
    S = {v: np.zeros((N, R), np.float32) for v in VARIANTS}
    pi_all, uB_all, Eu_all = np.zeros(N), np.zeros(N), np.zeros(N)
    for te in library_folds(lib, 10, seed + rep):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        m_all = Y[tr].mean(0)
        knn = p_knn(X[tr], Y[tr], X[te], None, m_all)
        enrich = (knn + EPS) / (m_all + EPS)
        # (#15) expression gate, for the reference variant
        gate_e = LogisticRegression(max_iter=1000).fit(fe[tr], resp[tr]).predict_proba(fe[te])[:, 1]
        # (#16) linear stage 1 on all training perturbations
        gl_te = ep.gate_scores(X[tr], u[tr], X[te])
        gl_tr = inner_oof(groups, lib, X, tr, u[tr], seed + 1000 + rep)
        ols = LinearRegression().fit(np.c_[gl_tr, fe[tr]], u[tr])
        sig_l = float(np.std(u[tr] - ols.predict(np.c_[gl_tr, fe[tr]])))
        pt_lin = pt_baseline(Y[tr], u[tr], ols.predict(np.c_[gl_te, fe[te]]), sig_l)
        # hurdle part A: responds?
        yb = resp[tr].astype(float)
        ga_te = ep.gate_scores(X[tr], yb, X[te])
        ga_tr = inner_oof(groups, lib, X, tr, yb, seed + 1000 + rep)
        pi = LogisticRegression(max_iter=1000).fit(np.c_[ga_tr, fe[tr]], resp[tr]).predict_proba(np.c_[ga_te, fe[te]])[:, 1]
        # hurdle part B: how strongly, among responders
        trR, tr0 = tr[resp[tr]], tr[~resp[tr]]
        gb_te = ep.gate_scores(X[trR], u[trR], X[te])
        gb_tr = inner_oof(groups, lib, X, trR, u[trR], seed + 2000 + rep)
        olsB = LinearRegression().fit(np.c_[gb_tr, fe[trR]], u[trR])
        sig_B = float(np.std(u[trR] - olsB.predict(np.c_[gb_tr, fe[trR]])))
        uB = olsB.predict(np.c_[gb_te, fe[te]])
        base_R = pt_baseline(Y[trR], u[trR], uB, sig_B)
        base_0 = Y[tr0].mean(0)
        pt_h = ((1 - pi)[:, None] * base_0 + pi[:, None] * base_R).astype(np.float32)
        pi_all[te], uB_all[te] = pi, uB
        Eu_all[te] = (1 - pi) * u[tr0].mean() + pi * uB
        S["marginal"][te] = m_all
        S["knn"][te] = knn
        S["expr_gate x knn"][te] = gate_e[:, None] * knn
        S["pt_linear x knn"][te] = pt_lin * enrich
        S["pt_hurdle"][te] = pt_h + 1e-6 * m_all
        S["pt_hurdle x knn"][te] = pt_h * enrich
    return S, pi_all, uB_all, Eu_all


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_pseudotime_hurdle_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, _ = load(TAU)
    fe = ctrl_expression(groups)
    if a.shuffle_control:
        X = X[np.random.default_rng(a.seed).permutation(len(groups))]
    n = Y.sum(1)
    u = np.log1p(n)
    resp = n >= TAU
    ids, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    wc = (np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(a.boot)])[:, inv]
          if a.boot else np.zeros((0, len(groups))))
    ones = np.ones(len(groups))

    rows, point = [], {v: [] for v in VARIANTS}
    boot = {v: np.zeros((a.repeats, a.boot)) for v in VARIANTS}
    diag = []
    for rep in range(a.repeats):
        S, pi, uB, Eu = run_repeat(groups, Y, lib, X, fe, rep, a.seed)
        diag.append({"auc_pi": roc_auc_score(resp, pi), "ap_pi": average_precision_score(resp, pi),
                     "spearman_uB_responders": spearmanr(uB[resp], u[resp])[0],
                     "spearman_Eu_all": spearmanr(Eu, u)[0]})
        for i in np.where(n >= 1)[0]:
            r = {"repeat": rep, "col": int(i), "wbid": groups[i], "n_calls": int(n[i])}
            for v in VARIANTS:
                r[f"ap_{v}"] = average_precision_score(Y[i], S[v][i])
            rows.append(r)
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
    pooled = [{"variant": v, "pooled_ap": float(np.mean(point[v])),
               **dict(zip(("ci95_low", "ci95_high"), ci(boot[v].mean(0)) if a.boot else (np.nan, np.nan)))}
              for v in VARIANTS]
    contrasts = []
    for v1, v2 in CONTRASTS:
        lo, hi = ci(boot[v1].mean(0) - boot[v2].mean(0)) if a.boot else (np.nan, np.nan)
        contrasts.append({"contrast": f"{v1}  minus  {v2}", "diff": float(np.mean(point[v1]) - np.mean(point[v2])),
                          "ci95_low": lo, "ci95_high": hi})
    stage1 = pd.DataFrame(diag).mean().to_dict()

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "pooled_ci.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "contrasts_ci.csv", index=False)
    (out / "stage1.json").write_text(json.dumps(stage1, indent=2))
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "repeats": a.repeats, "bootstrap": a.boot, "seed": a.seed, "eps": EPS,
        "split": "library-out 10-fold (same folds/seeds as eval_twostep.py)", "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 220)
    print(json.dumps(stage1))
    print(pd.DataFrame(summ).round(4).to_string(index=False))
    print(pd.DataFrame(pooled).round(4).to_string(index=False))
    print(pd.DataFrame(contrasts).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
