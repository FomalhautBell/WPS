#!/usr/bin/env python3
"""WBID-cluster bootstrap CIs for the two-step virtual prediction (pooled AP) and for the gates.

Rebuilds the out-of-fold scores of eval_twostep.py with the same folds and seeds (library-out, 3 repeats), for the
variants that matter, then bootstraps WBIDs:

  * a bootstrap replicate draws WBIDs with replacement; every construct of a drawn WBID enters with weight = number
    of times its WBID was drawn, and all its (construct, readout) cells carry that weight;
  * pooled AP of a replicate = weighted AP over all cells (equivalent to duplicating the drawn WBIDs), computed on the
    score order of the full data, tie-aware like sklearn (precision taken at each distinct score);
  * the same replicates are used for every variant and every repeat; a replicate's value is the mean over the repeats,
    so differences between variants are paired.

Reported: point estimate (full data, mean over repeats), 95% percentile CI, and paired differences.
Gates (construct level): AUC and AP with the same WBID resampling.
Output: results/eval_twostep_ci_dualfdr/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import eval_protocol as ep
from eval_stratum import TAU, gate_text, library_folds, load, p_knn, p_text
from eval_twostep import ctrl_expression, expression_proxy

VARIANTS = ("marginal", "onestep knn_all", "onestep text_all", "go_gate x knn_all", "proxy_go_expr_gate x knn_all",
            "ctrl_expr_gate x knn_all", "ctrl_go_expr_gate x knn_all", "ctrl_go_expr_gate x text_hard",
            "perfect_gate x knn_all")
CONTRASTS = (("ctrl_expr_gate x knn_all", "onestep knn_all"),
             ("ctrl_expr_gate x knn_all", "proxy_go_expr_gate x knn_all"),
             ("ctrl_go_expr_gate x knn_all", "proxy_go_expr_gate x knn_all"),
             ("ctrl_expr_gate x knn_all", "ctrl_go_expr_gate x knn_all"),
             ("proxy_go_expr_gate x knn_all", "onestep knn_all"),
             ("onestep knn_all", "marginal"),
             ("perfect_gate x knn_all", "ctrl_expr_gate x knn_all"))
GATES = ("go", "proxy_go_expr", "ctrl_expr", "ctrl_go_expr")


def oof(groups, Y, lib, X, T, fe_proxy, fe_ctrl, rep, seed):
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    y = (n >= TAU).astype(int)
    hasT = np.abs(T).sum(1) > 0
    S = {k: np.zeros((N, R), np.float32) for k in ("marg", "knn_all", "text_all", "text_hard")}
    G = {k: np.zeros(N) for k in GATES}
    for te in library_folds(lib, 10, seed + rep):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        hard = tr[n[tr] >= TAU]
        m_all, m_hard = Y[tr].mean(0), Y[hard].mean(0)
        S["marg"][te] = m_all
        S["knn_all"][te] = p_knn(X[tr], Y[tr], X[te], None, m_all)
        for name, idx, mg in (("all", tr, m_all), ("hard", hard, m_hard)):
            t = p_text(T[idx], Y[idx], T[te], None, mg)
            t[~hasT[te]] = mg
            S[f"text_{name}"][te] = t
        yb = y[tr].astype(float)
        g_te = ep.gate_scores(X[tr], yb, X[te])
        G["go"][te] = np.clip(g_te, 0, 1)
        g_tr = np.zeros(len(tr))
        for te2 in library_folds(lib[tr], 5, seed + 1000 + rep):
            tr2 = np.setdiff1d(np.arange(len(tr)), te2)
            tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
            g_tr[te2] = ep.gate_scores(X[tr][tr2], yb[tr2], X[tr][te2])
        lr = lambda A, B: LogisticRegression(max_iter=1000).fit(A, y[tr]).predict_proba(B)[:, 1]
        G["proxy_go_expr"][te] = lr(np.c_[g_tr, fe_proxy[tr]], np.c_[g_te, fe_proxy[te]])
        G["ctrl_expr"][te] = lr(fe_ctrl[tr], fe_ctrl[te])
        G["ctrl_go_expr"][te] = lr(np.c_[g_tr, fe_ctrl[tr]], np.c_[g_te, fe_ctrl[te]])
    perfect = y.astype(np.float32)[:, None]
    scores = {"marginal": S["marg"], "onestep knn_all": S["knn_all"], "onestep text_all": S["text_all"],
              "go_gate x knn_all": G["go"].astype(np.float32)[:, None] * S["knn_all"],
              "proxy_go_expr_gate x knn_all": G["proxy_go_expr"].astype(np.float32)[:, None] * S["knn_all"],
              "ctrl_expr_gate x knn_all": G["ctrl_expr"].astype(np.float32)[:, None] * S["knn_all"],
              "ctrl_go_expr_gate x knn_all": G["ctrl_go_expr"].astype(np.float32)[:, None] * S["knn_all"],
              "ctrl_go_expr_gate x text_hard": G["ctrl_go_expr"].astype(np.float32)[:, None] * S["text_hard"],
              "perfect_gate x knn_all": perfect * S["knn_all"]}
    return scores, G


class WeightedAP:
    """Tie-aware pooled AP for many cell weightings that differ only by a per-construct weight."""

    def __init__(self, score, Y):
        N, R = Y.shape
        s = score.ravel()
        order = np.argsort(-s, kind="stable")
        self.cidx = (order // R).astype(np.int32)
        self.y = Y.ravel()[order].astype(bool)
        ss = s[order]
        self.ends = np.r_[np.nonzero(ss[1:] != ss[:-1])[0], len(ss) - 1]

    def __call__(self, wc):
        w = wc[self.cidx]
        tp = np.cumsum(np.where(self.y, w, 0.0))[self.ends]
        al = np.cumsum(w)[self.ends]
        if tp[-1] <= 0:
            return np.nan
        dtp = np.diff(tp, prepend=0.0)
        prec = np.divide(tp, al, out=np.zeros_like(tp), where=al > 0)   # al == 0 only where dtp == 0 too
        return float(np.sum(dtp * prec) / tp[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, default=Path("results/eval_twostep_ci_dualfdr"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if (a.out / "pooled_ci.csv").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/pooled_ci.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, T = load(TAU)
    fe_proxy, fe_ctrl = expression_proxy(groups), ctrl_expression(groups)
    n = Y.sum(1).astype(int)
    y = (n >= TAU).astype(int)
    ids, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(0)
    mult = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(a.boot)])
    wc_boot = mult[:, inv].astype(np.float64)                      # (boot, constructs)
    ones = np.ones(len(groups))

    point = {v: [] for v in VARIANTS}
    boot = {v: np.zeros((a.repeats, a.boot)) for v in VARIANTS}
    gpoint = {g: [] for g in GATES}
    gboot = {g: np.zeros((a.repeats, a.boot, 2)) for g in GATES}
    for rep in range(a.repeats):
        scores, G = oof(groups, Y, lib, X, T, fe_proxy, fe_ctrl, rep, a.seed)
        for v in VARIANTS:
            wap = WeightedAP(scores[v], Y)
            point[v].append(wap(ones))
            if rep == 0 and v == "marginal":   # sanity check against sklearn on the full data
                ref = average_precision_score(Y.ravel(), scores[v].ravel())
                assert abs(ref - point[v][-1]) < 1e-9, (ref, point[v][-1])
            for b in range(a.boot):
                boot[v][rep, b] = wap(wc_boot[b])
            del wap
        for g in GATES:
            gpoint[g].append((roc_auc_score(y, G[g]), average_precision_score(y, G[g])))
            for b in range(a.boot):
                w = wc_boot[b]
                gboot[g][rep, b] = (roc_auc_score(y, G[g], sample_weight=w), average_precision_score(y, G[g], sample_weight=w))
        print(f"repeat {rep} done", flush=True)

    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    rows = []
    for v in VARIANTS:
        bm = boot[v].mean(0)
        lo, hi = ci(bm)
        rows.append({"variant": v, "pooled_ap": float(np.mean(point[v])), "ci95_low": lo, "ci95_high": hi})
    crows = []
    for v1, v2 in CONTRASTS:
        d = boot[v1].mean(0) - boot[v2].mean(0)
        lo, hi = ci(d)
        crows.append({"contrast": f"{v1}  minus  {v2}", "diff": float(np.mean(point[v1]) - np.mean(point[v2])),
                      "ci95_low": lo, "ci95_high": hi, "share_boot_le_0": float((d <= 0).mean())})
    grows = []
    for g in GATES:
        gp = np.array(gpoint[g]).mean(0)
        gb = gboot[g].mean(0)
        (al, ah), (pl, ph) = ci(gb[:, 0]), ci(gb[:, 1])
        grows.append({"gate": g, "auc": gp[0], "auc_ci95": [al, ah], "ap": gp[1], "ap_ci95": [pl, ph]})

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "pooled_ci.csv", index=False)
    pd.DataFrame(crows).to_csv(a.out / "contrasts_ci.csv", index=False)
    pd.DataFrame(grows).to_csv(a.out / "gate_ci.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({
        "tau": TAU, "repeats": a.repeats, "bootstrap": a.boot, "unit": "WBID", "n_wbids": int(len(ids)),
        "split": "library-out 10-fold (same folds and seeds as eval_twostep.py)", "seed": a.seed}, indent=2))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(crows).round(4).to_string(index=False))
    print(pd.DataFrame(grows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
