#!/usr/bin/env python3
"""Virtual end-to-end prediction: does a better gate (incl. one non-annotation feature) raise the pooled AP?

Follow-up to eval_stratum.py, where the two-step model did not beat one-step and a perfect gate gave ~0.20 pooled AP.

Design
------
Labels    : dualFDR < 0.05. Gate target: n_calls >= TAU (21; NOISE_FLOOR.md).
Splits    : library-out CV (as eval_stratum), `repeats` repeats.
Gates     : text   - text-kernel weighted mean of the training indicator (as eval_stratum)
            go     - dual ridge on GO (eval_protocol.gate_scores), clipped to [0, 1]
            expr   - logistic regression on an expression proxy of the perturbed gene (below), no annotation
            go_expr- logistic regression on [GO gate score, expression proxy]; the GO score fed to it on the training
                     side is itself out-of-fold (inner 5-fold library-out), so the combiner never sees in-sample scores
            perfect- the true indicator (ceiling)
Expression proxy (target gene's baseline expression, known in advance for any gene): fraction of the 1013 constructs in
            which the target gene, as a readout, passed EmpirDE's low-expression filter (dualFDR not NaN); plus an
            indicator for "below 0.855" (lowest fifth) and one for "not among the readouts at all". It does not use the
            response of the held-out construct (its own target cell is masked in the matrix anyway).
Conditional: text kernel and GO kNN (fixed hyper-parameters), trained on all constructs or only on n_calls >= TAU.
Metrics   : pooled AP over all (construct, readout) cells, the virtual-screen metric; a construct-weighted pooled AP
            (cell weights 1/max(n_calls,1)); gate AUC and gate AP (construct level, base rate = share >= TAU).
--expr ctrl: replace the proxy by the real baseline expression of the perturbed gene, mean log1p(CPM) over the 427
            empty-vector controls (data/ctrl_expression_427.csv.gz; wild-type baseline, so admissible a priori), plus an
            indicator for genes absent from that table. Results go to ..._ctrl[_shuffle]/.
            Knockdown fold change (data/knockdown_by_construct.csv) is NOT used: it is measured from the perturbed samples
            themselves, so it can only triage a finished run, not predict a new one.
Control   : --shuffle-control permutes GO and text features across constructs (the expression feature is left as is).
Output    : results/eval_twostep_dualfdr[_ctrl][_shuffle]/ ; not overwritten without --overwrite.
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

LOW_EXPR = 0.855   # lowest-fifth cut of the proxy among targets that are readouts (fixed before the runs)


def expression_proxy(groups):
    _, readouts, F = ep.read_matrix(ep.LABEL_SOURCES["dualfdr"])
    tested = (~np.isnan(F)).mean(1)
    ridx = {g: i for i, g in enumerate(readouts)}
    expr = np.array([tested[ridx[g]] if g in ridx else 0.0 for g in groups])
    absent = np.array([g not in ridx for g in groups])
    return np.c_[expr, expr < LOW_EXPR, absent].astype(float)


def ctrl_expression(groups):
    ctrl = pd.read_csv(ep.DATA / "ctrl_expression_427.csv.gz").set_index("gene")["ctrl_log1p_cpm"]
    e = np.array([ctrl.get(g, 0.0) for g in groups])
    absent = np.array([g not in ctrl.index for g in groups])
    return np.c_[e, absent].astype(float)


def run(groups, Y, lib, X, T, fe, repeats, seed):
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    y = (n >= TAU).astype(int)
    hasT = np.abs(T).sum(1) > 0
    yall = Y.ravel()
    w_cell = np.repeat(1.0 / np.maximum(n, 1), R)
    rows, gates = [], []
    for rep in range(repeats):
        S = {k: np.zeros((N, R), np.float32) for k in ("marg", "text_all", "text_hard", "knn_all", "knn_hard")}
        G = {k: np.zeros(N) for k in ("text", "go", "expr", "go_expr")}
        for te in library_folds(lib, 10, seed + rep):
            tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
            hard = tr[n[tr] >= TAU]
            m_all, m_hard = Y[tr].mean(0), Y[hard].mean(0)
            S["marg"][te] = m_all
            for name, idx, mg in (("all", tr, m_all), ("hard", hard, m_hard)):
                t = p_text(T[idx], Y[idx], T[te], None, mg)
                t[~hasT[te]] = mg
                S[f"text_{name}"][te] = t
                S[f"knn_{name}"][te] = p_knn(X[idx], Y[idx], X[te], None, mg)
            yb = y[tr].astype(float)
            gt = gate_text(T[tr], yb, T[te])
            gt[~hasT[te]] = yb.mean()
            G["text"][te] = gt
            g_te = ep.gate_scores(X[tr], yb, X[te])
            G["go"][te] = np.clip(g_te, 0, 1)
            g_tr = np.zeros(len(tr))
            for te2 in library_folds(lib[tr], 5, seed + 1000 + rep):
                tr2 = np.setdiff1d(np.arange(len(tr)), te2)
                tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
                g_tr[te2] = ep.gate_scores(X[tr][tr2], yb[tr2], X[tr][te2])
            G["expr"][te] = LogisticRegression(max_iter=1000).fit(fe[tr], y[tr]).predict_proba(fe[te])[:, 1]
            G["go_expr"][te] = LogisticRegression(max_iter=1000).fit(np.c_[g_tr, fe[tr]], y[tr]).predict_proba(
                np.c_[g_te, fe[te]])[:, 1]
        for k, g in G.items():
            gates.append({"repeat": rep, "gate": k, "auc": roc_auc_score(y, g), "ap": average_precision_score(y, g)})
        G["perfect"] = y.astype(float)

        def score(s):
            return (average_precision_score(yall, s.ravel()), average_precision_score(yall, s.ravel(), sample_weight=w_cell))

        res = {"marginal": score(S["marg"]), "onestep text_all": score(S["text_all"]), "onestep knn_all": score(S["knn_all"])}
        for gname, g in G.items():
            for c in ("text_hard", "text_all", "knn_hard", "knn_all"):
                res[f"{gname}_gate x {c}"] = score(g.astype(np.float32)[:, None] * S[c])
        rows += [{"repeat": rep, "variant": k, "pooled_ap": a, "weighted_ap": b} for k, (a, b) in res.items()]
        print(f"repeat {rep} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(gates)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--expr", choices=("proxy", "ctrl"), default="proxy", help="expression feature for the gate")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_twostep_dualfdr" + ("_ctrl" if a.expr == "ctrl" else "")
                        + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, T = load(TAU)
    fe = ctrl_expression(groups) if a.expr == "ctrl" else expression_proxy(groups)
    if a.shuffle_control:
        perm = np.random.default_rng(a.seed).permutation(len(groups))
        X, T = X[perm], T[perm]
    df, gates = run(groups, Y, lib, X, T, fe, a.repeats, a.seed)
    summ = df.groupby("variant", sort=False)[["pooled_ap", "weighted_ap"]].agg(["mean", "std"])
    summ.columns = [f"{x}_{y}" for x, y in summ.columns]
    gsum = gates.groupby("gate", sort=False)[["auc", "ap"]].agg(["mean", "std"])
    gsum.columns = [f"{x}_{y}" for x, y in gsum.columns]

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pooled_per_repeat.csv", index=False)
    summ.to_csv(out / "summary.csv")
    gates.to_csv(out / "gate_per_repeat.csv", index=False)
    gsum.to_csv(out / "gate_summary.csv")
    n = Y.sum(1)
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "repeats": a.repeats, "seed": a.seed, "split": "library-out 10-fold",
        "expr_feature": a.expr, "low_expr_cut": LOW_EXPR, "gate_base_rate": float((n >= TAU).mean()),
        "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    print(gsum.round(3).to_string())


if __name__ == "__main__":
    main()
