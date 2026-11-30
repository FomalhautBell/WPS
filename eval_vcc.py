#!/usr/bin/env python3
"""WPS scored with the Virtual Cell Challenge ruler (cell-eval 'vcc' profile: DES, PDS, MAE, baseline-normalised).

Reference implementation read: ArcInstitute/cell-eval (src/cell_eval/_score.py, metrics/_anndata.py, _types/_de.py).
VCC per perturbation:
  DES  overlap_at_N   true DE genes (FDR < 0.05) sorted by |log2FC|, N of them; predicted DE genes sorted the same
                      way; |top-N(pred) & true| / N; a perturbation without true DE genes scores 0
  PDS  discrimination_score_l1   L1 distance between the predicted effect (pred mean - ctrl mean) and every
                      perturbation's real effect, target gene excluded; score = 1 - rank(own real effect) / n_perts
  MAE  mean absolute error of the pseudobulk profile
Overall: each metric's mean over perturbations is normalised against a baseline that predicts the mean perturbation
profile for everyone: (u - b) / (1 - b) for DES and PDS, 1 - u / b for MAE; clipped at 0; the three are averaged.

Mapping to WPS (bulk, 3 replicates; declared before running)
------------------------------------------------------------
Effect      raw DESeq2 log2FC, NaN -> 0, clipped to |log2FC| <= 10 (the WPS analogue of pred mean - ctrl mean);
            MAE on the same effect (control profile shared, so expression MAE = effect MAE).
True DE     dualFDR < 0.05 (the protocol label), sorted by |log2FC|.
Pred DE     the model has no DE test, so its top-N genes by predicted call probability are used (= R-precision).
Candidates  for PDS: every construct except the other constructs of the same gene; the target gene's readout is
            excluded from the distance, as in cell-eval.
Models      out-of-fold, library-out 10 folds (seed 20261129), never the test library or gene in training:
              baseline   training mean call rate / mean effect (= cell-eval's base_mean, = our marginal)
              knn_go     GO cosine kNN (k = 31): mean calls / mean effect of the neighbours
              gate_knn   logistic gate on baseline expression (P(calls >= 21)); effect = pi * kNN effect over responsive
                         training constructs + (1 - pi) * mean effect of non-responsive training constructs;
                         DE ranking as knn_go (DES is scale-free)
            Repeat experiment (constructs with a second construct of the same gene): effect = that construct's real
            effect, DE ranking by its |z|; scored on the same subset as the model and the baseline.
Populations all 1013 constructs (closest to VCC: every test perturbation counts) and responsive (>= 21 calls).
Aggregation construct -> WBID mean -> mean; normalised scores and their 95% CIs from a WBID bootstrap (2000).
Control     --shuffle-control permutes the GO features across constructs.
Output      results/eval_vcc_dualfdr[_shuffle]/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import eval_protocol as ep
from eval_stratum import TAU, library_folds, load
from eval_twostep import ctrl_expression

SEED, K_NN, CLIP = 20261129, ep.K_NEIGHBORS, 10.0
WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
MODELS = ("baseline", "knn_go", "gate_knn")


def knn_avg(S_row, V):
    idx = np.argsort(-S_row)[:K_NN]
    w = np.maximum(S_row[idx], 0)
    return (w[:, None] * V[idx]).sum(0) / w.sum() if w.sum() > 0 else None


def oof(groups, lib, X, Y, D, fe, n):
    N, R = Y.shape
    resp = n >= TAU
    score = {m: np.zeros((N, R), np.float32) for m in MODELS}
    eff = {m: np.zeros((N, R), np.float32) for m in MODELS}
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        trR, tr0 = tr[resp[tr]], tr[~resp[tr]]
        mY, mD, mD0 = Y[tr].mean(0), D[tr].mean(0), D[tr0].mean(0)
        pi = LogisticRegression(max_iter=1000).fit(fe[tr], resp[tr]).predict_proba(fe[te])[:, 1]
        S, SR = _norm(X[te]) @ _norm(X[tr]).T, _norm(X[te]) @ _norm(X[trR]).T
        for a, i in enumerate(te):
            score["baseline"][i], eff["baseline"][i] = mY, mD
            ky = knn_avg(S[a], Y[tr]) if X[i].sum() > 0 else None
            kd = knn_avg(S[a], D[tr]) if X[i].sum() > 0 else None
            kdr = knn_avg(SR[a], D[trR]) if X[i].sum() > 0 else None
            score["knn_go"][i] = (ky if ky is not None else mY) + 1e-6 * mY
            eff["knn_go"][i] = kd if kd is not None else mD
            score["gate_knn"][i] = score["knn_go"][i]
            eff["gate_knn"][i] = pi[a] * (kdr if kdr is not None else D[trR].mean(0)) + (1 - pi[a]) * mD0
    return score, eff


def per_construct(i, pred_score, pred_eff, Y, D, true_order, cand, mask):
    # DES
    t = true_order[i]
    Nt = len(t)
    des = 0.0 if Nt == 0 else len(set(t) & set(np.argsort(-pred_score, kind="stable")[:Nt])) / Nt
    # PDS
    dist = np.abs(D[cand][:, mask] - pred_eff[mask]).sum(1)
    rank = int(np.flatnonzero(cand[np.argsort(dist, kind="stable")] == i)[0])
    pds = 1.0 - rank / len(cand)
    # MAE
    mae = float(np.abs(pred_eff[mask] - D[i, mask]).mean())
    return des, pds, mae


def normalise(m, b):
    return {"DES": max((m["DES"] - b["DES"]) / (1 - b["DES"]), 0.0),
            "PDS": max((m["PDS"] - b["PDS"]) / (1 - b["PDS"]), 0.0),
            "MAE": max(1 - m["MAE"] / b["MAE"], 0.0)}


def summarise(df, names, rng, label):
    d = df.groupby("wbid").mean(numeric_only=True)
    boots = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
    rows = []
    for nm in names:
        raw = {k: d[f"{nm}_{k}"].to_numpy() for k in ("DES", "PDS", "MAE")}
        base = {k: d[f"baseline_{k}"].to_numpy() for k in ("DES", "PDS", "MAE")}
        agg = lambda ix: normalise({k: raw[k][ix].mean() for k in raw}, {k: base[k][ix].mean() for k in base})
        full = agg(np.arange(len(d)))
        bs = np.array([[v for v in agg(ix).values()] + [np.mean(list(agg(ix).values()))] for ix in boots])
        lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        r = {"population": label, "n_wbids": len(d), "method": nm}
        for j, k in enumerate(("DES", "PDS", "MAE")):
            r[f"raw_{k}"] = raw[k].mean()
            r[f"base_{k}"] = base[k].mean()
            r[f"norm_{k}"], r[f"norm_{k}_lo"], r[f"norm_{k}_hi"] = full[k], lo[j], hi[j]
        r["vcc_score"], r["vcc_lo"], r["vcc_hi"] = np.mean(list(full.values())), lo[3], hi[3]
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_vcc_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, _ = load(TAU)
    lg, lr, L = ep.read_matrix(ep.LFC_PATH)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(lr) == list(readouts) == list(wr) and list(wg) == list(groups)
    D = np.clip(np.nan_to_num(L[:, ep.occurrence_align(list(groups), lg)].T), -CLIP, CLIP).astype(np.float32)
    Z = np.nan_to_num(W.T).astype(np.float32)
    n = Y.sum(1).astype(int)
    if a.shuffle_control:
        X = X[np.random.default_rng(SEED).permutation(len(groups))]
    fe = ctrl_expression(groups)
    score, eff = oof(groups, lib, X, Y, D, fe, n)

    ridx = {g: k for k, g in enumerate(readouts)}
    grp = collections.defaultdict(list)
    for i, g in enumerate(groups):
        grp[g].append(i)
    true_order = [np.flatnonzero(Y[i])[np.argsort(-np.abs(D[i, np.flatnonzero(Y[i])]), kind="stable")] for i in range(len(groups))]
    rows, twin = [], []
    allc = np.arange(len(groups))
    for i in range(len(groups)):
        cand = allc[(groups != groups[i]) | (allc == i)]
        mask = np.ones(len(readouts), bool)
        if groups[i] in ridx:
            mask[ridx[groups[i]]] = False
        r = {"col": i, "wbid": groups[i], "n_calls": int(n[i])}
        for m in MODELS:
            r[f"{m}_DES"], r[f"{m}_PDS"], r[f"{m}_MAE"] = per_construct(i, score[m][i], eff[m][i], Y, D, true_order, cand, mask)
        rows.append(r)
        for b in grp[groups[i]]:
            if b == i:
                continue
            t = dict(r)
            t["partner"] = b
            t["repeat_DES"], t["repeat_PDS"], t["repeat_MAE"] = per_construct(i, np.abs(Z[b]), D[b], Y, D, true_order, cand, mask)
            twin.append(t)
    df, tw = pd.DataFrame(rows), pd.DataFrame(twin)
    rng = np.random.default_rng(0)
    summ = summarise(df, MODELS[1:] + ("baseline",), rng, "all constructs") + \
        summarise(df[df.n_calls >= TAU], MODELS[1:] + ("baseline",), rng, f"responsive (>= {TAU})") + \
        summarise(tw, ("repeat",) + MODELS[1:], rng, "twin subset, all") + \
        summarise(tw[tw.n_calls >= TAU], ("repeat",) + MODELS[1:], rng, f"twin subset, responsive")
    summ = pd.DataFrame(summ)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    tw.to_csv(out / "twin_pairs.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "seed": SEED, "k_nn": K_NN, "log2fc_clip": CLIP, "tau": TAU, "split": "library-out 10-fold",
        "reference": "ArcInstitute/cell-eval vcc profile (overlap_at_N, discrimination_score_l1, mae; base_mean normalisation)",
        "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 250)
    cols = ["population", "n_wbids", "method", "raw_DES", "base_DES", "norm_DES", "raw_PDS", "base_PDS", "norm_PDS",
            "raw_MAE", "base_MAE", "norm_MAE", "vcc_score", "vcc_lo", "vcc_hi"]
    print(summ[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
