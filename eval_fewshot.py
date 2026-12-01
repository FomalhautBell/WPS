#!/usr/bin/env python3
"""'Measure a little, infer the rest': few-shot completion of a new perturbation's response.

Question: zero-shot prediction from annotation saturates far below a repeat experiment. If a new perturbation's
response is measured on only m readout genes, how well can the remaining genes be inferred, and how large must m be to
reach the repeat-experiment level?

Design, declared before running
-------------------------------
Held-out A   library-out CV (10 folds, seed 20261129): training never contains A's library or A's gene.
Measurement  A's real Wald z (clipped |z| <= 10) on m readout genes; evaluation only on the OTHER (unmeasured) readouts.
             m in {10, 25, 50, 100, 200, 500}.
Panels       random: one fixed random panel per m (seed 0, nested: the m=25 panel contains the m=10 one, etc.)
             topvar: the m readouts with the highest variance of z across the TRAINING constructs of the fold
Methods      marginal     training call rate (baseline)
             zeroshot     GO cosine kNN (k = 31), no measurement
             meas_knn     cosine of (z - training mean) on the m measured genes; the 31 most similar training
                          constructs (weights max(sim,0)); mean of their calls
             meas_go_knn  same, similarity = 0.5 * measured cosine + 0.5 * GO cosine
             meas_ridge   kernel ridge from the m measured z (standardised by the training SD) to all calls,
                          lambda = m (fixed, no tuning): mean + k_A (K + lambda I)^-1 (Y - mean)
Controls     meas_knn_wrong: the same as meas_knn but with the m measured values taken from a different, randomly
             paired held-out construct of the same fold (must fall to ~marginal); --shuffle-control permutes GO.
Reference    repeat experiment: for A with another construct B of the same gene, B's |z| scores A's unmeasured genes.
Cross        (added after seeing the same-sample results, as a stricter test) the m measured values are taken from B,
             i.e. from an independent experiment, so no sample-level noise is shared between the measured genes and
             A's unmeasured genes; methods meas_knn_cross / meas_go_knn_cross / meas_ridge_cross, same recipes.
             On the twin subset: paired WBID-bootstrap CIs for cross - repeat and same-sample - repeat.
Metrics      per-construct AP of the dualFDR < 0.05 calls on the unmeasured genes; delta vs marginal per WBID, 95% CI
             by WBID bootstrap (ep._cluster_boot); populations: responsive (>= 21 calls, primary) and >= 1 call;
             pooled AP over all constructs' unmeasured cells (point estimate).
Output       results/eval_fewshot_dualfdr[_shuffle]/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import eval_protocol as ep
from eval_stratum import TAU, library_folds, load

SEED, K_NN = 20261129, ep.K_NEIGHBORS
MS = (10, 25, 50, 100, 200, 500)
PANELS = ("random", "topvar")
METHODS = ("marginal", "zeroshot", "meas_knn", "meas_go_knn", "meas_ridge", "meas_knn_wrong")
WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def knn_from_sim(S, Ytr, fallback):
    out = np.tile(fallback, (S.shape[0], 1))
    for a in range(S.shape[0]):
        idx = np.argsort(-S[a])[:K_NN]
        w = np.maximum(S[a, idx], 0)
        if w.sum() > 0:
            out[a] = (w[:, None] * Ytr[idx]).sum(0) / w.sum()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_fewshot_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, _ = load(TAU)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(wg) == list(groups) and list(wr) == list(readouts)
    Z = np.clip(np.nan_to_num(W.T), -10, 10).astype(np.float32)
    N, R = Y.shape
    n = Y.sum(1).astype(int)
    if a.shuffle_control:
        X = X[np.random.default_rng(SEED).permutation(N)]
    rand_order = np.random.default_rng(0).permutation(R)
    grp = collections.defaultdict(list)
    for i, g in enumerate(groups):
        grp[g].append(i)
    Xn = _norm(X)

    rows, pooled_cells = [], collections.defaultdict(lambda: ([], []))
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        mY = Y[tr].mean(0)
        muZ, sdZ = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        S_go = Xn[te] @ Xn[tr].T
        zs = knn_from_sim(S_go, Y[tr], mY)
        has_go = X[te].sum(1) > 0
        zs[~has_go] = mY
        wrong = np.random.default_rng(SEED + int(te[0])).permutation(len(te))
        topvar_order = np.argsort(-Z[tr].var(0))
        for panel in PANELS:
            order = rand_order if panel == "random" else topvar_order
            for m in MS:
                meas = np.sort(order[:m])
                rest = np.setdiff1d(np.arange(R), meas)
                Ztr = (Z[tr][:, meas] - muZ[meas])
                Zte = (Z[te][:, meas] - muZ[meas])
                S_m = _norm(Zte) @ _norm(Ztr).T
                S_w = S_m[wrong]                                   # measurement of another held-out construct
                P = {"marginal": np.tile(mY, (len(te), 1)), "zeroshot": zs,
                     "meas_knn": knn_from_sim(S_m, Y[tr], mY),
                     "meas_go_knn": knn_from_sim(0.5 * S_m + 0.5 * S_go, Y[tr], mY),
                     "meas_knn_wrong": knn_from_sim(S_w, Y[tr], mY)}
                Ftr, Fte = Ztr / sdZ[meas], Zte / sdZ[meas]
                coef = np.linalg.solve(Ftr @ Ftr.T + m * np.eye(len(tr)), Y[tr] - mY)
                P["meas_ridge"] = mY + (Fte @ Ftr.T) @ coef
                for k, v in P.items():
                    P[k] = v + 1e-6 * mY
                for j, i in enumerate(te):
                    y = Y[i, rest]
                    for k in METHODS:
                        pooled_cells[(panel, m, k)][0].append(y)
                        pooled_cells[(panel, m, k)][1].append(P[k][j, rest].astype(np.float32))
                    if y.sum() < 1:
                        continue
                    r = {"col": int(i), "wbid": groups[i], "n_calls": int(n[i]), "panel": panel, "m": m,
                         "n_pos_rest": int(y.sum())}
                    for k in METHODS:
                        r[f"ap_{k}"] = average_precision_score(y, P[k][j, rest])
                    partners = [b for b in grp[groups[i]] if b != i]
                    r["ap_repeat"] = (np.mean([average_precision_score(y, np.abs(Z[b, rest])) for b in partners])
                                      if partners else np.nan)
                    cx = {"meas_knn_cross": [], "meas_go_knn_cross": [], "meas_ridge_cross": []}
                    for b in partners:
                        zb = (Z[b, meas] - muZ[meas])[None, :]
                        sb = _norm(zb) @ _norm(Ztr).T
                        cx["meas_knn_cross"].append(average_precision_score(y, knn_from_sim(sb, Y[tr], mY)[0, rest] + 1e-6 * mY[rest]))
                        cx["meas_go_knn_cross"].append(average_precision_score(
                            y, knn_from_sim(0.5 * sb + 0.5 * S_go[j:j + 1], Y[tr], mY)[0, rest] + 1e-6 * mY[rest]))
                        pr = mY + ((zb / sdZ[meas]) @ Ftr.T) @ coef
                        cx["meas_ridge_cross"].append(average_precision_score(y, pr[0, rest] + 1e-6 * mY[rest]))
                    for k, v in cx.items():
                        r[f"ap_{k}"] = np.mean(v) if v else np.nan
                    rows.append(r)
        print(f"fold with {len(te)} test constructs done", flush=True)

    df = pd.DataFrame(rows)
    summ = []
    for (panel, m), dpm in df.groupby(["panel", "m"]):
        for pop, mask in ((f"responsive (>= {TAU})", dpm.n_calls >= TAU), (">= 1 call", dpm.n_calls >= 1)):
            d = dpm[mask].groupby("wbid").mean(numeric_only=True)
            for k in METHODS[1:]:
                mu, lo, hi = ep._cluster_boot((d[f"ap_{k}"] - d.ap_marginal).values, np.arange(len(d)))
                summ.append({"panel": panel, "m": m, "population": pop, "method": k, "n_wbids": len(d),
                             "ap": d[f"ap_{k}"].mean(), "ap_marginal": d.ap_marginal.mean(),
                             "d_vs_marginal": mu, "lo": lo, "hi": hi})
            tw = d[d.ap_repeat.notna()]
            for k in ("repeat", "zeroshot", "meas_knn", "meas_go_knn", "meas_ridge",
                      "meas_knn_cross", "meas_go_knn_cross", "meas_ridge_cross"):
                if k == "repeat":
                    lo = hi = dr = np.nan
                else:
                    dr, lo, hi = ep._cluster_boot((tw[f"ap_{k}"] - tw.ap_repeat).values, np.arange(len(tw)))
                summ.append({"panel": panel, "m": m, "population": pop + ", twin subset", "method": k,
                             "n_wbids": len(tw), "ap": tw[f"ap_{k}"].mean(), "ap_marginal": tw.ap_marginal.mean(),
                             "d_vs_marginal": (tw[f"ap_{k}"] - tw.ap_marginal).mean(),
                             "d_vs_repeat": dr, "lo_vs_repeat": lo, "hi_vs_repeat": hi, "lo": np.nan, "hi": np.nan})
    pooled = []
    for (panel, m, k), (ys, ss) in pooled_cells.items():
        pooled.append({"panel": panel, "m": m, "method": k,
                       "pooled_ap": average_precision_score(np.concatenate(ys), np.concatenate(ss))})
    summ, pooled = pd.DataFrame(summ), pd.DataFrame(pooled)

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    pooled.to_csv(out / "pooled_ap.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "seed": SEED, "k_nn": K_NN, "m": MS, "panels": PANELS, "ridge_lambda": "m", "z_clip": 10, "tau": TAU,
        "split": "library-out 10-fold", "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 250)
    prim = summ[summ.population == f"responsive (>= {TAU})"].pivot_table(index=["panel", "m"], columns="method", values="ap")
    print(prim.round(3).to_string())
    print(summ[summ.population.str.contains("twin") & summ.population.str.startswith("responsive")]
          .pivot_table(index=["panel", "m"], columns="method", values="ap").round(3).to_string())
    print(pooled.pivot_table(index=["panel", "m"], columns="method", values="pooled_ap").round(3).to_string())


if __name__ == "__main__":
    main()
