#!/usr/bin/env python3
"""Replicate ceilings for several prediction targets, on one scale with the model.

Question: the gene-level call target has a low ceiling (a repeat experiment reaches pooled AP ~0.21). Which target is
better posed, i.e. has a high replicate ceiling AND a decent share of it captured by the model?

Design, declared before running
-------------------------------
Pairs     : ordered pairs (A, B) of different constructs of the same WBID (37 WBIDs, 49 unordered pairs). B's measurement
            is used as the "prediction" of A -- the repeat-experiment ceiling -- and scored exactly like a model.
            Primary: A has >= 21 calls. Secondary: A has >= 1 call.
Model     : GO kNN (k = 31, cosine), out-of-fold under library-out CV (10 folds, seed 20261129; the test library and the
            test WBID are never in training). It averages the neighbours' calls (for the call target) and their clipped
            Wald z (for every continuous target). Baseline ("marginal"): the training mean of calls / of z.
Targets / metrics:
  calls       AP of A's dualFDR < 0.05 calls; scores |z_B| (repeat), kNN call average (model), marginal
  z           Pearson of A's clipped z (|z| <= 10) over all readouts with z_B / kNN z / mean z
  programs_k  readouts clustered into k data-driven programs (k-means on 50 PCs of the readout x construct z matrix,
              built from constructs of single-construct WBIDs only, so no pair enters it); program activity = mean z of
              its readouts; Pearson of A's k-vector with B's / the model's / the mean's.  k in {50, 200}
  similar     "who does it look like": Pearson of A's z profile with each reference perturbation (>= 21 calls, not A's
              WBID, not A's or B's library); target = that similarity vector; Spearman with the same vector computed
              from z_B / kNN z / mean z.  Also reported: GO cosine to the references directly (annotation only), and
              precision@10 of the top-10 most similar references.
Summary   : per target, mean over ordered pairs -> WBID -> mean; 95% CI by WBID bootstrap (2000);
            share of ceiling = (model - baseline) / (repeat - baseline), its CI from the same bootstrap.
Output    : results/eval_ceilings_dualfdr/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score

import eval_protocol as ep
from eval_stratum import TAU, library_folds, load

K_NN = ep.K_NEIGHBORS
SEED = 20261129
WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def oof_knn(groups, lib, X, Y, Z):
    N = len(groups)
    pY, pZ, mY, mZ = (np.zeros(Y.shape, np.float32) for _ in range(4))
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        mY[te], mZ[te] = Y[tr].mean(0), Z[tr].mean(0)
        S = _norm(X[te]) @ _norm(X[tr]).T
        for a, i in enumerate(te):
            if X[i].sum() == 0:
                pY[i], pZ[i] = mY[i], mZ[i]
                continue
            idx = np.argsort(-S[a])[:K_NN]
            w = np.maximum(S[a, idx], 0)
            if w.sum() <= 0:
                pY[i], pZ[i] = mY[i], mZ[i]
                continue
            pY[i] = (w[:, None] * Y[tr][idx]).sum(0) / w.sum()
            pZ[i] = (w[:, None] * Z[tr][idx]).sum(0) / w.sum()
    return pY + 1e-6 * mY, pZ, mY, mZ


def programs(Z, single, k):
    M = Z[single].T                                    # readouts x constructs
    M = M - M.mean(1, keepdims=True)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    emb = U[:, :50] * s[:50]
    lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(emb)
    P = np.zeros((Z.shape[1], k))
    P[np.arange(len(lab)), lab] = 1.0
    return P / P.sum(0, keepdims=True)                 # readouts x k, column = mean over the program


def corr_rows(v, M):
    v = v - v.mean()
    Mc = M - M.mean(1, keepdims=True)
    return (Mc @ v) / np.maximum(np.linalg.norm(Mc, axis=1) * np.linalg.norm(v), 1e-12)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/eval_ceilings_dualfdr"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if (a.out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, _ = load(TAU)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(wg) == list(groups) and list(wr) == list(readouts)
    Z = np.clip(np.nan_to_num(W.T), -10, 10).astype(np.float32)
    n = Y.sum(1).astype(int)
    grp = collections.defaultdict(list)
    for i, g in enumerate(groups):
        grp[g].append(i)
    multi = {g for g, v in grp.items() if len(v) > 1}
    single = np.array([g not in multi for g in groups])
    pY, pZ, mY, mZ = oof_knn(groups, lib, X, Y, Z)
    Pk = {k: programs(Z, single, k) for k in (50, 200)}
    Xn = _norm(X)
    resp = n >= TAU

    rows = []
    for g in sorted(multi):
        for A, B in itertools.permutations(grp[g], 2):
            if n[A] < 1:
                continue
            r = {"wbid": g, "A": int(A), "B": int(B), "n_A": int(n[A]), "n_B": int(n[B])}
            y = Y[A]
            r.update(calls_repeat=average_precision_score(y, np.abs(Z[B])), calls_model=average_precision_score(y, pY[A]),
                     calls_base=average_precision_score(y, mY[A]))
            r.update(z_repeat=pearsonr(Z[A], Z[B])[0], z_model=pearsonr(Z[A], pZ[A])[0], z_base=pearsonr(Z[A], mZ[A])[0])
            for k, P in Pk.items():
                t = Z[A] @ P
                r.update({f"programs_{k}_repeat": pearsonr(t, Z[B] @ P)[0],
                          f"programs_{k}_model": pearsonr(t, pZ[A] @ P)[0],
                          f"programs_{k}_base": pearsonr(t, mZ[A] @ P)[0]})
            ref = np.where(resp & (groups != g) & (lib != lib[A]) & (lib != lib[B]))[0]
            target = corr_rows(Z[A], Z[ref])
            top = set(np.argsort(-target)[:10])
            for name, v in (("repeat", Z[B]), ("model", pZ[A]), ("base", mZ[A])):
                s = corr_rows(v, Z[ref])
                r[f"similar_{name}"] = spearmanr(target, s)[0]
                r[f"similar_p10_{name}"] = len(top & set(np.argsort(-s)[:10])) / 10
            go = Xn[ref] @ Xn[A]
            r["similar_go_only"] = spearmanr(target, go)[0]
            r["similar_p10_go_only"] = len(top & set(np.argsort(-go)[:10])) / 10
            rows.append(r)
    df = pd.DataFrame(rows)

    targets = ["calls", "z", "programs_50", "programs_200", "similar", "similar_p10"]
    rng = np.random.default_rng(0)
    out = []
    for pop, mask in (("A >= 21 calls", df.n_A >= TAU), ("A >= 1 call", df.n_A >= 1)):
        d = df[mask].groupby("wbid").mean(numeric_only=True)
        ids = d.index.to_numpy()
        boots = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
        for t in targets:
            rep, mod, base = d[f"{t}_repeat"].to_numpy(), d[f"{t}_model"].to_numpy(), d[f"{t}_base"].to_numpy()
            share = lambda ix: (mod[ix].mean() - base[ix].mean()) / (rep[ix].mean() - base[ix].mean())
            bs = np.array([[rep[ix].mean(), mod[ix].mean(), base[ix].mean(), share(ix)] for ix in boots])
            lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
            row = {"population": pop, "n_wbids": len(d), "n_pairs": int(mask.sum()), "target": t,
                   "repeat": rep.mean(), "repeat_lo": lo[0], "repeat_hi": hi[0],
                   "model": mod.mean(), "model_lo": lo[1], "model_hi": hi[1],
                   "baseline": base.mean(), "share_of_ceiling": share(np.arange(len(ids))),
                   "share_lo": lo[3], "share_hi": hi[3]}
            if t in ("similar", "similar_p10"):
                row["go_only"] = d[f"{t}_go_only"].mean()
            out.append(row)
    summ = pd.DataFrame(out)

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "pairs.csv", index=False)
    summ.to_csv(a.out / "summary.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({
        "tau": TAU, "k_nn": K_NN, "seed": SEED, "programs_k": [50, 200], "program_pcs": 50,
        "z_clip": 10, "split": "library-out 10-fold", "n_multi_wbids": len(multi),
        "single_construct_columns_for_programs": int(single.sum())}, indent=2))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
