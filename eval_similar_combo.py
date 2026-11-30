#!/usr/bin/env python3
"""Does co-expression add to the BEST 'who does it look like' predictors, not just to weak ones?

Follow-up to eval_similar.py (#20) and the co-expression direct test (eval_similar_coexpr.py): co-expression added
+0.01 to +0.02 AP on top of text-annotation similarity, but both are far below the hub baseline (profile A) and below
GO-kNN (profile B). Here co-expression is combined with the strongest methods, and used to pick neighbours.

Design, declared before running
-------------------------------
Population, exclusion, profiles A/B, residuals and target: exactly as eval_similar.py (references R_A = responsive
perturbations not in A's library or gene; residual = profile minus R_A's mean; target = cosine of residuals).
Co-expression sources (data/coexpr_*.npy, order data/coexpr_genes.csv): C = rebuilt SPELL compendium (median Pearson),
G = GeneMANIA (41 networks, weighted adjacency).
Methods on R_A:
  base        hub, kernel_txt, knn_go                                  (as in eval_similar.py)
  coexpr_X    X[A, reference] directly                                 X in {C, G}
  knn_X       residual profile predicted as the max(X,0)-weighted mean of the 31 references with the highest X[A, .],
              then cosine with each reference (the knn_go recipe with co-expression neighbours)
  M+X         equal-weight mean of the two methods' scores, each z-scored across R_A (no weight tuning)
              for M in {hub, kernel_txt, knn_go}, X in {C, G}
Metrics       AP of retrieving A's true top 10 (primary), precision@10, Spearman; per A -> WBID mean (NaN-skipping)
              -> mean; paired WBID bootstrap (2000) for: M+X - M, knn_X - knn_go, knn_X - hub.
Control       --shuffle-control relabels the genes of both co-expression matrices with one random permutation
              (rows and columns together); GO and text are untouched, so base methods do not change.
Output        results/eval_similar_combo_dualfdr[_shuffle]/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import eval_protocol as ep
from eval_similar import GAMMA, K_NN, _norm, metrics, profiles
from eval_stratum import TAU, load

BASE = ("hub", "kernel_txt", "knn_go")
SRC = {"C": "coexpr_compendium_median.npy", "G": "coexpr_genemania41.npy"}


def zs(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def method_names():
    names = list(BASE)
    for x in SRC:
        names += [f"coexpr_{x}", f"knn_{x}"] + [f"{m}+{x}" for m in BASE]
    return names


def contrasts():
    out = []
    for x in SRC:
        out += [(f"{m}+{x}", m) for m in BASE] + [(f"knn_{x}", "knn_go"), (f"knn_{x}", "hub")]
    return out


def run(groups, lib, X, Temb, prof, n, K):
    resp = n >= TAU
    Xn, Tn = _norm(X), _norm(Temb)
    hasX, hasT = X.sum(1) > 0, np.abs(Temb).sum(1) > 0
    rows = []
    for a in np.where(resp)[0]:
        ref = np.where(resp & (lib != lib[a]) & (groups != groups[a]))[0]
        mu = prof[ref].mean(0)
        Rr = _norm(prof[ref] - mu)
        tgt = Rr @ _norm(prof[a] - mu)
        go = Xn[ref] @ Xn[a] if hasX[a] else np.zeros(len(ref))
        tx = Tn[ref] @ Tn[a] if hasT[a] else np.zeros(len(ref))
        idx = np.argsort(-go)[:K_NN]
        w = np.maximum(go[idx], 0)
        p_knn = (w[:, None] * Rr[idx]).sum(0) / w.sum() if w.sum() > 0 else Rr.mean(0)
        wt = np.maximum(tx, 0) ** GAMMA
        p_txt = (wt[:, None] * Rr).sum(0) / wt.sum() if wt.sum() > 0 else Rr.mean(0)
        Srr = Rr @ Rr.T
        P = {"hub": (Srr.sum(1) - np.diag(Srr)) / (len(ref) - 1),
             "kernel_txt": Rr @ _norm(p_txt), "knn_go": Rr @ _norm(p_knn)}
        for x, M in K.items():
            c = M[a, ref]
            P[f"coexpr_{x}"] = c
            idc = np.argsort(-c)[:K_NN]
            wc = np.maximum(c[idc], 0)
            pk = (wc[:, None] * Rr[idc]).sum(0) / wc.sum() if wc.sum() > 0 else Rr.mean(0)
            P[f"knn_{x}"] = Rr @ _norm(pk)
            for m in BASE:
                P[f"{m}+{x}"] = 0.5 * zs(P[m]) + 0.5 * zs(c)
        r = {"col": int(a), "wbid": groups[a], "n_calls": int(n[a]), "n_ref": len(ref)}
        for k, v in P.items():
            r[f"{k}_spearman"], r[f"{k}_p10"], r[f"{k}_ap"] = metrics(tgt, v)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_similar_combo_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, Temb = load(TAU)
    n = Y.sum(1).astype(int)
    genes = pd.read_csv(ep.DATA / "coexpr_genes.csv").iloc[:, 0].astype(str).tolist()
    gi = {g: i for i, g in enumerate(genes)}
    miss = sorted(set(groups) - set(gi))
    assert not miss, f"{len(miss)} perturbed genes missing from coexpr_genes.csv"
    cidx = np.array([gi[g] for g in groups])
    perm = np.random.default_rng(a.seed).permutation(len(genes)) if a.shuffle_control else np.arange(len(genes))
    K = {}
    for x, f in SRC.items():
        M = np.nan_to_num(np.load(ep.DATA / f).astype(np.float64))
        M = M[np.ix_(perm, perm)]
        K[x] = M[np.ix_(cidx, cidx)]                       # construct x construct
    P = profiles(groups, readouts)
    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    names = method_names()
    summ, cont = [], []
    for pname, prof in P.items():
        df = run(groups, lib, X, Temb, prof, n, K)
        df.to_csv(out / f"per_construct_{pname}.csv", index=False)
        d = df.groupby("wbid").mean(numeric_only=True)
        boots = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
        for m in ("ap", "p10", "spearman"):
            for k in names:
                v = d[f"{k}_{m}"].to_numpy()
                bs = [np.nanmean(v[ix]) for ix in boots]
                summ.append({"profile": pname, "metric": m, "method": k, "n_wbids": len(d), "value": np.nanmean(v),
                             "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)})
            for k1, k2 in contrasts():
                v = (d[f"{k1}_{m}"] - d[f"{k2}_{m}"]).to_numpy()
                bs = [np.nanmean(v[ix]) for ix in boots]
                cont.append({"profile": pname, "metric": m, "contrast": f"{k1} - {k2}", "diff": np.nanmean(v),
                             "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)})
    summ, cont = pd.DataFrame(summ), pd.DataFrame(cont)
    summ.to_csv(out / "summary.csv", index=False)
    cont.to_csv(out / "contrasts.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "k_nn": K_NN, "text_gamma": GAMMA, "sources": SRC, "combination": "0.5*z(method)+0.5*z(coexpr)",
        "shuffle_control": a.shuffle_control, "seed": a.seed}, indent=2))
    pd.set_option("display.width", 220)
    print(summ[summ.metric == "ap"].round(3).to_string(index=False))
    print(cont[cont.metric == "ap"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
