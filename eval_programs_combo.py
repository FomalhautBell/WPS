#!/usr/bin/env python3
"""Flux-coupled neighbour + GO-kNN combined, in the 'virtual worm' benchmark (follow-up to #25).

Design, declared before running
-------------------------------
Same targets (44 published programs; fold-internal programs on the primary split), splits (gene + library out,
plate out, pathway out), metrics (per-perturbation profile Pearson, sign-aware precision@3) and WBID bootstrap as
eval_programs.py / eval_programs_flux.py.
  go_knn     GO-cosine kNN (k = 31) mean program vector
  fluxnb     mean program vector of training perturbations sharing a flux-coupled module with the target gene
  netnb      mean program vector of training perturbations sharing a non-currency metabolite
  combo      if the target gene has >= 1 flux-coupled training partner: 0.5 * fluxnb + 0.5 * go_knn; else go_knn
  combo_net  the same rule with netnb (and 'has >= 1 metabolite-sharing training partner') instead of fluxnb:
             the control for "any average of two predictors helps"
Equal weights, no tuning. Populations: all, metabolic, corresponding responsive subsets (>= 21 calls), and responsive genes with >= 1 flux-coupled
training partner in every fold they were tested in ('covered'). Paired: combo - go_knn, combo - fluxnb,
combo_net - go_knn, combo - combo_net.
Output: results/eval_v2/eval_programs_combo_dualfdr/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import eval_protocol as ep
from eval_programs_flux import flux_features
from eval_programs import (SEED, WALD, fold_programs, icel_features, populations, prof_r,
                           program_digest, program_matrix, program_splits, split_manifest, top3)
from eval_stratum import TAU, load

K_NN = ep.K_NEIGHBORS
MODELS = ("mean", "go_knn", "fluxnb", "netnb", "combo", "combo_net")
CONTRASTS = (("combo", "go_knn"), ("combo", "fluxnb"), ("combo_net", "go_knn"), ("combo", "combo_net"))
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def predict(tr, te, T, sets_flux, sets_met, Xn):
    mean = T[tr].mean(0)
    S = Xn[te] @ Xn[tr].T
    out = {m: np.tile(mean, (len(te), 1)) for m in MODELS}
    cov = np.zeros(len(te), bool)
    for a, i in enumerate(te):
        idx = np.argsort(-S[a], kind="stable")[:K_NN]
        w = np.maximum(S[a, idx], 0)
        go = (w[:, None] * T[tr][idx]).sum(0) / w.sum() if w.sum() > 0 else mean
        jf = [j for j in tr if sets_flux[i] & sets_flux[j]] if sets_flux[i] else []
        jm = [j for j in tr if sets_met[i] & sets_met[j]] if sets_met[i] else []
        fx = T[jf].mean(0) if jf else mean
        nt = T[jm].mean(0) if jm else mean
        out["go_knn"][a], out["fluxnb"][a], out["netnb"][a] = go, fx, nt
        out["combo"][a] = 0.5 * fx + 0.5 * go if jf else go
        out["combo_net"][a] = 0.5 * nt + 0.5 * go if jm else go
        cov[a] = bool(jf)
    return out, cov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/eval_v2/eval_programs_combo_dualfdr"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/summary.csv exists; pass --overwrite to replace it")
    groups, readouts, Y, lib, X, _ = load(TAU)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(wg) == list(groups) and list(wr) == list(readouts)
    Z = np.clip(np.nan_to_num(W.T), -10, 10).astype(np.float64)
    n = Y.sum(1).astype(int)
    _, main_sub, met_sets = icel_features(groups)
    _, flux_sets = flux_features(groups)
    Xn = _norm(X)
    Ppub, progs = program_matrix(readouts)
    K = len(progs)
    manifest = split_manifest(groups, lib, main_sub)

    fold_hashes = {}
    rows = []
    for target, kind in (("published", "geneLib"), ("published", "plate"), ("published", "pathway"), ("fold_programs", "geneLib")):
        OOF = {m: np.zeros((len(groups), K)) for m in MODELS}
        TRUE, COV = np.zeros((len(groups), K)), np.zeros(len(groups), bool)
        for fold, (tr, te) in enumerate(program_splits(manifest, kind)):
            P = Ppub if target == "published" else fold_programs(Z, tr, K)
            if target == "fold_programs":
                fold_hashes[fold] = program_digest(P)
            T = Z @ P
            pr, cov = predict(tr, te, T, flux_sets, met_sets, Xn)
            for m in MODELS:
                OOF[m][te] = pr[m]
            TRUE[te], COV[te] = T[te], cov
        for i in range(len(groups)):
            r = {"target": target, "split": kind, "col": i, "wbid": groups[i], "n_calls": int(n[i]), "covered": bool(COV[i])}
            for m in MODELS:
                r[f"{m}_r"], r[f"{m}_top3"] = prof_r(TRUE[i], OOF[m][i]), top3(TRUE[i], OOF[m][i])
            rows.append(r)
        print(f"{target} / {kind} done", flush=True)
    df = pd.DataFrame(rows).merge(manifest[["col", "wbid", "metabolic"]], on=["col", "wbid"], validate="many_to_one")
    summ = []
    for (target, kind), dk in df.groupby(["target", "split"]):
        covered = dk.groupby("wbid").covered.transform("all")
        for pop, mask in populations(dk) + [("responsive, covered", (dk.n_calls >= TAU) & covered)]:
            d = dk[mask].groupby("wbid").mean(numeric_only=True)
            for met in ("r", "top3"):
                for m in MODELS:
                    summ.append({"target": target, "split": kind, "population": pop, "metric": met, "method": m,
                                 "n_wbids": len(d), "value": d[f"{m}_{met}"].mean()})
                for k1, k2 in CONTRASTS:
                    mu, lo, hi = ep._cluster_boot((d[f"{k1}_{met}"] - d[f"{k2}_{met}"]).values, np.arange(len(d)))
                    summ.append({"target": target, "split": kind, "population": pop, "metric": met,
                                 "method": f"{k1} - {k2}", "n_wbids": len(d), "value": mu, "ci95_low": lo, "ci95_high": hi})
    summ = pd.DataFrame(summ)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(a.out / "folds.csv", index=False)
    df.to_csv(a.out / "per_construct.csv", index=False)
    summ.to_csv(a.out / "summary.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({"fold_program_sha256": fold_hashes, "seed": SEED, "k_nn": K_NN, "n_programs": K, "combo_weight": 0.5}, indent=2))
    pd.set_option("display.width", 250)
    v = summ[~summ.method.str.contains(" - ")].pivot_table(index=["target", "split", "population", "metric"], columns="method", values="value")
    print(v.round(3).to_string())
    c = summ[summ.method.str.contains(" - ")]
    print(c[["target", "split", "population", "metric", "method", "value", "ci95_low", "ci95_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
