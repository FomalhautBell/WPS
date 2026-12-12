#!/usr/bin/env python3
"""Flux coupling in the 'virtual worm' benchmark: the one input of Xuhang's proposal that #24 could not test.

Design, declared before running
-------------------------------
Everything as eval_programs.py (#24): targets (44 published programs; fold-internal programs on the primary split),
splits (gene + library out, pathway out, plate out), metrics (per-perturbation profile Pearson, sign-aware
precision@3), WBID bootstrap. New, from data/icel_flux_coupled_{genes,reactions}.csv (FVA + LP coupling on iCEL1314):
  flux features   in a coupled module (component size > 1), number of such modules, log(1 + largest module size),
                  log(1 + number of genes sharing a coupled module)
  fluxnb          mean program vector of training perturbations whose gene shares a coupled module (size > 1) with
                  the target gene; fallback: training mean           -- the direct test of "flux-coupled knockdowns
                  respond alike"
  ridge_icel      ridge (alpha 10) on the #24 iCEL features          (reference, as in #24)
  ridge_flux      ridge on iCEL + flux features
  mlp_flux        MLP (64 hidden, alpha 1e-2, early stopping, 3 seeds) on iCEL + flux features
  netnb, mean, go_knn as in #24
Paired contrasts: fluxnb - netnb, fluxnb - mean, ridge_flux - ridge_icel, mlp_flux - ridge_flux.
Coverage-restricted view: the same metrics on constructs whose gene sits in a coupled module (where fluxnb can act).
Descriptive check: Pearson of the 44-program vectors (published programs) for responsive pairs of different genes:
  flux-coupled pairs vs pairs sharing a non-currency metabolite but not coupled vs random pairs.
Output: results/eval_v2/eval_programs_flux_dualfdr/
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

import eval_protocol as ep
from eval_programs import (SEED, WALD, fold_programs, icel_features, populations, prof_r,
                           program_digest, program_matrix, program_splits, split_manifest, standardize, top3)
from eval_stratum import TAU, load

K_NN = ep.K_NEIGHBORS
MODELS = ("mean", "netnb", "fluxnb", "ridge_icel", "ridge_flux", "mlp_flux", "go_knn")
CONTRASTS = (("fluxnb", "netnb"), ("fluxnb", "mean"), ("ridge_flux", "ridge_icel"), ("mlp_flux", "ridge_flux"),
             ("go_knn", "mean"))
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def flux_features(groups):
    g = pd.read_csv(ep.DATA / "icel_flux_coupled_genes.csv")
    r = pd.read_csv(ep.DATA / "icel_flux_coupled_reactions.csv")
    size = dict(zip(r.component, r.component_size))
    g = g[g.component.map(size).fillna(1) > 1]
    comps = g.groupby("wbgene").component.apply(set).to_dict()
    members = g.groupby("component").wbgene.apply(set).to_dict()
    F, csets = [], []
    for gene in groups:
        cs = comps.get(gene, set())
        partners = set().union(*[members[c] for c in cs]) - {gene} if cs else set()
        F.append([float(bool(cs)), len(cs), np.log1p(max([size[c] for c in cs], default=0)), np.log1p(len(partners))])
        csets.append(cs)
    return np.array(F, float), csets


def nb_mean(T, tr, te, sets):
    out = np.zeros((len(te), T.shape[1]))
    for a, i in enumerate(te):
        js = [j for j in tr if sets[i] & sets[j]] if sets[i] else []
        out[a] = T[js].mean(0) if js else T[tr].mean(0)
    return out


def predict(tr, te, T, Fi, Ff, met_sets, csets, Xn):
    out = {"mean": np.tile(T[tr].mean(0), (len(te), 1)),
           "netnb": nb_mean(T, tr, te, met_sets), "fluxnb": nb_mean(T, tr, te, csets)}
    for name, F in (("icel", Fi), ("flux", np.c_[Fi, Ff])):
        Ftr, Fte = standardize(F, tr, te)
        out[f"ridge_{name}"] = Ridge(alpha=10.0).fit(Ftr, T[tr]).predict(Fte)
        if name == "flux":
            out["mlp_flux"] = np.mean([MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True,
                                                    max_iter=1000, random_state=s).fit(Ftr, T[tr]).predict(Fte)
                                       for s in range(3)], 0)
    S = Xn[te] @ Xn[tr].T
    kn = np.tile(T[tr].mean(0), (len(te), 1))
    for a in range(len(te)):
        idx = np.argsort(-S[a], kind="stable")[:K_NN]
        w = np.maximum(S[a, idx], 0)
        if w.sum() > 0:
            kn[a] = (w[:, None] * T[tr][idx]).sum(0) / w.sum()
    out["go_knn"] = kn
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/eval_v2/eval_programs_flux_dualfdr"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/summary.csv exists; pass --overwrite to replace it")
    groups, readouts, Y, lib, X, _ = load(TAU)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(wg) == list(groups) and list(wr) == list(readouts)
    Z = np.clip(np.nan_to_num(W.T), -10, 10).astype(np.float64)
    n = Y.sum(1).astype(int)
    Fi, main_sub, met_sets = icel_features(groups)
    Ff, csets = flux_features(groups)
    Xn = _norm(X)
    Ppub, progs = program_matrix(readouts)
    K = len(progs)
    manifest = split_manifest(groups, lib, main_sub)
    coupled = Ff[:, 0] > 0
    print(f"constructs in a coupled module: {coupled.sum()} / {len(groups)}; responsive: {(coupled & (n >= TAU)).sum()}", flush=True)

    fold_hashes = {}
    rows = []
    for target, kind in (("published", "geneLib"), ("published", "pathway"), ("published", "plate"), ("fold_programs", "geneLib")):
        OOF = {m: np.zeros((len(groups), K)) for m in MODELS}
        TRUE = np.zeros((len(groups), K))
        for fold, (tr, te) in enumerate(program_splits(manifest, kind)):
            P = Ppub if target == "published" else fold_programs(Z, tr, K)
            if target == "fold_programs":
                fold_hashes[fold] = program_digest(P)
            T = Z @ P
            pr = predict(tr, te, T, Fi, Ff, met_sets, csets, Xn)
            for m in MODELS:
                OOF[m][te] = pr[m]
            TRUE[te] = T[te]
        for i in range(len(groups)):
            r = {"target": target, "split": kind, "col": i, "wbid": groups[i], "n_calls": int(n[i]), "coupled": bool(coupled[i])}
            for m in MODELS:
                r[f"{m}_r"], r[f"{m}_top3"] = prof_r(TRUE[i], OOF[m][i]), top3(TRUE[i], OOF[m][i])
            rows.append(r)
        print(f"{target} / {kind} done", flush=True)
    df = pd.DataFrame(rows).merge(manifest[["col", "wbid", "metabolic"]], on=["col", "wbid"], validate="many_to_one")
    summ = []
    for (target, kind), dk in df.groupby(["target", "split"]):
        for pop, mask in populations(dk) + [("responsive, coupled genes", (dk.n_calls >= TAU) & dk.coupled)]:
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
    # descriptive pair check on the published program vectors
    T = Z @ Ppub
    resp = np.where(n >= TAU)[0]
    kinds = collections.defaultdict(list)
    for x in range(len(resp)):
        for y in range(x + 1, len(resp)):
            i, j = resp[x], resp[y]
            if groups[i] == groups[j]:
                continue
            c = np.corrcoef(T[i], T[j])[0, 1]
            if csets[i] & csets[j]:
                kinds["flux-coupled"].append((groups[i], groups[j], c))
            elif met_sets[i] & met_sets[j]:
                kinds["share metabolite, not coupled"].append((groups[i], groups[j], c))
            else:
                kinds["other"].append((groups[i], groups[j], c))
    pairs = []
    for k, v in kinds.items():
        # Resample WBIDs. Each edge inherits the multiplicities of both endpoints.
        ids = np.unique(groups[resp])
        pos = dict(zip(ids, range(len(ids))))
        i, j, v = zip(*v)
        left, right = np.array([pos[g] for g in i]), np.array([pos[g] for g in j])
        v = np.array(v)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(1000):
            count = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            weights = count[left] * count[right]
            if weights.sum():
                bs.append(np.average(v, weights=weights))
        pairs.append({"pair_kind": k, "n_pairs": len(v), "mean_r": v.mean(), "ci95_low": np.percentile(bs, 2.5),
                      "ci95_high": np.percentile(bs, 97.5)})
    pairs = pd.DataFrame(pairs)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(a.out / "folds.csv", index=False)
    df.to_csv(a.out / "per_construct.csv", index=False)
    summ.to_csv(a.out / "summary.csv", index=False)
    pairs.to_csv(a.out / "pair_similarity.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({"fold_program_sha256": fold_hashes, "seed": SEED, "k_nn": K_NN, "n_programs": K,
        "pair_bootstrap": "WBID endpoint multiplicity, 1000 draws", "n_coupled_constructs": int(coupled.sum()), "flux_features": ["in_module", "n_modules", "log1p_max_size", "log1p_partners"]}, indent=2))
    pd.set_option("display.width", 250)
    print(pairs.round(3).to_string(index=False))
    v = summ[(summ.metric == "r") & (~summ.method.str.contains(" - "))].pivot_table(index=["target", "split", "population"], columns="method", values="value")
    print(v.round(3).to_string())
    c = summ[(summ.metric == "r") & summ.method.str.contains(" - ")]
    print(c[["target", "split", "population", "method", "value", "ci95_low", "ci95_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
