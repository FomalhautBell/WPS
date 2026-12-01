#!/usr/bin/env python3
"""'Virtual worm' v1 benchmark (Xuhang's proposal): predict a new metabolic knockdown's transcriptional PROGRAMS.

Design, declared before running
-------------------------------
Target      44-dim program activity per construct = mean Wald z (clipped |z| <= 10, signed) over each program's genes
            (the 4,933 genes that belong to one of the 44 programs; DEGs in unassigned clusters are not used).
            Programs: (primary) the 44 published GEPs of Li et al., Nature 2025 (data/rewiring_gep_genes.csv), which
            were defined on all perturbations, test ones included; (sensitivity, 'fold programs') 44 programs
            re-estimated inside every training fold by k-means (seed 0) on 50 PCs of the readouts' z over the
            training constructs, so test perturbations never shape the outputs.
Inputs      'icel' features of the perturbed gene, from data/iCEL1314.json + data/icel_gpr_reactions.csv:
            in-model flag, log(1 + #reactions), log(1 + #metabolites), mean log metabolite degree, max isozyme
            alternatives, max complex size, isozyme-group flag, one-hot of the 30 most frequent subsystems.
            Flux coupling is not available and is not used.
Models      zero        no change (all zeros)
            mean        training mean program vector (the mean-perturbation baseline)
            netnb       mean program vector of training perturbations whose genes share a non-currency metabolite
                        (30 most connected metabolites excluded) with the target gene; fallback: mean
            ridge       multi-output ridge on standardised icel features (alpha = 10)
            mlp         sklearn MLPRegressor on the same inputs (64 hidden units, alpha = 1e-2, early stopping,
                        max_iter 1000), mean of 3 seeds
            go_knn      GO-cosine kNN (k = 31) average of training program vectors (reference: best annotation model)
            txt_kernel  text-embedding cosine^3 weighted average of training program vectors (reference)
Splits      geneLib     library-out 10 folds (no test library, no test gene in training)       [primary]
            pathway     GroupKFold(10) over the gene's main iCEL subsystem (genes outside iCEL: own group);
                        test gene excluded from training; same-library constructs may remain (batch can leak)
            plate       leave-one-plate-out (12; plates mix batch and pathway)
Metrics     profile_r   Pearson of predicted vs true 44-vector per construct (zero baseline: 0)
            top3        sign-aware precision@3: of the 3 programs with the largest |true activity| (with sign), how
                        many are in the predicted top 3 with the same sign
            program_rho per program, Spearman across held-out constructs of predicted vs true activity, then
                        averaged over programs (construct-level, pooled OOF)
            Populations: all constructs (weak responses included) and responsive (>= 21 calls). Per construct ->
            WBID mean; 95% CI by WBID bootstrap; paired: mlp - ridge, ridge - mean, best - mean.
Ceiling     repeat experiment: the other construct of the same gene's true vector predicts A's (37 WBIDs).
Output      results/eval_programs_dualfdr/
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

import eval_protocol as ep
from eval_stratum import TAU, library_folds, load

SEED, K_NN = 20261129, ep.K_NEIGHBORS
WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
MODELS = ("zero", "mean", "netnb", "ridge", "mlp", "go_knn", "txt_kernel")
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def icel_features(groups):
    model = json.load(open(ep.DATA / "iCEL1314.json"))
    gpr = pd.read_csv(ep.DATA / "icel_gpr_reactions.csv")
    met_deg = collections.Counter(m for r in model["reactions"] for m in r["metabolites"])
    currency = {m for m, _ in met_deg.most_common(30)}
    g_rxn, g_met = collections.defaultdict(set), collections.defaultdict(set)
    for r in model["reactions"]:
        for g in set(t for t in r.get("gene_reaction_rule", "").replace("(", " ").replace(")", " ").split()
                     if t.startswith("WBGene")):
            g_rxn[g].add(r["id"])
            g_met[g] |= set(r["metabolites"])
    info = gpr.set_index("rxn_id")
    subs = collections.Counter()
    for g in set(groups):
        for r in g_rxn.get(g, ()):
            if r in info.index:
                subs[info.at[r, "subsystem"]] += 1
    top_subs = [s for s, _ in subs.most_common(30)]
    iso_genes = set()
    for _, row in pd.read_csv(ep.DATA / "icel_gene_groups.csv").iterrows():
        if row["kind"] == "isozyme":
            iso_genes |= set(str(row["terms"]).replace("|", ";").split(";"))
    F, main_sub, met_sets = [], [], []
    for g in groups:
        rx = [r for r in g_rxn.get(g, ()) if r in info.index]
        mets = g_met.get(g, set())
        sub = collections.Counter(info.at[r, "subsystem"] for r in rx)
        f = [1.0 if g in g_rxn else 0.0, np.log1p(len(g_rxn.get(g, ()))), np.log1p(len(mets)),
             np.mean([np.log(met_deg[m]) for m in mets]) if mets else 0.0,
             max([info.at[r, "n_terms"] for r in rx], default=0), max([info.at[r, "max_complex_size"] for r in rx], default=0),
             1.0 if g in iso_genes else 0.0]
        f += [float(sub.get(s, 0) > 0) for s in top_subs]
        F.append(f)
        main_sub.append(sub.most_common(1)[0][0] if sub else f"none:{g}")
        met_sets.append(mets - currency)
    return np.array(F, float), np.array(main_sub, dtype=object), met_sets


def program_matrix(readouts):
    gp = pd.read_csv(ep.DATA / "rewiring_gep_genes.csv").dropna(subset=["program"])   # 4,933 genes in the 44 programs
    progs = sorted(gp.program.unique())
    ridx = {g: i for i, g in enumerate(readouts)}
    P = np.zeros((len(readouts), len(progs)))
    for k, pr in enumerate(progs):
        idx = [ridx[g] for g in gp.wbgene[gp.program == pr] if g in ridx]
        P[idx, k] = 1.0 / len(idx)
    return P, progs


def fold_programs(Z, tr, k):
    M = Z[tr].T - Z[tr].T.mean(1, keepdims=True)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(U[:, :50] * s[:50])
    P = np.zeros((Z.shape[1], k))
    P[np.arange(len(lab)), lab] = 1.0
    return P / np.maximum(P.sum(0, keepdims=True), 1)


def predict_fold(tr, te, T, F, met_sets, Xn, Tn):
    out = {"zero": np.zeros((len(te), T.shape[1])), "mean": np.tile(T[tr].mean(0), (len(te), 1))}
    nb = np.zeros((len(te), T.shape[1]))
    for a, i in enumerate(te):
        js = [j for j in tr if met_sets[i] & met_sets[j]] if met_sets[i] else []
        nb[a] = T[js].mean(0) if js else T[tr].mean(0)
    out["netnb"] = nb
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
    Ftr, Fte = (F[tr] - mu) / sd, (F[te] - mu) / sd
    out["ridge"] = Ridge(alpha=10.0).fit(Ftr, T[tr]).predict(Fte)
    out["mlp"] = np.mean([MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True, max_iter=1000,
                                       random_state=s).fit(Ftr, T[tr]).predict(Fte) for s in range(3)], 0)
    S = Xn[te] @ Xn[tr].T
    kn = np.tile(T[tr].mean(0), (len(te), 1))
    for a in range(len(te)):
        idx = np.argsort(-S[a])[:K_NN]
        w = np.maximum(S[a, idx], 0)
        if w.sum() > 0:
            kn[a] = (w[:, None] * T[tr][idx]).sum(0) / w.sum()
    out["go_knn"] = kn
    W = np.maximum(Tn[te] @ Tn[tr].T, 0) ** 3
    ok = W.sum(1) > 0
    tk = np.tile(T[tr].mean(0), (len(te), 1))
    tk[ok] = (W[ok] @ T[tr]) / W[ok].sum(1, keepdims=True)
    out["txt_kernel"] = tk
    return out


def top3(true, pred):
    t = np.argsort(-np.abs(true))[:3]
    p = set(np.argsort(-np.abs(pred))[:3])
    return np.mean([(k in p) and np.sign(pred[k]) == np.sign(true[k]) for k in t])


def prof_r(true, pred):
    return 0.0 if np.std(pred) < 1e-12 or np.std(true) < 1e-12 else float(np.corrcoef(true, pred)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/eval_programs_dualfdr"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{a.out}/summary.csv exists; pass --overwrite to replace it")
    groups, readouts, Y, lib, X, Temb = load(TAU)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(wg) == list(groups) and list(wr) == list(readouts)
    Z = np.clip(np.nan_to_num(W.T), -10, 10).astype(np.float64)
    n = Y.sum(1).astype(int)
    F, main_sub, met_sets = icel_features(groups)
    Xn, Tn = _norm(X), _norm(Temb)
    Ppub, progs = program_matrix(readouts)
    K = len(progs)
    plate = np.array([l.split("_")[0] for l in lib])
    grp = collections.defaultdict(list)
    for i, g in enumerate(groups):
        grp[g].append(i)

    def splits(kind):
        if kind == "geneLib":
            for te in library_folds(lib, 10, SEED):
                yield np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0], te
        elif kind == "pathway":
            for _, te in GroupKFold(10).split(np.zeros(len(groups)), groups=main_sub):
                yield np.where(~np.isin(np.arange(len(groups)), te) & ~np.isin(groups, groups[te]))[0], te
        else:
            for p in np.unique(plate):
                te = np.where(plate == p)[0]
                yield np.where((plate != p) & ~np.isin(groups, groups[te]))[0], te

    rows, pooled = [], collections.defaultdict(dict)
    for target in ("published", "fold_programs"):
        for kind in ("geneLib", "pathway", "plate"):
            if target == "fold_programs" and kind != "geneLib":
                continue
            OOF = {m: np.zeros((len(groups), K)) for m in MODELS + ("repeat",)}
            TRUE = np.zeros((len(groups), K))
            for tr, te in splits(kind):
                P = Ppub if target == "published" else fold_programs(Z, tr, K)
                T = Z @ P
                pr = predict_fold(tr, te, T, F, met_sets, Xn, Tn)
                for m in MODELS:
                    OOF[m][te] = pr[m]
                TRUE[te] = T[te]
                for i in te:
                    ps = [b for b in grp[groups[i]] if b != i]
                    OOF["repeat"][i] = T[ps].mean(0) if ps else np.nan
            for i in range(len(groups)):
                r = {"target": target, "split": kind, "col": i, "wbid": groups[i], "n_calls": int(n[i]),
                     "has_twin": len(grp[groups[i]]) > 1}
                for m in MODELS + ("repeat",):
                    if m == "repeat" and len(grp[groups[i]]) < 2:
                        r[f"{m}_r"] = r[f"{m}_top3"] = np.nan
                        continue
                    r[f"{m}_r"] = prof_r(TRUE[i], OOF[m][i])
                    r[f"{m}_top3"] = top3(TRUE[i], OOF[m][i])
                rows.append(r)
            for m in MODELS:
                rhos = [spearmanr(OOF[m][:, k], TRUE[:, k])[0] if np.std(OOF[m][:, k]) > 1e-12 else 0.0 for k in range(K)]
                pooled[(target, kind)][m] = float(np.nanmean(rhos))
            print(f"{target} / {kind} done", flush=True)
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    summ = []
    for (target, kind), dk in df.groupby(["target", "split"]):
        for pop, mask in (("all", dk.n_calls >= 0), (f"responsive (>= {TAU})", dk.n_calls >= TAU)):
            for sub, smask in (("", np.ones(len(dk), bool)), (", twin subset", dk.has_twin.to_numpy())):
                d = dk[mask & smask].groupby("wbid").mean(numeric_only=True)
                ms = MODELS + (("repeat",) if sub else ())
                for met in ("r", "top3"):
                    for m in ms:
                        v = d[f"{m}_{met}"].to_numpy()
                        rowd = {"target": target, "split": kind, "population": pop + sub, "metric": met, "method": m,
                                "n_wbids": len(d), "value": np.nanmean(v)}
                        for base in ("mean", "ridge"):
                            if m != base:
                                mu, lo, hi = ep._cluster_boot((d[f"{m}_{met}"] - d[f"{base}_{met}"]).values, np.arange(len(d)))
                                rowd.update({f"d_vs_{base}": mu, f"lo_vs_{base}": lo, f"hi_vs_{base}": hi})
                        summ.append(rowd)
    summ = pd.DataFrame(summ)
    prog = pd.DataFrame([{"target": t, "split": k, "method": m, "program_rho": v} for (t, k), dd in pooled.items() for m, v in dd.items()])
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "per_construct.csv", index=False)
    summ.to_csv(a.out / "summary.csv", index=False)
    prog.to_csv(a.out / "program_rho.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({"seed": SEED, "k_nn": K_NN, "programs": progs, "n_icel_features": int(F.shape[1]),
        "ridge_alpha": 10, "mlp": "64 hidden, alpha 1e-2, early stopping, 3 seeds", "flux_coupling": "not available"}, indent=2))
    pd.set_option("display.width", 250)
    v = summ[(summ.metric == "r") & (~summ.population.str.contains("twin"))].pivot_table(index=["target", "split", "population"], columns="method", values="value")
    print(v.round(3).to_string())
    print(prog.pivot_table(index=["target", "split"], columns="method", values="program_rho").round(3).to_string())


if __name__ == "__main__":
    main()
