#!/usr/bin/env python3
"""iCEL1314 (C. elegans metabolic network) as a second source of structure, added ONE module at a time.

Gene graph: two iCEL genes are adjacent when their reactions share a non-currency metabolite (see icel_graph.py).
Heat kernel H_beta = exp(-beta L_sym) on that graph.

Module A (perturbation-side kernel): K = (1-h) K_base + h K_icel(beta), K_icel = cosine-normalised H_beta over the
          perturbed genes.  Perturbations that sit close on the metabolic network are treated as similar.
Module B (pair prior): score(p, j) = neighbour-transfer score(p, j) * (1 + m_pj)^theta, where m_pj is the heat
          proximity of the perturbed gene p to readout j (iCEL readouts only; scaled to mean 1 over a row; the
          readout equal to the perturbed gene itself is masked, since a knocked-down gene is never called).
          This uses the 1.6x enrichment of calls one hop from the perturbed gene (explore_icel_enrichment.py).
Bases    : text = K_text ; tw = 0.5 K_text + 0.5 K_wormpath(rho=0.5)  (the best hierarchy kernel of eval_tree.py;
          chosen after seeing that run, so tw is a post-hoc base and is compared with its own tuned base).
Tuning / evaluation: identical to eval_kernels.py / eval_tree.py (same outer folds asserted, inner 5-fold WBID-grouped
          CV on training constructs, a priori grids, ablations = subsets of one score table, k = all neighbours).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import eval_kernels as ek
import eval_protocol as ep
import eval_tree as et
import icel_graph as ig

MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
BASES = ("text", "tw")
HN = (0.25, 0.5)
BETAS = (2.0, 5.0, 10.0)   # chosen from the kernel scale (top-5 neighbour similarity 0.16/0.56/0.84 vs 0.675 for text), not from labels
M_CAP = 10.0
THETAS = (0.25, 0.5, 1.0)
GAMMAS = (1.0, 3.0, 6.0)

CONFIGS = []


def set_grid(betas):
    """(Re)build the config list for a heat-kernel beta grid. Default grid = (2, 5, 10); the wider grid
    (2, 5, 10, 20, 50) adds the coarse scales and is reported next to, never instead of, the default."""
    global BETAS
    BETAS = tuple(betas)
    CONFIGS[:] = []
    for b in BASES:
        CONFIGS.extend([("base", b, None, None, g) for g in GAMMAS])
        CONFIGS.extend([("A", b, h, be, g) for h in HN for be in BETAS for g in GAMMAS])
        CONFIGS.extend([("B", b, th, be, g) for th in THETAS for be in BETAS for g in GAMMAS])


set_grid(BETAS)
SUBSETS = {}
for b in BASES:
    SUBSETS[f"{b}_base"] = (lambda c, b=b: c[0] == "base" and c[1] == b)
    SUBSETS[f"{b}_A"] = (lambda c, b=b: c[1] == b and c[0] in ("base", "A"))
    SUBSETS[f"{b}_B"] = (lambda c, b=b: c[1] == b and c[0] in ("base", "B"))
G = {}


def kernel(cfg):
    kind, b = cfg[0], cfg[1]
    Kb = G["Kb"][b]
    if kind == "A":
        h, be = cfg[2], cfg[3]
        return (1.0 - h) * Kb + h * G["Kicel"][be]
    return Kb


def predict_configs(tr, te, configs):
    Y = G["Y"]
    Ytr = Y[tr].astype(np.float64)
    mu = Ytr.mean(0)
    out, S = {}, {}
    for cfg in configs:
        ck = (cfg[0] == "A", cfg[1], cfg[2] if cfg[0] == "A" else None, cfg[3] if cfg[0] == "A" else None)
        if ck not in S:
            S[ck] = kernel(cfg)[np.ix_(te, tr)]
        P = ek.knn_pred(S[ck], Ytr, len(tr), cfg[4], 0.0, mu)
        if cfg[0] == "B":
            P = P * (1.0 + G["M"][cfg[3]][te]) ** cfg[2]
        out[cfg] = P
    return out, mu


def inner_scores(tr, seed):
    Y, groups = G["Y"], G["groups"]
    perm = tr[np.random.default_rng(seed).permutation(len(tr))]
    acc = {c: [] for c in CONFIGS}
    for itr, iva in GroupKFold(INNER_FOLDS).split(perm, groups=groups[perm]):
        itr, iva = perm[itr], perm[iva]
        elig = iva[Y[iva].sum(1) >= MIN_POS]
        if len(elig) == 0:
            continue
        scores, mu = predict_configs(itr, elig, CONFIGS)
        for cfg, Sm in scores.items():
            Sm = Sm + 1e-6 * mu
            acc[cfg] += [ek.fast_ap(Y[i], Sm[a]) for a, i in enumerate(elig)]
    return {c: (float(np.mean(v)) if v else -1.0) for c, v in acc.items()}


def outer_task(args):
    r, fold, tr, te, seed = args
    Y, groups = G["Y"], G["groups"]
    sc = inner_scores(tr, seed * 7919 + r * 101 + fold)
    chosen = {}
    for name, pred in SUBSETS.items():
        cand = [c for c in CONFIGS if pred(c)]
        chosen[name] = max(cand, key=lambda c: (sc[c], -cand.index(c)))
    need = sorted(set(chosen.values()), key=CONFIGS.index)
    scores, mu = predict_configs(tr, te, need)
    rows = []
    for a, i in enumerate(te):
        if Y[i].sum() < 5:
            continue
        y = Y[i]
        row = {"repeat": r, "col": int(i), "wbid": groups[i], "npos": int(y.sum()),
               "ap_marginal": average_precision_score(y, mu)}
        for name, cfg in chosen.items():
            row[f"ap_{name}"] = average_precision_score(y, scores[cfg][a] + 1e-6 * mu)
        rows.append(row)
    sel = [{"repeat": r, "fold": fold, "model": n, "config": json.dumps(c), "inner_ap": sc[c]} for n, c in chosen.items()]
    return rows, sel


def summarise(m, models, min_pos, seed=0):
    d = m[m.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    refs = {"marginal": "ap_marginal", "ep_ridge": "ap_ridge", "text_base": "ap_text_base", "tw_base": "ap_tw_base"}
    out = []
    for name in ("marginal",) + tuple(models) + ("ep_ridge",):
        col = refs.get(name, f"ap_{name}")
        row = {"model": name, "min_pos": min_pos, "n_wbids": len(d), "ap": d[col].mean()}
        for ref, rc in refs.items():
            if ref == name or name == "marginal":
                continue
            mean, lo, hi = ep._cluster_boot((d[col] - d[rc]).values, np.arange(len(d)), seed=seed)
            row.update({f"d_vs_{ref}": mean, f"d_vs_{ref}_lo": lo, f"d_vs_{ref}_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def build_icel(groups, readouts, pm=None):
    """Kernel over constructs (cosine-normalised heat kernel) and pair-prior matrices M[beta] (constructs x readouts)."""
    genes, A = ig.gene_graph(40)
    gi = {g: i for i, g in enumerate(genes)}
    cons_gene = np.array(groups) if pm is None else np.array(groups)[pm]    # gene whose features construct i carries
    a = np.array([gi.get(g, -1) for g in cons_gene])
    r = np.array([gi.get(g, -1) for g in readouts])
    in_r = r >= 0
    Kicel, M = {}, {}
    for be in BETAS:
        H = ig.heat_kernel(A, be)
        sub = np.zeros((len(a), len(a)))
        ok = a >= 0
        sub[np.ix_(ok, ok)] = H[np.ix_(a[ok], a[ok])]
        d = np.sqrt(np.maximum(np.diag(sub), 1e-12))
        Kicel[be] = (sub / d[:, None] / d[None, :]).astype(np.float64)
        Mb = np.zeros((len(a), len(readouts)), np.float32)
        Hr = H[:, r[in_r]]                                                  # (iCEL genes, iCEL readouts)
        rd = np.array(readouts)[in_r]
        for i in np.where(ok)[0]:
            row = Hr[a[i]].copy()
            row[rd == cons_gene[i]] = 0.0          # the perturbed gene itself is never called: mask BEFORE normalising
            keep = rd != cons_gene[i]
            row = row / max(row[keep].mean(), 1e-12)
            Mb[i, np.where(in_r)[0]] = np.minimum(row, M_CAP)
        M[be] = Mb
    return Kicel, M, float(ok.mean()), float(in_r.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--betas", default="2,5,10", help="comma-separated heat-kernel scales; 2,5,10,20,50 = coarse extension")
    a = p.parse_args()
    betas = tuple(float(x) for x in a.betas.split(","))
    set_grid(betas)
    out = Path("results/eval_icel_dualfdr" + ("" if betas == (2.0, 5.0, 10.0) else "_beta2")
               + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    et.pos_all = {}
    for i, g in enumerate(groups):
        et.pos_all.setdefault(g, []).append(i)
    Kgo, Kt, cov_t = ek.build_kernels(groups)
    wc, wp, cov_wc, cov_wp, comb = et.build_hier(list(groups), None)
    Kw = comb(wp, 0.5)
    pm = np.random.default_rng(a.seed).permutation(len(groups)) if a.shuffle_control else None
    Kicel, M, cov_ig, cov_r = build_icel(groups, readouts, pm)
    if pm is not None:                                  # permute text/wormpath features jointly with the iCEL ones
        ix = np.ix_(pm, pm)
        Kt, Kw = Kt[ix], Kw[ix]
    Kb = {"text": Kt, "tw": 0.5 * Kt + 0.5 * Kw}
    print(f"coverage: iCEL perturbed {cov_ig:.3f}, iCEL readouts {cov_r:.3f}", flush=True)
    G.update(Y=Y, groups=groups, Kb=Kb, Kicel=Kicel, M=M)

    tasks = []
    for r in range(a.repeats):
        perm = np.random.default_rng(a.seed + r).permutation(len(groups))
        for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(perm, groups=groups[perm])):
            tr, te = perm[tr], perm[te]
            assert not set(groups[tr]) & set(groups[te])
            tasks.append((r, fold, tr, te, a.seed))
    print(f"{len(tasks)} outer folds, {len(CONFIGS)} configs", flush=True)
    rows, sel = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (rw, sl) in enumerate(ex.map(outer_task, tasks), 1):
            rows += rw
            sel += sl
            print(f"  outer fold {k}/{len(tasks)} done", flush=True)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_condition.csv", index=False)
    pd.DataFrame(sel).to_csv(out / "selected_configs.csv", index=False)
    base = Path("results/eval_protocol_dualfdr") / ("per_condition_shuffle_control.csv" if a.shuffle_control
                                                    else "per_condition_main.csv")
    m = ek.paired_vs(df, base)
    summ = pd.concat([summarise(m, list(SUBSETS), t) for t in (MIN_POS, 5, 20)])
    summ.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "shuffle_control": a.shuffle_control, "bases": BASES, "h_icel": HN, "beta": BETAS, "theta": THETAS, "gamma": GAMMAS,
        "n_configs": len(CONFIGS), "icel_cutoff": 40, "coverage": {"icel_perturbed": cov_ig, "icel_readouts": cov_r}}, indent=2))
    pd.set_option("display.width", 260)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_text_base", "d_vs_text_base_lo", "d_vs_text_base_hi", "d_vs_tw_base", "d_vs_tw_base_lo", "d_vs_tw_base_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
