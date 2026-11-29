#!/usr/bin/env python3
"""Hierarchy (tree) kernels for the neighbour-transfer model: does a multiscale tree prior add to text?

Trees / hierarchies (all in the repo):
  WormCat   : one category path per gene (3 levels, 34 -> 246 -> 460 nodes); a true tree.
  WormPath  : 4 metabolic-pathway levels; a gene may sit in several pathways, so each level uses the cosine
              of the gene's membership vector instead of a single node.
Tree kernel (multiscale / ultrametric):  K_hier(rho) = sum_l rho^(l-1) * B_l,  cosine-normalised, where
  B_l(p,q) = 1[p and q share a node at level l]   (WormCat)   or   cosine of level-l membership (WormPath).
rho < 1 favours coarse scales, rho > 1 fine scales; a positive combination of nested block kernels is the
positive-weight form of a Haar-like multiscale expansion on the tree (Gavish, Nadler, Coifman 2010).
Combined with the text kernel:  K = (1-h) K_text + h K_hier.
Model / tuning / evaluation: same weighted neighbour mean, same outer folds (asserted), same inner-CV
protocol as eval_kernels.py; the grid is fixed a priori and ablations are subsets of one inner score table.
"""
from __future__ import annotations

import argparse
import glob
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

MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
H = (0.25, 0.5, 1.0)
RHO = (0.5, 1.0, 2.0)
SOURCES = ("wormcat", "wormpath", "both")
GAMMAS = (1.0, 3.0, 6.0)

CONFIGS = ([("text", 0.0, None, None, g) for g in GAMMAS]
           + [("hier", h, s, r, g) for s in SOURCES for r in RHO for h in H for g in GAMMAS])
SUBSETS = {
    "text_only": lambda c: c[0] == "text",
    "tree_wormcat": lambda c: c[0] == "text" or (c[2] == "wormcat"),
    "tree_wormpath": lambda c: c[0] == "text" or (c[2] == "wormpath"),
    "tree_both": lambda c: c[0] == "text" or (c[2] == "both"),
    "tree_any": lambda c: True,
    "tree_alone": lambda c: c[0] == "hier" and c[1] == 1.0,
}
G = {}


def cosine(F):
    n = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    return n @ n.T


def load_wormcat(genes):
    frames = [pd.read_csv(f) for f in sorted(glob.glob("wormcat/*/rgs_and_categories.csv"))]
    wc = pd.concat(frames)
    wc = wc[wc["Wormbase.ID"].astype(str).str.startswith("WBGene")].drop_duplicates("Wormbase.ID").set_index("Wormbase.ID")
    paths = [[wc.loc[g, c] if g in wc.index and pd.notna(wc.loc[g, c]) else None for c in ("Category.1", "Category.2", "Category.3")]
             for g in genes]
    return paths


def wormcat_blocks(genes):
    """B_l (l = 1..3): 1 if two genes share the same (cumulative) category node; 0 for unannotated genes."""
    paths = load_wormcat(genes)
    out = []
    for l in range(3):
        key = [("/".join(p[: l + 1]) if all(x is not None for x in p[: l + 1]) else None) for p in paths]
        codes = {k: i for i, k in enumerate(sorted({k for k in key if k is not None}))}
        M = np.zeros((len(genes), len(codes)), np.float32)
        for i, k in enumerate(key):
            if k is not None:
                M[i, codes[k]] = 1.0
        out.append((M @ M.T).astype(np.float32))
    return out, float(np.mean([p[0] is not None for p in paths]))


def wormpath_blocks(genes):
    blocks, cov = [], np.zeros(len(genes), bool)
    pos = {g: i for i, g in enumerate(genes)}
    sheets = pd.read_excel("wormpath/GeneSetsAtFourLevels_WBID.xls", sheet_name=None, header=None)
    for name in ("LEVEL 1", "LEVEL 2", "LEVEL 3", "LEVEL 4"):
        sets = [str(r[1]).split(";") for r in sheets[name].itertuples(index=False)]
        M = np.zeros((len(genes), len(sets)), np.float32)
        for j, members in enumerate(sets):
            for g in members:
                for i in pos_all.get(g, ()):
                    M[i, j] = 1.0
        cov |= M.sum(1) > 0
        blocks.append(cosine(M))
    return blocks, float(cov.mean())


def build_hier(genes, rho):
    wc, cov_wc = wormcat_blocks(genes)
    wp, cov_wp = wormpath_blocks(genes)

    def comb(blocks, r):
        K = sum((r ** l) * B for l, B in enumerate(blocks))
        d = np.sqrt(np.maximum(np.diag(K), 1e-12))
        return K / d[:, None] / d[None, :]
    return wc, wp, cov_wc, cov_wp, comb


def kern(cfg):
    if cfg[0] == "text":
        return G["Kt"]
    _, h, s, r, _g = cfg
    key = (s, r)
    if key not in G["cache"]:
        comb = G["comb"]
        if s == "wormcat":
            Kh = comb(G["wc"], r)
        elif s == "wormpath":
            Kh = comb(G["wp"], r)
        else:
            Kh = 0.5 * (comb(G["wc"], r) + comb(G["wp"], r))
        G["cache"][key] = Kh
    return (1.0 - h) * G["Kt"] + h * G["cache"][key]


def predict_configs(tr, te, configs):
    Y = G["Y"]
    Ytr = Y[tr].astype(np.float64)
    mu = Ytr.mean(0)
    out, S = {}, {}
    for cfg in configs:
        ck = cfg[:4]
        if ck not in S:
            S[ck] = kern(cfg)[np.ix_(te, tr)]
        out[cfg] = ek.knn_pred(S[ck], Ytr, len(tr), cfg[4], 0.0, mu)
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
    refs = {"marginal": "ap_marginal", "ep_ridge": "ap_ridge", "text_only": "ap_text_only"}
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = Path("results/eval_tree_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    global pos_all
    pos_all = {}
    for i, g in enumerate(groups):
        pos_all.setdefault(g, []).append(i)
    Kgo, Kt, cov_t = ek.build_kernels(groups)
    wc, wp, cov_wc, cov_wp, comb = build_hier(list(groups), None)
    print(f"coverage of perturbed constructs: text {cov_t:.3f} wormcat {cov_wc:.3f} wormpath {cov_wp:.3f}", flush=True)
    if a.shuffle_control:        # permute which gene each construct's features come from, jointly for ALL kernels
        pm = np.random.default_rng(a.seed).permutation(len(groups))
        ix = np.ix_(pm, pm)
        Kt = Kt[ix]
        wc = [B[ix] for B in wc]
        wp = [B[ix] for B in wp]
    G.update(Y=Y, groups=groups, Kt=Kt, wc=wc, wp=wp, comb=comb, cache={})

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
        "shuffle_control": a.shuffle_control, "h": H, "rho": RHO, "sources": SOURCES, "gamma": GAMMAS, "k": "all",
        "n_configs": len(CONFIGS), "coverage": {"text": cov_t, "wormcat": cov_wc, "wormpath": cov_wp}}, indent=2))
    pd.set_option("display.width", 240)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_text_only", "d_vs_text_only_lo", "d_vs_text_only_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
