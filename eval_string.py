#!/usr/bin/env python3
"""STRING v12.0 (C. elegans) as a third structure source, in two independent modules.

Graph : STRING combined_score >= 400 edges, weight = score/1000, random walk P = D^-1 W (16,486 nodes).
Module A (perturbation-side kernel): profile of a random walk with restart from each perturbed gene,
          R = (1-alpha) sum_{t<=8} alpha^t e_p P^t, with the gene's OWN entry removed (otherwise the kernel is
          dominated by each node's own spike); K_str(alpha) = cosine of the profiles.  K = (1-h) K_base + h K_str.
          alpha in {0.3, 0.7, 0.95} chosen from the kernel scale (top-5 neighbour similarity 0.57/0.66/0.75 vs 0.675
          for the text kernel), not from labels.
Module B (pair prior): score(p, j) * (1 + t1 [STRING score >= 700] + t2 [400 <= score < 700]); (t1,t2) in
          {(.25,.1), (.5,.2), (1,.4)}.  The indicator shape follows the measured enrichment (1.48x / 1.18x, see
          explore_string_enrichment.py); the continuous-heat-kernel multiplier used for iCEL hurt AP and is not reused.
          The perturbed gene's own readout is masked (a knocked-down gene is never called).
Bases / tuning / evaluation: identical to eval_icel.py (text, and tw = 0.5 text + 0.5 WormPath(rho=.5), a post-hoc
          base; same outer folds asserted; inner 5-fold WBID-grouped CV on training constructs; k = all neighbours;
          ablations are subsets of one score table; shuffle control permutes the gene each construct's features come from).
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
import string_graph as sg

MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
BASES = ("text", "tw")
HN = (0.25, 0.5)
ALPHAS = (0.3, 0.7, 0.95)
THETAS = ((0.25, 0.1), (0.5, 0.2), (1.0, 0.4))
GAMMAS = (1.0, 3.0, 6.0)

CONFIGS = []
for b in BASES:
    CONFIGS += [("base", b, None, None, g) for g in GAMMAS]
    CONFIGS += [("A", b, h, al, g) for h in HN for al in ALPHAS for g in GAMMAS]
    CONFIGS += [("B", b, i, None, g) for i in range(len(THETAS)) for g in GAMMAS]
SUBSETS = {}
for b in BASES:
    SUBSETS[f"{b}_base"] = (lambda c, b=b: c[0] == "base" and c[1] == b)
    SUBSETS[f"{b}_A"] = (lambda c, b=b: c[1] == b and c[0] in ("base", "A"))
    SUBSETS[f"{b}_B"] = (lambda c, b=b: c[1] == b and c[0] in ("base", "B"))
G = {}


def kernel(cfg):
    if cfg[0] == "A":
        return (1.0 - cfg[2]) * G["Kb"][cfg[1]] + cfg[2] * G["Kstr"][cfg[3]]
    return G["Kb"][cfg[1]]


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
            t1, t2 = THETAS[cfg[2]]
            sc = G["Sprior"][te]
            P = P * (1.0 + t1 * (sc >= 700) + t2 * ((sc >= 400) & (sc < 700)))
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


def build_string(groups, readouts, pm=None):
    """Kernels over constructs (one per alpha) and the raw STRING score matrix constructs x readouts."""
    cons_gene = np.array(groups) if pm is None else np.array(groups)[pm]       # gene whose features construct i carries
    genes, ix, Wraw, P = sg.load_graph(list(groups) + list(readouts))
    start = np.array([ix.get(g, -1) for g in cons_gene])
    Kstr = {}
    for al in ALPHAS:
        R = sg.diffusion_profiles(P, start, al)
        Kstr[al] = sg.cosine_rows(R, start)
        del R
    ri = np.array([ix[g] for g in readouts])
    Sprior = np.zeros((len(cons_gene), len(readouts)), np.float32)
    ok = start >= 0
    Sprior[ok] = Wraw[start[ok]][:, ri].toarray().astype(np.float32)
    Sprior[np.array(readouts)[None, :] == cons_gene[:, None]] = 0.0            # self readout is never called
    return Kstr, Sprior, float(ok.mean()), float((Sprior > 0).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = Path("results/eval_string_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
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
    Kstr, Sprior, cov_p, cov_pairs = build_string(groups, readouts, pm)
    if pm is not None:
        ix = np.ix_(pm, pm)
        Kt, Kw = Kt[ix], Kw[ix]
    Kb = {"text": Kt, "tw": 0.5 * Kt + 0.5 * Kw}
    print(f"STRING coverage: perturbed {cov_p:.3f}; pairs with a direct edge {cov_pairs:.4f}", flush=True)
    G.update(Y=Y, groups=groups, Kb=Kb, Kstr=Kstr, Sprior=Sprior)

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
        "shuffle_control": a.shuffle_control, "bases": BASES, "h_string": HN, "alpha": ALPHAS, "theta_pairs": THETAS,
        "gamma": GAMMAS, "n_configs": len(CONFIGS), "string_min_score": 400,
        "coverage": {"perturbed": cov_p, "pairs_with_edge": cov_pairs}}, indent=2))
    pd.set_option("display.width", 260)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_text_base", "d_vs_text_base_lo", "d_vs_text_base_hi", "d_vs_tw_base", "d_vs_tw_base_lo", "d_vs_tw_base_hi"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
