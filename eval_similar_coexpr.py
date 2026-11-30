#!/usr/bin/env python3
"""'Who does it look like': predict which known perturbations a new perturbation resembles.

Follow-up to eval_ceilings.py (#19): on a raw similarity target the shared program dominates (everyone looks like the
strong responders), so the shared part is removed before similarities are computed.

Design, declared before running
-------------------------------
Population : responsive perturbations A (>= 21 calls under dualFDR < 0.05), 283 constructs.
Exclusion  : for each A, "training" = all constructs not in A's library and not of A's WBID; references R_A = the
             responsive training constructs. Nothing from A's library or gene is used anywhere for A.
Profiles   : definition A (primary, the paper's): DEG-filtered log2FC -- raw log2FC where dualFDR < 0.1 and
             |log2FC| > log2(1.5), else 0. Definition B (sensitivity): Wald z clipped to |z| <= 10.
             Residual = profile minus the mean profile of R_A. Similarity = cosine of residuals.
Target     : s_A = similarity of A's residual to each reference's residual.
Predictions (ranking of R_A):
             go_only    cosine of GO annotation vectors (A vs reference)
             text_only  cosine of OpenAI text embeddings
             knn_go     residual profile predicted as the GO-cosine-weighted mean of the 31 most GO-similar references,
                        then cosine with each reference's residual
             kernel_txt residual profile predicted as the text-cosine^3-weighted mean over all references, then cosine
             hub        baseline: each reference's mean similarity to the other references of the same R_A
                        (A itself is never used), i.e. "looks like whoever everyone looks like"
Metrics    : Spearman(s_A, prediction); precision@10 (top-10 by s_A vs top-10 by prediction); AP of retrieving the
             true top-10. Per A -> per WBID mean -> mean (NaN-skipping: a constant prediction, e.g. go_only for a gene
             without GO terms, has no Spearman); 95% CI by WBID bootstrap (2000); paired differences.
Ceiling    : for A with another construct B of the same gene, B's residual is used as the prediction, on references
             also excluding B's library; all methods are re-scored on that same reference set.
Control    : --shuffle-control permutes GO and text features across constructs.
Output     : results/eval_similar_dualfdr[_shuffle]/ ; not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

import eval_protocol as ep

KB = None
from eval_stratum import TAU, load

K_NN, GAMMA, TOP = ep.K_NEIGHBORS, 3, 10
WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
PRED = ("coexpr", "coexpr2", "text+coexpr", "coexpr_man", "text+coexpr_man", "go_only", "text_only", "knn_go", "kernel_txt", "hub")
CONTRASTS = (("knn_go", "hub"), ("kernel_txt", "hub"), ("knn_go", "go_only"), ("kernel_txt", "knn_go"),
             ("go_only", "hub"), ("text_only", "hub"))
_norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)


def profiles(groups, readouts):
    fg, fr, F = ep.read_matrix(ep.LABEL_SOURCES["dualfdr"])
    lg, lr, L = ep.read_matrix(ep.LFC_PATH)
    wg, wr, W = ep.read_matrix(WALD)
    assert list(fg) == list(groups) == list(wg) and list(fr) == list(readouts) == list(lr) == list(wr)
    L = L[:, ep.occurrence_align(list(groups), lg)]
    deg = (np.nan_to_num(F, nan=1.0) < 0.1) & (np.abs(np.nan_to_num(L)) > ep.LOG2_1P5)
    A = np.where(deg, np.nan_to_num(L), 0.0).T.astype(np.float32)
    B = np.clip(np.nan_to_num(W), -10, 10).T.astype(np.float32)
    return {"A_filtered_log2fc": A, "B_z": B}


def metrics(target, pred):
    top = np.argsort(-target)[:TOP]
    lab = np.zeros(len(target), bool)
    lab[top] = True
    return (spearmanr(target, pred)[0], len(set(top) & set(np.argsort(-pred)[:TOP])) / TOP,
            average_precision_score(lab, pred))


def run(groups, lib, X, Temb, prof, n):
    resp = n >= TAU
    grp = collections.defaultdict(list)
    for i, g in enumerate(groups):
        grp[g].append(i)
    Xn, Tn = _norm(X), _norm(Temb)
    hasX, hasT = X.sum(1) > 0, np.abs(Temb).sum(1) > 0
    rows, twin = [], []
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
        hub = (Srr.sum(1) - np.diag(Srr)) / (len(ref) - 1)
        preds = {"go_only": go, "text_only": tx, "knn_go": Rr @ _norm(p_knn), "kernel_txt": Rr @ _norm(p_txt),
                 "hub": hub}
        if KB is not None:
            ka = int(KB["row"][a])
            kr = KB["row"][ref]
            preds["coexpr"] = KB["first"][ka][kr]
            preds["coexpr2"] = KB["second"][ka][kr]
            preds["text+coexpr"] = 0.5 * tx + 0.5 * KB["first"][ka][kr]
            preds["coexpr_man"] = KB["man"][ka][kr]
            preds["text+coexpr_man"] = 0.5 * tx + 0.5 * KB["man"][ka][kr]
        r = {"col": int(a), "wbid": groups[a], "n_calls": int(n[a]), "n_ref": len(ref)}
        for k, v in preds.items():
            r[f"{k}_spearman"], r[f"{k}_p10"], r[f"{k}_ap"] = metrics(tgt, v)
        rows.append(r)
        for b in grp[groups[a]]:                       # repeat-experiment ceiling on the twin subset
            if b == a:
                continue
            keep = lib[ref] != lib[b]
            t2 = tgt[keep]
            tw = {"col": int(a), "partner": int(b), "wbid": groups[a]}
            tw["repeat_spearman"], tw["repeat_p10"], tw["repeat_ap"] = metrics(t2, Rr[keep] @ _norm(prof[b] - mu))
            for k, v in preds.items():
                tw[f"{k}_spearman"], tw[f"{k}_p10"], tw[f"{k}_ap"] = metrics(t2, v[keep])
            twin.append(tw)
    return pd.DataFrame(rows), pd.DataFrame(twin)


def summarise(df, names, rng):
    d = df.groupby("wbid").mean(numeric_only=True)
    boots = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
    out = []
    for m in ("spearman", "p10", "ap"):
        for k in names:
            v = d[f"{k}_{m}"].to_numpy()
            bs = [np.nanmean(v[ix]) for ix in boots]
            out.append({"metric": m, "method": k, "n_wbids": len(d), "value": np.nanmean(v),
                        "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)})
    return pd.DataFrame(out), d, boots


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_similar_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, lib, X, Temb = load(TAU)
    n = Y.sum(1).astype(int)
    if a.shuffle_control:
        perm = np.random.default_rng(a.seed).permutation(len(groups))
        X, Temb = X[perm], Temb[perm]
    P = profiles(groups, readouts)
    global KB
    import os as _os
    _k = np.load(_os.path.join("..", "migration", "PIE", "compendium_coexpr_median.npy"))
    _k = np.nan_to_num(_k, nan=0.0)
    import gzip as _gz, csv as _csv
    with _gz.open("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", "rt") as _fh:
        _perts = sorted(set(next(_csv.reader(_fh))[1:]))
    _gi = {g: i for i, g in enumerate(_perts)}
    _rows = np.array([_gi[g] for g in groups])
    _kn = _k / np.maximum(np.linalg.norm(_k, axis=1, keepdims=True), 1e-9)
    _km = np.load(_os.path.join("..", "migration", "PIE", "coexpr_kernel.npy"))
    _km = np.nan_to_num(_km, nan=0.0)
    _kmn = _km / np.maximum(np.linalg.norm(_km, axis=1, keepdims=True), 1e-9)
    KB = {"row": _rows, "first": _k, "second": _kn @ _kn.T, "man": _km, "man2": _kmn @ _kmn.T}
    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    summaries, contr, twins = [], [], []
    for name, prof in P.items():
        df, tw = run(groups, lib, X, Temb, prof, n)
        df.to_csv(out / f"per_construct_{name}.csv", index=False)
        tw.to_csv(out / f"twin_{name}.csv", index=False)
        s, d, boots = summarise(df, PRED, rng)
        s.insert(0, "profile", name)
        summaries.append(s)
        for m in ("spearman", "p10", "ap"):
            for k1, k2 in CONTRASTS:
                v = (d[f"{k1}_{m}"] - d[f"{k2}_{m}"]).to_numpy()
                bs = [np.nanmean(v[ix]) for ix in boots]
                contr.append({"profile": name, "metric": m, "contrast": f"{k1} - {k2}", "diff": np.nanmean(v),
                              "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)})
        st, _, _ = summarise(tw, ("repeat",) + PRED, rng)
        st.insert(0, "profile", name)
        twins.append(st)
    summ, cont, twin = pd.concat(summaries), pd.DataFrame(contr), pd.concat(twins)
    summ.to_csv(out / "summary.csv", index=False)
    cont.to_csv(out / "contrasts.csv", index=False)
    twin.to_csv(out / "twin_ceiling.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "k_nn": K_NN, "text_gamma": GAMMA, "top": TOP, "deg_rule_profile_A": "dualFDR<0.1 & |log2FC|>log2(1.5)",
        "z_clip_profile_B": 10, "exclusion": "A's library and WBID", "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print(cont.round(3).to_string(index=False))
    print(twin.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
