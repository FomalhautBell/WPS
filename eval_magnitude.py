#!/usr/bin/env python3
"""Magnitude version of the neighbour-transfer model, scored on the SAME DE calls.

Question: does transferring neighbours' response MAGNITUDE (EmpirDE-normalised Wald z) predict a
held-out perturbation's DE calls better than transferring the 0/1 calls themselves?

Target   : T_tau = log1p(max(|z| - tau, 0)).  tau = 0 keeps everything, tau = 2 removes the noise
           floor (NTP controls: sd(z) ~ 0.95, 95th pct of |z| ~ 1.9), tau = 4 keeps only strong effects.
Model    : weighted neighbour mean over K(w) = (1-w) K_GO + w K_TEXT with weight max(K,0)^gamma
           (same kernels as eval_kernels.py).  Binary control: the same model on the 0/1 calls.
Tuning   : grids below are fixed a priori; configs are chosen per outer fold by an inner 5-fold,
           WBID-grouped CV on the TRAINING constructs only (criterion: AP of the dualFDR calls on
           inner-validation constructs with >= MIN_POS calls).  Ablations are subsets of one score table.
Eval     : identical outer folds, labels and metric as eval_protocol.py / eval_kernels.py
           (asserted).  Secondary: per-construct Spearman between predicted and observed log1p|z|.
Ceiling  : replicate_ceiling() scores each construct's calls from the |z| of a second construct of
           the same WBID (37 WBIDs have >1 construct): how well one construct predicts another.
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
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import eval_kernels as ek
import eval_protocol as ep

WALD = ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
MIN_POS = ep.MIN_POS
INNER_FOLDS = 5
W_TEXT = (0.0, 0.5, 1.0)
K_NEI = (63, 255, 0)           # 0 = all training constructs (kernel smoother)
GAMMAS = (1.0, 3.0, 6.0)
TAUS = (0.0, 2.0, 4.0)

CONFIGS = ([("bin", w, k, g, None) for w in W_TEXT for k in K_NEI for g in GAMMAS]
           + [("mag", w, k, g, t) for w in W_TEXT for k in K_NEI for g in GAMMAS for t in TAUS])
SUBSETS = {
    "bin_go": lambda c: c[0] == "bin" and c[1] == 0.0,
    "bin_multi": lambda c: c[0] == "bin",
    "mag_go": lambda c: c[0] == "mag" and c[1] == 0.0,
    "mag_text": lambda c: c[0] == "mag" and c[1] == 1.0,
    "mag_multi": lambda c: c[0] == "mag",
    "mag_multi_tau0": lambda c: c[0] == "mag" and c[4] == 0.0,
}
G = {}


def kern(w):
    return (1.0 - w) * G["Kgo"] + w * G["Kt"]


def target(cfg):
    return G["Y"] if cfg[0] == "bin" else G["T"][cfg[4]]


def predict_configs(tr, te, configs):
    out, S = {}, {}
    mu_bin = G["Y"][tr].mean(0)
    for cfg in configs:
        w = cfg[1]
        if w not in S:
            S[w] = kern(w)[np.ix_(te, tr)]
        Ttr = target(cfg)[tr].astype(np.float64)
        k = len(tr) if cfg[2] == 0 else cfg[2]
        out[cfg] = ek.knn_pred(S[w], Ttr, k, cfg[3], 0.0, Ttr.mean(0))
    return out, mu_bin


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
        for cfg, S in scores.items():
            S = S + 1e-6 * mu
            acc[cfg] += [ek.fast_ap(Y[i], S[a]) for a, i in enumerate(elig)]
    return {c: (float(np.mean(v)) if v else -1.0) for c, v in acc.items()}


def outer_task(args):
    r, fold, tr, te, seed = args
    Y, groups, T0 = G["Y"], G["groups"], G["T"][0.0]
    sc = inner_scores(tr, seed * 7919 + r * 101 + fold)
    chosen = {}
    for name, pred in SUBSETS.items():
        cand = [c for c in CONFIGS if pred(c)]
        chosen[name] = max(cand, key=lambda c: (sc[c], -cand.index(c)))
    need = sorted(set(chosen.values()), key=CONFIGS.index)
    scores, mu = predict_configs(tr, te, need)
    mu_t = T0[tr].mean(0)
    rows = []
    for a, i in enumerate(te):
        if Y[i].sum() < 5:
            continue
        y = Y[i]
        row = {"repeat": r, "col": int(i), "wbid": groups[i], "npos": int(y.sum()),
               "ap_marginal": average_precision_score(y, mu)}
        for name, cfg in chosen.items():
            row[f"ap_{name}"] = average_precision_score(y, scores[cfg][a] + 1e-6 * mu)
        row["rho_marginal"] = spearmanr(mu_t, T0[i])[0]
        for name in ("bin_multi", "mag_multi"):
            row[f"rho_{name}"] = spearmanr(scores[chosen[name]][a] + 1e-6 * mu, T0[i])[0]
        rows.append(row)
    sel = [{"repeat": r, "fold": fold, "model": n, "config": json.dumps(c), "inner_ap": sc[c]}
           for n, c in chosen.items()]
    return rows, sel


def replicate_ceiling(Y, Z, groups, model_df):
    """Predict construct A's calls from the |z| of another construct B of the same WBID."""
    rows = []
    wb = pd.Series(np.arange(len(groups))).groupby(groups).apply(list)
    mu = Y.mean(0)
    per = (model_df.groupby("col").mean(numeric_only=True)) if model_df is not None else None
    for w, idx in wb.items():
        if len(idx) < 2:
            continue
        for a in idx:
            if Y[a].sum() < MIN_POS:
                continue
            for b in idx:
                if b == a:
                    continue
                za, zb = Z[:, a], Z[:, b]
                row = {"wbid": w, "A": int(a), "B": int(b), "npos_A": int(Y[a].sum()), "npos_B": int(Y[b].sum()),
                       "ap_replicate_absz": average_precision_score(Y[a], np.abs(zb) + 1e-6 * mu),
                       "ap_replicate_calls": average_precision_score(Y[a], Y[b] + 1e-6 * mu),
                       "ap_marginal_fullY": average_precision_score(Y[a], mu),
                       "spearman_absz": spearmanr(np.abs(za), np.abs(zb))[0],
                       "pearson_z": float(np.corrcoef(za, zb)[0, 1]),
                       "frac_calls_A_also_called_B": float(Y[b][Y[a] == 1].mean())}
                if per is not None and a in per.index:
                    row.update({f"ap_{c[3:]}": per.loc[a, c] for c in per.columns if c.startswith("ap_")})
                rows.append(row)
    return pd.DataFrame(rows)


def summarise(m, models, min_pos, seed=0):
    d = m[m.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    refs = {"marginal": "ap_marginal", "ep_ridge": "ap_ridge", "bin_multi": "ap_bin_multi"}
    out = []
    for name in ("marginal",) + tuple(models) + ("ep_ridge",):
        col = refs.get(name, f"ap_{name}")
        row = {"model": name, "min_pos": min_pos, "n_wbids": len(d), "ap": d[col].mean()}
        for ref, rc in refs.items():
            if ref == name or name == "marginal":
                continue
            mean, lo, hi = ep._cluster_boot((d[col] - d[rc]).values, np.arange(len(d)), seed=seed)
            row.update({f"d_vs_{ref}": mean, f"d_vs_{ref}_lo": lo, f"d_vs_{ref}_hi": hi})
        if name in ("marginal", "bin_multi", "mag_multi"):
            rc = {"marginal": "rho_marginal"}.get(name, f"rho_{name}")
            row["spearman_logabsz"] = d[rc].mean()
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or Path("results/eval_magnitude_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite")

    groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    fraw, fro, _F = ep.read_matrix(ep.LABEL_SOURCES["dualfdr"])
    wraw, wro, Zfull = ep.read_matrix(WALD)
    assert wro == fro, "Wald and dualFDR readouts differ"
    Z = Zfull[:, ep.occurrence_align(fraw, wraw)]          # (readouts, constructs)
    assert Z.shape[1] == len(groups) and not np.isnan(Z).any()
    A = np.abs(Z.T).astype(np.float32)                     # constructs x readouts
    T = {t: np.log1p(np.maximum(A - t, 0.0)) for t in TAUS}
    Kgo, Kt, cov = ek.build_kernels(groups, a.seed if a.shuffle_control else None)
    G.update(Y=Y, T=T, groups=groups, Kgo=Kgo, Kt=Kt)

    tasks = []
    for r in range(a.repeats):
        perm = np.random.default_rng(a.seed + r).permutation(len(groups))
        for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(perm, groups=groups[perm])):
            tr, te = perm[tr], perm[te]
            assert not set(groups[tr]) & set(groups[te])
            tasks.append((r, fold, tr, te, a.seed))
    print(f"{len(tasks)} outer folds, {len(CONFIGS)} configs, text coverage {cov:.3f}", flush=True)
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
    if not a.shuffle_control:
        replicate_ceiling(Y, Z, groups, df).to_csv(out / "replicate_ceiling.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "shuffle_control": a.shuffle_control, "repeats": a.repeats, "folds": a.folds, "seed": a.seed,
        "w_text": W_TEXT, "k": K_NEI, "gamma": GAMMAS, "tau": TAUS, "n_configs": len(CONFIGS),
        "target": "log1p(max(|z|-tau,0)) of EmpirDE-normalised Wald z", "criterion": "AP of dualFDR<0.05 calls",
        "baseline_file": str(base)}, indent=2))
    pd.set_option("display.width", 240)
    cols = ["model", "n_wbids", "ap", "d_vs_marginal", "d_vs_marginal_lo", "d_vs_marginal_hi",
            "d_vs_bin_multi", "d_vs_bin_multi_lo", "d_vs_bin_multi_hi", "spearman_logabsz"]
    print(summ[summ.min_pos == MIN_POS][[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
