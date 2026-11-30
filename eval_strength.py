#!/usr/bin/env python3
"""Stage-1 (strength) feature and model comparison, as reported in STRENGTH_PREDICTION.md.

Splits: library-out 10 folds (same as eval_stratum/eval_pseudotime), target u = log1p(n_calls),
GO enters as the dual-ridge score (inner out-of-fold on the training side), then OLS.

python eval_strength.py            # feature sets, OLS only
python eval_strength.py --models   # adds HistGBM / LightGBM / RF / ExtraTrees
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

DATA = Path("data")
SEED = 20261129


def base_features(groups):
    """expr, paralog (needs esm/emb6b.npy), string, alliance, tissue profile."""
    f = {}
    ctrl = pd.read_csv(DATA / "ctrl_expression_427.csv.gz").set_index("gene")["ctrl_log1p_cpm"]
    f["expr"] = np.c_[[ctrl.get(g, 0.0) for g in groups], [g not in ctrl.index for g in groups]].astype(float)

    emb_p, id_p = Path("esm/emb6b.npy"), Path("esm/sae_active.npz")
    if emb_p.exists() and id_p.exists():
        E = np.asarray(np.load(emb_p, mmap_mode="r"), np.float32)
        ids = [str(x) for x in np.load(id_p, allow_pickle=False)["ids"]]
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        S = E @ E.T
        np.fill_diagonal(S, 0.0)
        par = pd.DataFrame({"c85": (S > 0.85).sum(1), "c90": (S > 0.90).sum(1),
                            "c95": (S > 0.95).sum(1), "top5": np.sort(S, 1)[:, -5:].mean(1)}, index=ids)
        f["paralog"] = np.array([[par.at[g, c] if g in par.index else 0.0 for c in par.columns] for g in groups], float)
    else:
        f["paralog"] = np.zeros((len(groups), 4))

    st = pd.read_csv(DATA / "string_6239_v12_wbgene_min400.tsv.gz", sep="\t")
    st.columns = ["g1", "g2", "score"]
    d7 = pd.concat([st[st.score >= 700].g1, st[st.score >= 700].g2]).value_counts()
    d4 = pd.concat([st[st.score >= 400].g1, st[st.score >= 400].g2]).value_counts()
    ms = st[st.score >= 400].groupby("g1").score.mean()
    f["string"] = np.array([[d4.get(g, 0), d7.get(g, 0), ms.get(g, 0.0)] for g in groups], float)

    al = pd.read_csv(DATA / "alliance_features_970.csv").set_index("gene")
    f["alliance"] = np.array([[al.at[g, c] if g in al.index else 0.0 for c in ("n_pheno", "has_lethal", "has_sterile")]
                              for g in groups], float)

    prof = pd.read_csv(DATA / "cengen_tissue_profile_970.csv", index_col=0)
    colmean = prof.mean()
    f["tissue"] = np.array([prof.loc[g].to_numpy() if g in prof.index else colmean.to_numpy() for g in groups], float)
    return f


def models():
    out = {"OLS": lambda: LinearRegression()}
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
    out["HistGBM"] = lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05,
                                                           min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    out["RF"] = lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.3,
                                              n_jobs=-1, random_state=0)
    out["ExtraTrees"] = lambda: ExtraTreesRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.3,
                                                    n_jobs=-1, random_state=0)
    try:
        import lightgbm as lgb
        out["LightGBM"] = lambda: lgb.LGBMRegressor(n_estimators=300, num_leaves=7, min_child_samples=20,
                                                    learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                                    colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, random_state=0)
    except Exception:
        print("[skip] lightgbm unavailable")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true")
    a = ap.parse_args()
    groups, readouts, Y, lib, X, _ = load(TAU)
    f = base_features(groups)
    u = np.log1p(Y.sum(1).astype(int))
    sets = {
        "go only": None,
        "go+expr": f["expr"],
        "go+expr+string": np.c_[f["expr"], f["string"]],
        "go+expr+paralog": np.c_[f["expr"], f["paralog"]],
        "go+expr+alliance": np.c_[f["expr"], f["alliance"]],
        "go+expr+tissue41": np.c_[f["expr"], f["tissue"]],
        "go+expr+all": np.c_[f["expr"], f["paralog"], f["string"], f["alliance"], f["tissue"]],
    }
    M = models() if a.models else {"OLS": lambda: LinearRegression()}
    acc = {(k, m): [] for k in sets for m in M}
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        g_te = ep.gate_scores(X[tr], u[tr], X[te])
        g_tr = np.zeros(len(tr))
        for te2 in library_folds(lib[tr], 5, SEED + 1000):
            tr2 = np.setdiff1d(np.arange(len(tr)), te2)
            tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
            g_tr[te2] = ep.gate_scores(X[tr][tr2], u[tr][tr2], X[tr][te2])
        for name, cols in sets.items():
            A_tr = np.c_[g_tr, cols[tr]] if cols is not None else np.c_[g_tr]
            A_te = np.c_[g_te, cols[te]] if cols is not None else np.c_[g_te]
            for mname, mk in M.items():
                acc[(name, mname)].append(spearmanr(mk().fit(A_tr, u[tr]).predict(A_te), u[te]).statistic)
    print("%-20s %s" % ("feature set", " ".join("%10s" % m for m in M)))
    for k in sets:
        print("%-20s %s" % (k, " ".join("%10.4f" % np.mean(acc[(k, m)]) for m in M)))


if __name__ == "__main__":
    main()