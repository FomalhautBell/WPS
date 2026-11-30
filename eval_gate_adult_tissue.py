"""Gate with adult (day-1) four-tissue expression from Roux 2023."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
PIE = os.path.join(ROOT, "migration", "PIE")


def ctrl_expression(groups):
    ctrl = pd.read_csv(os.path.join(ep.DATA, "ctrl_expression_427.csv.gz")).set_index("gene")["ctrl_log1p_cpm"]
    return np.c_[[ctrl.get(g, 0.0) for g in groups], [g not in ctrl.index for g in groups]].astype(float)


def tissue(groups):
    p = pd.read_csv(os.path.join(PIE, "roux_day1_four_tissue.csv"), index_col=0)
    cm = p.mean().to_numpy()
    T = np.array([p.loc[g].to_numpy() if g in p.index else cm for g in groups], float)
    share = T / np.maximum(T.sum(1, keepdims=True), 1e-6)
    return T, share


def main():
    groups, readouts, Y, lib, X, _ = load(TAU)
    y = (Y.sum(1).astype(int) >= TAU).astype(int)
    fe = ctrl_expression(groups)
    prof, share = tissue(groups)
    print("genes %d | tissues %s | positives %.2f" % (len(groups), list(prof.T.shape), y.mean()), flush=True)
    base, ti, tg = [], [], []
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        g_te = ep.gate_scores(X[tr], y[tr].astype(float), X[te])
        g_tr = np.zeros(len(tr))
        for te2 in library_folds(lib[tr], 5, SEED + 1000):
            tr2 = np.setdiff1d(np.arange(len(tr)), te2)
            tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
            g_tr[te2] = ep.gate_scores(X[tr][tr2], y[tr][tr2].astype(float), X[tr][te2])
        A = np.c_[g_tr, fe[tr]]; B = np.c_[g_te, fe[te]]
        base.append(roc_auc_score(y[te], LogisticRegression(max_iter=1000).fit(A, y[tr]).predict_proba(B)[:, 1]))
        A2 = np.c_[A, prof[tr], share[tr]]; B2 = np.c_[B, prof[te], share[te]]
        ti.append(roc_auc_score(y[te], LogisticRegression(max_iter=1000).fit(A2, y[tr]).predict_proba(B2)[:, 1]))
        tg.append(roc_auc_score(y[te], HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05,
                                                                 min_samples_leaf=20, l2_regularization=1.0,
                                                                 random_state=0).fit(A2, y[tr]).predict_proba(B2)[:, 1]))
    print("gate AUC: GO+expr %.4f | +4 tissue (logit) %.4f (%+.4f) | +4 tissue (GBM) %.4f (%+.4f)" % (
        np.mean(base), np.mean(ti), np.mean(ti) - np.mean(base), np.mean(tg), np.mean(tg) - np.mean(base)))


if __name__ == "__main__":
    main()