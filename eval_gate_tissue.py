"""Does whole-animal tissue expression improve the gate ("will it respond?")?"""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
PIE = os.path.join(ROOT, "migration", "PIE")


def ctrl_expression(groups):
    ctrl = pd.read_csv(os.path.join(ep.DATA, "ctrl_expression_427.csv.gz")).set_index("gene")["ctrl_log1p_cpm"]
    e = np.array([ctrl.get(g, 0.0) for g in groups])
    absent = np.array([g not in ctrl.index for g in groups])
    return np.c_[e, absent].astype(float)


def tissue(groups):
    p = pd.read_csv(os.path.join(PIE, "cao_tissue_profile.csv"), index_col=0)
    cols = list(p.columns)
    cm = p.mean(0).to_numpy()
    T = np.array([p.loc[g].to_numpy() if g in p.index else cm for g in groups], float)
    share = T / np.maximum(T.sum(1, keepdims=True), 1e-6)
    return T, share


def main():
    groups, readouts, Y, lib, X, T_txt = load(TAU)
    n = Y.sum(1).astype(int)
    y = (n >= TAU).astype(int)
    fe = ctrl_expression(groups)
    prof, share = tissue(groups)
    print("genes %d | tissue dims %d | positives %.2f" % (len(groups), prof.shape[1], y.mean()), flush=True)
    base = []
    tis = []
    tis_gbm = []
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        g_te = ep.gate_scores(X[tr], y[tr].astype(float), X[te])
        g_tr = np.zeros(len(tr))
        for te2 in library_folds(lib[tr], 5, SEED + 1000):
            tr2 = np.setdiff1d(np.arange(len(tr)), te2)
            tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
            g_tr[te2] = ep.gate_scores(X[tr][tr2], y[tr][tr2].astype(float), X[tr][te2])
        A = np.c_[g_tr, fe[tr]]; B = np.c_[g_te, fe[te]]
        m = LogisticRegression(max_iter=1000).fit(A, y[tr])
        base.append(roc_auc_score(y[te], m.predict_proba(B)[:, 1]))
        A2 = np.c_[A, prof[tr], share[tr]]; B2 = np.c_[B, prof[te], share[te]]
        m2 = LogisticRegression(max_iter=1000).fit(A2, y[tr])
        tis.append(roc_auc_score(y[te], m2.predict_proba(B2)[:, 1]))
        g2 = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05,
                                            min_samples_leaf=20, l2_regularization=1.0,
                                            random_state=0).fit(A2, y[tr])
        tis_gbm.append(roc_auc_score(y[te], g2.predict_proba(B2)[:, 1]))
    print("gate AUC (mean over folds):")
    print("  GO+expr (logistic)          %.4f +- %.4f" % (np.mean(base), np.std(base)))
    print("  + tissue 28 (logistic)      %.4f +- %.4f  (%+.4f)" % (np.mean(tis), np.std(tis), np.mean(tis) - np.mean(base)))
    print("  + tissue 28 (HistGBM)       %.4f +- %.4f  (%+.4f)" % (np.mean(tis_gbm), np.std(tis_gbm), np.mean(tis_gbm) - np.mean(base)))


if __name__ == "__main__":
    main()