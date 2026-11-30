"""Is the tissue profile a better expression estimate than the WPS bulk control mean?"""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
PIE = os.path.join(ROOT, "migration", "PIE")


def main():
    groups, readouts, Y, lib, X, _ = load(TAU)
    n_calls = Y.sum(1).astype(float)
    y = (n_calls >= TAU).astype(int)

    ctrl = pd.read_csv("data/ctrl_expression_427.csv.gz").set_index("gene")["ctrl_log1p_cpm"]
    tx = pd.read_csv(os.path.join(PIE, "roux_day1_four_tissue.csv"), index_col=0)
    feat = pd.read_csv(os.path.join(PIE, "roux_d1/GSM6338211_features_TC2_d1_1.tsv.gz"), sep="\t", header=None, names=["id","name","type"])
    name2id = dict(zip(feat.name.astype(str), feat.id.astype(str)))
    tx.index = [name2id.get(g, g) for g in tx.index]
    tx = tx.groupby(level=0).max()

    genes = [g for g in groups if g in tx.index]
    print("constructs with tissue profile: %d / %d" % (len(genes), len(groups)), flush=True)
    wps = np.array([ctrl.get(g, np.nan) for g in genes])
    roux_sum = np.log1p(np.expm1(tx.loc[genes]).sum(1).to_numpy())
    roux_max = tx.loc[genes].max(1).to_numpy()
    roux_mean = tx.loc[genes].mean(1).to_numpy()
    calls = np.array([n_calls[list(groups).index(g)] for g in genes])

    for name, v in (("WPS ctrl log1p CPM", wps), ("Roux sum log1p CPM", roux_sum),
                    ("Roux max tissue", roux_max), ("Roux mean tissue", roux_mean)):
        ok = np.isfinite(v)
        r = spearmanr(calls[ok], v[ok])
        print("  n_calls ~ %-20s rho=%+.3f (n=%d)" % (name, r.statistic, ok.sum()))
    ok = np.isfinite(wps)
    print("  WPS vs Roux-sum: rho=%+.3f" % spearmanr(wps[ok], roux_sum[ok]).statistic)

    # gate with each expression variant (+ GO score)
    def gate(expr_vecs, names):
        accs = {n: [] for n in names}
        for te in library_folds(lib, 10, SEED):
            tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
            g_te = ep.gate_scores(X[tr], y[tr].astype(float), X[te])
            g_tr = np.zeros(len(tr))
            for te2 in library_folds(lib[tr], 5, SEED + 1000):
                tr2 = np.setdiff1d(np.arange(len(tr)), te2)
                tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
                g_tr[te2] = ep.gate_scores(X[tr][tr2], y[tr][tr2].astype(float), X[tr][te2])
            for nm, E in expr_vecs.items():
                A = np.c_[g_tr, E[tr]]; B = np.c_[g_te, E[te]]
                m = LogisticRegression(max_iter=1000).fit(A, y[tr])
                accs[nm].append(roc_auc_score(y[te], m.predict_proba(B)[:, 1]))
        return {k: float(np.mean(v)) for k, v in accs.items()}

    n = len(groups)
    wps_full = np.array([ctrl.get(g, 0.0) for g in groups])
    tx_map = {g: i for i, g in enumerate(tx.index)}
    rsum_full = np.array([np.log1p(np.expm1(tx.loc[g]).sum()) if g in tx_map else np.nan for g in groups])
    flag = np.isnan(rsum_full).astype(float)
    rsum_full = np.nan_to_num(rsum_full, nan=float(np.nanmean(rsum_full)))
    E = {
        "WPS ctrl": np.c_[wps_full],
        "Roux sum": np.c_[rsum_full, flag],
        "both": np.c_[wps_full, rsum_full, flag],
    }
    res = gate(E, list(E))
    print()
    for k, v in res.items():
        print("  gate AUC with %-10s: %.4f" % (k, v))


if __name__ == "__main__":
    main()