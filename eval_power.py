"""Stage-1 OOF Spearman for raw n_calls vs power-normalised call rate."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd, gzip, csv
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
PIE = os.path.join(ROOT, "migration", "PIE")


def ctrl_expression(groups):
    ctrl = pd.read_csv(os.path.join(ep.DATA, "ctrl_expression_427.csv.gz")).set_index("gene")["ctrl_log1p_cpm"]
    e = np.array([ctrl.get(g, 0.0) for g in groups])
    absent = np.array([g not in ctrl.index for g in groups])
    return np.c_[e, absent].astype(float)


def main():
    groups, readouts, Y, lib, X, T = load(TAU)
    fdr = pd.read_csv("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", index_col=0)
    F = fdr.to_numpy(dtype=float)
    tested = ~np.isnan(F)
    n_tested = tested.sum(0).astype(float)
    n_calls = (tested & (np.nan_to_num(F, nan=1.0) < 0.05)).sum(0).astype(float)
    fe = ctrl_expression(groups)
    targets = {
        "log1p(n_calls)": np.log1p(n_calls),
        "log-odds call rate": np.log((n_calls + 0.5) / (n_tested - n_calls + 0.5)),
        "log1p(n_calls / tested)": np.log1p(n_calls / np.maximum(n_tested, 1) * 1e4),
    }
    out = {k: [] for k in targets}
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        for name, u in targets.items():
            g_te = ep.gate_scores(X[tr], u[tr], X[te])
            g_tr = np.zeros(len(tr))
            for te2 in library_folds(lib[tr], 5, SEED + 1000):
                tr2 = np.setdiff1d(np.arange(len(tr)), te2)
                tr2 = tr2[~np.isin(groups[tr][tr2], groups[tr][te2])]
                g_tr[te2] = ep.gate_scores(X[tr][tr2], u[tr][tr2], X[tr][te2])
            m = LinearRegression().fit(np.c_[g_tr, fe[tr]], u[tr])
            out[name].append(spearmanr(m.predict(np.c_[g_te, fe[te]]), u[te]).statistic)
    for k, v in out.items():
        print("%-26s OOF Spearman %.4f ± %.4f" % (k, np.mean(v), np.std(v)))


if __name__ == "__main__":
    main()