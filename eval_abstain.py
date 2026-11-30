"""Risk-coverage (abstention) for the two-kNN disagreement signal, on library-out folds."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import eval_protocol as ep
from eval_stratum import load, library_folds, p_knn, TAU

SEED = 20261129


def main():
    groups, readouts, Y, lib, X, T = load(TAU)
    n = Y.sum(1).astype(int)
    rows = []
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        marg = Y[tr].mean(0)
        S_go = ep.predict("knn", X[tr], Y[tr], X[te], marg)
        S_tx = p_knn(T[tr], Y[tr], T[te], None, marg)
        gate = ep.gate_scores(X[tr], (n[tr] >= TAU).astype(float), X[te])
        for a, i in enumerate(te):
            if Y[i].sum() < 10:
                continue
            rows.append({
                "col": int(i), "wbid": groups[i], "npos": int(Y[i].sum()),
                "ap_go": average_precision_score(Y[i], S_go[a]),
                "ap_tx": average_precision_score(Y[i], S_tx[a]),
                "ap_avg": average_precision_score(Y[i], (S_go[a] + S_tx[a]) / 2),
                "ap_marg": average_precision_score(Y[i], marg),
                "disagree": 1 - spearmanr(S_go[a], S_tx[a]).statistic,
                "gate": float(gate[a]),
            })
    d = pd.DataFrame(rows)
    per = d.groupby("wbid").mean(numeric_only=True)
    print("evaluated: %d constructs / %d WBIDs" % (len(d), len(per)))
    print("mean AP: go %.4f | text %.4f | avg %.4f | marginal %.4f" % (
        per.ap_go.mean(), per.ap_tx.mean(), per.ap_avg.mean(), per.ap_marg.mean()))
    print()
    for sig, name, asc in (("disagree", "disagreement (low = confident)", True),
                           ("gate", "gate score (high = confident)", False),
                           ("ap_marg", "CONTROL: rank by the marginal AP itself", False)):
        order = per[sig].sort_values(ascending=asc).index
        print("%s" % name)
        for cov in (1.0, 0.8, 0.6, 0.4, 0.2):
            k = max(int(len(order) * cov), 10)
            sel = per.loc[order[:k]]
            print("  coverage %3.0f%%  n=%3d  AP_avg %.4f  AP_go %.4f  (marginal %.4f)" % (
                cov * 100, k, sel.ap_avg.mean(), sel.ap_go.mean(), sel.ap_marg.mean()))
        exc = per.loc[order[k:]]
        print("  excluded tail: n=%d  AP_avg %.4f (abstained set should be worse)" % (len(exc), exc.ap_avg.mean()))
        print()


if __name__ == "__main__":
    main()